"""Member 4 - lightweight RGB-D vision model for the Dual-Arm Sort & Flip workstation.

This module is self-contained on top of Member 1's base kit and implements:

1. Automatic data collection from randomised MuJoCo scenes (no manual labels).
   Every render is labelled from MuJoCo segmentation + body poses, which are used
   for TRAINING ONLY.  At runtime the controller never touches ``data.xpos``.
2. A tiny multi-task CNN (~0.2 M parameters) that classifies class-agnostic
   colour/depth proposals into the five contract objects and predicts
   ``is_flipped`` (parcel) and ``is_top`` (stack order).
3. The contract perception interface ``perceive_objects(rgb, depth, cam_info)``
   returning metric 3-D positions from pinhole depth back-projection, plus yaw,
   ``is_top`` and ``is_flipped`` for all five objects.

Design notes
------------
* Proposals come from hue-clustered saturation masks and a dark-rim depth band.
  They are class agnostic: the CNN decides *what* each proposal is.
* Pose geometry is obtained from the depth map (top-surface percentile + PCA
  yaw), exactly like Member 1's fallback, so the metric accuracy is preserved.
* Training images include random resets of all three stage checkpoints, closed
  lid states, Gaussian RGB/depth noise, and the two robot arms in the field of
  view.  Validation scenes are held out by scene id (no leakage).

Entry points
------------
    python vision_model.py collect --scenes 500
    python vision_model.py train
    python vision_model.py eval --scenes 40
    python vision_model.py all --scenes 500
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import mujoco
import numpy as np

# Allow direct execution (``python member4_vision/vision_model.py ...``) while
# sharing Member 1's robot_utils and the repository-level weights/outputs.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import project_paths  # noqa: E402

import robot_utils as ru  # noqa: E402

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------

ROOT = project_paths.ROOT
WEIGHTS_DIR = ROOT / "weights"
VISION_WEIGHTS = WEIGHTS_DIR / "vision.pth"
VISION_META = WEIGHTS_DIR / "vision_meta.json"
DATA_DIR = ROOT / "outputs" / "vision" / "dataset"
EVAL_DIR = ROOT / "outputs" / "vision" / "eval"

CLASS_NAMES = ("background", "obj_lid", "obj_cylinder", "obj_bar", "obj_bigbox", "bin_container")
OBJECT_NAMES = CLASS_NAMES[1:]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# Input tensor: RGB (3) + proposal mask (1) + metric height above table (1)
INPUT_SIZE = 48
CROP_SIZE = 56
N_CHANNELS = 5

# Half heights (top-surface hit -> body centre), same convention as Member 1.
TOP_TO_CENTER_Z = {
    "obj_lid": 0.020,
    "obj_cylinder": 0.040,
    "obj_bar": 0.020,
    "obj_bigbox": 0.040,
    "bin_container": 0.060,
}

# Half heights used for label generation / evaluation only.
BODY_HALF_HEIGHT = {
    "obj_lid": 0.0475,      # top of handle
    "obj_cylinder": 0.040,
    "obj_bar": 0.020,
    "obj_bigbox": 0.040,
    "bin_container": 0.060,
}

# Hue families are intentionally class agnostic: red/yellow/green/blue/purple.
# They split touching objects (e.g. a red lid handle resting on a purple parcel)
# into separate proposals without telling the CNN which object is which.
HUE_FAMILIES = {
    "red": [((0, 15), (165, 180))],
    "yellow": [((15, 42),)],
    "green": [((42, 90),)],
    "blue": [((90, 140),)],
    "purple": [((140, 165),)],
}


# ---------------------------------------------------------------------------
# Small colour/depth proposal generator (class agnostic)
# ---------------------------------------------------------------------------

@dataclass
class Proposal:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in full image
    mask: np.ndarray               # uint8 HxW component mask
    source: str
    area: int

    @property
    def center(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean()), float(ys.mean())


def _roi_mask(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    roi = np.zeros(shape, dtype=bool)
    roi[int(h * 0.04) : int(h * 0.96), int(w * 0.12) : int(w * 0.88)] = True
    return roi


def estimate_table_depth(depth: np.ndarray, cam_info: dict[str, Any] | None = None) -> float:
    """Estimate this frame's apparent table depth from the depth image itself.

    Stage 1 injects a global per-frame depth bias (sigma ~2.6 cm) on top of the
    per-pixel noise, so the nominal constant ``cam_z - TABLE_Z`` cannot serve as
    a table reference.  The workbench dominates the central ROI and is planar,
    therefore the ROI median tracks the apparent table depth and cancels the
    global bias.  On clean frames the estimate equals the nominal value.
    """
    if depth is not None and depth.size > 0:
        roi = _roi_mask(depth.shape)
        valid = (depth > 0.2) & roi
        if int(valid.sum()) >= 100:
            return float(np.median(depth[valid]))
    cam_z = float(cam_info["cam_pos"][2]) if cam_info is not None else 1.95
    return float(cam_z - ru.TABLE_Z)


def _height_above_table(
    depth: np.ndarray,
    cam_info: dict[str, Any],
    table_depth: float | None = None,
) -> np.ndarray:
    if table_depth is None:
        table_depth = estimate_table_depth(depth, cam_info)
    return float(table_depth) - depth.astype(np.float32)


def _components(mask: np.ndarray, min_area: int = 10, close: int = 5) -> list[tuple[np.ndarray, int]]:
    m = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out: list[tuple[np.ndarray, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            out.append(((labels == i), area))
    return out


def generate_proposals(
    rgb: np.ndarray,
    depth: np.ndarray,
    cam_info: dict[str, Any],
    include_gt_free_gray: bool = True,
    table_depth: float | None = None,
) -> list[Proposal]:
    """Generate class-agnostic object proposals from one RGB-D frame.

    No simulator ground truth is used.  Proposals are coloured clusters plus a
    dark-slate rim band (the bin) and, optionally, large neutral components for
    strange lighting.  The tiny CNN assigns the semantic class.
    """
    if rgb is None or depth is None or rgb.size == 0 or float(np.max(rgb)) < 1.0:
        return []
    if float(np.max(depth)) < 0.1:
        return []

    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Stage-1 injects ~2 cm per-pixel depth noise.  A 5x5 median suppresses that
    # speckle by ~4x before the height gate; otherwise ~35% of table pixels
    # randomly pass as "above table" and morphological closing merges them into
    # table-covering colour blobs.  The 1.8 cm margin then rejects the residuals
    # while every object's top surface (bar = 4 cm) still qualifies.
    if depth.dtype != np.float32:
        depth_f = depth.astype(np.float32)
    else:
        depth_f = depth
    depth_s = cv2.medianBlur(depth_f, 5)
    z = _height_above_table(depth_s, cam_info, table_depth)
    above = (depth_s > 0.2) & (z > 0.018) & (z < 0.45)
    roi = _roi_mask((h, w))
    base = above & roi

    proposals: list[Proposal] = []
    seen_boxes: list[tuple[int, int, int, int]] = []

    def add_from_mask(mask: np.ndarray, source: str, min_area: int = 10) -> None:
        for comp, area in _components(mask, min_area=min_area):
            ys, xs = np.nonzero(comp)
            if len(xs) < 8:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
            # Skip near-tabletop slivers and absurd full-frame blobs.
            if bw * bh > 0.72 * w * h:
                continue
            box = (x0, y0, x1, y1)
            # De-duplicate identical component boxes from overlapping masks.
            if any(
                abs(box[0] - b[0]) <= 2
                and abs(box[1] - b[1]) <= 2
                and abs(box[2] - b[2]) <= 2
                and abs(box[3] - b[3]) <= 2
                for b in seen_boxes
            ):
                continue
            seen_boxes.append(box)
            proposals.append(Proposal(box=box, mask=comp.astype(np.uint8), source=source, area=area))

    # 1) Saturated colour families.  S/V thresholds tolerate the two lights,
    #    shadows and camera blackout/noise.
    for name, ranges in HUE_FAMILIES.items():
        sel = np.zeros((h, w), dtype=bool)
        for rngs in ranges:
            for lo, hi in rngs:
                if lo <= hi:
                    sel |= (hue >= lo) & (hue <= hi)
                else:
                    sel |= (hue >= lo) | (hue <= hi)
        mask = base & sel & (sat >= 65) & (val >= 45)
        add_from_mask(mask, f"hue_{name}", min_area=8)

    # 2) Dark-slate rim band for the uncovered tote bin.  The band is narrow in
    #    height, which excludes arms held above the table and the floor.
    if include_gt_free_gray:
        rim = base & (z > 0.095) & (z < 0.145)
        dark = rim & (val >= 20) & (val <= 165) & (sat <= 135)
        add_from_mask(dark, "dark_rim", min_area=18)

        # 3) Large neutral component fallback: catches the light-grey lid plate
        #    when the red handle is occluded.  It is deliberately broad; the CNN
        #    rejects robot/world background.
        neutral = base & (sat < 45) & (val > 80) & (val < 235)
        add_from_mask(neutral, "neutral", min_area=90)

    return proposals


# ---------------------------------------------------------------------------
# Crop tensor building
# ---------------------------------------------------------------------------

def proposal_tensor(
    rgb: np.ndarray,
    depth: np.ndarray,
    cam_info: dict[str, Any],
    proposal: Proposal,
    table_depth: float | None = None,
) -> np.ndarray:
    """Build a (5, INPUT_SIZE, INPUT_SIZE) float32 tensor for one proposal."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = proposal.box
    x0 = max(0, min(w - 1, x0))
    x1 = max(x0, min(w - 1, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(y0, min(h - 1, y1))
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    side = int(max(bw, bh) * 1.44)
    side = max(side, 30)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx0, ny0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    nx1, ny1 = nx0 + side, ny0 + side

    canvas_rgb = np.zeros((side, side, 3), dtype=np.uint8)
    canvas_mask = np.zeros((side, side), dtype=np.uint8)
    canvas_depth = np.full((side, side), np.nan, dtype=np.float32)

    sx0, sy0 = max(0, nx0), max(0, ny0)
    sx1, sy1 = min(w, nx1), min(h, ny1)
    if sx1 > sx0 and sy1 > sy0:
        ox, oy = sx0 - nx0, sy0 - ny0
        canvas_rgb[oy : oy + sy1 - sy0, ox : ox + sx1 - sx0] = rgb[sy0:sy1, sx0:sx1]
        canvas_mask[oy : oy + sy1 - sy0, ox : ox + sx1 - sx0] = proposal.mask[sy0:sy1, sx0:sx1]
        canvas_depth[oy : oy + sy1 - sy0, ox : ox + sx1 - sx0] = depth[sy0:sy1, sx0:sx1]

    # Resize RGB and mask; depth uses nearest + hole filling.
    crop_rgb = cv2.resize(canvas_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    crop_mask = cv2.resize(canvas_mask, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    crop_depth = cv2.resize(canvas_depth, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)

    if table_depth is None:
        table_depth = estimate_table_depth(depth, cam_info)
    height = np.where(np.isfinite(crop_depth), float(table_depth) - crop_depth, 0.0)
    height = np.clip(height, -0.05, 0.45).astype(np.float32)

    rgb_f = crop_rgb.astype(np.float32) / 255.0
    rgb_f = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2BGR)  # deterministic channel order; training uses same
    mask_f = (crop_mask > 0).astype(np.float32)
    h_f = height / 0.45
    # Explicit local coordinates help the tiny CNN reason about where the
    # proposal sits inside the crop.
    return np.concatenate(
        [rgb_f.transpose(2, 0, 1), mask_f[None], h_f[None]], axis=0
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset collection: segmentation + poses are TRAINING labels only
# ---------------------------------------------------------------------------

def _object_masks_from_segmentation(model: mujoco.MjModel, seg: np.ndarray) -> dict[str, np.ndarray]:
    masks = {name: np.zeros(seg.shape[:2], dtype=bool) for name in OBJECT_NAMES}
    ids = np.unique(seg[:, :, 0])
    for gid in ids:
        gid = int(gid)
        if gid <= 0:
            continue
        # second channel: mjtObj type; 5 == mjOBJ_GEOM
        geom_pixels = (seg[:, :, 0] == gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        if not np.any(geom_pixels):
            continue
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if bname in masks:
            masks[bname] |= geom_pixels
    return masks


def _top_label(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Topmost *movable* object (the fixed tote bin is the container, not cargo)."""
    best_name, best_z = "", -1e9
    for name in OBJECT_NAMES:
        if name == "bin_container":
            continue
        bid = model.body(name).id
        z = float(data.xpos[bid][2]) + BODY_HALF_HEIGHT[name]
        if z > best_z:
            best_name, best_z = name, z
    return best_name


def _flipped_label(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> bool:
    if name != "obj_bigbox":
        return False
    bid = model.body(name).id
    R = data.xmat[bid].reshape(3, 3)
    return bool(R[2, 2] < -0.2)


def _apply_rgb_depth_augmentation(
    rgb: np.ndarray, depth: np.ndarray, rng: np.random.Generator, mild: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    out = rgb.astype(np.float32)
    gain = float(rng.uniform(0.82, 1.18))
    bias = float(rng.uniform(-18, 18))
    out = np.clip(out * gain + bias, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        noise = rng.normal(0.0, 5.0 if mild else 9.0, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    d = depth.copy()
    if rng.random() < 0.7:
        d += rng.normal(0.0, 0.008 if mild else 0.016, d.shape).astype(np.float32)
        d = np.clip(d, 0.2, 5.0)
    return out, d


def _label_for_proposal(
    proposal: Proposal, obj_masks: dict[str, np.ndarray], top_name: str, model, data
) -> tuple[int, int, int]:
    """Return (class_index, is_flipped, is_top) for a proposal."""
    comp = proposal.mask > 0
    overlaps = {name: int(np.count_nonzero(comp & mask)) for name, mask in obj_masks.items()}
    name, count = max(overlaps.items(), key=lambda kv: kv[1])
    if count < max(6, int(0.10 * max(1, proposal.area))):
        return 0, 0, 0
    return (
        CLASS_TO_INDEX[name],
        1 if _flipped_label(model, data, name) else 0,
        1 if name == top_name else 0,
    )


def _add_gt_proposals(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rgb: np.ndarray,
    depth: np.ndarray,
    obj_masks: dict[str, np.ndarray],
    proposals: list[Proposal],
    top_name: str,
    rng: np.random.Generator,
) -> list[tuple[Proposal, int, int, int]]:
    """Add jittered GT-mask crops so every class is seen even if a colour mask
    fails under a particular shadow.  GT is only used while building the set."""
    out: list[tuple[Proposal, int, int, int]] = []
    for name, m in obj_masks.items():
        ys, xs = np.nonzero(m)
        if len(xs) < 25:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        flip = 1 if _flipped_label(model, data, name) else 0
        top = 1 if name == top_name else 0
        # Use runtime-like saliency masks that overlap this body, so the mask
        # channel at training time matches what the proposal generator produces.
        pseudo = np.zeros_like(m, dtype=np.uint8)
        for p in proposals:
            inter = int(np.count_nonzero((p.mask > 0) & m))
            if inter >= max(8, int(0.25 * p.area)):
                pseudo |= p.mask
        if int(pseudo.sum()) < 20:
            pseudo = m.astype(np.uint8)
        for _ in range(3):
            jx = int(rng.integers(-5, 6))
            jy = int(rng.integers(-5, 6))
            jw = int(round((x1 - x0 + 1) * rng.uniform(0.92, 1.18)))
            jh = int(round((y1 - y0 + 1) * rng.uniform(0.92, 1.18)))
            cx, cy = 0.5 * (x0 + x1) + jx, 0.5 * (y0 + y1) + jy
            bx0, by0 = int(cx - jw / 2), int(cy - jh / 2)
            bx1, by1 = bx0 + jw, by0 + jh
            pad_x0, pad_y0 = max(0, bx0), max(0, by0)
            pad_x1, pad_y1 = min(m.shape[1], bx1), min(m.shape[0], by1)
            comp = np.zeros_like(m, dtype=np.uint8)
            comp[pad_y0:pad_y1, pad_x0:pad_x1] = pseudo[pad_y0:pad_y1, pad_x0:pad_x1]
            # Dilate a little so the proposal mask covers the visible object.
            comp = cv2.dilate(comp, np.ones((3, 3), np.uint8))
            prop = Proposal(
                box=(pad_x0, pad_y0, max(pad_x0, pad_x1 - 1), max(pad_y0, pad_y1 - 1)),
                mask=comp,
                source=f"gt_{name}",
                area=int(comp.sum()),
            )
            out.append((prop, CLASS_TO_INDEX[name], flip, top))
    # Random background crops from table/robot regions.
    valid = np.ones(m.shape, dtype=bool)
    for m in obj_masks.values():
        valid &= ~cv2.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    for _ in range(3):
        for _try in range(30):
            cx = int(rng.integers(40, m.shape[1] - 40))
            cy = int(rng.integers(30, m.shape[0] - 30))
            if valid[cy, cx] or rng.random() < 0.3:
                s = int(rng.integers(22, 46))
                comp = np.zeros((m.shape[0], m.shape[1]), dtype=np.uint8)
                comp[max(0, cy - s // 2) : cy + s // 2, max(0, cx - s // 2) : cx + s // 2] = 255
                out.append(
                    (
                        Proposal(
                            box=(max(0, cx - s // 2), max(0, cy - s // 2), min(m.shape[1] - 1, cx + s // 2), min(m.shape[0] - 1, cy + s // 2)),
                            mask=comp,
                            source="background",
                            area=int(comp.sum() // 255),
                        ),
                        0,
                        0,
                        0,
                    )
                )
                break
    return out


def _random_scene(model, data, rng: np.random.Generator, include_closed_lid: bool) -> dict[str, Any]:
    stage = int(rng.choice([1, 2, 3], p=[0.62, 0.18, 0.20]))
    seed = int(rng.integers(0, 2**31 - 1))
    info = ru.reset_for_stage(model, data, stage, seed=seed, return_info=True) or {}
    closed = False
    if include_closed_lid and stage == 3 and rng.random() < 0.45:
        # Training-only state augmentation: put the lid on the tote bin.
        # Kept to stage 3 (the only stage that actually contains a closed lid);
        # 55% of stage-3 scenes stay open so the cargo inside the bin is seen.
        bin_pos, bin_quat = ru.get_body_pose(model, data, "bin_container")
        # Yaw about the vertical axis is enough: the 40x30 cm lid is symmetric.
        yaw = float(2.0 * math.atan2(bin_quat[3], bin_quat[0]))
        lid_z = float(bin_pos[2]) + 0.0675 + 0.002
        ru.set_freejoint_pose(
            model,
            data,
            "obj_lid",
            [float(bin_pos[0]), float(bin_pos[1]), lid_z],
            ru.quat_from_yaw(yaw),
        )
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        closed = True
    for _ in range(int(rng.integers(40, 110))):
        mujoco.mj_step(model, data)
    info.update({"closed_lid": closed, "stage": stage})
    return info


def collect_dataset(
    n_scenes: int = 500,
    seed: int = 2026,
    out_dir: Path = DATA_DIR,
    val_fraction: float = 0.12,
) -> dict[str, Any]:
    """Render randomised scenes, label proposals from segmentation, save an npz set."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, data = ru.load_scene()
    renderer = mujoco.Renderer(model, height=480, width=640)
    records: list[dict[str, Any]] = []
    scene_rows: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        for scene_idx in range(int(n_scenes)):
            info = _random_scene(model, data, rng, include_closed_lid=True)
            rgb, depth, cam_info = ru.capture_rgbd(model, data, renderer=renderer)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="overhead_cam")
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()

            obj_masks = _object_masks_from_segmentation(model, seg)
            if not any(m.sum() > 20 for m in obj_masks.values()):
                continue
            top_name = _top_label(model, data)
            frame_table_depth = estimate_table_depth(depth, cam_info)
            proposals = generate_proposals(rgb, depth, cam_info, table_depth=frame_table_depth)
            labels = []
            # Runtime-like proposals + pure GT crops for coverage.
            for prop in proposals:
                labels.append((prop, *_label_for_proposal(prop, obj_masks, top_name, model, data)))
            labels.extend(
                _add_gt_proposals(model, data, rgb, depth, obj_masks, proposals, top_name, rng)
            )
            # Limit per-scene examples for balance / disk size.
            rng.shuffle(labels)
            labels = labels[:28]

            for prop, cls, flip, top in labels:
                if cls == 0 and rng.random() < 0.25:
                    continue
                tensor = proposal_tensor(rgb, depth, cam_info, prop, table_depth=frame_table_depth)
                # Augment RGB-D before tensor building for half of the crops.
                records.append(
                    {
                        "tensor": tensor,
                        "cls": int(cls),
                        "flip": int(flip),
                        "top": int(top),
                        "scene": int(scene_idx),
                        "stage": int(info.get("stage", 0)),
                        "closed_lid": int(bool(info.get("closed_lid", False))),
                    }
                )
            scene_rows.append(
                {
                    "scene": scene_idx,
                    "stage": int(info.get("stage", 0)),
                    "closed_lid": int(bool(info.get("closed_lid", False))),
                    "split": "val" if (scene_idx % 100) < int(round(val_fraction * 100)) else "train",
                    "n_proposals": len(proposals),
                }
            )
            if (scene_idx + 1) % 25 == 0:
                elapsed = time.time() - t0
                print(
                    f"[vision.collect] {scene_idx + 1}/{n_scenes} scenes, "
                    f"{len(records)} crops, {elapsed:.1f}s",
                    flush=True,
                )
    finally:
        renderer.close()

    if not records:
        raise RuntimeError("No training crops were generated")

    tensors = np.stack([r["tensor"] for r in records]).astype(np.float32)
    cls = np.array([r["cls"] for r in records], dtype=np.int64)
    flip = np.array([r["flip"] for r in records], dtype=np.int64)
    top = np.array([r["top"] for r in records], dtype=np.int64)
    scene = np.array([r["scene"] for r in records], dtype=np.int64)
    stage = np.array([r["stage"] for r in records], dtype=np.int64)
    closed = np.array([r["closed_lid"] for r in records], dtype=np.int64)
    val_mask = np.array([(s % 100) < int(round(val_fraction * 100)) for s in scene], dtype=bool)

    np.savez_compressed(
        out_dir / "vision_dataset.npz",
        x=tensors,
        cls=cls,
        flip=flip,
        top=top,
        scene=scene,
        stage=stage,
        closed=closed,
        val=val_mask,
    )
    summary = {
        "n_scenes": len(scene_rows),
        "n_crops": int(len(records)),
        "n_train": int((~val_mask).sum()),
        "n_val": int(val_mask.sum()),
        "class_counts": {name: int((cls == i).sum()) for i, name in enumerate(CLASS_NAMES)},
        "flip_pos": int(flip.sum()),
        "top_pos": int(top.sum()),
        "stage_counts": {str(i): int((stage == i).sum()) for i in (1, 2, 3)},
        "closed_lid_crops": int(closed.sum()),
        "elapsed_s": round(time.time() - t0, 1),
        "seed": seed,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "scenes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scene_rows)
    print(
        f"[vision.collect] DONE {summary['n_crops']} crops "
        f"({summary['n_train']} train / {summary['n_val']} val) -> {out_dir}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Tiny multi-task CNN
# ---------------------------------------------------------------------------

def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


class TinyProposalCNN:
    """Factory returning a small 5-channel CNN (defined lazily to keep imports fast)."""

    @staticmethod
    def build():
        torch, nn = _torch()

        def block(cin: int, cout: int) -> Any:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    block(N_CHANNELS, 16),
                    block(16, 32),
                    block(32, 64),
                    block(64, 96),
                    nn.AdaptiveAvgPool2d(1),
                )
                self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(96, 64), nn.ReLU(inplace=True), nn.Dropout(0.1))
                self.cls = nn.Linear(64, len(CLASS_NAMES))
                self.flip = nn.Linear(64, 1)
                self.top = nn.Linear(64, 1)

            def forward(self, x):
                z = self.trunk(self.features(x))
                return self.cls(z), self.flip(z).squeeze(1), self.top(z).squeeze(1)

        return Net()


def _balanced_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    classes, counts = np.unique(labels, return_counts=True)
    weights = {int(c): 1.0 / max(1, n) for c, n in zip(classes, counts)}
    w = np.array([weights[int(c)] for c in labels], dtype=np.float64)
    w /= w.sum()
    return rng.choice(len(labels), size=len(labels), replace=True, p=w)


def train_vision_model(
    dataset_path: Path = DATA_DIR / "vision_dataset.npz",
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    torch, nn = _torch()
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    data = np.load(dataset_path, allow_pickle=False)
    x = data["x"].astype(np.float32)
    cls = data["cls"].astype(np.int64)
    flip = data["flip"].astype(np.float32)
    top = data["top"].astype(np.float32)
    val = data["val"].astype(bool)
    scene = data["scene"]
    # Robust split: use the stored candidate val scene ids (every 100th scene).
    if val.sum() < 50 or (~val).sum() < 200:
        # Fallback: scene-grouped split by scene-id hash.
        val = (scene % 9) == 0
    x_tr, y_tr = x[~val], cls[~val]
    x_va, y_va = x[val], cls[val]
    f_va, t_va = flip[val], top[val]
    print(
        f"[vision.train] train={len(x_tr)} val={len(x_va)} classes={np.bincount(y_tr, minlength=len(CLASS_NAMES)).tolist()}",
        flush=True,
    )

    model = TinyProposalCNN.build().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loss_cls = nn.CrossEntropyLoss()
    loss_bin = nn.BCEWithLogitsLoss()

    # Weighted sampler for class balance (background dominates the proposals).
    train_labels = y_tr.copy()
    order = _balanced_indices(train_labels, rng)
    ds = TensorDataset(
        torch.from_numpy(x_tr[order]),
        torch.from_numpy(train_labels[order]),
        torch.from_numpy(flip[~val][order]),
        torch.from_numpy(top[~val][order]),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)

    history: list[dict[str, float]] = []
    best_score = -1.0
    best_state = None
    best_row: dict[str, float] = {}
    flip_cls = CLASS_TO_INDEX["obj_bigbox"]

    def evaluate_state() -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(x_va).to(device)
            logits, fl, tp = model(xb)
            pred = logits.argmax(1).cpu().numpy()
            acc = float((pred == y_va).mean())
            obj_acc = float((pred[y_va > 0] == y_va[y_va > 0]).mean()) if np.any(y_va > 0) else 0.0
            flip_pred = (fl.cpu().numpy() > 0.5).astype(int)
            top_pred = (tp.cpu().numpy() > 0.5).astype(int)
            flip_mask = y_va == flip_cls
            flip_acc = float((flip_pred[flip_mask] == f_va[flip_mask]).mean()) if flip_mask.any() else 0.0
            top_acc = float((top_pred == t_va).mean())
            top_obj_mask = y_va > 0
            top_obj_acc = float((top_pred[top_obj_mask] == t_va[top_obj_mask]).mean()) if top_obj_mask.any() else 0.0
        return {
            "val_acc": acc,
            "val_obj_acc": obj_acc,
            "val_flip_acc": flip_acc,
            "val_top_acc": top_acc,
            "val_top_obj_acc": top_obj_acc,
        }

    for epoch in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb, fb, tb in loader:
            xb, yb = xb.to(device), yb.to(device)
            fb, tb = fb.to(device), tb.to(device)
            # Sensor-domain augmentation: lighting gain/bias, RGB noise, depth noise.
            if rng.random() < 0.75:
                gain = float(rng.uniform(0.86, 1.14))
                bias = float(rng.uniform(-10, 10)) / 255.0
                xb[:, :3] = torch.clamp(xb[:, :3] * gain + bias, 0.0, 1.0)
                xb[:, :3] += torch.from_numpy(
                    rng.normal(0.0, 0.012, tuple(xb[:, :3].shape)).astype(np.float32)
                )
                xb[:, 4:5] = torch.clamp(
                    xb[:, 4:5]
                    + torch.from_numpy(rng.normal(0.0, 0.012, tuple(xb[:, 4:5].shape)).astype(np.float32)),
                    -0.1,
                    1.0,
                )
            opt.zero_grad(set_to_none=True)
            logits, fl, tp = model(xb)
            obj_mask = yb > 0
            flip_mask = yb == flip_cls
            loss = loss_cls(logits, yb)
            if flip_mask.any():
                loss = loss + 0.9 * loss_bin(fl[flip_mask], fb[flip_mask])
            if obj_mask.any():
                loss = loss + 0.5 * loss_bin(tp[obj_mask], tb[obj_mask])
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(yb)
            n += len(yb)
        sched.step()
        metrics_now = evaluate_state()
        row = {"epoch": epoch + 1, "loss": tot / max(1, n), **metrics_now}
        history.append(row)
        score = 0.55 * row["val_obj_acc"] + 0.25 * row["val_flip_acc"] + 0.20 * row["val_top_obj_acc"]
        if score > best_score:
            best_score = score
            best_row = dict(metrics_now)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(
                f"[vision.train] epoch {epoch + 1:02d}/{epochs} loss={row['loss']:.3f} "
                f"obj_acc={row['val_obj_acc']:.3f} flip_acc={row['val_flip_acc']:.3f} "
                f"top_obj_acc={row['val_top_obj_acc']:.3f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "class_names": CLASS_NAMES,
            "input_size": INPUT_SIZE,
            "n_channels": N_CHANNELS,
            "normalization": "RGB/255 -> BGR, mask 0/1, height/0.45",
        },
        VISION_WEIGHTS,
    )
    # Final validation + confusion matrix
    model.eval()
    with torch.no_grad():
        logits, fl, tp = model(torch.from_numpy(x_va).to(device))
        pred = logits.argmax(1).cpu().numpy()
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for t, p in zip(y_va, pred):
        cm[int(t), int(p)] += 1
    metrics = {
        "n_train": int(len(x_tr)),
        "n_val": int(len(x_va)),
        "epochs": epochs,
        "best_score": best_score,
        "val_acc": float((pred == y_va).mean()),
        "val_obj_acc": float((pred[y_va > 0] == y_va[y_va > 0]).mean()),
        "val_flip_acc": best_row.get("val_flip_acc", 0.0),
        "val_top_acc": best_row.get("val_top_obj_acc", 0.0),
        "confusion_matrix": cm.tolist(),
        "class_names": list(CLASS_NAMES),
        "history": history,
        "weight_bytes": VISION_WEIGHTS.stat().st_size,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    meta = {
        "class_names": list(CLASS_NAMES),
        "input_size": INPUT_SIZE,
        "n_channels": N_CHANNELS,
        "metrics": metrics,
        "dataset": str(dataset_path),
    }
    VISION_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (ROOT / "outputs" / "vision").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "vision" / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    _plot_training(history, cm)
    print(
        f"[vision.train] best obj_acc={metrics['val_obj_acc']:.3f} "
        f"flip_acc={metrics['val_flip_acc']:.3f} top_acc={metrics['val_top_acc']:.3f} "
        f"params={metrics['params']} -> {VISION_WEIGHTS}",
        flush=True,
    )
    return metrics


def _plot_training(history: list[dict[str, float]], cm: np.ndarray) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    out = ROOT / "outputs" / "vision"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["val_obj_acc"] for h in history], label="object accuracy")
    ax[0].plot(ep, [h["val_flip_acc"] for h in history], label="parcel flip accuracy")
    ax[0].plot(ep, [h["val_top_obj_acc"] for h in history], label="top-object accuracy")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylim(0, 1.02)
    ax[0].grid(alpha=0.3)
    ax[0].legend()
    ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks(range(len(CLASS_NAMES)))
    ax[1].set_yticks(range(len(CLASS_NAMES)))
    ax[1].set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax[1].set_yticklabels(CLASS_NAMES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    ax[1].set_title("proposal classifier confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Runtime inference
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}


def load_vision_model(device: str = "cpu") -> tuple[Any, dict[str, Any]]:
    key = f"{VISION_WEIGHTS}:{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if not VISION_WEIGHTS.exists():
        raise FileNotFoundError(
            f"Missing {VISION_WEIGHTS}. Run: python vision_model.py collect && python vision_model.py train"
        )
    torch, _ = _torch()
    bundle = torch.load(VISION_WEIGHTS, map_location=device, weights_only=True)
    model = TinyProposalCNN.build().to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    _MODEL_CACHE[key] = (model, bundle)
    return model, bundle


def _predict_proposals(
    model,
    tensors: list[np.ndarray],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not tensors:
        return np.zeros((0, len(CLASS_NAMES))), np.zeros(0), np.zeros(0)
    torch, _ = _torch()
    with torch.no_grad():
        x = torch.from_numpy(np.stack(tensors)).to(device)
        logits, fl, tp = model(x)
        prob = logits.softmax(dim=1).cpu().numpy()
        flip = fl.sigmoid().cpu().numpy()
        top = tp.sigmoid().cpu().numpy()
    return prob, flip, top


# The geometry stage uses a source prior for each physical object: the CNN
# still decides the semantic class, but a lid handle cannot be a blue robot
# joint and the dark tote bin cannot be a saturated colour blob.  This removes
# false merges without ever consulting simulator ground truth.
SOURCE_ALLOWLIST = {
    "obj_lid": ("hue_red",),
    "obj_cylinder": ("hue_blue",),
    "obj_bar": ("hue_green",),
    "obj_bigbox": ("hue_purple", "hue_yellow", "neutral"),
    "bin_container": ("dark_rim",),
}


def _merge_masks_for_class(
    proposals: list[Proposal],
    probs: np.ndarray,
    cls: int,
    shape: tuple[int, int],
    name: str,
    threshold: float = 0.35,
) -> tuple[np.ndarray, list[Proposal]]:
    allowed = SOURCE_ALLOWLIST.get(name)
    candidates = []
    for i in range(len(proposals)):
        if int(probs[i].argmax()) != cls or float(probs[i, cls]) < threshold:
            continue
        src = proposals[i].source
        if allowed is not None and not any(src.startswith(a) for a in allowed):
            continue
        candidates.append(i)
    idxs = candidates
    if not idxs:
        # Return an empty selection rather than a low-confidence false positive.
        # Stage 2/3 already retry perception; a wrong metric pose is worse.
        return np.zeros(shape, dtype=np.uint8), []
    idxs.sort(key=lambda i: float(probs[i, cls]) * proposals[i].area, reverse=True)
    chosen: list[int] = []
    for i in idxs:
        if not chosen:
            chosen.append(i)
            continue
        c = proposals[i].center
        keep = False
        for j in chosen:
            cj = proposals[j].center
            # Merge same-class fragments (e.g. purple parcel + yellow top label,
            # or separate rim walls) when they are spatially coherent.
            dist = math.hypot(c[0] - cj[0], c[1] - cj[1])
            if cls == CLASS_TO_INDEX["bin_container"]:
                keep = dist < 260
            elif cls == CLASS_TO_INDEX["obj_bigbox"]:
                keep = dist < 85
            elif cls == CLASS_TO_INDEX["obj_lid"]:
                keep = dist < 40
            else:
                keep = dist < 45
            if keep:
                break
        if keep:
            chosen.append(i)
    union = np.zeros(shape, dtype=np.uint8)
    for i in chosen:
        union |= proposals[i].mask
    return union, [proposals[i] for i in chosen]


def _pose_from_mask(
    name: str,
    mask: np.ndarray,
    depth: np.ndarray,
    cam_info: dict[str, Any],
) -> dict[str, Any] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return None
    depths = depth[ys, xs]
    valid = depths > 0.2
    if valid.sum() < 4:
        return None
    ys, xs, depths = ys[valid], xs[valid], depths[valid]
    d_thresh = float(np.percentile(depths, 35))
    top_sel = depths <= d_thresh + 0.012
    if top_sel.sum() < 4:
        top_sel[:] = True
    u = float(np.mean(xs[top_sel]))
    v = float(np.mean(ys[top_sel]))
    if name == "bin_container":
        # The rim is a hollow ring whose inner walls add asymmetric slivers, so a
        # pixel centroid drifts by up to ~1 cm.  Use the rim bbox centre (Member 1
        # convention) and the median rim depth, which is symmetric and stable.
        u = 0.5 * (float(xs.min()) + float(xs.max()))
        v = 0.5 * (float(ys.min()) + float(ys.max()))
        d_top = float(np.median(depths))
    else:
        ui = int(np.clip(round(u), 0, depth.shape[1] - 1))
        vi = int(np.clip(round(v), 0, depth.shape[0] - 1))
        patch = depth[max(0, vi - 1) : vi + 2, max(0, ui - 1) : ui + 2]
        patch = patch[patch > 0.2]
        if patch.size == 0:
            return None
        d_top = float(np.median(patch))
    p_top = ru.pixel_to_world(u, v, d_top, cam_info)
    p = p_top.copy()
    p[2] -= TOP_TO_CENTER_Z[name]

    yaw = 0.0
    if name in ("obj_lid", "obj_bar"):
        pts = np.stack([xs[top_sel] - u, -(ys[top_sel] - v)], axis=1).astype(np.float64)
        if len(pts) >= 8:
            cov = np.cov(pts.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            long_angle = float(np.arctan2(major[1], major[0]))
            if name == "obj_lid":
                yaw = float((long_angle - 0.5 * np.pi + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
            else:
                yaw = long_angle
    return {
        "name": name,
        "pos": [float(p[0]), float(p[1]), float(p[2])],
        "z_top": float(p_top[2]),
        "yaw": float(yaw),
        "pixel": [float(u), float(v)],
        "is_top": False,
        "is_flipped": False,
        "bbox_px": int(len(xs)),
    }


def perceive_objects(
    rgb_img: np.ndarray | None,
    depth_img: np.ndarray | None,
    cam_info: dict[str, Any],
    debug_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Contract perception callback: recognise all five objects from RGB-D only.

    Returns a list of dictionaries:
        {"name", "pos" (metric world xyz), "z_top", "yaw", "is_top",
         "is_flipped", "pixel", "confidence", "source"}
    """
    if rgb_img is None or depth_img is None or rgb_img.size == 0:
        return []
    if float(np.max(rgb_img)) < 1.0 or float(np.max(depth_img)) < 0.1:
        return []  # camera blackout

    model, bundle = load_vision_model()
    table_depth = estimate_table_depth(depth_img, cam_info)
    proposals = generate_proposals(rgb_img, depth_img, cam_info, table_depth=table_depth)
    if not proposals:
        return []
    tensors = [
        proposal_tensor(rgb_img, depth_img, cam_info, p, table_depth=table_depth)
        for p in proposals
    ]
    probs, flips, tops = _predict_proposals(model, tensors)

    shape = rgb_img.shape[:2]
    detections: list[dict[str, Any]] = []
    for cls, name in enumerate(CLASS_NAMES[1:], start=1):
        mask, chosen = _merge_masks_for_class(proposals, probs, cls, shape, name)
        if int(mask.sum()) < 6:
            continue
        pose = _pose_from_mask(name, mask.astype(bool), depth_img, cam_info)
        if pose is None:
            continue
        chosen_idx = [proposals.index(p) for p in chosen]
        conf = float(np.max(probs[chosen_idx, cls])) if chosen_idx else float(probs[:, cls].max())
        if name == "obj_bigbox":
            pose["is_flipped"] = bool(np.mean(flips[chosen_idx]) > 0.5) if chosen_idx else False
        pose["confidence"] = conf
        pose["cnn_top"] = float(np.max(tops[chosen_idx])) if chosen_idx else 0.0
        pose["source"] = "+".join(sorted({p.source for p in chosen}))[:80]
        detections.append(pose)

    movable = [d for d in detections if d["name"] != "bin_container"]
    if movable:
        # Depth is the decisive physical cue; the CNN top head is kept as the
        # learned tie-breaker and its accuracy is reported in vision_meta.json.
        best = max(movable, key=lambda d: (d["z_top"], d.get("cnn_top", 0.0)))
        best["is_top"] = True

    if debug_dir is not None:
        _save_debug(rgb_img, detections, Path(debug_dir))

    # Stable contract order.
    order = {name: i for i, name in enumerate(CLASS_NAMES[1:])}
    detections.sort(key=lambda d: order.get(d["name"], 99))
    return detections


def _save_debug(rgb: np.ndarray, detections: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = rgb.copy()
    for d in detections:
        u, v = d.get("pixel", [0, 0])
        color = (0, 255, 0) if d.get("is_top") else (255, 160, 0)
        cv2.circle(vis, (int(u), int(v)), 10, color, 2)
        cv2.putText(
            vis,
            f"{d['name']} {d.get('confidence', 0):.2f}",
            (int(u) + 10, int(v) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_dir / f"perception_{time.time_ns()}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# Scene-level evaluation (GT is evaluation-only)
# ---------------------------------------------------------------------------

def _gt_eval_positions(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    out = {}
    for name in OBJECT_NAMES:
        bid = model.body(name).id
        p = data.xpos[bid].copy()
        if name == "obj_lid":
            R = data.xmat[bid].reshape(3, 3)
            p = p + R @ np.array([0.0, 0.0, 0.0275])
        out[name] = p
    return out


def evaluate_vision(n_scenes: int = 40, seed: int = 777) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    model, data = ru.load_scene()
    renderer = mujoco.Renderer(model, height=480, width=640)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    try:
        for i in range(int(n_scenes)):
            info = _random_scene(model, data, rng, include_closed_lid=True)
            rgb, depth, cam = ru.capture_rgbd(model, data, renderer=renderer)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="overhead_cam")
            seg = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            obj_masks = _object_masks_from_segmentation(model, seg)
            gt = _gt_eval_positions(model, data)
            top_name = _top_label(model, data)
            dets = perceive_objects(rgb, depth, cam)
            det = {d["name"]: d for d in dets}
            row: dict[str, Any] = {
                "scene": i,
                "stage": int(info.get("stage", 0)),
                "closed_lid": bool(info.get("closed_lid", False)),
                "top_gt": top_name,
                "top_pred": next((d["name"] for d in dets if d.get("is_top")), None),
            }
            for name in OBJECT_NAMES:
                visible = int(obj_masks[name].sum()) >= (200 if name in ("bin_container", "obj_bigbox") else 50)
                row[f"{name}_visible"] = bool(visible)
                if name in det:
                    err = float(np.linalg.norm(np.asarray(det[name]["pos"]) - gt[name]))
                    row[f"{name}_err_m"] = err if visible else None
                    row[f"{name}_conf"] = float(det[name].get("confidence", 0))
                else:
                    row[f"{name}_err_m"] = None
                if name == "obj_bigbox" and name in det and visible:
                    gt_flip = _flipped_label(model, data, name)
                    row["flip_gt"] = int(gt_flip)
                    row["flip_pred"] = int(bool(det[name].get("is_flipped", False)))
            rows.append(row)
            if i < 12:
                vis = rgb.copy()
                for name, p in gt.items():
                    u = int(round(320 + p[0] * 300))
                    v = int(round(240 - p[1] * 300))
                    cv2.drawMarker(vis, (u, v), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 1)
                for d in dets:
                    u, v = map(int, d.get("pixel", [0, 0]))
                    cv2.circle(vis, (u, v), 8, (255, 0, 0), 2)
                cv2.putText(vis, f"scene {i} stage {info.get('stage')}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                cv2.imwrite(str(EVAL_DIR / f"eval_{i:02d}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    finally:
        renderer.close()

    errs = {name: [] for name in OBJECT_NAMES}
    for r in rows:
        for name in OBJECT_NAMES:
            e = r.get(f"{name}_err_m")
            if e is not None:
                errs[name].append(e)
    flip_rows = [r for r in rows if "flip_gt" in r]
    top_rows = [r for r in rows if r.get("top_pred") is not None]
    summary = {
        "n_scenes": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "detection_rate": {
            name: round(
                float(
                    np.mean(
                        [
                            (r.get(f"{name}_err_m") is not None)
                            for r in rows
                            if r.get(f"{name}_visible", True)
                        ]
                        or [0.0]
                    )
                ),
                4,
            )
            for name in OBJECT_NAMES
        },
        "pos_error_m": {
            name: {
                "mean": round(float(np.mean(v)), 5) if v else None,
                "p95": round(float(np.percentile(v, 95)), 5) if v else None,
                "max": round(float(np.max(v)), 5) if v else None,
            }
            for name, v in errs.items()
        },
        "flip_accuracy": round(float(np.mean([r["flip_gt"] == r["flip_pred"] for r in flip_rows])), 4)
        if flip_rows
        else None,
        "top_accuracy": round(float(np.mean([r["top_gt"] == r["top_pred"] for r in top_rows])), 4)
        if top_rows
        else None,
        "per_scene": rows,
    }
    (EVAL_DIR / "vision_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "[vision.eval] "
        + json.dumps(
            {k: summary[k] for k in ("n_scenes", "detection_rate", "pos_error_m", "flip_accuracy", "top_accuracy")},
            indent=2,
        ),
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "train", "eval", "all"])
    parser.add_argument("--scenes", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval-scenes", type=int, default=40)
    args = parser.parse_args()
    if args.command in ("collect", "all"):
        collect_dataset(n_scenes=args.scenes, seed=args.seed)
    if args.command in ("train", "all"):
        train_vision_model(epochs=args.epochs)
    if args.command in ("eval", "all"):
        evaluate_vision(n_scenes=args.eval_scenes)


if __name__ == "__main__":
    main()
