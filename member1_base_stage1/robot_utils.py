"""Shared dual-arm robot control, IK, RGB-D fallback perception, and stage-reset utilities.

Member 1 Base Kit (`robot_utils.py`) for AIR5058 Dual-Arm Sort & Flip (Final Spec).
Strictly follows the project contract in AIR5058_Project_Execution_Manual.md:
- Prefix convention: `left_`, `right_`
- End-effector sites: `left_ee`, `right_ee`
- Gripper actuators: `left_gripper`, `right_gripper`
- Zero hardcoded qpos indices (always resolved via `mj_name2id` + `jnt_qposadr`)
- Automatic `logger.log(...)` hook inside every simulation step when a logger is passed
- Built-in `capture_rgbd()`, `pixel_to_world()`, and `fallback_perceive()` so Members 1/2/3
  can run true RGB-D perception across all stages without ever reading `data.xpos` for control
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

try:
    import mink  # type: ignore

    _HAS_MINK = True
except Exception:
    mink = None
    _HAS_MINK = False


# This module lives in member1_base_stage1/; the shared assets/ folder stays at
# the repository root so the scene contract is common to all members.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE_XML = PROJECT_ROOT / "assets" / "scene.xml"

TABLE_Z = 0.75

# Half-heights used by RGB-D back-projection to map top-surface depth hit -> grasp center Z
OBJ_TOP_TO_CENTER_Z = {
    "obj_lid": 0.020,       # Handle height is 4.0 cm -> top minus 2.0 cm = handle grasp center
    "obj_cylinder": 0.040,  # Height 8 cm
    "obj_bar": 0.020,       # Height 4 cm
    "obj_bigbox": 0.040,    # Height 8 cm
    "bin_container": 0.060, # Height 12 cm
}

ARM_JOINT_BASES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

ARM_ACTUATOR_BASES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]

# Safe elevated home joint configurations (radians): arms tucked neatly toward outer edges
# of the workbench, high above objects, zero overhead_cam occlusion on all 5 objects.
HOME_QPOS_LEFT = np.array([-0.85, -2.05, 2.25, -1.77, -1.5708, 0.0], dtype=float)
HOME_QPOS_RIGHT = np.array([0.85, -2.05, 2.25, -1.77, -1.5708, 0.0], dtype=float)

# Default top-down gripper orientation (w, x, y, z): local +Z aligned with world -Z
DEFAULT_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)


# ---------------------------------------------------------------------------
# Quaternion & Geometry Utilities (MuJoCo convention: [w, x, y, z])
# ---------------------------------------------------------------------------

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Quaternion [w, x, y, z] for pure rotation around world +Z by `yaw` radians."""
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=float)


def quat_from_z_down(yaw: float = 0.0) -> np.ndarray:
    """Top-down gripper orientation [w, x, y, z] with optional yaw around world Z."""
    q = quat_mul(quat_from_yaw(yaw), DEFAULT_DOWN_QUAT)
    return q / np.linalg.norm(q)


def _mat_to_quat_wxyz(mat3: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(mat3).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _orientation_error(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """3D rotation error vector (axis * angle) in world frame from R_cur to R_des."""
    R_err = R_des @ R_cur.T
    return Rotation.from_matrix(R_err).as_rotvec()


# ---------------------------------------------------------------------------
# Model Lookup Helpers (Zero Hardcoded Indices)
# ---------------------------------------------------------------------------

def load_scene(xml_path: str | Path | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the dual-arm MuJoCo scene and return (model, data)."""
    path = Path(xml_path) if xml_path is not None else DEFAULT_SCENE_XML
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _arm_ids(model: mujoco.MjModel, arm: str) -> dict[str, Any]:
    if arm not in ("left", "right"):
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
    jnt_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_{name}")
        for name in ARM_JOINT_BASES
    ]
    act_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_{name}")
        for name in ARM_ACTUATOR_BASES
    ]
    qpos_adrs = [int(model.jnt_qposadr[jid]) for jid in jnt_ids]
    dof_adrs = [int(model.jnt_dofadr[jid]) for jid in jnt_ids]
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_ee")
    grip_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_gripper")
    q_min = np.array([model.jnt_range[jid, 0] for jid in jnt_ids], dtype=float)
    q_max = np.array([model.jnt_range[jid, 1] for jid in jnt_ids], dtype=float)
    kp = np.array([float(model.actuator_gainprm[aid, 0]) for aid in act_ids], dtype=float)
    ctrl_min = np.array([float(model.actuator_ctrlrange[aid, 0]) for aid in act_ids], dtype=float)
    ctrl_max = np.array([float(model.actuator_ctrlrange[aid, 1]) for aid in act_ids], dtype=float)
    return {
        "jnt_ids": jnt_ids,
        "act_ids": act_ids,
        "qpos_adrs": qpos_adrs,
        "dof_adrs": dof_adrs,
        "site_id": site_id,
        "grip_act_id": grip_act_id,
        "q_min": q_min,
        "q_max": q_max,
        "kp": kp,
        "ctrl_min": ctrl_min,
        "ctrl_max": ctrl_max,
    }


_ARM_BODY_SETS_CACHE: dict[int, tuple[frozenset[int], frozenset[int]]] = {}


def _robot_arm_body_sets(model: mujoco.MjModel) -> tuple[frozenset[int], frozenset[int]]:
    """Cache body ids belonging to the left_* and right_* robot arms."""
    key = id(model)
    cached = _ARM_BODY_SETS_CACHE.get(key)
    if cached is not None:
        return cached
    left: set[int] = set()
    right: set[int] = set()
    for bid in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if name.startswith("left_"):
            left.add(bid)
        elif name.startswith("right_"):
            right.add(bid)
    cached = (frozenset(left), frozenset(right))
    _ARM_BODY_SETS_CACHE[key] = cached
    return cached


def arm_arm_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    dist_threshold: float = 0.001,
) -> list[tuple[str, str, float]]:
    """Return active contacts between left_* and right_* robot bodies.

    Each item is ``(body1_name, body2_name, signed_distance)``.  A negative
    distance indicates penetration; the default threshold also catches
    near-contact within 1 mm.  Object contacts are ignored.
    """
    left_bodies, right_bodies = _robot_arm_body_sets(model)
    hits: list[tuple[str, str, float]] = []
    if not left_bodies or not right_bodies:
        return hits
    for contact in data.contact:
        if float(contact.dist) > dist_threshold:
            continue
        b1 = int(model.geom_bodyid[contact.geom1])
        b2 = int(model.geom_bodyid[contact.geom2])
        if not (
            (b1 in left_bodies and b2 in right_bodies)
            or (b1 in right_bodies and b2 in left_bodies)
        ):
            continue
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1) or f"body{b1}"
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2) or f"body{b2}"
        hits.append((n1, n2, float(contact.dist)))
    return hits


def format_arm_arm_contacts(hits: list[tuple[str, str, float]]) -> str:
    """Compact human-readable summary of arm-arm contacts for diagnostics."""
    if not hits:
        return "none"
    worst = min(h[2] for h in hits)
    pairs = sorted({tuple(sorted((h[0], h[1]))) for h in hits})
    preview = ", ".join(f"{a}/{b}" for a, b in pairs[:3])
    suffix = f" (+{len(pairs) - 3} more pairs)" if len(pairs) > 3 else ""
    return f"{len(hits)} contact(s), max_penetration={max(0.0, -worst) * 1000.0:.2f} mm [{preview}{suffix}]"


def _write_arm_ctrl_with_gravity_comp(
    data: mujoco.MjData, ids: dict[str, Any], q_cmd: np.ndarray
) -> None:
    """Write position targets to arm actuators with exact qfrc_bias gravity compensation."""
    for k, act_id in enumerate(ids["act_ids"]):
        dof_id = ids["dof_adrs"][k]
        kp_k = max(ids["kp"][k], 1.0)
        u = float(q_cmd[k] + data.qfrc_bias[dof_id] / kp_k)
        data.ctrl[act_id] = float(np.clip(u, ids["ctrl_min"][k], ids["ctrl_max"][k]))


def get_ee_pose(
    model: mujoco.MjModel, data: mujoco.MjData, arm: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pos[3], quat_wxyz[4]) of `left_ee` or `right_ee` in world frame."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_ee")
    pos = data.site_xpos[site_id].copy()
    mat = data.site_xmat[site_id].reshape(3, 3)
    return pos, _mat_to_quat_wxyz(mat)


def get_site_pos(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    """Return world 3D position of a named site."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if sid < 0:
        raise KeyError(f"Site {site_name!r} not found in model")
    return data.site_xpos[sid].copy()


def get_body_pose(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground-truth (pos[3], quat_wxyz[4]) of a body (for evaluation/reset ONLY)."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        raise KeyError(f"Body {body_name!r} not found in model")
    return data.xpos[bid].copy(), data.xquat[bid].copy()


def set_freejoint_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    pos: np.ndarray | list[float],
    quat_wxyz: np.ndarray | list[float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    """Set pose [x,y,z, qw,qx,qy,qz] of a freejoint object without hardcoded indices."""
    jnt_name = f"{body_name}_joint"
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
    if jnt_id < 0:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"Body {body_name!r} not found")
        jnt_id = int(model.body_jntadr[bid])
    adr = int(model.jnt_qposadr[jnt_id])
    q = np.asarray(quat_wxyz, dtype=float)
    q = q / np.linalg.norm(q)
    data.qpos[adr : adr + 3] = np.asarray(pos, dtype=float)
    data.qpos[adr + 3 : adr + 7] = q


def _call_logger(
    logger: Any,
    data: mujoco.MjData,
    step_name: str,
    target_pos: np.ndarray | list[float],
    uncertainty: str,
) -> None:
    if logger is not None:
        logger.log(
            data=data,
            step_name=step_name,
            target_pos=list(np.asarray(target_pos, dtype=float)),
            uncertainty=uncertainty,
        )


# ---------------------------------------------------------------------------
# Overhead RGB-D Capture, Pinhole Back-Projection & Fallback Perception
# (Shared by Members 1, 2, 3 during development; Member 4 swaps in trained CNN)
# ---------------------------------------------------------------------------

def capture_rgbd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer | None = None,
    cam_name: str = "overhead_cam",
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render RGB (H,W,3 uint8) and metric Depth in meters (H,W float32) from `cam_name`."""
    own_renderer = renderer is None
    if own_renderer:
        renderer = mujoco.Renderer(model, height=height, width=width)

    mujoco.mj_forward(model, data)

    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    rgb = renderer.render().copy()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    depth = renderer.render().copy().astype(np.float32)
    renderer.disable_depth_rendering()

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    cam_info = {
        "cam_name": cam_name,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "fovy": float(model.cam_fovy[cam_id]),
        "cam_pos": data.cam_xpos[cam_id].copy(),
        "cam_mat": data.cam_xmat[cam_id].reshape(3, 3).copy(),
    }

    if own_renderer:
        renderer.close()

    return rgb, depth, cam_info


def pixel_to_world(
    u: float, v: float, depth_m: float, cam_info: dict[str, Any]
) -> np.ndarray:
    """Back-project pixel (u, v) with metric depth `depth_m` into world 3D coordinates.

    MuJoCo camera convention: +X right, +Y up, -Z forward.
        f   = H / (2 * tan(fovy / 2))
        x_c =  (u - cx) * d / f
        y_c = -(v - cy) * d / f
        z_c = -d
        p_world = R_cam @ p_c + t_cam
    """
    H = float(cam_info["height"])
    W = float(cam_info["width"])
    fovy_rad = np.deg2rad(float(cam_info["fovy"]))
    f = H / (2.0 * np.tan(0.5 * fovy_rad))
    cx = (W - 1.0) * 0.5
    cy = (H - 1.0) * 0.5

    d = float(depth_m)
    x_c = (float(u) - cx) * d / f
    y_c = -(float(v) - cy) * d / f
    z_c = -d

    p_c = np.array([x_c, y_c, z_c], dtype=float)
    R_cam = np.asarray(cam_info["cam_mat"], dtype=float).reshape(3, 3)
    t_cam = np.asarray(cam_info["cam_pos"], dtype=float).reshape(3)
    return R_cam @ p_c + t_cam


def fallback_perceive(
    rgb_img: np.ndarray | None,
    depth_img: np.ndarray | None,
    cam_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Color + depth back-projection perception interface for Members 1/2/3 development.

    Strictly follows Section 3.3 contract without peeking `data.xpos`:
        returns [{"name": "obj_lid", "pos": [x, y, z], "is_top": True, "is_flipped": False, ...}, ...]
    Note:
        - For `obj_lid`, `pos` is the 3D grasp center of its crimson top handle, and `yaw` is
          the handle's long-axis orientation (radians) so the gripper aligns cleanly at any angle.
        - Recognizes all 5 scene objects: `obj_lid`, `obj_cylinder`, `obj_bar`, `obj_bigbox`,
          and `bin_container` (when uncovered).
    """
    if (
        rgb_img is None
        or depth_img is None
        or rgb_img.size == 0
        or float(np.max(rgb_img)) < 1.0
        or float(np.max(depth_img)) < 0.1
    ):
        return []

    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    H, W = rgb_img.shape[:2]

    cam_z = float(cam_info["cam_pos"][2])
    table_depth_m = cam_z - TABLE_Z
    # Only consider pixels strictly above tabletop (excludes flat zone mats & wood table)
    above_table = ((depth_img > 0.2) & (depth_img < (table_depth_m - 0.012))).astype(np.uint8) * 255

    # Central tabletop ROI (excludes robot pedestals at x = +-0.54 m and gantry posts)
    roi_mask = np.zeros((H, W), dtype=np.uint8)
    roi_mask[int(H * 0.06) : int(H * 0.94), int(W * 0.16) : int(W * 0.84)] = 255
    roi_mask = cv2.bitwise_and(roi_mask, above_table)

    yellow_label_mask = cv2.inRange(hsv, np.array([18, 120, 145]), np.array([36, 255, 255]))
    purple_mask = cv2.inRange(hsv, np.array([130, 65, 65]), np.array([166, 255, 255]))

    color_masks: dict[str, np.ndarray] = {
        # Vivid crimson red top handle of obj_lid
        "obj_lid": cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 125, 80]), np.array([10, 255, 255])),
            cv2.inRange(hsv, np.array([170, 125, 80]), np.array([179, 255, 255])),
        ),
        "obj_cylinder": cv2.inRange(hsv, np.array([102, 130, 70]), np.array([126, 255, 255])),
        "obj_bar": cv2.inRange(hsv, np.array([48, 105, 70]), np.array([86, 255, 255])),
        "obj_bigbox": cv2.bitwise_or(purple_mask, yellow_label_mask),
    }

    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((7, 7), np.uint8)

    detections: list[dict[str, Any]] = []

    for name, raw_mask in color_masks.items():
        mask = cv2.bitwise_and(raw_mask, roi_mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            continue

        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        if int(stats[best_idx, cv2.CC_STAT_AREA]) < 30:
            continue

        comp_mask = labels == best_idx
        comp_depths = depth_img[comp_mask]
        valid_depths = comp_depths[comp_depths > 0.2]
        if valid_depths.size == 0:
            continue

        # Focus on the top face pixels (closest 35% depth) so side-wall perspective doesn't bias XY/Z
        d_thresh = float(np.percentile(valid_depths, 35))
        top_ys, top_xs = np.where(comp_mask & (depth_img > 0.2) & (depth_img <= d_thresh + 0.012))
        if top_xs.size >= 8:
            u = float(np.mean(top_xs))
            v = float(np.mean(top_ys))
        else:
            u, v = float(centroids[best_idx, 0]), float(centroids[best_idx, 1])

        u_i = int(np.clip(round(u), 0, W - 1))
        v_i = int(np.clip(round(v), 0, H - 1))

        # Local 3x3 depth patch at centroid (keeps realistic frame noise visible for Kalman filter)
        patch = depth_img[max(0, v_i - 1) : min(H, v_i + 2), max(0, u_i - 1) : min(W, u_i + 2)]
        valid = patch[patch > 0.2]
        if valid.size == 0:
            continue
        d_top = float(np.median(valid))

        p_top = pixel_to_world(u, v, d_top, cam_info)
        p_center = p_top.copy()
        p_center[2] = p_top[2] - OBJ_TOP_TO_CENTER_Z.get(name, 0.03)

        # Estimate long-axis yaw via PCA on pixel coordinates (useful for obj_lid handle & obj_bar)
        est_yaw = 0.0
        if top_xs.size >= 15:
            # Image +u = world +X, image -v = world +Y
            pts_xy = np.stack([top_xs - u, -(top_ys - v)], axis=1)
            cov = np.cov(pts_xy.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            # For obj_lid handle, local +Y is long axis -> lid_yaw = angle(major) - pi/2
            long_angle = float(np.arctan2(major[1], major[0]))
            if name == "obj_lid":
                # Wrap to (-pi/2, pi/2] since 2-finger handle grasp is 180 deg symmetric
                est_yaw = float(long_angle - 0.5 * np.pi)
                est_yaw = float((est_yaw + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
            else:
                est_yaw = long_angle

        is_flipped = False
        if name == "obj_bigbox":
            x0, y0, bw, bh, _ = stats[best_idx]
            pad = 12
            sub_y = yellow_label_mask[
                max(0, y0 - pad) : min(H, y0 + bh + pad),
                max(0, x0 - pad) : min(W, x0 + bw + pad),
            ]
            is_flipped = int(np.count_nonzero(sub_y)) < 40

        detections.append(
            {
                "name": name,
                "pos": [float(p_center[0]), float(p_center[1]), float(p_center[2])],
                "z_top": float(p_top[2]),
                "yaw": est_yaw,
                "pixel": [u, v],
                "is_top": False,
                "is_flipped": is_flipped,
            }
        )

    # Detect uncovered bin_container (largest dark-slate component at rim height z ~ TABLE_Z + 0.12)
    bin_rim_depth = ((depth_img > (table_depth_m - 0.145)) & (depth_img < (table_depth_m - 0.095))).astype(np.uint8) * 255
    dark_slate = cv2.inRange(hsv, np.array([85, 15, 25]), np.array([135, 95, 125]))
    bin_mask = cv2.bitwise_and(cv2.bitwise_and(dark_slate, bin_rim_depth), roi_mask)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    b_num, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if b_num > 1:
        b_areas = b_stats[1:, cv2.CC_STAT_AREA]
        b_best = int(np.argmax(b_areas)) + 1
        if int(b_stats[b_best, cv2.CC_STAT_AREA]) >= 250:
            comp_bin = b_labels == b_best
            b_ys, b_xs = np.where(comp_bin)
            bu = 0.5 * (float(np.min(b_xs)) + float(np.max(b_xs)))
            bv = 0.5 * (float(np.min(b_ys)) + float(np.max(b_ys)))
            bd = float(np.median(depth_img[comp_bin]))
            p_rim = pixel_to_world(bu, bv, bd, cam_info)
            p_bin = p_rim.copy()
            p_bin[2] = p_rim[2] - OBJ_TOP_TO_CENTER_Z["bin_container"]
            detections.append(
                {
                    "name": "bin_container",
                    "pos": [float(p_bin[0]), float(p_bin[1]), float(p_bin[2])],
                    "z_top": float(p_rim[2]),
                    "yaw": 0.0,
                    "pixel": [bu, bv],
                    "is_top": False,
                    "is_flipped": False,
                }
            )

    # Mark the single highest movable object (excluding bin_container) as is_top=True
    movable = [d for d in detections if d["name"] != "bin_container"]
    if movable:
        top_det = max(movable, key=lambda d: d["z_top"])
        top_det["is_top"] = True

    return detections


# ---------------------------------------------------------------------------
# IK Solvers: Primary `mink` QP-IK + Automatic Damped Least-Squares Fallback
# ---------------------------------------------------------------------------

def _ik_step_dls(
    model: mujoco.MjModel,
    data_ik: mujoco.MjData,
    ids: dict[str, Any],
    p_des: np.ndarray,
    R_des: np.ndarray | None,
    q_home: np.ndarray,
    damping: float = 0.04,
    pos_gain: float = 0.75,
    rot_gain: float = 0.65,
    null_gain: float = 0.02,
    max_dq: float = 0.06,
) -> np.ndarray:
    """Single-step Damped Least-Squares IK on the 6 joints of one arm."""
    mujoco.mj_kinematics(model, data_ik)
    mujoco.mj_comPos(model, data_ik)

    site_id = ids["site_id"]
    dof_adrs = ids["dof_adrs"]
    qpos_adrs = ids["qpos_adrs"]

    p_cur = data_ik.site_xpos[site_id]
    R_cur = data_ik.site_xmat[site_id].reshape(3, 3)

    jacp = np.zeros((3, model.nv), dtype=float)
    jacr = np.zeros((3, model.nv), dtype=float)
    mujoco.mj_jacSite(model, data_ik, jacp, jacr, site_id)

    Jp = jacp[:, dof_adrs]
    e_p = pos_gain * (p_des - p_cur)

    if R_des is not None:
        Jr = jacr[:, dof_adrs]
        e_r = rot_gain * _orientation_error(R_cur, R_des)
        J = np.vstack([Jp, Jr])
        err = np.concatenate([e_p, e_r])
    else:
        J = Jp
        err = e_p

    JJt = J @ J.T + (damping**2) * np.eye(J.shape[0])
    J_pinv = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0]))
    dq = J_pinv @ err

    q_cur = np.array([data_ik.qpos[a] for a in qpos_adrs], dtype=float)
    null_proj = np.eye(6) - J_pinv @ J
    dq = dq + null_proj @ (null_gain * (q_home - q_cur))

    max_abs = float(np.max(np.abs(dq)))
    if max_abs > max_dq:
        dq *= max_dq / max_abs
    q_next = np.clip(q_cur + dq, ids["q_min"], ids["q_max"])
    for k, a in enumerate(qpos_adrs):
        data_ik.qpos[a] = q_next[k]
    return q_next


class _MinkArmSolver:
    """Pre-allocated mink QP-IK solver for one 6-DoF arm (fast per-step updates)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        q_init: np.ndarray,
        ids: dict[str, Any],
        arm: str,
        q_home: np.ndarray,
        with_orientation: bool = True,
    ):
        self.model = model
        self.ids = ids
        self.config = mink.Configuration(model, q=q_init.copy())
        self.ee_task = mink.FrameTask(
            frame_name=f"{arm}_ee",
            frame_type="site",
            position_cost=25.0,
            orientation_cost=5.0 if with_orientation else 0.0,
            lm_damping=1e-3,
        )
        damp_weights = np.full(model.nv, 1e5, dtype=float)
        for d in ids["dof_adrs"]:
            damp_weights[d] = 1e-3
        self.damping_task = mink.DampingTask(model, cost=damp_weights)

        self.posture_task = mink.PostureTask(model, cost=5e-3)
        q_target_full = self.config.q.copy()
        for k, a in enumerate(ids["qpos_adrs"]):
            q_target_full[a] = q_home[k]
        self.posture_task.set_target(q_target_full)
        self.tasks = [self.ee_task, self.posture_task, self.damping_task]

    def solve_step(
        self,
        p_des: np.ndarray,
        R_des: np.ndarray | None,
        dt: float = 0.02,
        n_iters: int = 2,
    ) -> np.ndarray:
        R_mat = self.config.data.site_xmat[self.ids["site_id"]].reshape(3, 3) if R_des is None else R_des
        T_mat = np.eye(4)
        T_mat[:3, :3] = R_mat
        T_mat[:3, 3] = p_des
        self.ee_task.set_target(mink.SE3.from_matrix(T_mat))

        for _ in range(n_iters):
            vel = mink.solve_ik(
                self.config,
                self.tasks,
                dt=dt,
                solver="daqp",
                damping=1e-4,
            )
            vel_masked = np.zeros_like(vel)
            for d in self.ids["dof_adrs"]:
                vel_masked[d] = np.clip(vel[d], -4.5, 4.5)
            self.config.integrate_inplace(vel_masked, dt)

        q_next = np.array([self.config.q[a] for a in self.ids["qpos_adrs"]], dtype=float)
        return np.clip(q_next, self.ids["q_min"], self.ids["q_max"])


def _make_slerp(R0: np.ndarray, R1: np.ndarray) -> Slerp:
    key_rots = Rotation.from_matrix(np.stack([R0, R1], axis=0))
    return Slerp([0.0, 1.0], key_rots)


# ---------------------------------------------------------------------------
# Core Public Control API
# ---------------------------------------------------------------------------

def move_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: str,
    target_pos: np.ndarray | list[float],
    target_quat: np.ndarray | list[float] | None = None,
    steps: int = 220,
    logger: Any = None,
    step_name: str = "",
    uncertainty: str = "NONE",
    pos_tol: float = 0.004,
    rot_tol: float = 0.05,
    use_mink: bool = True,
    settle_steps: int = 260,
) -> tuple[bool, float]:
    """Move a single arm (`left` or `right`) smoothly to target_pos / target_quat via IK."""
    ids = _arm_ids(model, arm)
    q_home = HOME_QPOS_LEFT if arm == "left" else HOME_QPOS_RIGHT

    p_goal = np.asarray(target_pos, dtype=float).reshape(3)
    R_goal = _quat_wxyz_to_mat(DEFAULT_DOWN_QUAT if target_quat is None else target_quat)

    mujoco.mj_forward(model, data)
    p_start = data.site_xpos[ids["site_id"]].copy()
    R_start = data.site_xmat[ids["site_id"]].reshape(3, 3).copy()
    slerp = _make_slerp(R_start, R_goal)

    data_ik = mujoco.MjData(model)
    data_ik.qpos[:] = data.qpos[:]
    mujoco.mj_forward(model, data_ik)

    mink_solver = None
    if use_mink and _HAS_MINK:
        try:
            mink_solver = _MinkArmSolver(model, data.qpos, ids, arm, q_home, with_orientation=True)
        except Exception:
            mink_solver = None

    other_arm = "right" if arm == "left" else "left"
    other_ids = _arm_ids(model, other_arm)
    q_other_hold = np.array([data.qpos[a] for a in other_ids["qpos_adrs"]], dtype=float)

    ramp_steps = max(1, int(steps))
    total_steps = ramp_steps + max(0, int(settle_steps))
    q_cmd = np.array([data.qpos[a] for a in ids["qpos_adrs"]], dtype=float)
    goal_ik_locked = False
    # Runtime arm-arm safety monitor.  If the move starts contact-free and a
    # contact appears, abort immediately instead of continuing the trajectory.
    guard_contacts = not bool(arm_arm_contacts(model, data))
    collision_aborted = False

    for i in range(total_steps):
        alpha = 0.5 * (1.0 - np.cos(np.pi * ((i + 1) / ramp_steps))) if i < ramp_steps else 1.0
        p_wp = (1.0 - alpha) * p_start + alpha * p_goal
        R_wp = slerp(alpha).as_matrix()

        need_ik = (i < ramp_steps and i % 4 == 0) or (i >= ramp_steps and not goal_ik_locked)
        if need_ik:
            n_it = 8 if i >= ramp_steps else 2
            if mink_solver is not None:
                try:
                    q_cmd = mink_solver.solve_step(p_wp, R_wp, dt=0.02, n_iters=n_it)
                except Exception:
                    mink_solver = None
                    data_ik.qpos[:] = data.qpos[:]
            if mink_solver is None:
                for _ in range(10 if i >= ramp_steps else 4):
                    q_cmd = _ik_step_dls(model, data_ik, ids, p_wp, R_wp, q_home)
            if i >= ramp_steps:
                goal_ik_locked = True

        _write_arm_ctrl_with_gravity_comp(data, ids, q_cmd)
        _write_arm_ctrl_with_gravity_comp(data, other_ids, q_other_hold)

        mujoco.mj_step(model, data)
        _call_logger(logger, data, step_name, p_goal, uncertainty)
        if guard_contacts and arm_arm_contacts(model, data):
            collision_aborted = True
            break

        if i >= ramp_steps:
            p_err = float(np.linalg.norm(data.site_xpos[ids["site_id"]] - p_goal))
            r_err = float(
                np.linalg.norm(
                    _orientation_error(data.site_xmat[ids["site_id"]].reshape(3, 3), R_goal)
                )
            )
            if p_err < pos_tol and r_err < rot_tol:
                break

    final_err = float(np.linalg.norm(data.site_xpos[ids["site_id"]] - p_goal))
    return (
        final_err < max(pos_tol * 2.5, 0.015) and not collision_aborted,
        final_err,
    )


def move_dual_arms(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_target_pos: np.ndarray | list[float],
    right_target_pos: np.ndarray | list[float],
    left_target_quat: np.ndarray | list[float] | None = None,
    right_target_quat: np.ndarray | list[float] | None = None,
    steps: int = 240,
    logger: Any = None,
    step_name: str = "",
    uncertainty: str = "NONE",
    pos_tol: float = 0.005,
    rot_tol: float = 0.06,
    use_mink: bool = True,
    settle_steps: int = 280,
) -> tuple[bool, tuple[float, float]]:
    """Synchronously move BOTH arms along smooth interpolated IK trajectories."""
    ids_l = _arm_ids(model, "left")
    ids_r = _arm_ids(model, "right")

    p_goal_l = np.asarray(left_target_pos, dtype=float).reshape(3)
    p_goal_r = np.asarray(right_target_pos, dtype=float).reshape(3)
    R_goal_l = _quat_wxyz_to_mat(DEFAULT_DOWN_QUAT if left_target_quat is None else left_target_quat)
    R_goal_r = _quat_wxyz_to_mat(DEFAULT_DOWN_QUAT if right_target_quat is None else right_target_quat)

    mujoco.mj_forward(model, data)
    p_start_l = data.site_xpos[ids_l["site_id"]].copy()
    p_start_r = data.site_xpos[ids_r["site_id"]].copy()
    slerp_l = _make_slerp(data.site_xmat[ids_l["site_id"]].reshape(3, 3).copy(), R_goal_l)
    slerp_r = _make_slerp(data.site_xmat[ids_r["site_id"]].reshape(3, 3).copy(), R_goal_r)

    data_ik = mujoco.MjData(model)
    data_ik.qpos[:] = data.qpos[:]
    mujoco.mj_forward(model, data_ik)

    mink_l = None
    mink_r = None
    if use_mink and _HAS_MINK:
        try:
            mink_l = _MinkArmSolver(model, data.qpos, ids_l, "left", HOME_QPOS_LEFT, with_orientation=True)
            mink_r = _MinkArmSolver(model, data.qpos, ids_r, "right", HOME_QPOS_RIGHT, with_orientation=True)
        except Exception:
            mink_l = mink_r = None

    ramp_steps = max(1, int(steps))
    total_steps = ramp_steps + max(0, int(settle_steps))
    mid_goal = 0.5 * (p_goal_l + p_goal_r)
    q_l = np.array([data.qpos[a] for a in ids_l["qpos_adrs"]], dtype=float)
    q_r = np.array([data.qpos[a] for a in ids_r["qpos_adrs"]], dtype=float)
    goal_ik_locked = False
    guard_contacts = not bool(arm_arm_contacts(model, data))
    collision_aborted = False

    for i in range(total_steps):
        alpha = 0.5 * (1.0 - np.cos(np.pi * ((i + 1) / ramp_steps))) if i < ramp_steps else 1.0
        p_wp_l = (1.0 - alpha) * p_start_l + alpha * p_goal_l
        p_wp_r = (1.0 - alpha) * p_start_r + alpha * p_goal_r
        R_wp_l = slerp_l(alpha).as_matrix()
        R_wp_r = slerp_r(alpha).as_matrix()

        need_ik = (i < ramp_steps and i % 4 == 0) or (i >= ramp_steps and not goal_ik_locked)
        if need_ik:
            n_it = 8 if i >= ramp_steps else 2
            if mink_l is not None:
                try:
                    q_l = mink_l.solve_step(p_wp_l, R_wp_l, dt=0.02, n_iters=n_it)
                except Exception:
                    mink_l = None
            if mink_l is None:
                for _ in range(10 if i >= ramp_steps else 4):
                    q_l = _ik_step_dls(model, data_ik, ids_l, p_wp_l, R_wp_l, HOME_QPOS_LEFT)

            if mink_r is not None:
                try:
                    q_r = mink_r.solve_step(p_wp_r, R_wp_r, dt=0.02, n_iters=n_it)
                except Exception:
                    mink_r = None
            if mink_r is None:
                for _ in range(10 if i >= ramp_steps else 4):
                    q_r = _ik_step_dls(model, data_ik, ids_r, p_wp_r, R_wp_r, HOME_QPOS_RIGHT)

            if i >= ramp_steps:
                goal_ik_locked = True

        _write_arm_ctrl_with_gravity_comp(data, ids_l, q_l)
        _write_arm_ctrl_with_gravity_comp(data, ids_r, q_r)

        mujoco.mj_step(model, data)
        _call_logger(logger, data, step_name, mid_goal, uncertainty)
        if guard_contacts and arm_arm_contacts(model, data):
            collision_aborted = True
            break

        if i >= ramp_steps:
            err_l = float(np.linalg.norm(data.site_xpos[ids_l["site_id"]] - p_goal_l))
            err_r = float(np.linalg.norm(data.site_xpos[ids_r["site_id"]] - p_goal_r))
            if err_l < pos_tol and err_r < pos_tol:
                break

    final_l = float(np.linalg.norm(data.site_xpos[ids_l["site_id"]] - p_goal_l))
    final_r = float(np.linalg.norm(data.site_xpos[ids_r["site_id"]] - p_goal_r))
    ok = (
        (final_l < max(pos_tol * 2.5, 0.015))
        and (final_r < max(pos_tol * 2.5, 0.015))
        and not collision_aborted
    )
    return ok, (final_l, final_r)


def set_gripper(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: str,
    open_ratio: float,
    steps: int = 90,
    logger: Any = None,
    step_name: str = "",
    uncertainty: str = "NONE",
) -> None:
    """Open or close Robotiq 2F-85 gripper(s) (`open_ratio`: 1.0=open, 0.0=closed)."""
    ctrl_val = float((1.0 - np.clip(open_ratio, 0.0, 1.0)) * 255.0)
    arms = ["left", "right"] if arm == "both" else [arm]
    for a in arms:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{a}_gripper")
        if aid < 0:
            raise KeyError(f"Actuator {a}_gripper not found")
        data.ctrl[aid] = ctrl_val

    ids_l = _arm_ids(model, "left")
    ids_r = _arm_ids(model, "right")
    q_hold_l = np.array([data.qpos[a] for a in ids_l["qpos_adrs"]], dtype=float)
    q_hold_r = np.array([data.qpos[a] for a in ids_r["qpos_adrs"]], dtype=float)

    target_ref = (
        get_ee_pose(model, data, arms[0])[0]
        if len(arms) == 1
        else 0.5 * (get_ee_pose(model, data, "left")[0] + get_ee_pose(model, data, "right")[0])
    )
    for _ in range(max(1, int(steps))):
        _write_arm_ctrl_with_gravity_comp(data, ids_l, q_hold_l)
        _write_arm_ctrl_with_gravity_comp(data, ids_r, q_hold_r)
        mujoco.mj_step(model, data)
        _call_logger(logger, data, step_name, target_ref, uncertainty)


def go_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    steps: int = 240,
    open_grippers: bool = True,
    logger: Any = None,
    step_name: str = "Go Home",
    uncertainty: str = "NONE",
) -> None:
    """Smoothly return both arms to safe elevated home pose and open both grippers."""
    ids_l = _arm_ids(model, "left")
    ids_r = _arm_ids(model, "right")

    if open_grippers:
        data.ctrl[ids_l["grip_act_id"]] = 0.0
        data.ctrl[ids_r["grip_act_id"]] = 0.0

    q0_l = np.array([data.qpos[a] for a in ids_l["qpos_adrs"]], dtype=float)
    q0_r = np.array([data.qpos[a] for a in ids_r["qpos_adrs"]], dtype=float)

    n_steps = max(1, int(steps))
    for i in range(n_steps):
        alpha = 0.5 * (1.0 - np.cos(np.pi * ((i + 1) / n_steps)))
        q_l = (1.0 - alpha) * q0_l + alpha * HOME_QPOS_LEFT
        q_r = (1.0 - alpha) * q0_r + alpha * HOME_QPOS_RIGHT
        _write_arm_ctrl_with_gravity_comp(data, ids_l, q_l)
        _write_arm_ctrl_with_gravity_comp(data, ids_r, q_r)

        mujoco.mj_step(model, data)
        mid = 0.5 * (data.site_xpos[ids_l["site_id"]] + data.site_xpos[ids_r["site_id"]])
        _call_logger(logger, data, step_name, mid, uncertainty)


# ---------------------------------------------------------------------------
# 3 Parallel Debug Checkpoints: reset_for_stage(model, data, stage_id)
# ---------------------------------------------------------------------------

def _set_arms_to_home_instant(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    ids_l = _arm_ids(model, "left")
    ids_r = _arm_ids(model, "right")
    for k, a in enumerate(ids_l["qpos_adrs"]):
        data.qpos[a] = HOME_QPOS_LEFT[k]
    for k, act_id in enumerate(ids_l["act_ids"]):
        data.ctrl[act_id] = HOME_QPOS_LEFT[k]
    for k, a in enumerate(ids_r["qpos_adrs"]):
        data.qpos[a] = HOME_QPOS_RIGHT[k]
    for k, act_id in enumerate(ids_r["act_ids"]):
        data.ctrl[act_id] = HOME_QPOS_RIGHT[k]
    data.ctrl[ids_l["grip_act_id"]] = 0.0
    data.ctrl[ids_r["grip_act_id"]] = 0.0


def reset_for_stage(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stage_id: int,
    seed: int | None = None,
    return_info: bool = False,
) -> dict[str, Any] | None:
    """Reset the simulation to one of the 3 parallel-development stage checkpoints.

    stage_id = 1: Randomized poses/angles + random stack order (`lid_on_bin` vs `lid_on_bigbox`,
                  with `obj_lid` always on top) + `obj_bigbox` 50% flipped 180 deg.
    stage_id = 2: `obj_lid` already placed in `zone_handover`; remaining items have +-5 cm
                  random offsets and `obj_bigbox` 50% flipped (unlocks Member 2).
    stage_id = 3: `obj_cylinder`, `obj_bar`, and upright `obj_bigbox` placed slightly skewed
                  inside `bin_container` (+-5 cm random offset); `obj_lid` resting on
                  `zone_handover` ready for Step 6 lid-closing (unlocks Member 3).
    """
    if stage_id not in (1, 2, 3):
        raise ValueError(f"stage_id must be 1, 2, or 3, got {stage_id}")

    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(model, data)
    _set_arms_to_home_instant(model, data)

    ho = get_site_pos(model, data, "zone_handover")
    info: dict[str, Any] = {"stage_id": stage_id, "seed": seed}

    if stage_id == 1:
        # 1) Bin at back-center of table
        bin_x = float(rng.uniform(-0.03, 0.03))
        bin_y = float(0.34 + rng.uniform(-0.02, 0.02))
        bin_yaw = float(rng.uniform(-0.10, 0.10))
        set_freejoint_pose(model, data, "bin_container", [bin_x, bin_y, TABLE_Z + 0.062], quat_from_yaw(bin_yaw))

        # 2) Bigbox on left-center (oriented primarily along Y to leave room for lid at zone_handover)
        bb_x = float(-0.23 + rng.uniform(-0.03, 0.03))
        bb_y = float(-0.02 + rng.uniform(-0.03, 0.03))
        bb_yaw = float(0.5 * np.pi + rng.uniform(-0.22, 0.22))
        is_flipped = bool(rng.random() < 0.5)
        q_bb = quat_from_yaw(bb_yaw)
        if is_flipped:
            q_bb = quat_mul(q_bb, np.array([0.0, 1.0, 0.0, 0.0]))
        set_freejoint_pose(model, data, "obj_bigbox", [bb_x, bb_y, TABLE_Z + 0.042], q_bb)

        # 3) Cylinder on right-back side (random angle in [-pi, pi])
        cyl_x = float(0.33 + rng.uniform(-0.03, 0.03))
        cyl_y = float(0.24 + rng.uniform(-0.03, 0.03))
        set_freejoint_pose(model, data, "obj_cylinder", [cyl_x, cyl_y, TABLE_Z + 0.042], quat_from_yaw(float(rng.uniform(-np.pi, np.pi))))

        # 4) Bar on left-back side
        bar_x = float(-0.31 + rng.uniform(-0.03, 0.03))
        bar_y = float(0.28 + rng.uniform(-0.03, 0.03))
        bar_yaw = float(0.5 * np.pi + rng.uniform(-0.22, 0.22))
        set_freejoint_pose(model, data, "obj_bar", [bar_x, bar_y, TABLE_Z + 0.022], quat_from_yaw(bar_yaw))

        # 5) Random stack order: obj_lid either covers bin_container (50%) or rests atop obj_bigbox (50%)
        stack_mode = "lid_on_bin" if rng.random() < 0.5 else "lid_on_bigbox"
        z_flip_180 = np.pi if rng.random() < 0.5 else 0.0
        if stack_mode == "lid_on_bin":
            lid_x = bin_x + float(rng.uniform(-0.015, 0.015))
            lid_y = bin_y + float(rng.uniform(-0.015, 0.015))
            lid_z = TABLE_Z + 0.12 + 0.009
            lid_yaw = float(bin_yaw + z_flip_180 + rng.uniform(-0.14, 0.14))
        else:
            lid_x = bb_x + float(rng.uniform(-0.015, 0.015))
            lid_y = bb_y + float(rng.uniform(-0.015, 0.015))
            lid_z = TABLE_Z + 0.08 + 0.009
            lid_yaw = float(0.5 * np.pi + z_flip_180 + rng.uniform(-0.22, 0.22))
        set_freejoint_pose(model, data, "obj_lid", [lid_x, lid_y, lid_z], quat_from_yaw(lid_yaw))

        info.update({"is_flipped": is_flipped, "stack_mode": stack_mode, "lid_yaw": round(lid_yaw, 3)})

    elif stage_id == 2:
        # Lid already staged at zone_handover; remaining items with +-5 cm random offsets
        set_freejoint_pose(
            model, data, "obj_lid",
            [ho[0] + rng.uniform(-0.015, 0.015), ho[1] + rng.uniform(-0.015, 0.015), TABLE_Z + 0.009],
            quat_from_yaw(float(rng.uniform(-0.10, 0.10))),
        )
        bin_x = float(rng.uniform(-0.05, 0.05))
        bin_y = float(0.34 + rng.uniform(-0.03, 0.03))
        set_freejoint_pose(model, data, "bin_container", [bin_x, bin_y, TABLE_Z + 0.062], quat_from_yaw(float(rng.uniform(-0.08, 0.08))))

        bb_x = float(-0.23 + rng.uniform(-0.05, 0.03))
        bb_y = float(-0.02 + rng.uniform(-0.05, 0.05))
        is_flipped = bool(rng.random() < 0.5)
        q_bb = quat_from_yaw(float(0.5 * np.pi + rng.uniform(-0.25, 0.25)))
        if is_flipped:
            q_bb = quat_mul(q_bb, np.array([0.0, 1.0, 0.0, 0.0]))
        set_freejoint_pose(model, data, "obj_bigbox", [bb_x, bb_y, TABLE_Z + 0.042], q_bb)

        cyl_x = float(0.33 + rng.uniform(-0.05, 0.05))
        cyl_y = float(0.24 + rng.uniform(-0.05, 0.05))
        set_freejoint_pose(model, data, "obj_cylinder", [cyl_x, cyl_y, TABLE_Z + 0.042], [1, 0, 0, 0])

        bar_x = float(-0.31 + rng.uniform(-0.05, 0.05))
        bar_y = float(0.28 + rng.uniform(-0.05, 0.05))
        set_freejoint_pose(model, data, "obj_bar", [bar_x, bar_y, TABLE_Z + 0.022], quat_from_yaw(float(0.5 * np.pi + rng.uniform(-0.25, 0.25))))
        info.update({"is_flipped": is_flipped})

    elif stage_id == 3:
        # Cylinder, bar, and upright bigbox slightly skewed inside bin; lid waiting at zone_handover
        bin_x = float(rng.uniform(-0.05, 0.05))
        bin_y = float(0.33 + rng.uniform(-0.04, 0.04))
        bin_yaw = float(rng.uniform(-0.10, 0.10))
        set_freejoint_pose(model, data, "bin_container", [bin_x, bin_y, TABLE_Z + 0.062], quat_from_yaw(bin_yaw))

        set_freejoint_pose(
            model, data, "obj_lid",
            [ho[0] + rng.uniform(-0.02, 0.02), ho[1] + rng.uniform(-0.02, 0.02), TABLE_Z + 0.009],
            quat_from_yaw(float(rng.uniform(-0.12, 0.12))),
        )

        c, s = np.cos(bin_yaw), np.sin(bin_yaw)
        inner_z = TABLE_Z + 0.016  # 1.5 cm bin bottom thickness

        def _in_bin(lx: float, ly: float, hz: float) -> list[float]:
            wx = bin_x + c * lx - s * ly
            wy = bin_y + s * lx + c * ly
            return [wx, wy, inner_z + hz + 0.004]

        set_freejoint_pose(
            model, data, "obj_bigbox",
            _in_bin(-0.04 + rng.uniform(-0.015, 0.015), -0.015 + rng.uniform(-0.015, 0.015), 0.04),
            quat_from_yaw(bin_yaw + float(rng.uniform(-0.18, 0.18))),
        )
        set_freejoint_pose(
            model, data, "obj_cylinder",
            _in_bin(0.115 + rng.uniform(-0.015, 0.015), 0.055 + rng.uniform(-0.015, 0.015), 0.04),
            [1, 0, 0, 0],
        )
        set_freejoint_pose(
            model, data, "obj_bar",
            _in_bin(0.115 + rng.uniform(-0.01, 0.01), -0.045 + rng.uniform(-0.015, 0.015), 0.02),
            quat_from_yaw(bin_yaw + 0.5 * np.pi + float(rng.uniform(-0.20, 0.20))),
        )
        info.update({"bin_pos": [bin_x, bin_y], "bin_yaw": bin_yaw})

    ids_l = _arm_ids(model, "left")
    ids_r = _arm_ids(model, "right")
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    for _ in range(60):
        _write_arm_ctrl_with_gravity_comp(data, ids_l, HOME_QPOS_LEFT)
        _write_arm_ctrl_with_gravity_comp(data, ids_r, HOME_QPOS_RIGHT)
        mujoco.mj_step(model, data)

    return info if return_info else None


# ---------------------------------------------------------------------------
# Lightweight CSV Logger (compatible with Member 5's exact 13-col CSV schema)
# ---------------------------------------------------------------------------

class CSVStepLogger:
    """Stand-in logger matching Member 5's `logger_hud.py` interface & CSV schema."""

    HEADER = [
        "time",
        "step_name",
        "left_x",
        "left_y",
        "left_z",
        "right_x",
        "right_y",
        "right_z",
        "target_x",
        "target_y",
        "target_z",
        "pos_error",
        "uncertainty",
    ]

    def __init__(self, model: mujoco.MjModel, log_every: int = 5):
        self.model = model
        self.log_every = max(1, int(log_every))
        self.left_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_ee")
        self.right_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_ee")
        self.rows: list[list[Any]] = []
        self._counter = 0

    def log(
        self,
        data: mujoco.MjData,
        step_name: str,
        target_pos: list[float] | np.ndarray,
        uncertainty: str = "NONE",
    ) -> None:
        self._counter += 1
        if self._counter % self.log_every != 0:
            return
        lp = data.site_xpos[self.left_sid]
        rp = data.site_xpos[self.right_sid]
        tp = np.asarray(target_pos, dtype=float)
        err = min(float(np.linalg.norm(lp - tp)), float(np.linalg.norm(rp - tp)))
        self.rows.append(
            [
                round(float(data.time), 4),
                step_name,
                round(float(lp[0]), 5),
                round(float(lp[1]), 5),
                round(float(lp[2]), 5),
                round(float(rp[0]), 5),
                round(float(rp[1]), 5),
                round(float(rp[2]), 5),
                round(float(tp[0]), 5),
                round(float(tp[1]), 5),
                round(float(tp[2]), 5),
                round(err, 5),
                uncertainty,
            ]
        )

    def save_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)
            writer.writerows(self.rows)
        return out
