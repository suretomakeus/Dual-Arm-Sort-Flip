"""Stage 1 (Step 1): Overhead RGB-D Perception, Disturbance 1 (2-3cm Noise + 1.0-1.5s Blackout),
3D Kalman Filter & Lid Removal to `zone_handover`.

Member 1 Stage 1 module (`stage1_sort.py`) for AIR5058 Dual-Arm Sort & Flip (Final Spec).
Strictly obeys course red lines:
- NEVER reads `data.xpos` / ground-truth coordinates for perception or control.
- Uses `perceive_fn` (defaulting to `robot_utils.fallback_perceive`; Member 4 swaps in trained CNN).
- Exposes exact project contract functions:
    * `perceive_objects(rgb_img, depth_img, cam_info) -> list[dict]`
    * `run_stage1(model, data, logger, config, perceive_fn=None) -> tuple[bool, str]`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import mujoco
import numpy as np

from robot_utils import (
    TABLE_Z,
    CSVStepLogger,
    capture_rgbd,
    fallback_perceive,
    get_body_pose,
    get_site_pos,
    go_home,
    load_scene,
    move_arm,
    pixel_to_world,
    quat_from_z_down,
    reset_for_stage,
    set_gripper,
)

# Re-export contract perception function name for backward compatibility
perceive_objects = fallback_perceive


# ---------------------------------------------------------------------------
# 1. Disturbance 1: Strong Depth Gaussian Noise (sigma=2-3cm) + 1.0-1.5s Blackout
# ---------------------------------------------------------------------------

@dataclass
class VisualDisturbance1:
    """Injects Gaussian depth noise N(0, sigma^2) (2-3cm) and Bernoulli 1.0-1.5s blackout."""

    sigma_pixel: float = 0.020       # Per-pixel Gaussian depth noise std (2.0 cm)
    sigma_frame: float = 0.026       # Per-frame sensor range jitter std (2.6 cm)
    sigma_xy_px: float = 3.5         # Simulated 2D pixel registration jitter (pixels)
    dropout_prob: float = 0.25       # Per-frame Bernoulli trigger probability
    dropout_min_s: float = 1.0       # Minimum blackout duration (s)
    dropout_max_s: float = 1.5       # Maximum blackout duration (s)
    max_dropouts: int = 1            # Single 1.0-1.5s blackout episode per Stage 1 scan
    seed: int | None = None

    _rng: np.random.Generator = field(init=False, repr=False)
    _dropout_until: float = field(default=-1.0, init=False, repr=False)
    _dropout_triggered_count: int = field(default=0, init=False, repr=False)
    _last_dropout_dur: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def apply(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        sim_time: float,
        enable_noise: bool = True,
        force_dropout: bool = False,
        allow_trigger: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Apply Disturbance 1 and return (corrupted_rgb, corrupted_depth, event_tag)."""
        if not enable_noise:
            return rgb, depth, "NONE"

        can_trigger = (
            allow_trigger
            and sim_time >= self._dropout_until
            and self._dropout_triggered_count < self.max_dropouts
        )
        if can_trigger and (force_dropout or self._rng.random() < self.dropout_prob):
            dur = float(self._rng.uniform(self.dropout_min_s, self.dropout_max_s))
            self._last_dropout_dur = dur
            self._dropout_until = sim_time + dur
            self._dropout_triggered_count += 1

        if sim_time < self._dropout_until:
            return np.zeros_like(rgb), np.zeros_like(depth), "CAMERA_DROPOUT"

        pix_noise = self._rng.normal(0.0, self.sigma_pixel, size=depth.shape).astype(np.float32)
        frame_bias = float(self._rng.normal(0.0, self.sigma_frame))
        noisy_depth = np.clip(depth + pix_noise + frame_bias, 0.2, 5.0)

        dx = int(np.round(self._rng.normal(0.0, self.sigma_xy_px)))
        dy = int(np.round(self._rng.normal(0.0, self.sigma_xy_px)))
        if dx != 0 or dy != 0:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            noisy_rgb = cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            noisy_depth = cv2.warpAffine(noisy_depth, M, (depth.shape[1], depth.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        else:
            noisy_rgb = rgb.copy()

        return noisy_rgb, noisy_depth, "SENSOR_NOISE"


# ---------------------------------------------------------------------------
# 2. 3D Kalman Filter ("Remember Estimate + Coast Through 1.0-1.5s Blackout")
# ---------------------------------------------------------------------------

class SimpleKalmanFilter3D:
    """Minimal 3D constant-position Kalman filter for noise smoothing & dropout bridging."""

    def __init__(
        self,
        process_var: float = 1e-5,
        meas_var: float = (0.028**2),
        init_var: float = 0.05,
        outlier_gate_m: float = 0.12,
    ):
        self.Q = np.eye(3, dtype=float) * process_var
        self.R = np.eye(3, dtype=float) * meas_var
        self.init_var = init_var
        self.outlier_gate_m = outlier_gate_m
        self.x_hat: np.ndarray | None = None
        self.P: np.ndarray = np.eye(3, dtype=float) * init_var
        self.n_updates: int = 0
        self.n_dropouts: int = 0

    def predict(self) -> np.ndarray | None:
        if self.x_hat is not None:
            self.P = self.P + self.Q
        return None if self.x_hat is None else self.x_hat.copy()

    def step(self, z_meas: np.ndarray | None) -> np.ndarray | None:
        self.predict()
        if z_meas is None:
            self.n_dropouts += 1
            return None if self.x_hat is None else self.x_hat.copy()

        z = np.asarray(z_meas, dtype=float).reshape(3)
        if self.x_hat is None:
            self.x_hat = z.copy()
            self.P = np.eye(3, dtype=float) * self.init_var
            self.n_updates = 1
            return self.x_hat.copy()

        innov = z - self.x_hat
        if self.n_updates >= 5 and float(np.linalg.norm(innov)) > self.outlier_gate_m:
            return self.x_hat.copy()

        S = self.P + self.R
        K = self.P @ np.linalg.inv(S)
        self.x_hat = self.x_hat + K @ innov
        self.P = (np.eye(3) - K) @ self.P
        self.n_updates += 1
        return self.x_hat.copy()


def _circular_mean_half_pi(angles: list[float]) -> float:
    """Circular mean for 180-degree symmetric handle orientations in (-pi/2, pi/2]."""
    if not angles:
        return 0.0
    s = float(np.mean(np.sin(2.0 * np.asarray(angles))))
    c = float(np.mean(np.cos(2.0 * np.asarray(angles))))
    return 0.5 * float(np.arctan2(s, c))


# ---------------------------------------------------------------------------
# 3. Stage 1 Entry Function: RGB-D Filtering + Step 1 (Remove Lid to zone_handover)
# ---------------------------------------------------------------------------

def run_stage1(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    logger: Any = None,
    config: dict[str, Any] | None = None,
    perceive_fn: Callable | None = None,
    seed: int | None = None,
    return_diagnostics: bool = False,
) -> tuple[bool, str] | tuple[bool, str, dict[str, Any]]:
    """Run Stage 1 (Step 1): RGB-D perception + Disturbance 1 + Kalman filter + lid removal.

    Contract signature:
        run_stage1(model, data, logger, config, perceive_fn=None) -> tuple[bool, str]
    """
    cfg = {
        "enable_noise": True,
        "enable_filter": True,
        "enable_drop": True,
        "enable_recovery": True,
        "use_ml_slip": True,
    }
    if config is not None:
        cfg.update(config)

    enable_noise = bool(cfg.get("enable_noise", True))
    enable_filter = bool(cfg.get("enable_filter", True))
    detector = perceive_fn if perceive_fn is not None else fallback_perceive

    disturbance = VisualDisturbance1(seed=seed)
    renderer = mujoco.Renderer(model, height=480, width=640)

    # ---- Perception Scan: 30 frames (3.0 s sim time) spanning a 1.0-1.5 s camera blackout ----
    n_scan_frames = 30
    steps_per_frame = 50  # 50 * 0.002s = 0.1s per frame

    kf_by_name: dict[str, SimpleKalmanFilter3D] = {}
    yaw_samples: dict[str, list[float]] = {}
    top_votes: dict[str, int] = {}
    last_raw_top: dict[str, Any] | None = None
    trace_raw: list[list[float] | None] = []
    trace_kf: list[list[float] | None] = []
    trace_events: list[str] = []
    blackout_frames = 0

    try:
        for frame_idx in range(n_scan_frames):
            for _ in range(steps_per_frame):
                mujoco.mj_step(model, data)

            rgb_clean, depth_clean, cam_info = capture_rgbd(model, data, renderer=renderer)

            # Allow Bernoulli 1.0-1.5s blackout in the final third of scan; guarantee trigger by frame 18
            allow_trig = frame_idx >= 17
            force_drop = enable_noise and (frame_idx == 18) and (disturbance._dropout_triggered_count == 0)
            rgb_obs, depth_obs, event_tag = disturbance.apply(
                rgb_clean,
                depth_clean,
                sim_time=float(data.time),
                enable_noise=enable_noise,
                force_dropout=force_drop,
                allow_trigger=allow_trig,
            )
            trace_events.append(event_tag)
            if event_tag == "CAMERA_DROPOUT":
                blackout_frames += 1

            dets = detector(rgb_obs, depth_obs, cam_info)
            det_map = {d["name"]: d for d in dets}

            frame_top = next((d for d in dets if d.get("is_top")), None)
            if frame_top is not None:
                top_votes[frame_top["name"]] = top_votes.get(frame_top["name"], 0) + 1
                last_raw_top = frame_top
            else:
                last_raw_top = None

            known_names = set(kf_by_name.keys()) | set(det_map.keys())
            for name in known_names:
                if name not in kf_by_name:
                    kf_by_name[name] = SimpleKalmanFilter3D()
                meas = det_map[name]["pos"] if name in det_map else None
                kf_by_name[name].step(meas)
                if name in det_map and "yaw" in det_map[name]:
                    yaw_samples.setdefault(name, []).append(float(det_map[name]["yaw"]))

            track_name = max(top_votes, key=top_votes.get) if top_votes else "obj_lid"
            raw_pt = det_map[track_name]["pos"] if track_name in det_map else None
            kf_pt = (
                kf_by_name[track_name].x_hat.tolist()
                if (track_name in kf_by_name and kf_by_name[track_name].x_hat is not None)
                else None
            )
            trace_raw.append(raw_pt)
            trace_kf.append(kf_pt)

            if logger is not None:
                ref_pos = (
                    kf_pt
                    if (enable_filter and kf_pt is not None)
                    else (raw_pt if raw_pt is not None else [0.0, 0.0, TABLE_Z])
                )
                logger.log(
                    data=data,
                    step_name="Step 1a: RGB-D Perception & Kalman Filter",
                    target_pos=ref_pos,
                    uncertainty=event_tag,
                )
    finally:
        renderer.close()

    # Select target handle coordinates according to enable_filter switch (ablation-ready!)
    if enable_filter:
        if not top_votes:
            go_home(model, data, logger=logger, step_name="Step 1: Go Home")
            res = (False, "Perception failed: no top object detected across scan window")
            return (*res, {"blackout_frames": blackout_frames}) if return_diagnostics else res
        target_name = max(top_votes, key=top_votes.get)
        target_pos = kf_by_name[target_name].x_hat.copy()
        target_yaw = _circular_mean_half_pi(yaw_samples.get(target_name, [0.0]))
    else:
        if last_raw_top is None:
            go_home(model, data, logger=logger, step_name="Step 1: Go Home")
            res = (
                False,
                "Ablation failure (enable_filter=False): camera blackout dropout caused lost target",
            )
            diag = {
                "target_name": None,
                "estimated_pos": None,
                "blackout_frames": blackout_frames,
                "trace_raw": trace_raw,
                "trace_kf": trace_kf,
                "trace_events": trace_events,
            }
            return (*res, diag) if return_diagnostics else res
        target_name = last_raw_top["name"]
        target_pos = np.asarray(last_raw_top["pos"], dtype=float)
        target_yaw = float(last_raw_top.get("yaw", 0.0))

    # ---- Step 1: Left-Arm Portal Pick & Place of Top Lid (`obj_lid`) to `zone_handover` ----
    # Robotiq 2F-85 fingers open along local Y; obj_lid handle thin axis is local X -> +pi/2 aligns jaws cleanly!
    grasp_quat = quat_from_z_down(yaw=target_yaw + 0.5 * np.pi)
    # Keep the original 40 cm X / 30 cm Y footprint (Stage 2 expects this long
    # side along X: rotating it 90 deg made the lid block the parcel sweep down
    # to y=-0.27 and every dual-carry grasp failed).  Shift the drop +5 cm in X
    # so the 40 cm edge clears the parked bigbox (seen on seed 1010, where the
    # lid landed tilted on its edge).  Stage 2 recenters the lid with its own
    # 3.5 cm gate after `arrange` has moved the parcel out of the way.
    place_quat = quat_from_z_down(yaw=0.5 * np.pi)

    hover_z = float(target_pos[2] + 0.16)
    grasp_z = float(target_pos[2] - 0.002)

    handover_site = get_site_pos(model, data, "zone_handover")
    # Handle center sits 0.0275 m above lid plate center, lid plate center sits 0.0075 m above table
    lid_handle_place_z = TABLE_Z + 0.0075 + 0.0275 + 0.006
    place_xy = np.array([handover_site[0] + 0.05, handover_site[1]], dtype=float)
    place_hover = np.array([place_xy[0], place_xy[1], TABLE_Z + 0.25], dtype=float)
    place_down = np.array([place_xy[0], place_xy[1], lid_handle_place_z], dtype=float)

    step1 = "Step 1: Left-Arm Open Lid to Handover"

    # 1. Open left gripper & move above lid handle
    set_gripper(model, data, "left", open_ratio=1.0, steps=40, logger=logger, step_name=step1)
    move_arm(
        model, data, "left",
        [target_pos[0], target_pos[1], hover_z],
        grasp_quat,
        steps=240,
        logger=logger,
        step_name=step1,
    )

    # 2. Descend vertically onto handle center
    move_arm(
        model, data, "left",
        [target_pos[0], target_pos[1], grasp_z],
        grasp_quat,
        steps=200,
        logger=logger,
        step_name=step1,
    )

    # 3. Close gripper firmly on handle
    set_gripper(model, data, "left", open_ratio=0.0, steps=90, logger=logger, step_name=step1)

    # 4. Lift lid vertically clear of bin / bigbox
    move_arm(
        model, data, "left",
        [target_pos[0], target_pos[1], hover_z + 0.05],
        grasp_quat,
        steps=220,
        logger=logger,
        step_name=step1,
    )

    # 5. Translate & orient lid cleanly above zone_handover
    move_arm(
        model, data, "left",
        place_hover,
        place_quat,
        steps=280,
        logger=logger,
        step_name=step1,
    )

    # 6. Lower lid gently onto zone_handover
    move_arm(
        model, data, "left",
        place_down,
        place_quat,
        steps=220,
        logger=logger,
        step_name=step1,
    )

    # 7. Release handle
    set_gripper(model, data, "left", open_ratio=1.0, steps=60, logger=logger, step_name=step1)

    # 8. Retreat vertically & return both arms cleanly to home pose
    move_arm(
        model, data, "left",
        place_hover,
        place_quat,
        steps=180,
        logger=logger,
        step_name=step1,
    )
    go_home(model, data, steps=220, open_grippers=True, logger=logger, step_name="Step 1: Go Home")

    # ---- Post-hoc verification (evaluation only, never used by controller) ----
    lid_pos, _ = get_body_pose(model, data, "obj_lid")
    xy_err = float(np.linalg.norm(lid_pos[:2] - handover_site[:2]))
    z_ok = abs(float(lid_pos[2]) - (TABLE_Z + 0.0075)) < 0.03
    success = (xy_err < 0.075) and z_ok

    msg = (
        f"SUCCESS: {target_name} placed at zone_handover "
        f"(xy_err={xy_err*100:.1f} cm, blackout_frames={blackout_frames})"
        if success
        else f"FAILED: obj_lid ended at {np.round(lid_pos, 3).tolist()} "
        f"(xy_err={xy_err*100:.1f} cm from zone_handover, blackout_frames={blackout_frames})"
    )

    if return_diagnostics:
        diag = {
            "target_name": target_name,
            "estimated_pos": target_pos.tolist(),
            "estimated_yaw": target_yaw,
            "final_lid_pos": lid_pos.tolist(),
            "handover_xy_err_m": xy_err,
            "blackout_frames": blackout_frames,
            "blackout_dur_s": round(disturbance._last_dropout_dur, 2),
            "trace_raw": trace_raw,
            "trace_kf": trace_kf,
            "trace_events": trace_events,
        }
        return success, msg, diag

    return success, msg


def main() -> None:
    model, data = load_scene()
    logger = CSVStepLogger(model, log_every=10)
    reset_info = reset_for_stage(model, data, stage_id=1, seed=101, return_info=True)
    print(f"[stage1_sort] Initialized Stage 1: {reset_info}")

    config = {
        "enable_noise": True,
        "enable_filter": True,
        "enable_drop": True,
        "enable_recovery": True,
        "use_ml_slip": True,
    }
    ok, msg, diag = run_stage1(
        model, data, logger=logger, config=config, seed=101, return_diagnostics=True
    )
    print(f"[stage1_sort] Result: {ok} | {msg}")

    if ok:
        out_npy = Path(__file__).resolve().parent.parent / "s1_end.npy"
        np.save(out_npy, data.qpos)
        print(f"[stage1_sort] Saved real seam state -> {out_npy} (shape={data.qpos.shape})")

    csv_path = logger.save_csv(Path(__file__).resolve().parent.parent / "outputs" / "stage1_demo_log.csv")
    print(f"[stage1_sort] Saved trajectory CSV ({len(logger.rows)} rows) -> {csv_path}")


if __name__ == "__main__":
    main()
