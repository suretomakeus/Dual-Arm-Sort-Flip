"""Measure five randomized Stage 2 trials and five repetitions of the Stage 1 seam.

Ground-truth poses below are used exclusively by the independent evaluator.
Controller inputs remain RGB-D detections passed through run_stage2.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from stage2_flip import load_checkpoint, run_stage2


class AuditLogger(ru.CSVStepLogger):
    """Check contacts at every physics step, separately from CSV downsampling."""

    def __init__(self, model):
        super().__init__(model, log_every=10)
        self.zone = model.site("zone_handover").id
        self.bar = model.body("obj_bar").id
        self.box = model.body("obj_bigbox").id
        self.pads = {
            model.body(f"{arm}_g_{finger}_pad").id: 1 << (2 * j + k)
            for j, arm in enumerate(("left", "right"))
            for k, finger in enumerate(("left", "right"))
        }
        self.reseated = False
        self.stage = 0
        self.overlap = self.max_overlap = 0
        self.peak_z = 0.0
        self.bar_lost = False
        self.carry_frames = 0
        self.carry_gaps = 0
        self.flip_frames = 0
        self.flip_gaps = 0
        self.sideways = False
        self.start_normal = None
        self.rotation_degrees = 0.0
        self.axis_drift = 0.0
        self.arm_contact_steps = 0
        self.arm_contact_max_penetration = 0.0
        self.arm_contact_pairs: dict[str, int] = {}

    def pad_mask(self, data, body):
        mask = 0
        for contact in data.contact:
            if contact.dist > 0.001:
                continue
            a, b = self.model.geom_bodyid[contact.geom]
            if a == body:
                mask |= self.pads.get(b, 0)
            elif b == body:
                mask |= self.pads.get(a, 0)
        return mask

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        super().log(data, step_name, target_pos, uncertainty)
        arm_hit = False
        for contact in data.contact:
            if contact.dist > 0.001:
                continue
            a, b = self.model.geom_bodyid[contact.geom]
            na = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(a)) or ""
            nb = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""
            if not (
                (na.startswith("left_") and nb.startswith("right_"))
                or (nb.startswith("left_") and na.startswith("right_"))
            ):
                continue
            arm_hit = True
            self.arm_contact_max_penetration = max(
                self.arm_contact_max_penetration, max(0.0, -float(contact.dist))
            )
            pair = "|".join(sorted((na, nb)))
            self.arm_contact_pairs[pair] = self.arm_contact_pairs.get(pair, 0) + 1
        if arm_hit:
            self.arm_contact_steps += 1
        if step_name.startswith("Step 3"):
            if data.xpos[self.bar, 2] < ru.TABLE_Z + 0.18:
                return
            mask = self.pad_mask(data, self.bar)
            if self.stage == 0 and mask == 3:
                self.stage = 1
            near_zone = (
                np.linalg.norm(data.xpos[self.bar, :2] - data.site_xpos[self.zone, :2])
                < 0.06
            )
            if self.stage in (1, 2) and near_zone and mask == 15:
                self.overlap += 1
                self.max_overlap = max(self.max_overlap, self.overlap)
                if self.overlap * self.model.opt.timestep >= 0.04:
                    self.stage = 2
            else:
                self.overlap = 0
            if self.stage == 2 and mask == 12:
                self.stage = 3
            if mask == 0 and self.stage in (1, 2):
                self.bar_lost = True
            return
        if step_name == "Step 4: Seat parcel":
            self.reseated = True
        if not step_name.startswith("Step 4"):
            return
        z = float(data.xpos[self.box, 2])
        if z < ru.TABLE_Z + 0.18:
            return
        self.peak_z = max(self.peak_z, z)
        mask = self.pad_mask(data, self.box)
        both = bool(mask & 3 and mask & 12)
        if "Dual carry" in step_name:
            self.carry_frames += 1
            self.carry_gaps += int(not both)
        if "180 degree flip" not in step_name:
            return
        self.flip_frames += 1
        self.flip_gaps += int(not both)
        if not both:
            return
        rot = data.xmat[self.box].reshape(3, 3)
        normal = rot[:, 2]
        if self.start_normal is None and normal[2] < -0.94:
            self.start_normal = normal.copy()
            self.start_axis = rot[:, 1].copy()
        if self.start_normal is not None:
            self.axis_drift = max(
                self.axis_drift,
                float(
                    np.degrees(np.arccos(np.clip(self.start_axis @ rot[:, 1], -1, 1)))
                ),
            )
            if abs(normal[2]) < 0.15:
                self.sideways = True
            if self.sideways and normal[2] > 0.94:
                angle = float(
                    np.degrees(np.arccos(np.clip(self.start_normal @ normal, -1, 1)))
                )
                self.rotation_degrees = max(self.rotation_degrees, angle)

    def audit(self, needs_flip):
        handover = self.stage == 3 and not self.bar_lost
        carry = self.carry_frames > 0 and self.carry_gaps == 0
        flip = (
            (
                self.rotation_degrees >= 165
                and self.axis_drift <= 15
                and self.flip_gaps == 0
            )
            if needs_flip
            else self.flip_frames == 0
        )
        collisions_free = self.arm_contact_steps == 0
        return handover and carry and flip and collisions_free, {
            "reseat_attempted": self.reseated,
            "left_both_right_in_order": handover,
            "arm_arm_collision_free": collisions_free,
            "arm_arm_contact_steps": self.arm_contact_steps,
            "arm_arm_max_penetration_mm": round(
                self.arm_contact_max_penetration * 1000.0, 2
            ),
            "arm_arm_contact_pairs": dict(
                sorted(self.arm_contact_pairs.items(), key=lambda kv: -kv[1])
            ),
            "bar_overlap_ms": round(
                self.max_overlap * self.model.opt.timestep * 1000, 1
            ),
            "peak_parcel_z_m": self.peak_z,
            "flip_required": bool(needs_flip),
            "flip_sideways": self.sideways,
            "peak_normal_rotation_deg": round(self.rotation_degrees, 3),
            "max_roll_axis_drift_deg": round(self.axis_drift, 3),
            "flip_steps": self.flip_frames,
            "flip_steps_missing_pad_contact": self.flip_gaps,
            "carry_steps": self.carry_frames,
            "carry_steps_missing_pad_contact": self.carry_gaps,
        }


def evaluate(model, data):
    bin_position, bin_quat = ru.get_body_pose(model, data, "bin_container")
    inverse = Rotation.from_quat(bin_quat[[1, 2, 3, 0]]).inv()
    objects = {}
    passed = True
    for name in ("obj_cylinder", "obj_bar", "obj_bigbox"):
        position, quat = ru.get_body_pose(model, data, name)
        orientation = Rotation.from_quat(quat[[1, 2, 3, 0]])
        relative = inverse.apply(position - bin_position)
        local_rotation = inverse * orientation
        if name == "obj_cylinder":
            # Support function of a cylinder projected onto each bin axis.
            axis = local_rotation.as_matrix()[:, 2]
            extent = 0.04 * np.abs(axis) + 0.03 * np.sqrt(np.maximum(0.0, 1 - axis**2))
        else:
            size = [0.08, 0.02, 0.02] if name == "obj_bar" else [0.12, 0.08, 0.04]
            extent = np.abs(local_rotation.as_matrix()) @ size
        contained = bool(
            np.all(
                np.abs(relative[:2]) + extent[:2] <= np.array([0.185, 0.135]) + 0.006
            )
            and relative[2] - extent[2] >= -0.052
            and relative[2] + extent[2] <= 0.070
        )
        vertical_alignment = float(local_rotation.as_matrix()[2, 2])
        upright = bool(vertical_alignment > np.cos(np.deg2rad(15)))
        objects[name] = {
            "position": position.tolist(),
            "bin_relative": relative.tolist(),
            "contained": contained,
            "upright": upright,
        }
        passed &= contained and (name == "obj_bar" or upright)
        if name == "obj_bigbox":
            # Require a seated parcel; a raised edge can keep the lid from closing.
            passed &= abs(relative[2] + 0.005) < 0.008
        if name == "obj_cylinder":
            passed &= relative[0] < 0
        if name == "obj_bar":
            passed &= relative[0] > 0
    home_errors = {}
    for arm, home in (("left", ru.HOME_QPOS_LEFT), ("right", ru.HOME_QPOS_RIGHT)):
        ids = ru._arm_ids(model, arm)
        error = float(np.max(np.abs(data.qpos[ids["qpos_adrs"]] - home)))
        home_errors[arm] = error
        passed &= error < 0.10
    lid_position, lid_q = ru.get_body_pose(model, data, "obj_lid")
    lid_error = float(
        np.linalg.norm(
            lid_position[:2] - ru.get_site_pos(model, data, "zone_handover")[:2]
        )
    )
    lid_upright = bool(Rotation.from_quat(lid_q[[1, 2, 3, 0]]).as_matrix()[2, 2] > 0.96)
    bin_upright = bool(inverse.as_matrix()[2, 2] > 0.99)
    passed &= (
        lid_error < 0.08
        and lid_upright
        and bin_upright
        and abs(lid_position[2] - ru.TABLE_Z - 0.0075) < 0.01
    )
    return bool(passed), {
        "objects": objects,
        "home_max_joint_error_rad": home_errors,
        "lid_handover_error_m": lid_error,
        "bin_upright": bin_upright,
        "lid_upright": lid_upright,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--mode", choices=["reset", "seam", "both"], default="both")
    parser.add_argument("--checkpoint", type=Path, default=Path("s1_end.npy"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage2"))
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Ordered seeds, overrides --trials"
    )
    parser.add_argument("--snapshot", type=Path, default=Path("s2_end.npy"))
    parser.add_argument(
        "--summary-only", action="store_true", help="Skip per-step CSV export"
    )
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    model, data = ru.load_scene()
    results = []
    seam_snapshot = None
    modes = ["reset", "seam"] if args.mode == "both" else [args.mode]
    for mode in modes:
        for seed in args.seeds or [101 * (i + 1) for i in range(args.trials)]:
            if mode == "reset":
                reset_info = ru.reset_for_stage(
                    model, data, 2, seed=seed, return_info=True
                )
            else:
                load_checkpoint(model, data, args.checkpoint)
                reset_info = {"checkpoint": str(args.checkpoint)}
            _, initial_q = ru.get_body_pose(model, data, "obj_bigbox")
            initial_z = float(
                Rotation.from_quat(initial_q[[1, 2, 3, 0]]).as_matrix()[2, 2]
            )
            # Diagnostic only. Report pre-existing intersections without resampling.
            initial_overlap = max(
                [0.0]
                + [
                    -float(c.dist)
                    for c in data.contact
                    if set(model.geom_bodyid[c.geom])
                    == {model.body("obj_bar").id, model.body("bin_container").id}
                ]
            )
            logger = AuditLogger(model)
            started = time.perf_counter()
            ok, message = run_stage2(
                model,
                data,
                logger,
                {"enable_noise": not args.clean, "enable_filter": True, "seed": seed},
                ru.fallback_perceive,
            )
            passed, metrics = evaluate(model, data)
            actions_passed, metrics["motion"] = logger.audit(initial_z < 0)
            passed = bool(passed and actions_passed)
            metrics["initial_bar_bin_penetration_mm"] = round(initial_overlap * 1000, 2)
            if ok and not passed:
                message = "Independent verification failed: " + (
                    "motion" if not actions_passed else "final geometry"
                )
            row = {
                "initial_parcel_z_alignment": initial_z,
                "mode": mode,
                "seed": seed,
                "reset_info": reset_info,
                "controller_success": ok,
                "evaluation_success": passed,
                "success": bool(ok and passed),
                "message": message,
                "wall_seconds": round(time.perf_counter() - started, 2),
                "simulation_seconds": float(data.time),
                "metrics": metrics,
            }
            results.append(row)
            if not args.summary_only:
                logger.save_csv(out / f"{mode}_{seed}.csv")
            (out / "verification.json").write_text(
                json.dumps(
                    {"enable_noise": not args.clean, "trials": results},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if row["success"] and mode == "seam" and seam_snapshot is None:
                seam_snapshot = data.qpos.copy()
                with mujoco.Renderer(model, height=480, width=640) as renderer:
                    renderer.update_scene(data, camera="overhead_cam")
                    cv2.imwrite(
                        str(out / "s2_end_overhead.png"),
                        cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR),
                    )
    all_passed = all(row["success"] for row in results)
    if all_passed and seam_snapshot is not None:
        np.save(args.snapshot, seam_snapshot)
    print(f"Passed {sum(row['success'] for row in results)}/{len(results)}", flush=True)
    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
