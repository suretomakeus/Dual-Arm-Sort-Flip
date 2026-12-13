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

import robot_utils as ru
from stage2_flip import load_checkpoint, run_stage2


class AuditLogger(ru.CSVStepLogger):
    """Observe the physical handover and roll independently of controller flags."""

    def __init__(self, model):
        super().__init__(model, log_every=10)
        self.handover = False
        self.sideways = False
        self.lifted = False
        self.peak_z = 0.0

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        super().log(data, step_name, target_pos, uncertainty)
        if self._counter % self.log_every or not step_name.startswith(
            ("Step 3", "Step 4")
        ):
            return
        name = "obj_bar" if step_name.startswith("Step 3") else "obj_bigbox"
        pos, q = ru.get_body_pose(self.model, data, name)
        if pos[2] < ru.TABLE_Z + 0.15:
            return
        arms = set()
        for contact in data.contact:
            bodies = [
                self.model.body(self.model.geom_bodyid[g]).name for g in contact.geom
            ]
            if name in bodies:
                arms.update(b.split("_")[0] for b in bodies if "_g_" in b)
        if arms != {"left", "right"}:
            return
        if name == "obj_bar":
            self.handover = True
        else:
            self.peak_z = max(self.peak_z, float(pos[2]))
            self.lifted = True
            if abs(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()[2, 2]) < 0.15:
                self.sideways = True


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
            extent = np.array([0.03, 0.03, 0.04])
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
        passed &= contained and (name != "obj_bigbox" or upright)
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
    lid_position, _ = ru.get_body_pose(model, data, "obj_lid")
    lid_error = float(
        np.linalg.norm(
            lid_position[:2] - ru.get_site_pos(model, data, "zone_handover")[:2]
        )
    )
    passed &= lid_error < 0.08
    return bool(passed), {
        "objects": objects,
        "home_max_joint_error_rad": home_errors,
        "lid_handover_error_m": lid_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--mode", choices=["reset", "seam", "both"], default="both")
    parser.add_argument("--checkpoint", type=Path, default=Path("s1_end.npy"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage2"))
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
        for trial in range(args.trials):
            seed = 101 * (trial + 1)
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
            metrics["airborne_dual_contacts"] = {
                "bar": logger.handover,
                "parcel": logger.lifted,
                "parcel_sideways": logger.sideways,
                "peak_parcel_z_m": logger.peak_z,
            }
            passed = (
                passed
                and logger.handover
                and logger.lifted
                and (initial_z > 0 or logger.sideways)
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
        np.save("s2_end.npy", seam_snapshot)
    print(f"Passed {sum(row['success'] for row in results)}/{len(results)}", flush=True)
    raise SystemExit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
