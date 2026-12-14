"""Verification, visualization, and 5-trial benchmark suite for Member 1 (Final Spec: obj_lid).

Usage:
    python verify_member1.py --base-only   # Verify scene, resets, IK, fallback_perceive
    python verify_member1.py               # Run full base + 5-trial Stage 1 + ablation + plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
import stage1_sort as s1


ROOT = _bootstrap.ROOT
OUT_DIR = ROOT / "outputs"


def render_cam(model: mujoco.MjModel, data: mujoco.MjData, cam: str, w: int = 640, h: int = 480) -> np.ndarray:
    r = mujoco.Renderer(model, height=h, width=w)
    mujoco.mj_forward(model, data)
    r.update_scene(data, camera=cam)
    img = r.render().copy()
    r.close()
    return img


def _gt_grasp_center(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    """Ground-truth grasp reference point (evaluation ONLY): handle center for obj_lid, body center for others."""
    pos, _ = ru.get_body_pose(model, data, name)
    if name == "obj_lid":
        pos = pos + np.array([0.0, 0.0, 0.0275])
    return pos


def verify_base_kit() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, data = ru.load_scene()
    print(f"[BaseCheck] Loaded scene: nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}")

    # 1) Check all 3 reset_for_stage checkpoints
    for sid in (1, 2, 3):
        info = ru.reset_for_stage(model, data, sid, seed=42 + sid, return_info=True)
        print(f"[BaseCheck] reset_for_stage({sid}): {info}")
        if sid == 1:
            for arm in ("left", "right"):
                pos, _ = ru.get_ee_pose(model, data, arm)
                s_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{arm}_ee")
                z_axis = data.site_xmat[s_id].reshape(3, 3)[:, 2]
                print(f"    {arm}_ee pos={np.round(pos, 3)}, z_axis={np.round(z_axis, 3)}")
            Image.fromarray(render_cam(model, data, "demo_cam", 800, 600)).save(OUT_DIR / "scene_demo.png")
            Image.fromarray(render_cam(model, data, "overhead_cam", 640, 480)).save(OUT_DIR / "scene_overhead.png")
        else:
            Image.fromarray(render_cam(model, data, "demo_cam", 800, 600)).save(OUT_DIR / f"stage{sid}_reset.png")

    # 2) Check fallback_perceive() accuracy across Stage 1 (lid_on_bin & lid_on_bigbox) and Stage 2 (all 5 objects visible!)
    print("\n[BaseCheck] RGB-D fallback_perceive() Accuracy Check (zero data.xpos peeking):")
    r = mujoco.Renderer(model, height=480, width=640)
    for label, sid, seed in [("Stage1-A", 1, 10), ("Stage1-B", 1, 42), ("Stage2-All5", 2, 42)]:
        info = ru.reset_for_stage(model, data, sid, seed=seed, return_info=True)
        rgb, depth, cam_info = ru.capture_rgbd(model, data, renderer=r)
        dets = ru.fallback_perceive(rgb, depth, cam_info)
        print(f"  {label} ({info}): depth=[{depth.min():.3f}, {depth.max():.3f}] m, detected={len(dets)}")
        for d in dets:
            gt_pos = _gt_grasp_center(model, data, d["name"])
            err_mm = float(np.linalg.norm(np.array(d["pos"]) - gt_pos) * 1000.0)
            print(
                f"    {d['name']:13s} | est={np.round(d['pos'], 3)} | gt={np.round(gt_pos, 3)} | "
                f"3D err={err_mm:5.1f} mm | yaw={d.get('yaw', 0.0):+.2f} | top={d['is_top']} | flip={d['is_flipped']}"
            )
    r.close()

    # 3) Check single-arm IK, dual-arm IK, gripper, and go_home
    print("\n[BaseCheck] Testing move_arm, move_dual_arms, set_gripper, go_home...")
    ru.reset_for_stage(model, data, 1, seed=42)
    logger = ru.CSVStepLogger(model, log_every=10)
    ok_l, err_l = ru.move_arm(model, data, "left", [-0.12, 0.05, 1.00], steps=220, logger=logger, step_name="IK Single Test")
    ok_dual, (err_dl, err_dr) = ru.move_dual_arms(
        model, data,
        left_target_pos=[-0.16, 0.06, 1.02],
        right_target_pos=[0.16, 0.06, 1.02],
        steps=240,
        logger=logger,
        step_name="IK Dual Test",
    )
    ru.set_gripper(model, data, "both", open_ratio=0.0, steps=60, logger=logger, step_name="Gripper Close Test")
    ru.go_home(model, data, steps=220, open_grippers=True, logger=logger, step_name="Go Home Test")
    print(f"  Single left IK: ok={ok_l}, err={err_l*1000:.1f} mm")
    print(f"  Dual-arm IK:    ok={ok_dual}, err_L={err_dl*1000:.1f} mm, err_R={err_dr*1000:.1f} mm")
    print(f"  CSVStepLogger recorded {len(logger.rows)} rows (header={len(logger.HEADER)} cols)")


def _make_kalman_plot(diag: dict, gt_pos: np.ndarray, save_path: Path) -> None:
    raw = diag["trace_raw"]
    kf = diag["trace_kf"]
    events = diag["trace_events"]
    frames = np.arange(len(raw))

    raw_arr = np.full((len(raw), 3), np.nan)
    kf_arr = np.full((len(kf), 3), np.nan)
    for i, r in enumerate(raw):
        if r is not None:
            raw_arr[i] = r
    for i, k in enumerate(kf):
        if k is not None:
            kf_arr[i] = k

    fig, axes = plt.subplots(3, 1, figsize=(8.8, 6.8), sharex=True)
    labels = ["X (m)", "Y (m)", "Z (m)"]
    first_drop = events.index("CAMERA_DROPOUT") if "CAMERA_DROPOUT" in events else -1
    dur_s = diag.get("blackout_dur_s", 1.2)
    for idx, ax in enumerate(axes):
        for i, ev in enumerate(events):
            if ev == "CAMERA_DROPOUT":
                ax.axvspan(
                    i - 0.5, i + 0.5, color="#ffcccc", alpha=0.55,
                    label=f"Camera Blackout ({dur_s:.1f}s)" if (idx == 0 and i == first_drop) else None,
                )
        ax.axhline(gt_pos[idx], color="#2d3436", linestyle="--", linewidth=1.4, label="Ground Truth (Lid Handle)" if idx == 0 else None)
        ax.plot(frames, raw_arr[:, idx], "o-", color="#e17055", alpha=0.75, markersize=4.5, linewidth=1.0, label="Raw RGB-D (2-3cm Noise + Dropout)" if idx == 0 else None)
        ax.plot(frames, kf_arr[:, idx], "-", color="#0984e3", linewidth=2.4, label="3D Kalman Filter Estimate" if idx == 0 else None)
        ax.set_ylabel(labels[idx], fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_title("Stage 1 Perception: 3D Kalman Filter Bridging 2-3cm Depth Noise & 1.0-1.5s Blackout", fontsize=11.2, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.5, ncol=2)
    axes[2].set_xlabel("RGB-D Observation Frame (0.1 s/frame)", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def run_stage1_benchmarks() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, data = ru.load_scene()

    print("\n================ STAGE 1: 5-TRIAL BENCHMARK (2-3cm NOISE + 1.0-1.5s BLACKOUT + KALMAN ON) ================")
    seeds = [101, 202, 303, 404, 505]
    n_pass = 0
    saved_seam = False

    for idx, seed in enumerate(seeds, start=1):
        t0 = time.perf_counter()
        info = ru.reset_for_stage(model, data, stage_id=1, seed=seed, return_info=True)
        gt_handle_init = _gt_grasp_center(model, data, "obj_lid")
        logger = ru.CSVStepLogger(model, log_every=10)

        if idx == 1:
            img_start = render_cam(model, data, "demo_cam", 640, 480)
            rgb_ov, depth_ov, cam_info = ru.capture_rgbd(model, data)
            dets_clean = ru.fallback_perceive(rgb_ov, depth_ov, cam_info)
            vis_ov = rgb_ov.copy()
            for d in dets_clean:
                u, v = int(d["pixel"][0]), int(d["pixel"][1])
                color = (0, 255, 80) if d["is_top"] else (255, 220, 40)
                cv2.circle(vis_ov, (u, v), 9, color, 2)
                tag = f"{d['name']}{' [TOP]' if d['is_top'] else ''}{' [FLIP]' if d['is_flipped'] else ''}"
                cv2.putText(vis_ov, tag, (max(5, u - 55), max(18, v - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
                cv2.putText(vis_ov, tag, (max(5, u - 55), max(18, v - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1)
            Image.fromarray(vis_ov).save(OUT_DIR / "stage1_perception_annotated.png")

        cfg = {
            "enable_noise": True,
            "enable_filter": True,
            "enable_drop": True,
            "enable_recovery": True,
            "use_ml_slip": True,
        }
        ok, msg, diag = s1.run_stage1(
            model, data, logger=logger, config=cfg, perceive_fn=ru.fallback_perceive, seed=seed, return_diagnostics=True
        )
        dt_wall = time.perf_counter() - t0
        if ok:
            n_pass += 1

        est_err_mm = float(np.linalg.norm(np.array(diag["estimated_pos"]) - gt_handle_init) * 1000.0) if diag.get("estimated_pos") else float("nan")
        print(
            f"  Trial {idx}/5 (seed={seed}, {info['stack_mode']:13s}, flip={str(info['is_flipped']):5s}, drop={diag.get('blackout_dur_s',0):.2f}s): "
            f"{'PASS' if ok else 'FAIL'} | est_err={est_err_mm:4.1f} mm | {msg} ({dt_wall:.1f}s)"
        )

        if idx == 1:
            img_end = render_cam(model, data, "demo_cam", 640, 480)
            fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.5))
            axs[0].imshow(img_start)
            axs[0].set_title(f"Stage 1 Start ({info['stack_mode']}, flip={info['is_flipped']})", fontsize=10.5)
            axs[0].axis("off")
            axs[1].imshow(img_end)
            axs[1].set_title("Stage 1 End (Lid Opened to zone_handover + Arms Home)", fontsize=10.5)
            axs[1].axis("off")
            plt.tight_layout()
            plt.savefig(OUT_DIR / "stage1_before_after.png", dpi=150)
            plt.close(fig)

            _make_kalman_plot(diag, gt_handle_init, OUT_DIR / "stage1_kalman_plot.png")
            logger.save_csv(OUT_DIR / "stage1_trial1_log.csv")

        if ok and not saved_seam:
            np.save(ROOT / "s1_end.npy", data.qpos)
            saved_seam = True
            print(f"    -> Saved verified seam state s1_end.npy (shape={data.qpos.shape})")
            for obj in ("obj_lid", "obj_cylinder", "obj_bar", "obj_bigbox", "bin_container"):
                p, _ = ru.get_body_pose(model, data, obj)
                print(f"       seam {obj:14s}: {np.round(p, 3).tolist()}")

    print(f"--> Full System (enable_filter=True) Success Rate: {n_pass}/5 ({n_pass*20}%)")

    print("\n================ ABLATION A: 3 TRIALS (2-3cm NOISE + 1.0-1.5s BLACKOUT, enable_filter=False) ================")
    n_abl_pass = 0
    for idx, seed in enumerate([101, 202, 303], start=1):
        ru.reset_for_stage(model, data, stage_id=1, seed=seed)
        cfg_abl = {
            "enable_noise": True,
            "enable_filter": False,
            "enable_drop": True,
            "enable_recovery": True,
            "use_ml_slip": True,
        }
        ok, msg = s1.run_stage1(model, data, logger=None, config=cfg_abl, perceive_fn=ru.fallback_perceive, seed=seed)
        if ok:
            n_abl_pass += 1
        print(f"  Ablation Trial {idx}/3 (seed={seed}): {'PASS' if ok else 'FAIL'} | {msg}")
    print(f"--> Ablation A (enable_filter=False) Success Rate: {n_abl_pass}/3 ({n_abl_pass/3*100:.0f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()

    verify_base_kit()
    if not args.base_only:
        run_stage1_benchmarks()


if __name__ == "__main__":
    main()
