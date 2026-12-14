"""Record a clean HUD-annotated MP4 demonstration video of Stage 1 (Lid Opening under 1.0-1.5s Blackout).

Output: outputs/stage1_demo.mp4
"""

from __future__ import annotations

from pathlib import Path
import cv2
import mujoco
import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
import stage1_sort as s1


ROOT = _bootstrap.ROOT
OUT_MP4 = ROOT / "outputs" / "stage1_demo.mp4"


class VideoHUDLogger:
    """Drop-in logger implementing the exact contract `log(...)` while recording MP4."""

    def __init__(
        self,
        model: mujoco.MjModel,
        out_path: Path,
        fps: int = 30,
        capture_every: int = 12,
        width: int = 960,
        height: int = 720,
    ):
        self.model = model
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.capture_every = max(1, int(capture_every))
        self.width = width
        self.height = height

        self.renderer_main = mujoco.Renderer(model, height=height, width=width)
        self.renderer_pip = mujoco.Renderer(model, height=180, width=240)
        self.left_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_ee")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
        self._step_calls = 0
        self.frames_written = 0

    def _compose_frame(
        self,
        data: mujoco.MjData,
        step_name: str,
        target_pos: list[float],
        uncertainty: str,
    ) -> np.ndarray:
        self.renderer_main.update_scene(data, camera="demo_cam")
        rgb = self.renderer_main.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        pip_w, pip_h = 240, 180
        if uncertainty == "CAMERA_DROPOUT":
            pip_bgr = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
            cv2.putText(
                pip_bgr, "SIGNAL LOST", (38, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 60, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                pip_bgr, "(1.0-1.5s BLACKOUT)", (18, 114),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 160, 255), 1, cv2.LINE_AA,
            )
        else:
            self.renderer_pip.update_scene(data, camera="overhead_cam")
            pip_rgb = self.renderer_pip.render()
            pip_bgr = cv2.cvtColor(pip_rgb, cv2.COLOR_RGB2BGR)
            if uncertainty == "SENSOR_NOISE":
                noise = np.random.default_rng(self.frames_written).integers(
                    -20, 21, size=pip_bgr.shape, dtype=np.int16
                )
                pip_bgr = np.clip(pip_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        margin = 16
        x0 = self.width - pip_w - margin
        y0 = self.height - pip_h - margin
        cv2.rectangle(bgr, (x0 - 3, y0 - 26), (x0 + pip_w + 3, y0 + pip_h + 3), (24, 28, 34), -1)
        bgr[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip_bgr
        cv2.rectangle(bgr, (x0 - 2, y0 - 2), (x0 + pip_w + 2, y0 + pip_h + 2), (220, 225, 230), 2)
        cv2.putText(
            bgr, "overhead_cam (RGB-D)", (x0 + 6, y0 - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA,
        )

        overlay = bgr.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 64), (18, 22, 28), -1)
        bgr = cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0)

        lp = data.site_xpos[self.left_sid]
        cv2.putText(
            bgr, f"{step_name}", (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (245, 248, 252), 2, cv2.LINE_AA,
        )
        cv2.putText(
            bgr, f"Sim Time: {data.time:5.2f} s   |   Left EE: ({lp[0]:+.2f}, {lp[1]:+.2f}, {lp[2]:+.2f})   |   3D KF: ON",
            (18, 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 200, 215), 1, cv2.LINE_AA,
        )

        badge_map = {
            "NONE": ("STATUS: NOMINAL", (46, 165, 95)),
            "SENSOR_NOISE": ("EVENT: DEPTH NOISE 2-3cm (KF ON)", (20, 145, 235)),
            "CAMERA_DROPOUT": ("ALERT: CAMERA BLACKOUT (KF HOLD)", (45, 55, 235)),
        }
        label, color = badge_map.get(uncertainty, (f"EVENT: {uncertainty}", (200, 150, 40)))
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
        bx0 = self.width - tw - 34
        cv2.rectangle(bgr, (bx0, 14), (self.width - 14, 50), color, -1)
        cv2.putText(
            bgr, label, (bx0 + 10, 38),
            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return bgr

    def log(
        self,
        data: mujoco.MjData,
        step_name: str,
        target_pos: list[float],
        uncertainty: str = "NONE",
    ) -> None:
        self._step_calls += 1
        if "Step 1a" in step_name:
            frame = self._compose_frame(data, step_name, target_pos, uncertainty)
            for _ in range(3):
                self.writer.write(frame)
                self.frames_written += 1
            return

        if self._step_calls % self.capture_every != 0:
            return
        frame = self._compose_frame(data, step_name, target_pos, uncertainty)
        self.writer.write(frame)
        self.frames_written += 1

    def add_hold_frames(
        self, data: mujoco.MjData, step_name: str, target_pos: list[float], n_frames: int = 30
    ) -> None:
        frame = self._compose_frame(data, step_name, target_pos, "NONE")
        for _ in range(n_frames):
            self.writer.write(frame)
            self.frames_written += 1

    def close(self) -> None:
        self.writer.release()
        self.renderer_main.close()
        self.renderer_pip.close()


def main() -> None:
    model, data = ru.load_scene()
    info = ru.reset_for_stage(model, data, stage_id=1, seed=101, return_info=True)
    print(f"[record_stage1_demo] Start state: {info}")

    vid_logger = VideoHUDLogger(model, OUT_MP4, fps=30, capture_every=12)
    try:
        vid_logger.add_hold_frames(data, "Stage 1 Initialized (Lid Covering Bin)", [0.0, 0.0, ru.TABLE_Z], n_frames=24)

        cfg = {
            "enable_noise": True,
            "enable_filter": True,
            "enable_drop": True,
            "enable_recovery": True,
            "use_ml_slip": True,
        }
        ok, msg = s1.run_stage1(model, data, logger=vid_logger, config=cfg, perceive_fn=ru.fallback_perceive, seed=101)
        print(f"[record_stage1_demo] Stage 1 finished: ok={ok} | {msg}")

        vid_logger.add_hold_frames(
            data,
            "Step 1 Complete: Lid Opened to zone_handover & Arms Home",
            ru.get_site_pos(model, data, "zone_handover").tolist(),
            n_frames=36,
        )
    finally:
        vid_logger.close()

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    dur_s = vid_logger.frames_written / 30.0
    print(f"[record_stage1_demo] Saved {OUT_MP4} ({vid_logger.frames_written} frames, {dur_s:.1f}s @ 30fps, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
