"""Unified 13-column CSV logger with OpenCV HUD overlay and demo-camera video.

Member 5's original `logger_hud.py` was not available in the final assembly, so
this drop-in replacement implements the frozen contract used by `main.py`:

* ``log(data, step_name, target_pos, uncertainty)`` is called automatically by
  every :mod:`robot_utils` movement primitive.
* The CSV schema is exactly the 13-course-column header defined in the manual,
  inherited from :class:`robot_utils.CSVStepLogger`.
* When ``video_path`` is given, a ``demo_cam`` MP4 with a real-time HUD is
  recorded.  Frames are emitted on a fixed simulation-time grid, so a 20 fps
  file plays back at ``1x`` speed (the multiplier is drawn in the corner).
* The HUD highlights the three disturbance events injected by the pipeline:
  ``SENSOR_NOISE``, ``CAMERA_DROPOUT`` and ``SLIP_DISTURBANCE``.

The module deliberately has no dependency on the experiment runner; it can be
used by any stage demo:

    logger = HUDLogger(model, log_every=10, video_path="outputs/demo.mp4")
    run_stage1(model, data, logger=logger, ...)
    logger.close()
    logger.save_csv("outputs/demo.csv")
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

# Allow direct execution (``python member5_logging/logger_hud.py``) while
# sharing Member 1's robot_utils and the repository-level outputs folder.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import project_paths  # noqa: E402

import robot_utils as ru  # noqa: E402


# Colour palette (BGR, OpenCV order).
_COLORS = {
    "NONE": (72, 175, 94),
    "SENSOR_NOISE": (20, 150, 245),
    "CAMERA_DROPOUT": (45, 55, 235),
    "SLIP_DISTURBANCE": (205, 65, 195),
    "SUCCESS": (72, 175, 94),
    "FAILED": (45, 55, 235),
    "OTHER": (200, 155, 55),
}
_BADGES = {
    "NONE": "STATUS: NOMINAL",
    "SENSOR_NOISE": "EVENT: DEPTH NOISE (KALMAN ON)",
    "CAMERA_DROPOUT": "ALERT: CAMERA BLACKOUT (KALMAN HOLD)",
    "SLIP_DISTURBANCE": "ALERT: SLIP DISTURBANCE",
    "SUCCESS": "RESULT: SUCCESS",
    "FAILED": "RESULT: FAILED",
}


class HUDLogger(ru.CSVStepLogger):
    """CSV step logger with optional HUD-overlaid H.264 demo-camera recording."""

    def __init__(
        self,
        model: mujoco.MjModel,
        log_every: int = 10,
        video_path: str | Path | None = None,
        fps: int = 20,
        speed: float = 1.0,
        width: int = 864,
        height: int = 480,
        seed: int | None = None,
        trial: int | None = None,
        total_trials: int | None = None,
        label: str = "",
    ):
        super().__init__(model, log_every=log_every)
        self.video_path = Path(video_path) if video_path is not None else None
        self.fps = max(1, int(fps))
        self.speed = max(0.05, float(speed))
        self.frame_dt = 1.0 / (self.fps * self.speed)
        self.width = int(width)
        self.height = int(height)
        self.seed = seed
        self.trial = trial
        self.total_trials = total_trials
        self.label = label
        self.stage = 0

        self.renderer: mujoco.Renderer | None = None
        self.writer: Any = None
        self._writer_kind: str | None = None
        self.frames_written = 0
        self._prev_sim_time: float | None = None
        self._frame_debt = 0.0
        self._closed = False
        self._started_wall = time.perf_counter()

        if self.video_path is not None:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            if self.video_path.exists():
                self.video_path.unlink()
            self.renderer = mujoco.Renderer(model, height=self.height, width=self.width)
            self._open_writer()

    # ------------------------------------------------------------------
    # Video writer helpers
    # ------------------------------------------------------------------
    def _open_writer(self) -> None:
        assert self.video_path is not None
        try:
            import imageio.v2 as imageio

            self.writer = imageio.get_writer(
                str(self.video_path),
                format="FFMPEG",
                mode="I",
                fps=self.fps,
                codec="libx264",
                quality=8,
                macro_block_size=8,
                ffmpeg_params=["-pix_fmt", "yuv420p"],
            )
            self._writer_kind = "imageio"
        except Exception:
            # Robust fallback for machines without imageio-ffmpeg.
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(self.video_path), fourcc, float(self.fps), (self.width, self.height)
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {self.video_path}")
            self.writer = writer
            self._writer_kind = "cv2"

    def _append_frame(self, frame_bgr: np.ndarray) -> None:
        if self._writer_kind == "imageio":
            self.writer.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        else:
            self.writer.write(frame_bgr)
        self.frames_written += 1

    # ------------------------------------------------------------------
    # HUD drawing
    # ------------------------------------------------------------------
    def set_stage(self, stage: int) -> None:
        self.stage = int(stage)

    def _hud_frame(self, data: mujoco.MjData, step_name: str, uncertainty: str) -> np.ndarray:
        assert self.renderer is not None
        self.renderer.update_scene(data, camera="demo_cam")
        rgb = self.renderer.render()
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Translucent top/bottom bars keep the 3D scene readable.
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 60), (18, 22, 28), -1)
        cv2.rectangle(
            overlay, (0, self.height - 32), (self.width, self.height), (18, 22, 28), -1
        )
        frame = cv2.addWeighted(overlay, 0.80, frame, 0.20, 0.0)

        cv2.putText(
            frame,
            step_name[:64],
            (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 248, 252),
            2,
            cv2.LINE_AA,
        )
        stage_txt = f"stage {self.stage}/3" if self.stage else "assembly"
        trial_txt = ""
        if self.trial is not None:
            trial_txt = f" | trial {self.trial}"
            if self.total_trials:
                trial_txt += f"/{self.total_trials}"
        seed_txt = f" | seed {self.seed}" if self.seed is not None else ""
        cv2.putText(
            frame,
            f"t = {data.time:6.2f} s | {stage_txt}{trial_txt}{seed_txt}",
            (14, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (186, 201, 216),
            1,
            cv2.LINE_AA,
        )

        # Event badge, top right.
        color = _COLORS.get(uncertainty, _COLORS["OTHER"])
        badge = _BADGES.get(uncertainty, f"EVENT: {uncertainty}")
        (tw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        bx0 = max(8, self.width - tw - 34)
        cv2.rectangle(frame, (bx0, 12), (self.width - 12, 48), color, -1)
        cv2.putText(
            frame,
            badge,
            (bx0 + 9, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Bottom bar: run description, speed annotation and frame counter.
        if self.label:
            cv2.putText(
                frame,
                self.label[:72],
                (14, self.height - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (215, 225, 235),
                1,
                cv2.LINE_AA,
            )
        speed_txt = f"{self.speed:g}x speed"
        meta = f"{speed_txt} | {self.fps} fps | frame {self.frames_written:05d}"
        (mw, _), _ = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(
            frame,
            meta,
            (self.width - mw - 14, self.height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (190, 204, 218),
            1,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------
    # Public logging API
    # ------------------------------------------------------------------
    def log(
        self,
        data: mujoco.MjData,
        step_name: str,
        target_pos: list[float] | np.ndarray,
        uncertainty: str = "NONE",
    ) -> None:
        super().log(data, step_name, target_pos, uncertainty)
        if self.writer is None or self._closed:
            return

        # Accumulate simulated time independently of the call cadence, then
        # emit exactly the number of frames needed for 1x playback.
        now = float(data.time)
        if self._prev_sim_time is None:
            self._prev_sim_time = now
            return
        dt = now - self._prev_sim_time
        self._prev_sim_time = now
        self._frame_debt += max(0.0, dt)
        if self._frame_debt < 0.85 * self.frame_dt:
            return

        n_frames = max(1, int(self._frame_debt / self.frame_dt))
        n_frames = min(n_frames, 10)
        frame = self._hud_frame(data, step_name, uncertainty)
        for _ in range(n_frames):
            self._append_frame(frame)
        self._frame_debt -= n_frames * self.frame_dt

    def add_hold_frames(
        self,
        data: mujoco.MjData,
        step_name: str,
        target_pos: list[float] | np.ndarray,
        n_frames: int = 20,
        uncertainty: str = "NONE",
    ) -> None:
        """Append a static title/outro card without advancing the simulation."""
        if self.writer is None or self._closed:
            return
        frame = self._hud_frame(data, step_name, uncertainty)
        for _ in range(max(0, int(n_frames))):
            self._append_frame(frame)
        self._prev_sim_time = float(data.time)
        self._frame_debt = 0.0

    # ------------------------------------------------------------------
    # Finalisation
    # ------------------------------------------------------------------
    def video_metadata(self) -> dict[str, Any] | None:
        if self.video_path is None:
            return None
        return {
            "path": str(self.video_path),
            "fps": self.fps,
            "speed": self.speed,
            "width": self.width,
            "height": self.height,
            "frames": self.frames_written,
            "duration_s": round(self.frames_written / self.fps, 2),
            "codec": "H.264 (yuv420p)" if self._writer_kind == "imageio" else "mp4v",
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.writer is not None:
            if self._writer_kind == "imageio":
                self.writer.close()
            else:
                self.writer.release()
            self.writer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self) -> "HUDLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def demo() -> None:
    """Small self-test: record a two-second HUD clip of the default scene."""
    import robot_utils as ru

    out = project_paths.ROOT / "outputs" / "logger_hud_demo.mp4"
    model, data = ru.load_scene()
    logger = HUDLogger(
        model,
        log_every=10,
        video_path=out,
        seed=101,
        trial=1,
        total_trials=1,
        label="logger_hud self-test",
    )
    try:
        logger.set_stage(1)
        for _ in range(1000):
            mujoco.mj_step(model, data)
            logger.log(
                data,
                "Step 1a: RGB-D Perception & Kalman Filter",
                [0.0, 0.0, ru.TABLE_Z],
                "SENSOR_NOISE" if 300 < data.time * 500 < 600 else "NONE",
            )
        logger.add_hold_frames(data, "Self-test complete", [0.0, 0.0, 0.0], 20)
    finally:
        logger.close()
    print(f"Saved {out} ({logger.frames_written} frames, {logger.video_metadata()})")


if __name__ == "__main__":
    demo()
