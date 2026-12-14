"""Capture a real seam trial, then render only recorded frames. Requires ffmpeg on PATH."""

import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from stage2_flip import load_checkpoint
from stage3_pack import BIN, run_stage3
from verify_member3 import Audit, cargo_ok, lid_ok


class Record(Audit):
    def __init__(self, m, d):
        super().__init__(m, d)
        self.frames = []

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        super().log(data, step_name, target_pos, uncertainty)
        if data.time >= 0.1 * len(self.frames):
            self.frames.append((data.time, step_name, uncertainty, data.qpos.copy()))


def render(m, log, metrics, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation = 90, -55
    # Only the demonstration uses the following camera and rendering options.
    m.vis.quality.offsamples = 2
    m.vis.quality.shadowsize = 1024
    w, h = 960, 540
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{w}x{h + 100}",
        "-pix_fmt",
        "rgb24",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        with mujoco.Renderer(m, height=h, width=w) as renderer:
            for time, step, event, q in log.frames:
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                x, y, z = d.body(BIN).xpos
                if step.startswith("Step 5"):
                    cam.lookat[:] = [x, y - 0.035, z + 0.07]
                    cam.distance = 0.84
                elif step.startswith("Step 6"):
                    cam.lookat[:] = [0, 0.155, 0.92]
                    cam.distance = 1.25
                else:
                    cam.lookat[:] = [x, y, z + 0.07]
                    cam.distance = 1.14
                renderer.update_scene(d, camera=cam)
                frame = np.full((h + 100, w, 3), [15, 28, 44], np.uint8)
                frame[50:-50] = renderer.render()

                def text(
                    x, y, msg, scale=0.58, color=(235, 243, 250), bold=1, frame=frame
                ):
                    cv2.putText(
                        frame,
                        msg,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        scale,
                        color,
                        bold,
                        cv2.LINE_AA,
                    )

                accent = (110, 228, 201)
                text(20, 33, "AIR5058    /    STAGE 3", 0.57, accent, 2)
                text(270, 33, step, 0.66, (255, 255, 255), 2)
                text(812, 32, f"{time:04.1f} s   2x")
                text(20, h + 82, f"BIN LIFT    {max(0, 1000 * (z - 0.81)):4.0f} mm")
                if metrics["disturbance_s"] <= time < metrics["disturbance_s"] + 0.5:
                    text(300, h + 82, "PAD FRICTION   -75%", 0.6, (255, 184, 91), 2)
                elif event != "NONE":
                    text(300, h + 82, event.replace("_", " "), 0.55, (255, 184, 91), 2)
                if time >= metrics["alarm_s"]:
                    text(650, h + 82, "SLIP ALARM  /  RECOVERY", 0.56, accent, 2)
                frame[-4:, : round(w * time / log.frames[-1][0])] = accent
                process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg encode failed")


if __name__ == "__main__":
    model, data = ru.load_scene()
    load_checkpoint(model, data, "s2_end.npy")
    log = Record(model, data)
    metrics = {}
    ok, msg = run_stage3(
        model,
        data,
        log,
        {"seed": 202, "enable_noise": True, "stage3_metrics": metrics},
        ru.fallback_perceive,
    )
    print(ok, msg, metrics, flush=True)
    if not (
        ok
        and metrics.get("regrasp")
        and log.low_after_alarm
        and cargo_ok(data)
        and lid_ok(data)
        and np.linalg.norm(
            data.body(BIN).xpos[:2] - ru.get_site_pos(model, data, "zone_shipping")[:2]
        )
        < 0.025
    ):
        raise RuntimeError("Demo failed verification")
    render(model, log, metrics, Path("outputs/stage3/stage3_demo.mp4"))
