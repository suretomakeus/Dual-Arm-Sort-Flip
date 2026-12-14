"""Run a real inverted trial, then render its recorded states without affecting control.

Optional video dependencies: Pillow and imageio-ffmpeg. Outputs are local MP4s.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from stage2_flip import run_stage2
from verify_member2 import AuditLogger, evaluate

WIDTH, HEIGHT, FPS = 1280, 720, 30
ROLL = "Step 4: Synchronous 180 degree flip"
CARRY = "Step 4: Dual carry"


class Recorder(AuditLogger):
    """Record only telemetry during the simulation. Render later, after validation."""

    def __init__(self, model):
        super().__init__(model)
        self.states = []
        self.phases = []
        self.times = []
        self.sides = []
        self.positions = []
        self.angles = []

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        super().log(data, step_name, target_pos, uncertainty)
        if step_name in (ROLL, CARRY, "Step 4: Seat parcel") or self.states:
            self.states.append(data.qpos.copy())
            self.phases.append(step_name)
            self.times.append(data.time)
            self.positions.append(data.xpos[self.box].copy())
            mask = self.pad_mask(data, self.box)
            self.sides.append(bool(mask & 3 and mask & 12))
            self.angles.append(
                np.degrees(np.arccos(np.clip(-data.xmat[self.box, 8], -1.0, 1.0)))
            )


def simulate(seed):
    model, data = ru.load_scene()
    ru.reset_for_stage(model, data, 2, seed=seed)
    if data.xmat[model.body("obj_bigbox").id, 8] > 0:
        raise ValueError("Choose a seed with an inverted parcel, e.g. 202")
    logger = Recorder(model)
    ok, message = run_stage2(
        model,
        data,
        logger,
        dict(seed=seed, enable_noise=True, enable_filter=True),
        ru.fallback_perceive,
    )
    verified, metrics = logger.audit(True)
    print(message, metrics, flush=True)
    if not (ok and verified and evaluate(model, data)[0]):
        raise RuntimeError("Demo trial did not pass the physical checks")
    return model, logger


def font(size, bold=False):
    names = (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "DejaVuSans.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class Director:
    def __init__(self, logger):
        self.log = logger
        self.pos = np.asarray(logger.positions)
        self.angle = np.asarray(logger.angles)
        self.t = np.array(logger.times)
        self.t -= self.t[0]
        self.carry = logger.phases.index(CARRY)
        turning = np.flatnonzero(
            (self.angle > 4)
            & (self.angle < 176)
            & (self.pos[:, 2] > 0.94)
            & (np.arange(len(self.t)) < self.carry)
        )
        self.slow_start = self.t[turning[0]] - 0.24
        self.slow_end = self.t[turning[-1]] + 0.24
        self.cam = mujoco.MjvCamera()
        self.bold = font(27, True)
        self.small = font(19, True)
        self.normal = font(21)
        self.mint = (114, 239, 202)
        self.white = (247, 249, 253)
        self.grey = (181, 197, 212)
        self.hold = np.flatnonzero(logger.sides)
        self.landing = self.hold[-1]
        self.first = self.hold[0]
        self.release = self.hold[self.hold < self.carry][-1]
        self.pickup = self.hold[self.hold >= self.carry][0]

    def camera(self, i):
        cam = self.cam
        x, y, z = self.pos[i]
        if i < self.carry:
            # View the labeled face during the half-turn.
            cam.azimuth, cam.elevation, cam.distance = 270, -30, 0.81
            cam.lookat[:] = [x, y, z + 0.035]
        else:
            # Continuous following shot from the opposite side of the workbench.
            cam.azimuth, cam.elevation, cam.distance = 90, -68, 0.86
            cam.lookat[:] = [x, y, z + 0.04]
        return cam

    def title(self, i):
        if i < self.first:
            return "Approach"
        if i < self.release:
            if self.t[i] < self.slow_start:
                return "Bilateral lift"
            if self.t[i] <= self.slow_end:
                return "Synchronized roll"
            return "Lower upright"
        if i < self.carry:
            return "Check orientation"
        if i < self.pickup:
            return "Regrasp"
        if i < self.landing:
            return "Transfer to bin"
        return "Settle in bin"

    def hud(self, rgb, i, slow):
        img = Image.fromarray(rgb)
        g = ImageDraw.Draw(img, "RGBA")
        g.rectangle((0, 0, WIDTH, 65), fill=(10, 22, 36, 236))
        g.rectangle((0, HEIGHT - 76, WIDTH, HEIGHT), fill=(10, 22, 36, 236))
        g.rectangle((28, 21, 33, 45), fill=self.mint)
        g.text(
            (49, 31),
            "AIR5058    /    STEP 04",
            font=self.small,
            fill=self.mint,
            anchor="lm",
        )
        g.text(
            (284, 30),
            "Dual-arm parcel flip",
            font=self.bold,
            fill=self.white,
            anchor="lm",
        )
        g.text(
            (WIDTH - 32, 31),
            "1.8 kg     /     MuJoCo     /     " + ("0.5x" if slow else "1.0x"),
            font=self.normal,
            fill=self.grey,
            anchor="rm",
        )
        y = HEIGHT - 37
        g.text((29, y), self.title(i), font=self.bold, fill=self.white, anchor="lm")
        g.text((381, y), "PAD CONTACT", font=self.small, fill=self.grey, anchor="lm")
        both = self.log.sides[i]
        g.ellipse((539, y - 6, 551, y + 6), fill=self.mint if both else self.grey)
        g.text(
            (563, y),
            "BOTH" if both else "OPEN",
            font=self.small,
            fill=self.mint if both else self.grey,
            anchor="lm",
        )
        g.text((746, y), "ROLL", font=self.small, fill=self.grey, anchor="lm")
        angle = self.angle[i]
        g.rounded_rectangle((821, y - 4, 1125, y + 4), 4, fill=(60, 78, 99))
        if angle > 1:
            g.rounded_rectangle(
                (821, y - 4, 821 + round(angle * 304 / 180), y + 4), 4, fill=self.mint
            )
        g.text(
            (WIDTH - 32, y),
            f"{angle:.1f}°",
            font=self.bold,
            fill=self.white,
            anchor="rm",
        )
        return img.tobytes()


def encode(path):
    return subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def render(model, logger, out):
    director = Director(logger)
    d = mujoco.MjData(model)
    out.mkdir(parents=True, exist_ok=True)
    clean = encode(out / "stage2_flip_clean.mp4")
    hud = encode(out / "stage2_flip.mp4")
    frames = [0, 0]
    start = director.slow_start
    end = director.slow_end
    # Each input is a real simulation state. Sample at 60 Hz only for the
    # half-speed interval and keep the clean version at normal speed.
    try:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for k in range(int(director.t[-1] * FPS * 2) + 1):
                t = k / (FPS * 2)
                slow = start <= t <= end
                if k % 2 and not slow:
                    continue
                i = round(t / model.opt.timestep)
                d.qpos[:] = logger.states[i]
                mujoco.mj_forward(model, d)
                renderer.update_scene(d, camera=director.camera(i))
                rgb = renderer.render()
                if k % 2 == 0:
                    clean.stdin.write(rgb.tobytes())
                    frames[0] += 1
                hud.stdin.write(director.hud(rgb, i, slow))
                frames[1] += 1
    finally:
        for encoder in (clean, hud):
            encoder.stdin.close()
        status = [encoder.wait() for encoder in (clean, hud)]
    if any(status):
        raise RuntimeError(f"FFmpeg failed: {status}")
    print("Clean and annotated frame counts", frames, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2/video"))
    args = parser.parse_args()
    render(*simulate(args.seed), args.out)
