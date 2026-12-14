"""Steps 5–7. All movable targets originate from the overhead perception callback."""

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

# Allow direct execution (``python member3_stage3/stage3_pack.py ...``) by
# adding the repository root and every member folder to sys.path.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import project_paths  # noqa: E402

import robot_utils as ru  # noqa: E402
from slip_detector import STRIDE, WEIGHTS, Detector, FrictionDrop, Sensors  # noqa: E402
from stage2_flip import Motion, Stage2Failure, _Stage2, solve  # noqa: E402

BIN = "bin_container"
LID = "obj_lid"
CYL = "obj_cylinder"
Z = np.array([0.0, 0.0, 1.0])


def refine_rim(rgb, depth, info, obj):
    """Fit the outside rectangle near the detected bin. The stock callback returns yaw=0."""
    p = np.asarray(obj["pos"])
    if p.shape != (3,) or not np.isfinite(p).all():
        raise Stage2Failure("Invalid bin estimate")
    mask = cv2.inRange(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (85, 15, 25), (135, 95, 125)
    )
    z = info["cam_pos"][2] - depth
    mask[np.abs(z - ru.TABLE_Z - 0.12) > 0.016] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        (u, v), (w, h), a = cv2.minAreaRect(cnt)
        if not (159 < max(w, h) < 173 and 119 < min(w, h) < 132):
            continue
        xyz = ru.pixel_to_world(u, v, info["cam_pos"][2] - ru.TABLE_Z - 0.1195, info)
        if np.linalg.norm(xyz[:2] - p[:2]) < 0.035:
            return dict(
                obj,
                pos=xyz - 0.06 * Z,
                yaw=np.deg2rad((-(a if w > h else a + 90) + 90) % 180 - 90),
            )
    return obj


class Guard:
    def __init__(self, c, parent):
        self.c = c
        self.parent = parent

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        a, b = data.site_xpos[self.c.sites]
        if np.dot(a - b, a - b) < 0.125**2 and not getattr(self.c, "homing", False):
            raise Stage2Failure("Insufficient separation between grippers")
        ru._call_logger(self.parent, data, step_name, target_pos, uncertainty)


class StopPush(Exception):
    pass


class Pack(_Stage2):
    def __init__(self, model, data, logger, config, perceive_fn):
        def detect(rgb, dep, info):
            items = list(perceive_fn(rgb, dep, info) or [])
            self.bar = next(
                (
                    o
                    for o in items
                    if isinstance(o, dict)
                    and o.get("name") == "obj_bar"
                    and np.shape(o.get("pos")) == (3,)
                ),
                None,
            )
            return [
                refine_rim(rgb, dep, info, o)
                if isinstance(o, dict) and o.get("name") == BIN
                else o
                for o in items
            ]

        super().__init__(model, data, logger, config, detect)
        self.metrics = config.get("stage3_metrics", {})
        self.metrics.clear()
        self.logger = Guard(self, logger)
        self.sites = [i["site_id"] for i in self.arms.values()]
        self.pad_ids = {
            model.geom(f"{arm}_g_{finger}_pad{k}").id: arm
            for arm in self.arms
            for finger in ("left", "right")
            for k in [1, 2]
        }

    def force(self, arm, name):
        total = 0.0
        bid = self.model.body(name).id
        f = np.empty(6)
        for k, c in enumerate(self.data.contact):
            a, b = c.geom
            if (self.pad_ids.get(a) == arm and self.model.geom_bodyid[b] == bid) or (
                self.pad_ids.get(b) == arm and self.model.geom_bodyid[a] == bid
            ):
                mujoco.mj_contactForce(self.model, self.data, k, f)
                total += f[0]
        return total

    def bilateral(self):
        force = self.force("right", self.part)
        self.peak = max(self.peak, force)
        self.filtered = 0.82 * self.filtered + 0.18 * force
        if self.filtered > self.limit or force > 65:
            raise StopPush

    def align(self):
        self.step_name = "Step 5: Compliant cylinder alignment"
        scene = self.observe([BIN, CYL, LID], in_bin=True)
        # The independent reset can spawn the plate partly under one wall.
        # Pull the handle clear on the table before locating the rim again.
        lid = scene[LID]
        if abs(lid["pos"][1] - scene[BIN]["pos"][1]) < 0.323:
            point = lid["pos"].copy()
            point[2] = ru.TABLE_Z + 0.035
            q = ru.quat_from_z_down(lid["yaw"] + np.pi / 2)
            self.step_name = "Step 5: Clear lid from rim"
            self.move("right", point + 0.17 * Z, q)
            self.move("right", point, q)
            self.grip("right", 0)
            dest = point + np.array([0, -0.065, 0.003])
            self.move("right", dest, q, steps=270)
            self.grip("right", 1)
            self.move("right", dest + 0.17 * Z, q)
            self.home()
            self.step_name = "Step 5: Compliant cylinder alignment"
            scene = self.observe([BIN, CYL], in_bin=True)
        box, part = scene[BIN], scene[CYL]
        p = box["pos"].copy()
        p[2] = ru.TABLE_Z + 0.06
        yaw = box["yaw"]
        rot = R.from_euler("z", yaw)
        x, y, _ = rot.inv().apply(part["pos"] - p)
        if abs(x) > 0.18 or abs(y) > 0.135 or abs(part["pos"][2] - p[2]) > 0.035:
            raise Stage2Failure("Cylinder outside working region")
        # Push from the inside towards the nearest end wall.
        sign = 1 if y > 0 else -1
        start = p + rot.apply([x, y - sign * 0.054, 0.019 if sign > 0 else 0.005])
        end = p + rot.apply([x, sign * 0.066, 0.020 if sign > 0 else 0.005])
        q = ru.quat_from_z_down(yaw + np.pi / 2)
        self.part = CYL
        self.limit = 22
        # In the actual Stage 2 layout there is a clear corridor behind
        # the right bar. Its broad end face tolerates a longer sliding push.
        if x < 0 and self.bar is not None:
            bar = np.asarray(self.bar["pos"], dtype=float)
            u, v, _ = rot.inv().apply(bar - p)
            if (
                0.095 < u < 0.168
                and abs(v) < 0.021
                and abs(bar[2] - p[2] + 0.025) < 0.020
            ):
                self.part = "obj_bar"
                self.step_name = "Step 5: Compliant bar alignment"
                self.limit = 35
                sign = -1 if v <= 0 else 1
                start = p + rot.apply([u, v - sign * 0.106, 0.009])
                end = p + rot.apply([u, -sign * 0.042, 0.011])
        self.metrics["push_target"] = self.part
        self.grip("right", 0.0)
        self.move("right", start + 0.16 * Z, q)
        self.move("right", start, q)
        mo = Motion(self)
        orient = R.from_matrix(ru._quat_wxyz_to_mat(q))
        self.peak = self.filtered = 0.0
        self.monitor_grip = True
        try:
            mo.line(
                490 if self.part == "obj_bar" else 530,
                lambda t: {1: (start + (end - start) * t, orient)},
                settle=0,
            )
        except StopPush:
            pass
        finally:
            self.monitor_grip = False
        self.metrics.update(push_n=self.peak)
        if self.peak <= 0:
            raise Stage2Failure("No alignment contact")
        point = self.data.site_xpos[self.sites[1]].copy()
        self.move("right", point - rot.apply([0, sign * 0.012, 0]), q, steps=100)
        self.move("right", point - rot.apply([0, sign * 0.012, 0]) + 0.16 * Z, q)
        self.home()

    def seal(self):
        self.step_name = "Step 6: Brace bin and close lid"
        scene = self.observe([BIN, LID])
        box, lid = scene[BIN], scene[LID]
        self.center = box["pos"]
        self.yaw = box["yaw"]
        rot = R.from_euler("z", self.yaw)
        brace = self.center + rot.apply([-0.2186, 0, 0.015])
        q = ru._mat_to_quat_wxyz(
            (rot * R.from_euler("x", np.pi) * R.from_euler("y", 0.62)).as_matrix()
        )
        self.grip("left", 0.4)
        self.move("left", brace + rot.apply([-0.04, 0, 0.16]), q)
        self.move("left", brace + rot.apply([-0.04, 0, 0]), q)
        self.move("left", brace, q, steps=250)
        self.metrics.update(brace_n=self.force("left", BIN))
        if self.metrics["brace_n"] <= 0:
            raise Stage2Failure("No left wall contact")
        # Keep the commanded left pose under load instead of repeatedly
        # replacing the brace target with the deflected joint measurement.
        pair = Motion(self)
        left = self.arms["left"]
        pair.q[0] = solve(
            self.model, pair.w, left, pair.q[0], brace, ru._quat_wxyz_to_mat(q)
        )

        def move(point, quat, steps=320):
            p, old = ru.get_ee_pose(self.model, self.data, "right")
            start = R.from_matrix(ru._quat_wxyz_to_mat(old))
            delta = (
                R.from_matrix(ru._quat_wxyz_to_mat(quat)) * start.inv()
            ).as_rotvec()
            pair.line(
                steps,
                lambda t: {1: (p + (point - p) * t, R.from_rotvec(t * delta) * start)},
                settle=65,
            )

        def grip(opening):
            self.data.ctrl[self.arms["right"]["grip_act_id"]] = (1 - opening) * 255
            pair.run(120, [pair.q, pair.q], 0)

        point = lid["pos"]
        grab = ru.quat_from_z_down(lid["yaw"] + np.pi / 2)
        move(point + 0.22 * Z, grab)
        move(point, grab)
        grip(0.0)
        if not self.has_grasp("right", LID):
            raise Stage2Failure("Handle missed")
        move(point + 0.21 * Z, grab)
        place = ru.quat_from_z_down(self.yaw + np.pi / 2)
        move(self.center + 0.18 * Z, place, steps=520)
        move(self.center + 0.102 * Z, place, steps=300)
        if not self.has_grasp("right", LID):
            raise Stage2Failure("Handle lost")
        self.metrics.update(brace_end_n=self.force("left", BIN))
        if self.metrics["brace_end_n"] <= 0:
            raise Stage2Failure("Lost left wall contact")
        grip(1.0)
        move(self.center + 0.18 * Z, place)
        self.move("left", brace + rot.apply([-0.05, 0, 0]), q, steps=160)
        self.move("left", brace + rot.apply([-0.05, 0, 0.16]), q)
        self.home()

    def segment(self, n, point, width, first=False):
        """One time law for both wrists. Tilt clears the overhanging lid."""
        mo = self.motion
        goal = np.r_[point, width]
        tilt = R.from_euler("y", 0.28)

        def way(t):
            a = self.last + t * (goal - self.last)
            return [(p, r * tilt) for p, r in mo.pair(a[:3], a[3], self.yaw)]

        mo.line(n, way, mo.q if first else None)
        self.last = goal

    def acquire(self, p, width=0.210):
        self.grip("both", 0.70)
        self.motion = Motion(self)
        self.last = np.r_[p + 0.17 * Z, 0.25]
        self.segment(300, p, 0.25, True)
        self.segment(240, p, width)
        self.check_walls()
        self.segment(280, p + LIFT * Z, width)
        self.check_walls()

    def check_walls(self):
        if min(self.force(a, BIN) for a in self.arms) < 1:
            raise Stage2Failure("Both grippers must contact the bin itself")

    def target(self):
        point = ru.get_site_pos(self.model, self.data, "zone_shipping").copy()
        point[2] += HEIGHT
        return point

    def localized(self):
        handle = self.observe([LID], in_bin=True)[LID]["pos"]
        if abs(handle[2] - ru.TABLE_Z - 0.155) > 0.025:
            raise Stage2Failure("Lid is off the bin")
        p = handle.copy()
        p[2] = ru.TABLE_Z + HEIGHT
        p[1] += 0.003
        return p

    def release(self, p):
        self.segment(155, p, 0.255)
        self.segment(260, p + 0.17 * Z, 0.255)
        self.home()

    def ship(self):
        self.step_name = "Step 7: Dual-arm shipping"
        cfg = self.config
        detector = Detector(
            cfg.get("use_ml_slip", True), cfg.get("slip_weights", WEIGHTS)
        )
        goal = self.target()
        self.metrics.update(alarm=False, regrasp=False)
        for attempt in range(2):
            source = self.localized()
            if not attempt and np.linalg.norm(source[:2] - self.center[:2]) > 0.025:
                raise Stage2Failure("Lid and rim centers disagree")
            self.step_name = "Step 7: Regrasp" if attempt else "Step 7: Grip"
            width = 0.209 if attempt else 0.210
            self.acquire(source, width)
            if attempt:
                self.metrics["regrasp"] = True
            self.step_name = "Step 7: Dual carry"
            duration = max(
                700, int(np.sqrt(np.linalg.norm(goal - source) / 0.7) * 1400)
            )
            critical = not attempt and cfg.get("enable_drop", True)
            onset = (
                int(np.random.default_rng(cfg.get("seed")).uniform(0.2, 0.8) * duration)
                if critical
                else None
            )
            watch = Watch(self, detector, onset)
            # The classifier was fitted on first carries. A single recovery is
            # allowed. During a shorter, tighter regrasp, monitor wall contact.
            watch.active = not attempt
            watch.transport = True
            parent = self.logger
            self.logger = watch
            try:
                try:
                    self.segment(duration, goal + Z * LIFT, width)
                except LostLoad:
                    self.step_name = "Step 7: Contact lost"
                    self.hold(260)
                    raise Stage2Failure("Lost wall contact during transport")
                except Alarm:
                    watch.transport = False
                    # The logger supplies the current commanded midpoint. Stop
                    # horizontal travel and lower before opening the two hands.
                    self.step_name = "Step 7: Safe lowering"
                    self.last = np.r_[watch.point, 0.210]
                    t = watch.k / (duration - 1)
                    velocity = (goal - source) * (
                        6 * t * (1 - t) / (duration * self.model.opt.timestep)
                    )
                    land = watch.point + velocity * 0.045
                    land[2] = source[2]
                    self.segment(46, land + 0.036 * Z, 0.209)
                    self.segment(125, land, 0.209)
                    self.release(land)
                    continue
                watch.active = False
                watch.transport = False
                self.check_walls()
                self.segment(260, goal, width)
                self.release(goal)
                if np.linalg.norm(self.localized()[:2] - goal[:2]) > 0.03:
                    raise Stage2Failure("Final visual check failed")
                return
            finally:
                watch.drop.close()
                self.logger = parent
        raise Stage2Failure("Repeated slip")


HEIGHT = 0.078
LIFT = 0.055


class LostLoad(Exception):
    pass


class Alarm(Exception):
    pass


class Watch:
    """Monitor through the per-step hook including when no external logger is attached."""

    def __init__(self, c, detector, onset):
        self.c = c
        self.parent = c.logger
        self.detector = detector
        self.sensor = Sensors(c.model, c.arms)
        self.drop = FrictionDrop(c.model, c.pad_ids)
        self.onset = onset
        self.k = 0
        self.active = True
        self.hits = 0
        self.misses = 0

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        self.drop.tick(data.time)
        if self.active:
            self.k += 1
            if self.k == self.onset:
                self.drop.start(data.time)
                self.c.metrics["disturbance_s"] = data.time
        ru._call_logger(
            self.parent,
            data,
            step_name,
            target_pos,
            "SLIP_DISTURBANCE" if self.drop.until is not None else uncertainty,
        )
        if step_name == "Step 7: Dual carry" and getattr(self, "transport", False):
            self.misses = (
                0
                if all(self.c.force(a, BIN) > 0 for a in self.c.arms)
                else self.misses + 1
            )
            if self.misses >= 20:
                self.transport = False
                self.active = False
                raise LostLoad
        if not self.active or self.k % STRIDE:
            return
        x = self.sensor.sample(data)
        if x is not None and self.k > 36:
            self.hits = self.hits + 1 if self.detector.predict(x) else 0
            if self.hits >= 2:
                self.active = False
                self.c.metrics["alarm"] = True
                self.c.metrics.setdefault("alarm_s", data.time)
                if self.c.config.get("enable_recovery", True):
                    self.point = np.array(target_pos)
                    raise Alarm


def run_stage3(
    model, data, logger=None, config=None, perceive_fn=None
) -> tuple[bool, str]:
    """Run on the live Stage 2 state. No reset and no object pose writes."""
    c = Pack(
        model, data, logger, dict(config or {}), perceive_fn or ru.fallback_perceive
    )
    try:
        c.align()
        c.seal()
        c.ship()
        return True, "SUCCESS: sealed bin delivered"
    except (Stage2Failure, ValueError, OSError) as exc:
        return False, f"{c.step_name}: {exc}"
    finally:
        c.renderer.close()
        c.homing = True
        c.home()
