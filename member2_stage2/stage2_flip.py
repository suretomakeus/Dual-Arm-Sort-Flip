"""Member 2, Steps 2–4. Object targets come exclusively from RGB-D perception.

Run ``python stage2_flip.py --checkpoint s1_end.npy`` for the Stage 1 seam,
or ``python stage2_flip.py --seed 42`` for the independent Stage 2 reset.
"""

from __future__ import annotations

import argparse
import cv2
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline

# Allow direct execution (``python member2_stage2/stage2_flip.py ...``) by
# adding the repository root and every member folder to sys.path.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import project_paths  # noqa: E402

import robot_utils as ru  # noqa: E402
from stage1_sort import VisualDisturbance1  # noqa: E402


class Stage2Failure(RuntimeError):
    """An observable grasp, perception, or motion condition failed."""


def solve(model, work, ids, q, p, rot):
    idx = ids["qpos_adrs"]
    sid = ids["site_id"]
    jac = np.empty((6, model.nv))
    for _ in range(80):
        work.qpos[idx] = q
        mujoco.mj_fwdPosition(model, work)
        err = np.r_[
            p - work.site_xpos[sid],
            R.from_matrix(rot @ work.site_xmat[sid].reshape(3, 3).T).as_rotvec(),
        ]
        if np.linalg.norm(err) < 1e-6:
            return q
        mujoco.mj_jacSite(model, work, jac[:3], jac[3:], sid)
        J = jac[:, ids["dof_adrs"]]
        dq = J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 0.0001, err)
        q = q + dq / max(1, np.max(abs(dq)) / 0.28)
    raise Stage2Failure(f"IK did not converge at {p}, residual {err}")


class Motion:
    """Plan in a scratch state. Only actuator commands are sent to the live robot."""

    def __init__(self, c):
        self.c = c
        self.d = d = c.data
        self.m = m = c.model
        self.w = mujoco.MjData(m)
        self.ids = list(c.arms.values())
        self.q = np.array([d.qpos[i["qpos_adrs"]] for i in self.ids])

    def line(self, n, fn, seed=None, settle=35):
        q = self.q.copy() if seed is None else np.array(seed, dtype=float)
        path = []
        references = []
        for t in np.linspace(0, 1, max(3, n // 16 + 1)):
            goals = fn(t)
            goals = goals if isinstance(goals, dict) else dict(enumerate(goals))
            # The shared CSV has one target column. Use the commanded arm,
            # or the planned midpoint when both arms move.
            references.append(np.mean([g[0] for g in goals.values()], axis=0))
            for j, (p, rot) in goals.items():
                q[j] = solve(self.m, self.w, self.ids[j], q[j], p, rot.as_matrix())
            path.append(q.copy())
        if seed is not None:
            self.run(750, [self.q, path[0]], 80)
        self.run(n, path, settle, references)

    def run(self, n, path, settle, references=None):
        m, d = self.m, self.d
        # Smooth time scaling and velocity feedforward (actuator damping / kp = 0.2 s).
        traj = CubicSpline(np.linspace(0, 1, len(path)), path)
        t = np.linspace(0, 1, n)
        a = t * t * (3 - 2 * t)
        if references is not None:
            references = CubicSpline(np.linspace(0, 1, len(path)), references)(a)
        pos = traj(a)
        vel = traj(a, 1) * (6 * t * (1 - t) / (n * m.opt.timestep))[:, None, None]

        # Motion-control safety layer:
        # (1) preflight the planned joint trajectory in a scratch MjData and
        #     reject any path that would bring left/right arms into contact,
        # (2) monitor the live physics state at every step and abort on any
        #     unexpected arm-arm contact (tracking error or disturbance).
        # Homing/retraction and already-contacting states are exempt so the
        # controller can always recover to the safe home configuration.
        homing = bool(getattr(self.c, "homing", False))
        started_in_contact = bool(ru.arm_arm_contacts(m, d))
        guard_active = not homing and not started_in_contact
        if guard_active:
            checker = getattr(self, "_collision_check", None)
            if checker is None:
                checker = mujoco.MjData(m)
                self._collision_check = checker
            sample_indices = np.unique(
                np.linspace(0, len(pos) - 1, min(len(pos), 64)).astype(int)
            )
            for idx in sample_indices:
                checker.qpos[:] = d.qpos[:]
                for j, i in enumerate(self.ids):
                    checker.qpos[i["qpos_adrs"]] = pos[idx, j]
                mujoco.mj_forward(m, checker)
                hits = ru.arm_arm_contacts(m, checker)
                if hits:
                    raise Stage2Failure(
                        "Collision guard blocked planned arm-arm contact during "
                        f"{self.c.step_name}: {ru.format_arm_arm_contacts(hits)}"
                    )

        for k in range(n + settle):
            h = min(k, n - 1)
            for j, i in enumerate(self.ids):
                delta = pos[h, j] - d.qpos[i["qpos_adrs"]]
                ctrl = (
                    pos[h, j]
                    + 0.2 * vel[h, j]
                    + 3 * delta
                    + d.qfrc_bias[i["dof_adrs"]] / i["kp"]
                )
                d.ctrl[i["act_ids"]] = ctrl
            mujoco.mj_step(m, d)
            if guard_active:
                hits = ru.arm_arm_contacts(m, d)
                if hits:
                    raise Stage2Failure(
                        f"Collision guard stopped {self.c.step_name}: "
                        f"{ru.format_arm_arm_contacts(hits)}"
                    )
            if self.c.monitor_grip:
                self.c.bilateral()
            if self.c.logger is not None:
                ru._call_logger(
                    self.c.logger,
                    d,
                    self.c.step_name,
                    (
                        references[h]
                        if references is not None
                        else np.mean(
                            d.site_xpos[[i["site_id"] for i in self.ids]], axis=0
                        )
                    ),
                    "NONE",
                )
        self.q = pos[-1].copy()

    def pair(self, center, width, yaw=0, roll=None):
        rz = R.from_euler("z", yaw)
        for side in [-1, 1]:
            if roll is None:
                rot = R.from_euler("x", np.pi) * R.from_euler(
                    "z", 0 if side < 0 else np.pi
                )
            else:
                rot = (
                    R.from_euler("x", roll)
                    * R.from_euler("y", -side * np.pi / 2)
                    * R.from_euler("z", 0 if side < 0 else np.pi)
                )
            yield center + rz.apply([side * width, 0, 0]), rz * rot


class _Stage2:
    def __init__(self, model, data, logger, config, perceive_fn):
        self.model = model
        self.data = data
        self.logger = logger
        self.config = config
        self.perceive_fn = perceive_fn
        self.renderer = mujoco.Renderer(model, height=480, width=640)
        self.disturbance = VisualDisturbance1(seed=config.get("seed"))
        self.step_name = "Stage 2: Perception"
        self.arms = {arm: ru._arm_ids(model, arm) for arm in ("left", "right")}
        self.parcel_id = model.body("obj_bigbox").id
        self.pad_arms = {
            model.body(f"{arm}_g_{side}_pad").id: arm
            for arm in self.arms
            for side in ("left", "right")
        }
        self.monitor_grip = False

    def hold(self, steps=25, uncertainty="NONE"):
        commands = {
            arm: self.data.qpos[ids["qpos_adrs"]].copy()
            for arm, ids in self.arms.items()
        }
        for _ in range(steps):
            for arm, ids in self.arms.items():
                ru._write_arm_ctrl_with_gravity_comp(self.data, ids, commands[arm])
            mujoco.mj_step(self.model, self.data)
            ru._call_logger(
                self.logger,
                self.data,
                self.step_name,
                ru.get_ee_pose(self.model, self.data, "right")[0],
                uncertainty,
            )

    def observe(self, names, in_bin=False):
        """Register the static tabletop edges before callback-based localization."""
        filtered = self.config.get("enable_filter", True)
        noisy = self.config.get("enable_noise", True)
        count = 6 if noisy and filtered else 1
        total = None
        valid = 0
        for _ in range(65):
            self.hold(30, "SENSOR_NOISE" if noisy else "NONE")
            rgb, depth, info = ru.capture_rgbd(
                self.model, self.data, renderer=self.renderer
            )
            rgb, depth, event = self.disturbance.apply(
                rgb, depth, self.data.time, enable_noise=noisy
            )
            if event == "CAMERA_DROPOUT":
                self.hold(100, event)
                continue
            if noisy and filtered:
                # Fixed overhead camera, 640 x 480. Use the workbench silhouette
                # as a registration reference independent of any movable objects.
                white = rgb.min(axis=2) > 245
                dx = int(np.median(white[390:430, :50].sum(axis=1))) - 26
                dy = 29 - int(np.median(white[420:, 90:180].sum(axis=0)))
                if abs(dx) > 16 or abs(dy) > 16:
                    continue
                rgb = np.roll(rgb, (-dy, -dx), axis=(0, 1))
                depth = np.roll(depth, (-dy, -dx), axis=(0, 1))
                reference = np.median(depth[380:430, 75:175])
                depth = depth + (info["cam_pos"][2] - ru.TABLE_Z - reference)
                total = depth if total is None else total + depth
                valid += 1
                if valid < count:
                    continue
                depth = cv2.medianBlur((total / valid).astype(np.float32), 5)
            if (
                filtered
                and "obj_bar" in names
                and self.perceive_fn is ru.fallback_perceive
            ):
                # Preserve green pixels in the shadow of the robot and parcel.
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                shadow = cv2.inRange(hsv, (48, 105, 32), (86, 255, 69)) > 0
                rgb = rgb.copy()
                rgb[shadow] = np.minimum(255, rgb[shadow].astype(int) * 3)
            if (
                filtered
                and "obj_bigbox" in names
                and self.perceive_fn is ru.fallback_perceive
            ):
                # Mask the shipping stripes at table height. Join the two
                # purple panels split by the tape on the underside.
                rgb = rgb.copy()
                rgb[depth > info["cam_pos"][2] - ru.TABLE_Z - 0.045] = 0
                hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                purple = cv2.inRange(hsv, (130, 65, 65), (166, 255, 255))
                filled = cv2.morphologyEx(
                    purple, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8)
                )
                tape = (filled > 0) & (hsv[:, :, 0] < 18)
                rgb[tape] = [190, 55, 220]
                if not in_bin:
                    expected_depth = info["cam_pos"][2] - ru.TABLE_Z - 0.08
                    flat = (filled > 0) & (np.abs(depth - expected_depth) < 0.023)
                    depth[flat] = expected_depth
            detections = self.perceive_fn(rgb, depth, info)
            if detections is None:
                continue
            found = {
                o["name"]: dict(o)
                for o in detections
                if isinstance(o, dict) and o.get("name") in names
            }
            if not all(n in found for n in names):
                continue
            for name in names:
                item = found[name]
                try:
                    pos = np.array(item.get("pos"), dtype=float)
                    yaw = float(
                        item.get(
                            "yaw",
                            np.pi / 2 if name in ("obj_bar", "obj_bigbox") else 0.0,
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise Stage2Failure(f"Invalid detection for {name}") from exc
                if not np.isfinite(yaw):
                    raise Stage2Failure(f"Invalid yaw for {name}")
                item["yaw"] = yaw
                if name == "obj_bigbox" and not isinstance(
                    item.get("is_flipped"), (bool, np.bool_)
                ):
                    raise Stage2Failure("Parcel detection missing boolean is_flipped")
                if pos.shape != (3,) or not np.isfinite(pos).all():
                    raise Stage2Failure("Invalid detection")
                measured_z = float(pos[2])
                if filtered and name in (
                    "obj_cylinder",
                    "obj_bar",
                    "obj_lid",
                    "bin_container",
                    "obj_bigbox",
                ):
                    height = {
                        "obj_cylinder": 0.04,
                        "obj_bar": 0.02,
                        "obj_lid": 0.035,
                        "bin_container": 0.06,
                        "obj_bigbox": 0.04,
                    }[name]
                    if name in ("obj_cylinder", "obj_bar", "obj_bigbox") and in_bin:
                        height += 0.015
                    if (
                        "pixel" in item
                        and name != "bin_container"
                        and abs(pos[2] - ru.TABLE_Z - height) < 0.04
                    ):
                        top = height + ru.OBJ_TOP_TO_CENTER_Z[name]
                        pos = ru.pixel_to_world(
                            *item["pixel"], info["cam_pos"][2] - ru.TABLE_Z - top, info
                        )
                    # Never project a failed placement onto the bin floor.
                    if not in_bin and abs(measured_z - ru.TABLE_Z - height) > 0.055:
                        raise Stage2Failure(
                            f"{name}: depth inconsistent with the support plane ({measured_z:.3f} m)"
                        )
                    pos[2] = measured_z if in_bin else ru.TABLE_Z + height
                item["pos"] = pos
                if name in ("obj_bar", "obj_bigbox"):
                    item["yaw"] = float(item.get("yaw", np.pi / 2) % np.pi)
            return found
        raise Stage2Failure(f"Missing detections: {names}")

    def home(self):
        previous_homing = getattr(self, "homing", False)
        self.homing = True
        try:
            ru.go_home(
                self.model,
                self.data,
                steps=420,
                logger=self.logger,
                step_name=self.step_name,
            )
            # Settle the last small joint errors after the shared home routine.
            mo = Motion(self)
            mo.run(130, [np.array([ru.HOME_QPOS_LEFT, ru.HOME_QPOS_RIGHT])] * 2, 40)
        finally:
            self.homing = previous_homing

    def move(self, arm, position, quat=None, steps=320):
        mo = Motion(self)
        j = int(arm == "right")
        p, q = ru.get_ee_pose(self.model, self.data, arm)
        old = R.from_quat(q[[1, 2, 3, 0]])
        rot = R.from_matrix(ru._quat_wxyz_to_mat(quat))
        delta = (rot * old.inv()).as_rotvec()

        def interpolate(t):
            return {j: (p + (position - p) * t, R.from_rotvec(delta * t) * old)}

        mo.line(steps, interpolate, settle=65)

    def grip(self, arm, opening):
        ru.set_gripper(
            self.model,
            self.data,
            arm,
            opening,
            steps=120,
            logger=self.logger,
            step_name=self.step_name,
        )

    def has_grasp(self, arm, object_name):
        """Require contact on both opposed fingertip pads of the commanded gripper."""
        object_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, object_name)
        contacted = set()
        for contact in self.data.contact:
            pair = (int(contact.geom1), int(contact.geom2))
            for pad, other in (pair, pair[::-1]):
                if self.model.geom_bodyid[other] != object_id:
                    continue
                name = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, pad) or ""
                )
                for finger in ("left", "right"):
                    if (
                        name.startswith(f"{arm}_g_{finger}_pad")
                        and contact.dist <= 0.001
                    ):
                        contacted.add(finger)
        return len(contacted) == 2

    def pick(self, arm, name, offset=0.0, initial=None):
        for attempt in range(2):
            detection = (
                initial
                if initial is not None and attempt == 0
                else self.observe([name])[name]
            )
            point = detection["pos"].copy()
            yaw = float(detection.get("yaw", 0.0))
            quat = ru.quat_from_z_down(0.0 if name == "obj_cylinder" else yaw)
            point[:2] += offset * np.array([np.cos(yaw), np.sin(yaw)])
            # Pinch slightly above center to keep the fingers clear of the tabletop.
            point[2] += 0.006
            hover = point + [0, 0, 0.20]
            self.grip(arm, 0.61 if name == "obj_bar" else 1.0)
            # Keep the wrist clear of the shoulder singularity when crossing
            # from the home side of the pedestal to a far-out cylinder.
            if name == "obj_cylinder" and point[0] > 0.35:
                self.move(arm, np.array([0.30, -0.04, hover[2]]), quat, steps=220)
            self.move(arm, hover, quat)
            self.move(arm, point, quat)
            self.grip(arm, 0.0)
            if self.has_grasp(arm, name):
                self.move(arm, hover, quat)
                if self.has_grasp(arm, name):
                    return point, quat, yaw
            self.grip(arm, 0.61 if name == "obj_bar" else 1.0)
            self.move(arm, hover, quat)
        raise Stage2Failure(f"{name}: {arm} failed to acquire a stable two-pad grasp")

    def bin_target(self, xy, half_height):
        detection = self.bin
        yaw = float(detection.get("yaw", 0.0))
        rotation = R.from_euler("z", yaw)
        target = detection["pos"] + rotation.apply([*xy, 0.0])
        # Interior floor is 4.5 cm below the bin body's center.
        target[2] = detection["pos"][2] - 0.045 + half_height + 0.008
        return target, yaw

    def place(self, arm, target, quat):
        hover = target + [0, 0, 0.24]
        self.move(arm, hover, quat)
        self.move(arm, target, quat, steps=420)
        self.grip(arm, 1.0)
        self.move(arm, hover, quat)

    def cylinder(self):
        self.step_name = "Step 2: Right-Arm Cylinder Into Left Slot"
        scene = self.observe(["bin_container", "obj_bar"])
        self.bin = scene["bin_container"]
        bar = scene["obj_bar"]
        if self.bin["pos"][0] - bar["pos"][0] < 0.283:
            # Slide the empty bin a little to give the donor gripper clearance.
            p = self.bin["pos"].copy()
            q = ru.quat_from_z_down()
            self.grip("right", 0)
            for offset in (
                [0.10, 0, 0.16],
                [0.10, 0, -0.024],
                [0.23, 0, -0.024],
                [0.10, 0, -0.024],
                [0.10, 0, 0.16],
            ):
                self.move("right", p + offset, q, steps=420)
            self.home()
            cleared = self.observe(["bin_container", "obj_bar"])
            self.bin = cleared["bin_container"]
            if self.bin["pos"][0] - cleared["obj_bar"]["pos"][0] < 0.245:
                raise Stage2Failure(
                    "Bar still trapped at the bin wall after clearance maneuver"
                )
        self.pick("right", "obj_cylinder")
        target, _ = self.bin_target([-0.135, -0.04], 0.04)
        self.place("right", target + [0, 0, 0.089], ru.quat_from_z_down())
        self.home()
        self.check_in_bin("obj_cylinder")

    def move_lid(self, target_xy):
        """Recenter the lid for the Stage 3 handover."""
        detection = self.observe(["obj_lid"])["obj_lid"]
        handle = detection["pos"].copy()
        yaw = float(detection.get("yaw", 0.0))
        quat = ru.quat_from_z_down(yaw + np.pi / 2)
        arm = "right"
        self.grip(arm, 1.0)
        self.move(arm, handle + [0, 0, 0.28], quat)
        self.move(arm, handle, quat)
        self.grip(arm, 0.0)
        if not self.has_grasp(arm, "obj_lid"):
            raise Stage2Failure("Lid alignment could not acquire the handle")
        self.move(arm, handle + [0, 0, 0.16], quat)
        high = np.array([target_xy[0], target_xy[1], 0.945])
        self.move(arm, high, quat, steps=420)
        place = np.array([target_xy[0], target_xy[1], ru.TABLE_Z + 0.041])
        self.move(arm, place, quat)
        self.grip(arm, 1.0)
        self.move(arm, high, quat)
        self.home()

    def bar(self):
        self.step_name = "Step 3: Left-to-Right Aerial Handover"
        # Pick the far end if the near end is very close to the parcel.
        bar = self.observe(["obj_bar"])["obj_bar"]
        direction = -1 if bar["pos"][1] < 0.25 else 1
        self.pick("left", "obj_bar", offset=-0.055 * direction, initial=bar)
        # Present the bar along world X, with the donor end on the left side
        # and the receiver end on the right side.  A Y-aligned presentation
        # (yaw = pi/2) placed both wrists in the same central corridor and the
        # right wrist links collided with the left gripper during transfer.
        yaw = 0.0 if direction > 0 else np.pi
        left_quat = ru.quat_from_z_down(yaw)
        center = ru.get_site_pos(self.model, self.data, "zone_handover") + [0, 0, 0.36]
        # With the yaw chosen above, direction * [cos(yaw), sin(yaw)] is +X:
        # the left arm always keeps the left end and the right arm the right end.
        axis = direction * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        left_point = center - 0.055 * axis + [0, 0, 0.006]
        right_point = center + 0.055 * axis + [0, 0, 0.004]
        self.move("left", left_point, left_quat, steps=440)
        self.grip("right", 1.0)
        self.move("right", right_point + [0, 0, 0.115], left_quat)
        self.move("right", right_point, left_quat)
        self.grip("right", 0.0)
        if not self.has_grasp("right", "obj_bar"):
            raise Stage2Failure("Handover receiver has no two-pad contact")
        self.grip("left", 1.0)
        self.move("left", left_point + [-0.07, 0, 0.135], left_quat)
        if not self.has_grasp("right", "obj_bar"):
            raise Stage2Failure("Bar slipped after donor release")
        target, bin_yaw = self.bin_target([0.138, 0.0], 0.02)
        place_yaw = bin_yaw + np.pi / 2
        place_axis = direction * np.array([np.cos(place_yaw), np.sin(place_yaw), 0.0])
        self.place(
            "right",
            target + 0.055 * place_axis + [0, 0, 0.110],
            ru.quat_from_z_down(place_yaw),
        )
        self.home()
        self.check_in_bin("obj_bar")

    def seat_parcel(self, rim, side):
        """Nudge a raised edge inward above the rim, then withdraw vertically."""
        self.step_name = "Step 4: Seat parcel"
        self.grip("right", 0)
        for distance, height in (
            (0.18, 0.23),
            (0.172, 0.085),
            (0.110, 0.085),
            (0.110, 0.18),
        ):
            self.move(
                "right",
                rim + [0, side * distance, height],
                ru.quat_from_z_down(),
                steps=200,
            )
        self.home()

    def check_in_bin(self, name, allow_reseat=False):
        self.step_name = "Check " + name
        detections = self.observe([name, "bin_container"], in_bin=True)
        item = detections[name]
        container = detections["bin_container"]
        relative = R.from_euler("z", -float(container.get("yaw", 0))).apply(
            item["pos"] - container["pos"]
        )
        # A tilted label shifts toward the elevated edge in the top-depth
        # measurement. Only attempt the correction inside the bin footprint.
        if (
            allow_reseat
            and name == "obj_bigbox"
            and not item["is_flipped"]
            and abs(relative[0]) < 0.045
            and 0.028 < abs(relative[1]) < 0.108
            and 0.014 < relative[2] < 0.095
        ):
            self.seat_parcel(container["pos"], np.sign(relative[1]))
            return self.check_in_bin(name)
        # The final measurement must agree with the expected floor height
        # and leave room for the object's footprint, not just its center.
        expected_z = -0.025 if name == "obj_bar" else -0.005
        limit = {
            "obj_bar": (0.171, 0.070),
            "obj_cylinder": (0.166, 0.116),
            "obj_bigbox": (0.114, 0.028),
        }[name]
        wrong_slot = (name == "obj_bar" and relative[0] <= 0) or (
            name == "obj_cylinder" and relative[0] >= 0
        )
        if (
            wrong_slot
            or np.any(np.abs(relative[:2]) > limit)
            or abs(relative[2] - expected_z) > 0.027
        ):
            raise Stage2Failure(f"{name} is outside bin interior: {relative.tolist()}")
        return item

    def parcel(self):
        return self.observe(["obj_bigbox"])["obj_bigbox"]

    def arrange(self):
        self.step_name = "Step 4: Align parcel"
        q = ru.quat_from_z_down(np.pi / 2)
        self.move("left", np.array([-0.34, 0.2, 1.0]), q)
        x, y, _ = self.parcel()["pos"]
        # Use two perpendicular sweeps to separate the parcel from the lid and square it.
        # A wide finger can catch the left bin wall during the first sweep.
        if y + 0.165 > self.bin["pos"][1] - 0.18:
            x = max(x - 0.04, min(x, self.bin["pos"][0] - 0.29))
        self.move("left", np.array([x, y + 0.165, 0.799]), q)
        self.move("left", np.array([x, -0.201, 0.799]), q, steps=540)
        self.move("left", np.array([x, -0.11, 0.93]), q)
        self.move("left", np.array([-0.34, 0.2, 1.0]), q)
        x, y, _ = self.parcel()["pos"]
        if y > -0.29:
            self.move("left", np.array([x, y + 0.158, 0.807]), q)
            self.move("left", np.array([x, -0.201, 0.807]), q, steps=480)
            self.move("left", np.array([x, -0.11, 0.93]), q)
            self.move("left", np.array([-0.34, 0.2, 1.0]), q)
            x, y, _ = self.parcel()["pos"]
        self.square_parcel(x, y)
        x, y, _ = self.parcel()["pos"]
        if x < -0.035 and y < -0.27:
            # A protruding lid corner can stop the first lateral sweep.
            # Clear it before trying again from the observed position.
            self.center_lid()
            self.step_name = "Step 4: Realign parcel"
            x, y, _ = self.parcel()["pos"]
            self.square_parcel(x, y)
            x, y, _ = self.parcel()["pos"]
        if abs(x) > 0.035 or y > -0.27:
            raise Stage2Failure("Parcel outside the shared grasp corridor")

    def square_parcel(self, x, y):
        q = ru.quat_from_z_down(0)
        # Route around the left pedestal instead of crossing its singularity.
        if x - 0.147 < -0.395:
            self.move("left", np.array([-0.30, -0.16, 1.0]), q)
        self.move("left", np.array([x - 0.147, y, 1.0]), q)
        self.move("left", np.array([x - 0.147, y, 0.795]), q)
        self.move("left", np.array([-0.091, y, 0.795]), q, steps=530)
        self.move("left", np.array([-0.16, y, 0.96]), q)
        self.home()

    def bilateral(self):
        """Check the two opposing grippers using actual pad contacts only."""
        arms = set()
        for contact in self.data.contact:
            a, b = self.model.geom_bodyid[contact.geom]
            if a == self.parcel_id:
                other = b
            elif b == self.parcel_id:
                other = a
            else:
                continue
            if other in self.pad_arms and contact.dist <= 0.001:
                arms.add(self.pad_arms[other])
                if len(arms) == 2:
                    return
        raise Stage2Failure(
            f"{self.step_name}: missing pad contact on {sorted(self.arms.keys()-arms)}"
        )

    def transport(self, o, flip):
        """Squeeze with opposing closed tips for roll, then regrasp vertically for transfer."""
        self.step_name = (
            "Step 4: Synchronous 180 degree flip" if flip else "Step 4: Dual carry"
        )
        # The back edge approaches the upper camera crop for distant bins.
        # Provide extra reach and a firmer squeeze to limit pitch at full extension.
        far_bin = not flip and self.bin["pos"][1] > 0.355
        self.grip("both", 0 if flip else (0.4 if far_bin else 0.5))
        mo = Motion(self)
        # Select the elbow-up IK branch so both wrists clear the bench.
        seed = (
            [[-1.41, -1.6, 2.4, -0.8, 0.16, 0], [0.63, -1.6, 2.4, -0.8, -4.08, 0]]
            if flip
            else mo.q
        )
        p = o["pos"].copy()
        # Keep the load on the fingertip pads, below the spring links.
        p[2] += 0.011 if flip else 0.022
        hover = p + [0, 0, 0.22]
        width = 0.091 if flip else (0.083 if far_bin else 0.084)
        last = np.r_[hover, 0.112, 0.0]

        def segment(n, center, gap, angle=0, initial=None, grasp=False):
            nonlocal last
            target = np.r_[center, gap, angle]

            def waypoint(t):
                a = last + t * (target - last)
                return mo.pair(a[:3], a[3], roll=a[4] if flip else None)

            self.monitor_grip = grasp and last[3] == width
            try:
                mo.line(n, waypoint, initial)
            finally:
                self.monitor_grip = False
            last = target
            if grasp:
                self.bilateral()

        segment(360, p, 0.112, initial=seed)
        segment(240, p, width, grasp=True)
        segment(450, hover, width, grasp=True)
        if flip:
            segment(700, hover, width, np.pi, grasp=True)
            segment(440, p, width, np.pi, grasp=True)
            segment(200, p, 0.112, np.pi)
            segment(380, hover, 0.112, np.pi)
        else:
            drop = self.bin["pos"] + np.array(
                [0.002, 0.014 if far_bin else 0.010, 0.081]
            )
            segment(870, drop + [0, 0, 0.095], width, grasp=True)
            segment(290, drop, width, grasp=True)
            segment(130, drop, 0.118)
            segment(300, drop + [0, 0, 0.12], 0.118)
        mo.run(750, [mo.q, np.array([ru.HOME_QPOS_LEFT, ru.HOME_QPOS_RIGHT])], 80)
        self.home()

    def finish(self):
        o = self.parcel()
        for _ in range(2):
            if not o["is_flipped"]:
                break
            self.transport(o, True)
            o = self.parcel()
        if o["is_flipped"]:
            raise Stage2Failure("Parcel still inverted after retry")
        self.bin = self.observe(["bin_container"])["bin_container"]
        self.transport(o, False)

    def bigbox(self):
        self.arrange()
        self.center_lid()
        self.finish()

    def center_lid(self):
        target = ru.get_site_pos(self.model, self.data, "zone_handover")[:2]
        if (
            np.linalg.norm(self.observe(["obj_lid"])["obj_lid"]["pos"][:2] - target)
            > 0.035
        ):
            self.step_name = "Step 4: Recenter lid"
            self.move_lid(target)


def run_stage2(
    model, data, logger=None, config=None, perceive_fn=None
) -> tuple[bool, str]:
    """Run Steps 2–4 on the current state, then return both arms home.

    Supports the shared enable_noise/enable_filter switches. Stage 3 disturbance
    switches are accepted in config for end-to-end caller compatibility.
    """
    controller = _Stage2(
        model, data, logger, dict(config or {}), perceive_fn or ru.fallback_perceive
    )
    try:
        controller.cylinder()
        controller.bar()
        controller.bigbox()
        result = controller.check_in_bin("obj_bigbox", allow_reseat=True)
        if result["is_flipped"]:
            raise Stage2Failure("Inverted parcel in bin")
        for name in ("obj_cylinder", "obj_bar"):
            controller.check_in_bin(name)

        return (
            True,
            "SUCCESS: cylinder, handed-over bar, and upright parcel are inside the bin",
        )
    except Stage2Failure as exc:
        return False, str(exc)
    finally:
        controller.renderer.close()
        controller.home()


def load_checkpoint(model, data, checkpoint):
    """Restore Member 1's qpos-only snapshot and initialize position controls."""
    qpos = np.load(checkpoint, allow_pickle=False)
    if qpos.shape != (model.nq,) or not np.all(np.isfinite(qpos)):
        raise ValueError(f"Expected finite qpos with shape {(model.nq,)}")
    mujoco.mj_resetData(model, data)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    for arm in ("left", "right"):
        ids = ru._arm_ids(model, arm)
        ru._write_arm_ctrl_with_gravity_comp(data, ids, data.qpos[ids["qpos_adrs"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--clean", action="store_true", help="Disable camera noise")
    args = parser.parse_args()
    model, data = ru.load_scene()
    if args.checkpoint:
        load_checkpoint(model, data, args.checkpoint)
    else:
        ru.reset_for_stage(model, data, 2, seed=args.seed)
    logger = ru.CSVStepLogger(model, log_every=10)
    ok, message = run_stage2(
        model,
        data,
        logger,
        {"enable_noise": not args.clean, "enable_filter": True, "seed": args.seed},
        ru.fallback_perceive,
    )
    print(message, flush=True)
    output_dir = Path("outputs/stage2")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.save_csv(output_dir / "stage2_log.csv")
    if ok:
        np.save(
            args.output
            or ("s2_end.npy" if args.checkpoint else output_dir / "reset_end.npy"),
            data.qpos,
        )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
