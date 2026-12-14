"""Fast negative controls for the Stage 2 evaluator. No controller motions here."""

import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from stage2_flip import Stage2Failure, _Stage2, load_checkpoint
from verify_member2 import AuditLogger, evaluate


class Member2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.d = ru.load_scene()

    def setUp(self):
        load_checkpoint(self.m, self.d, _bootstrap.ROOT / "s2_end.npy")

    def test_saved_seam_stays_seated(self):
        self.assertTrue(evaluate(self.m, self.d)[0])
        mujoco.mj_step(self.m, self.d, nstep=500)
        self.assertTrue(evaluate(self.m, self.d)[0])

    def test_reject_inversion_and_bad_placement(self):
        for name, offset, rotation in [
            ("obj_bigbox", 0, [0, 1, 0, 0]),
            ("obj_bigbox", 0.014, [1, 0, 0, 0]),
            ("obj_cylinder", 0, [np.sqrt(0.5), 0, np.sqrt(0.5), 0]),
            ("obj_lid", 0, [0, 1, 0, 0]),
        ]:
            with self.subTest(name=name, offset=offset):
                self.setUp()
                pos, q = ru.get_body_pose(self.m, self.d, name)
                ru.set_freejoint_pose(
                    self.m,
                    self.d,
                    name,
                    pos + [0, 0, offset],
                    ru.quat_mul(q, np.array(rotation)),
                )
                mujoco.mj_forward(self.m, self.d)
                self.assertFalse(evaluate(self.m, self.d)[0])

    def test_contact_gap_or_incomplete_roll_rejected(self):
        log = AuditLogger(self.m)
        log.stage = 3
        log.carry_frames = 100
        self.assertTrue(log.audit(False)[0])
        self.assertFalse(log.audit(True)[0])
        log.flip_frames = 100
        log.sideways = True
        log.rotation_degrees = 179
        self.assertTrue(log.audit(True)[0])
        log.flip_gaps = 1
        self.assertFalse(log.audit(True)[0])
        log.flip_gaps = 0
        log.carry_gaps = 1
        self.assertFalse(log.audit(True)[0])

    def test_no_single_frame_handover(self):
        log = AuditLogger(self.m)
        # Stand-in contact readings for this evaluator-only test.
        _, q = ru.get_body_pose(self.m, self.d, "obj_bar")
        target = ru.get_site_pos(self.m, self.d, "zone_handover") + [0, 0, 0.35]
        ru.set_freejoint_pose(self.m, self.d, "obj_bar", target, q)
        mujoco.mj_forward(self.m, self.d)
        with patch.object(log, "pad_mask", side_effect=[3, 15, 12]):
            for _ in range(3):
                log.log(self.d, "Step 3", target)
        log.carry_frames = 100
        self.assertFalse(log.audit(False)[0])

    def test_visual_check_rejects_raised_parcel(self):
        controller = _Stage2.__new__(_Stage2)
        controller.observe = lambda *a, **kw: {
            "bin_container": {"pos": np.array([0, 0.34, 0.81])},
            "obj_bigbox": {"pos": np.array([0, 0.34, 0.88]), "is_flipped": False},
        }
        with self.assertRaises(Stage2Failure):
            controller.check_in_bin("obj_bigbox")


if __name__ == "__main__":
    unittest.main()
