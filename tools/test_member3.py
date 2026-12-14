"""Fast regression checks, including negative cases that must fail safely."""

import csv
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from slip_detector import FEATURES, Detector, FrictionDrop, Sensors
from stage2_flip import Stage2Failure
from stage3_pack import Guard, Watch, run_stage3
from verify_member3 import cargo_ok, lid_ok


class DetectorTests(unittest.TestCase):
    def test_fixed_baseline_does_not_need_weights(self):
        detector = Detector(False, "absent.pkl")
        self.assertFalse(detector.predict(np.zeros(5)))
        self.assertTrue(detector.predict([0.00011, 0, 0, 0, 0]))

    def test_window_requires_six_samples(self):
        model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=0))
        sensors = Sensors(
            model,
            {
                arm: {"site_id": i, "act_ids": list(range(6))}
                for i, arm in enumerate(["left", "right"])
            },
        )
        for k in range(6):
            observation = SimpleNamespace(
                time=0.008 * k,
                actuator_force=np.zeros(6),
                geom_xpos=np.zeros((1, 3)),
                site_xpos=np.zeros((2, 3)),
            )
            x = sensors.sample(observation)
            if k < 5:
                self.assertIsNone(x)
        np.testing.assert_allclose(x, 0)

    def test_friction_scope_and_expiration(self):
        m = SimpleNamespace(geom_friction=np.ones((5, 3)))
        event = FrictionDrop(m, [1, 4])
        event.start(2.0)
        event.tick(2.499)
        np.testing.assert_allclose(m.geom_friction[:, 0], [1, 0.25, 1, 1, 0.25])
        np.testing.assert_allclose(m.geom_friction[:, 1:], 1.0)
        event.tick(2.5)
        np.testing.assert_allclose(m.geom_friction, 1.0)
        event.start(3.0)
        event.close()
        np.testing.assert_allclose(m.geom_friction, 1.0)

    def test_injection_does_not_set_alarm(self):
        model = SimpleNamespace(
            geom_friction=np.ones((3, 3)), geom=lambda name: SimpleNamespace(id=0)
        )
        arms = {
            arm: {"site_id": i, "act_ids": list(range(6))}
            for i, arm in enumerate(["left", "right"])
        }
        c = SimpleNamespace(
            model=model, arms=arms, pad_ids=[0], logger=None, metrics={}, config={}
        )
        watch = Watch(c, Detector(False), 12)
        for k in range(64):
            data = SimpleNamespace(
                time=0.002 * k,
                actuator_force=np.zeros(6),
                geom_xpos=np.zeros((1, 3)),
                site_xpos=np.zeros((2, 3)),
            )
            watch.log(data, "Step 7: Dual carry", np.zeros(3))
        self.assertIn("disturbance_s", c.metrics)
        self.assertNotIn("alarm_s", c.metrics)
        watch.drop.close()

    def test_weight_roundtrip_on_held_out_scene(self):
        with Path("outputs/stage3/training.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 180)
        model = Detector()
        test = [r for r in rows if r["scene"] == "42"]
        self.assertEqual(len(test), 30)
        y = [int(r["label"]) for r in test]
        pred = [model.predict([float(r[k]) for k in FEATURES]) for r in test]
        self.assertGreaterEqual(np.mean(np.equal(y, pred)), 0.9)

    def test_guard(self):
        guard = Guard(SimpleNamespace(sites=[0, 1]), None)
        with self.assertRaises(Stage2Failure):
            guard.log(SimpleNamespace(site_xpos=np.zeros((2, 3))), "test", [0] * 3)


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.d = ru.load_scene()

    def test_invalid_perception_does_not_use_ground_truth(self):
        ru.reset_for_stage(self.m, self.d, 3, seed=101)
        friction = self.m.geom_friction.copy()

        def broken(*args):
            return [
                {"name": n, "pos": [np.nan, 0, 0]}
                for n in ["bin_container", "obj_lid", "obj_cylinder"]
            ]

        ok, msg = run_stage3(self.m, self.d, None, {"enable_noise": False}, broken)
        self.assertFalse(ok)
        self.assertIn("Invalid bin estimate", msg)
        np.testing.assert_allclose(self.m.geom_friction, friction)
        for side, home in [("left", ru.HOME_QPOS_LEFT), ("right", ru.HOME_QPOS_RIGHT)]:
            ids = ru._arm_ids(self.m, side)
            np.testing.assert_allclose(self.d.qpos[ids["qpos_adrs"]], home, atol=0.02)

    def test_unsealed_and_empty_are_rejected(self):
        ru.reset_for_stage(self.m, self.d, 3, seed=101)
        self.assertFalse(lid_ok(self.d))
        ru.reset_for_stage(self.m, self.d, 2, seed=101)
        self.assertFalse(cargo_ok(self.d))


if __name__ == "__main__":
    unittest.main()
