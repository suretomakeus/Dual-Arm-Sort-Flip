"""Stage 3 tactile disturbance and causal sensor-window classifier."""

import pickle
from collections import deque
from pathlib import Path

import numpy as np

# Trained classifier lives in the repository-level frozen ``weights/`` folder.
WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "slip_clf.pkl"
FEATURES = (
    "width_range_m",
    "torque_range_Nm",
    "torque_diff_range_Nm",
    "velocity_diff_m_s",
    "vertical_speed_m_s",
)
STRIDE = 4


class FrictionDrop:
    """Pad geoms have higher contact priority than the walls in the supplied XML."""

    def __init__(self, model, pads):
        self.model = model
        self.pads = list(pads)
        self.normal = model.geom_friction[self.pads, 0].copy()
        self.until = None

    def start(self, time):
        self.model.geom_friction[self.pads, 0] = 0.25 * self.normal
        self.until = time + 0.5

    def tick(self, time):
        if self.until is not None and time >= self.until - 1e-9:
            self.close()

    def close(self):
        self.model.geom_friction[self.pads, 0] = self.normal
        self.until = None


class Sensors:
    def __init__(self, model, arms):
        self.sites = [a["site_id"] for a in arms.values()]
        self.joints = np.array([a["act_ids"] for a in arms.values()])
        self.pads = np.array(
            [
                [
                    model.geom(f"{arm}_g_{finger}_pad1").id
                    for finger in ("left", "right")
                ]
                for arm in arms
            ]
        )
        self.buf = deque(maxlen=6)

    def sample(self, data):
        # Only robot geometry and actuator channels, never object state.
        pads = data.geom_xpos[self.pads]
        widths = np.linalg.norm(pads[:, 0] - pads[:, 1], axis=1)
        self.buf.append(
            (
                data.time,
                widths,
                data.actuator_force[self.joints],
                data.site_xpos[self.sites],
            )
        )
        if len(self.buf) < self.buf.maxlen:
            return None
        time, width, tau, ee = map(np.array, zip(*self.buf))
        vel = np.diff(ee, axis=0) / np.diff(time)[:, None, None]
        return np.array(
            [
                np.ptp(width, axis=0).max(),
                np.ptp(tau, axis=0).max(),
                np.ptp(tau[:, 0] - tau[:, 1], axis=0).max(),
                np.linalg.norm(vel[:, 0] - vel[:, 1], axis=1).max(),
                abs(vel[:, :, 2]).max(),
            ]
        )


def threshold(x):
    return bool(x[0] > 0.00010)


class Detector:
    def __init__(self, use_ml=True, path=WEIGHTS):
        self.model = None
        if use_ml:
            with Path(path).open("rb") as f:
                bundle = pickle.load(f)
            if bundle["features"] != FEATURES:
                raise ValueError("Wrong slip feature schema")
            self.model = bundle["model"]

    def predict(self, x):
        if self.model is None:
            return threshold(x)
        return bool(self.model.predict([x])[0])
