"""Generate independent randomized transport segments after a common physical pickup per scene."""

import copy
import json
import pickle
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from slip_detector import FEATURES, STRIDE, WEIGHTS, FrictionDrop, Sensors, threshold
from stage2_flip import Motion, load_checkpoint
from stage3_pack import BIN, LIFT, Pack, Z


class Complete(Exception):
    pass


class Trial:
    def __init__(self, c, step, disturbed, lag):
        self.step = step
        self.end = step + lag
        self.disturbed = disturbed
        self.sensor = Sensors(c.model, c.arms)
        self.drop = FrictionDrop(c.model, c.pad_ids)
        self.k = 0
        self.sites = self.sensor.sites

    def log(self, data, **kw):
        self.k += 1
        if self.k == self.step:
            if self.disturbed:
                self.drop.start(data.time)
            self.ref = self.relative(data)
        if self.k >= self.end - 5 * STRIDE and (self.end - self.k) % STRIDE == 0:
            self.x = self.sensor.sample(data)
        if self.k == self.end:
            self.slip = self.ref - self.relative(data)
            raise Complete

    def relative(self, data):
        # Evaluation only: measure actual vertical sliding for labels, never used by control.
        return float(data.body(BIN).xpos[2] - data.site_xpos[self.sites, 2].mean())


def collect(seed, trials=30):
    m, d = ru.load_scene()
    rng = np.random.default_rng(seed + 16000)
    if seed == 0:
        load_checkpoint(m, d, "s2_end.npy")
    else:
        ru.reset_for_stage(m, d, 3, seed)
    c = Pack(m, d, None, {"enable_noise": False}, ru.fallback_perceive)
    try:
        c.align()
        c.seal()
        p = c.localized()
        c.acquire(p)
        initial = copy.copy(d)
        reference = c.last.copy()
        q = c.motion.q.copy()
        rows = []
        for i in range(trials):
            c.data = copy.copy(initial)
            c.motion = Motion(c)
            c.motion.q = q.copy()
            c.last = reference.copy()
            n = int(rng.integers(1100, 1501))
            event = int(n * rng.uniform(0.2, 0.8))
            trial = Trial(c, event, i % 2 == 1, int(rng.integers(10, 24)))
            c.logger = trial
            try:
                c.segment(n, c.target() + LIFT * Z, 0.210)
            except Complete:
                pass
            finally:
                trial.drop.close()
            rows.append(
                dict(
                    scene=seed,
                    trial=i,
                    duration_steps=n,
                    onset_step=event,
                    lag_steps=trial.end - event,
                    disturbed=trial.disturbed,
                    relative_drop_m=trial.slip,
                    label=int(trial.slip > 0.00015),
                    **dict(zip(FEATURES, trial.x)),
                )
            )
        return rows
    finally:
        c.renderer.close()


def train(rows):
    import csv

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix

    out = Path("outputs/stage3")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "training.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    x = np.array([[row[k] for k in FEATURES] for row in rows])
    y = np.array([row["label"] for row in rows])
    test = np.array([row["scene"] == rows[-1]["scene"] for row in rows])
    model = RandomForestClassifier(
        n_estimators=32, max_depth=5, min_samples_leaf=2, random_state=17
    )
    model.fit(x[~test], y[~test])
    result = {
        "total": len(rows),
        "train": int(sum(~test)),
        "test": int(sum(test)),
        "held_out_scene": rows[-1]["scene"],
        "positives": int(y.sum()),
        "label_order": ["normal", "slip"],
    }
    for k, pred in [
        ("ml", model.predict(x[test])),
        ("threshold", [threshold(t) for t in x[test]]),
    ]:
        result[k] = confusion_matrix(y[test], pred, labels=[0, 1]).tolist()
    WEIGHTS.parent.mkdir(exist_ok=True)
    with WEIGHTS.open("wb") as f:
        pickle.dump({"model": model, "features": FEATURES}, f)
    print(result)
    (out / "training.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        train(
            [
                r
                for group in pool.map(collect, [0, 101, 202, 404, 505, 42])
                for r in group
            ]
        )
