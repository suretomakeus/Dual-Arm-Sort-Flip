"""Run Stage 3 and independently score the simulated payload. Ground truth is evaluation-only."""

import argparse
import gc
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: E402,F401  (adds member folders to sys.path)
import robot_utils as ru
from stage2_flip import load_checkpoint
from stage3_pack import BIN, CYL, LID, run_stage3

SEEDS = [101, 202, 303, 404, 505]
MODES = ("full", "no_recovery", "threshold", "clean")


def relative(data, name):
    b = data.body(BIN)
    return b.xmat.reshape(3, 3).T @ (data.body(name).xpos - b.xpos)


class Audit(ru.CSVStepLogger):
    def __init__(self, model, data):
        super().__init__(model, log_every=10)
        self.both = 0
        self.high = 0
        self.low_after_alarm = False
        self.initial = relative(data, CYL)
        self.bar_start = relative(data, "obj_bar")
        self.bar_end = None
        self.aligned = None
        self.pads = {
            model.body(f"{arm}_g_{side}_pad").id: arm
            for arm in ("left", "right")
            for side in ("left", "right")
        }
        self.bid = model.body(BIN).id
        self.spread = []
        self.friction_ticks = 0
        self.sealed = False

    def log(self, data, step_name, target_pos, uncertainty="NONE"):
        super().log(data, step_name, target_pos, uncertainty)
        if uncertainty == "SLIP_DISTURBANCE":
            self.friction_ticks += 1
        if step_name.startswith("Step 6") and self.aligned is None:
            self.aligned = relative(data, CYL)
            self.bar_end = relative(data, "obj_bar")
        if step_name == "Step 7: Grip":
            self.sealed = lid_ok(data)
        if (
            step_name == "Step 7: Safe lowering"
            and data.body(BIN).xpos[2] < ru.TABLE_Z + 0.065
        ):
            self.low_after_alarm = True
        if step_name == "Step 7: Dual carry":
            z = data.body(BIN).xpos[2] - ru.TABLE_Z - 0.06
            self.high = max(self.high, z)
            if z > 0.025:
                self.spread.append(
                    float(
                        np.linalg.norm(
                            data.site_xpos[self.left_sid]
                            - data.site_xpos[self.right_sid]
                        )
                    )
                )
                arms = set()
                for contact in data.contact:
                    a, b = self.model.geom_bodyid[contact.geom]
                    if a == self.bid and b in self.pads:
                        arms.add(self.pads[b])
                    if b == self.bid and a in self.pads:
                        arms.add(self.pads[a])
                    if len(arms) == 2:
                        self.both += 1
                        break


def lid_ok(data):
    xy = relative(data, LID)
    rot = data.body(BIN).xmat.reshape(3, 3).T @ data.body(LID).xmat.reshape(3, 3)
    return bool(
        np.linalg.norm(xy[:2]) < 0.015
        and abs(xy[2] - 0.0675) < 0.004
        and rot[2, 2] > 0.995
        and abs(rot[0, 0]) > 0.995
    )


def cargo_ok(data):
    b = data.body(BIN)
    for name, size in [
        (CYL, None),
        ("obj_bar", [0.08, 0.02, 0.02]),
        ("obj_bigbox", [0.12, 0.08, 0.04]),
    ]:
        r = b.xmat.reshape(3, 3).T @ data.body(name).xmat.reshape(3, 3)
        if r[2, 2] < 0.96:
            return False
        h = np.array([0.03, 0.03, 0.04]) if size is None else abs(r) @ size
        local = relative(data, name)
        if (
            (abs(local[:2]) + h[:2] > [0.189, 0.139]).any()
            or local[2] - h[2] < -0.05
            or local[2] + h[2] > 0.061
        ):
            return False
    return True


def trial(job):
    # Release cyclic references from previous trials before allocating a new renderer.
    gc.collect()
    mode, source, seed, noise, out = job
    model, data = ru.load_scene()
    if source == "reset":
        ru.reset_for_stage(model, data, 3, seed=seed)
    else:
        load_checkpoint(model, data, "s2_end.npy")
    log = Audit(model, data)
    metrics = {}
    config = {
        "seed": seed,
        "enable_noise": noise,
        "enable_filter": True,
        "enable_drop": mode != "clean",
        "enable_recovery": mode != "no_recovery",
        "use_ml_slip": mode != "threshold",
        "stage3_metrics": metrics,
    }
    before = model.geom_friction.copy()
    ok, msg = run_stage3(model, data, log, config, ru.fallback_perceive)
    dest = ru.get_site_pos(model, data, "zone_shipping")
    bin_pos = data.body(BIN).xpos
    err = float(np.linalg.norm(bin_pos[:2] - dest[:2]))
    home = max(
        np.max(abs(data.qpos[ru._arm_ids(model, arm)["qpos_adrs"]] - q))
        for arm, q in [("left", ru.HOME_QPOS_LEFT), ("right", ru.HOME_QPOS_RIGHT)]
    )
    tests = {
        "controller": ok,
        "pushed": metrics.get("push_n", 0) > 0,
        "braced": metrics.get("brace_n", 0) > 0,
        "closed_before_lift": log.sealed,
        "both_arms": log.both * model.opt.timestep > 0.1,
        "shipped": err < 0.025
        and abs(bin_pos[2] - 0.81) < 0.005
        and data.body(BIN).xmat[8] > 0.995,
        "lid": lid_ok(data),
        "cargo": cargo_ok(data),
        "home": home < 0.02,
        "friction_restored": np.array_equal(before, model.geom_friction),
    }
    if metrics.get("push_target") == "obj_bar":
        tests["bar_aligned"] = (
            log.bar_end is not None and 0.040 <= abs(log.bar_end[1]) <= 0.059
        )
    if mode != "clean":
        tests["disturbed"] = abs(log.friction_ticks * model.opt.timestep - 0.5) < 0.003
        if mode != "no_recovery":
            tests["closed_loop"] = (
                log.low_after_alarm
                and metrics.get("regrasp", False)
                and metrics.get("alarm_s", -1) >= metrics.get("disturbance_s", np.inf)
            )
    else:
        tests["no_false_alarm"] = not metrics.get("alarm")
    row = {
        "mode": mode,
        "source": source,
        "seed": seed,
        "noise": noise,
        "passed": all(tests.values()),
        "checks": tests,
        "message": msg,
        "metrics": metrics,
        "bin_xyz": bin_pos.tolist(),
        "lid_xyz": data.body(LID).xpos.tolist(),
        "bar_before": log.bar_start.tolist(),
        "bar_after": None if log.bar_end is None else log.bar_end.tolist(),
        "cylinder_before": log.initial.tolist(),
        "cylinder_after": None if log.aligned is None else log.aligned.tolist(),
        "max_lift_m": log.high,
        "dual_contact_s": log.both * model.opt.timestep,
        "ee_spacing_range_m": [min(log.spread), max(log.spread)]
        if log.spread
        else None,
        "xy_error_m": err,
        "sim_s": data.time,
        "disturbance_s": log.friction_ticks * model.opt.timestep,
    }
    target = out / source / mode
    target.mkdir(parents=True, exist_ok=True)
    log.save_csv(target / f"{seed}.csv")
    (target / f"{seed}.json").write_text(
        json.dumps(row, default=lambda x: x.item(), indent=2)
    )
    print(
        source,
        mode,
        seed,
        row["passed"],
        msg,
        [k for k, v in tests.items() if not v],
        flush=True,
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["reset", "seam"], default="seam")
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["full"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage3"))
    args = parser.parse_args()
    jobs = [
        (mode, args.source, seed, not args.no_noise, args.out)
        for mode in args.modes
        for seed in args.seeds
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(trial, jobs))
    for mode in args.modes:
        group = [r for r in results if r["mode"] == mode]
        print(mode, sum(r["passed"] for r in group), "/", len(group))
    raise SystemExit(
        int(any(not r["passed"] and r["mode"] in ["full", "clean"] for r in results))
    )
