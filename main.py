"""Member 4 integration: full pipeline, 10 trials, ablations and baseline comparison.

This is the one-command entry point for the AIR5058 Dual-Arm Sort & Flip final
assembly.  It chains the three independently developed stages on a single live
scene:

    reset_for_stage(1) -> stage1_sort.run_stage1 -> stage2_flip.run_stage2
                       -> stage3_pack.run_stage3 -> ground-truth evaluation

Every control-time target is produced by the trained lightweight CNN through
``vision_model.perceive_objects(rgb, depth, cam_info)``.  Simulator ground truth
is read only *after* a trial finishes, for evaluation and for the CSV metrics;
it is never passed to a controller.

Experiment groups (manual section 4, Member 4):

* ``full``                  - all five switches on, 10 seeds.
* ``ablation_a_filter``     - ``enable_filter=False`` (Kalman filter off).
* ``ablation_b_recovery``   - ``enable_recovery=False`` (slip recovery off).
* ``comparison_c_threshold``- ``use_ml_slip=False`` (fixed-threshold baseline).

Outputs (default ``outputs/experiments/``):

    <suite>/seed_<seed>/trajectory.csv   # exact 13-column manual schema
    <suite>/seed_<seed>/trial.json       # diagnostics, stage metrics, GT checks
    <suite>/trials.csv                   # one row per trial
    <suite>/summary.json
    videos/full_seed<seed>_end_to_end.mp4
    videos/failure_ablation_a_seed<seed>.mp4
    videos/failure_ablation_b_seed<seed>.mp4
    overall_summary.json
    overall_summary.md

Usage examples::

    python main.py                                  # full 4-suite run + videos
    python main.py --no-video                       # metrics only
    python main.py --suite full --trials 1          # quick smoke test
    python main.py --seeds 101 202 --fresh          # custom seeds, clean outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Member-folder layout: main.py stays at the repository root and adds every
# member folder to sys.path before importing the shared stage modules.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import project_paths  # noqa: E402  (adds member1..member5 folders)

import robot_utils as ru
import stage1_sort
import stage2_flip
import stage3_pack
import vision_model
from logger_hud import HUDLogger


DEFAULT_OUTPUT = ROOT / "outputs" / "experiments"

# The ten official seeds used for every group.  The first three are the seams
# already validated by Members 1-3; the remaining seven exercise new scenes.
SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

BASE_CONFIG: dict[str, Any] = {
    "enable_noise": True,     # Disturbance 1: 2-3 cm depth noise + 1.0-1.5 s blackout
    "enable_filter": True,    # Kalman filter + visual understanding
    "enable_drop": True,      # Disturbance 2: friction drop during shipping
    "enable_recovery": True,  # Learned slip alarm -> safe set-down -> regrasp
    "use_ml_slip": True,      # Random-forest detector (False = fixed threshold)
}

SUITE_ORDER = (
    "full",
    "ablation_a_filter",
    "ablation_b_recovery",
    "comparison_c_threshold",
)

SUITES: dict[str, dict[str, Any]] = {
    "full": {
        "short": "Full",
        "label": "Full system (CNN perception + Kalman filter + ML slip recovery)",
        "overrides": {},
        "record_video": True,
        "video_stem": "full_seed{seed}_end_to_end",
        "video_label": "Full system | unedited end-to-end run",
    },
    "ablation_a_filter": {
        "short": "Ablation A",
        "label": "Ablation A: no visual filter (enable_filter=False)",
        "overrides": {"enable_filter": False},
        "record_video": True,
        "video_stem": "failure_ablation_a_no_filter_seed{seed}",
        "video_label": "Ablation A | no Kalman filter | failure clip",
    },
    "ablation_b_recovery": {
        "short": "Ablation B",
        "label": "Ablation B: no slip recovery (enable_recovery=False)",
        "overrides": {"enable_recovery": False},
        "record_video": True,
        "video_stem": "failure_ablation_b_no_recovery_seed{seed}",
        "video_label": "Ablation B | no slip recovery | failure clip",
    },
    "comparison_c_threshold": {
        "short": "Comparison C",
        "label": "Comparison C: fixed-threshold slip detector (use_ml_slip=False)",
        "overrides": {"use_ml_slip": False},
        "record_video": False,
        "video_stem": "",
        "video_label": "",
    },
}

TRIAL_COLUMNS = [
    "suite",
    "trial",
    "seed",
    "stack_mode",
    "initial_flipped",
    "success",
    "pipeline_success",
    "gt_success",
    "stage_reached",
    "stage1_ok",
    "stage2_ok",
    "stage3_ok",
    "stage1_wall_s",
    "stage2_wall_s",
    "stage3_wall_s",
    "sim_time_s",
    "wall_time_s",
    "blackout_frames",
    "blackout_dur_s",
    "lid_place_err_mm",
    "bin_xy_err_mm",
    "lid_on_bin",
    "lid_xy_err_mm",
    "lid_z_rel_mm",
    "cargo_in_bin",
    "bigbox_upright",
    "alarm",
    "regrasp",
    "disturbance_s",
    "alarm_s",
    "alarm_delay_ms",
    "slip_detection",
    "recovery_success",
    "stage1_msg",
    "stage2_msg",
    "stage3_msg",
]


# ---------------------------------------------------------------------------
# Small JSON / statistics helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rel(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _as_float(value: Any, digits: int = 5) -> float | None:
    try:
        if value is None:
            return None
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _mm(value: Any) -> float | None:
    v = _as_float(value, 6)
    return None if v is None else round(v * 1000.0, 2)


def _mean(values: list[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return round(float(np.mean(vals)), 4)


def _pct(value: Any) -> str:
    v = _as_float(value, 4)
    return "n/a" if v is None else f"{100.0 * v:.1f}%"


def _rate(num: int, den: int) -> float | None:
    return None if den <= 0 else round(num / den, 4)


# ---------------------------------------------------------------------------
# Ground-truth final evaluation (evaluation only, never used for control)
# ---------------------------------------------------------------------------

CARGO_NAMES = ("obj_cylinder", "obj_bar", "obj_bigbox")
WORLD_Z = np.array([0.0, 0.0, 1.0], dtype=float)


def _body_pose(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> tuple[np.ndarray, np.ndarray]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"Body {name!r} not found")
    return data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3).copy()


def _body_upright(mat: np.ndarray) -> bool:
    return bool(float(mat[:, 2] @ WORLD_Z) > 0.94)


def evaluate_final_state(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    """Independent physical verification of the delivered scene.

    The controller never sees these numbers.  They are computed after the last
    stage has returned and are stored in the trial JSON / trials.csv.
    """
    mujoco.mj_forward(model, data)
    ship = ru.get_site_pos(model, data, "zone_shipping")

    bin_pos, bin_mat = _body_pose(model, data, "bin_container")
    lid_pos, lid_mat = _body_pose(model, data, "obj_lid")

    bin_xy_err = float(np.linalg.norm(bin_pos[:2] - ship[:2]))
    bin_on_table = bool(abs(float(bin_pos[2]) - (ru.TABLE_Z + 0.06)) < 0.03)
    bin_upright = _body_upright(bin_mat)
    bin_delivered = bool(bin_xy_err <= 0.03 and bin_on_table and bin_upright)

    lid_xy_err = float(np.linalg.norm(lid_pos[:2] - bin_pos[:2]))
    lid_z_rel = float(lid_pos[2] - bin_pos[2])
    lid_on_bin = bool(lid_xy_err <= 0.06 and abs(lid_z_rel - 0.0675) <= 0.03)
    lid_upright = _body_upright(lid_mat)

    cargo: dict[str, Any] = {}
    for name in CARGO_NAMES:
        pos, mat = _body_pose(model, data, name)
        local = bin_mat.T @ (pos - bin_pos)
        in_bin = bool(
            abs(float(local[0])) < 0.19
            and abs(float(local[1])) < 0.14
            and -0.05 <= float(local[2]) <= 0.06
        )
        cargo[name] = {
            "in_bin": in_bin,
            "upright": _body_upright(mat),
            "local_xyz": [round(float(v), 4) for v in local],
        }
    cargo_count = sum(1 for name in CARGO_NAMES if cargo[name]["in_bin"])

    gt_success = bool(
        bin_delivered
        and lid_on_bin
        and lid_upright
        and cargo_count == len(CARGO_NAMES)
        and cargo["obj_cylinder"]["upright"]
        and cargo["obj_bigbox"]["upright"]
    )

    return {
        "gt_success": gt_success,
        "bin_delivered": bin_delivered,
        "bin_xy_err_m": round(bin_xy_err, 5),
        "bin_on_table": bin_on_table,
        "bin_upright": bin_upright,
        "lid_on_bin": lid_on_bin,
        "lid_upright": lid_upright,
        "lid_xy_err_m": round(lid_xy_err, 5),
        "lid_z_rel_m": round(lid_z_rel, 5),
        "cargo": cargo,
        "cargo_in_bin_count": int(cargo_count),
    }


# ---------------------------------------------------------------------------
# Slip-detection metric derivation
# ---------------------------------------------------------------------------

def _slip_metrics(
    cfg: dict[str, Any], metrics: dict[str, Any], stage3_ok: bool, stage3_ran: bool
) -> dict[str, Any]:
    """Convert Stage-3 event timestamps into TP / FN / FP and recovery status.

    ``disturbance_s`` is the simulation time at which the 75% friction drop
    starts; ``alarm_s`` is written by the first positive detector window.  A
    true positive is an alarm at or after the physical disturbance, a false
    positive fires earlier, and a false negative never fires.  Trials that fail
    before Stage 3 never exercise the shipping detector and are marked N/A.
    """
    enabled = bool(cfg.get("enable_drop", True))
    alarm = bool(metrics.get("alarm", False))
    regrasp = bool(metrics.get("regrasp", False))
    disturbance_s = _as_float(metrics.get("disturbance_s"))
    alarm_s = _as_float(metrics.get("alarm_s"))

    if alarm_s is not None and disturbance_s is not None:
        delay_ms = round((alarm_s - disturbance_s) * 1000.0, 2)
    else:
        delay_ms = None

    if not enabled or not stage3_ran:
        detection = "N/A"
    elif alarm and disturbance_s is not None and alarm_s is not None and alarm_s + 1e-9 >= disturbance_s:
        detection = "TP"
    elif alarm:
        detection = "FP"
    else:
        detection = "FN"

    return {
        "enabled": enabled,
        "alarm": alarm,
        "regrasp": regrasp,
        "disturbance_s": disturbance_s,
        "alarm_s": alarm_s,
        "alarm_delay_ms": delay_ms,
        "detection": detection,
        "recovery_success": bool(regrasp and stage3_ok),
    }


# ---------------------------------------------------------------------------
# One trial: reset(1) -> Stage 1 -> Stage 2 -> Stage 3 -> evaluation
# ---------------------------------------------------------------------------

def _trial_config(suite_key: str, seed: int) -> dict[str, Any]:
    cfg = dict(BASE_CONFIG)
    cfg.update(SUITES[suite_key]["overrides"])
    cfg["seed"] = int(seed)
    cfg["stage3_metrics"] = {}
    return cfg


def run_trial(
    suite_key: str,
    seed: int,
    trial_no: int,
    total_trials: int,
    out_root: Path,
    video_path: Path | None = None,
    video_label: str = "",
) -> dict[str, Any]:
    suite = SUITES[suite_key]
    cfg = _trial_config(suite_key, seed)
    trial_dir = out_root / suite_key / f"seed_{seed}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    model, data = ru.load_scene()
    reset_info = ru.reset_for_stage(model, data, 1, seed=seed, return_info=True) or {}

    try:
        logger = HUDLogger(
            model,
            log_every=10,
            video_path=video_path,
            seed=seed,
            trial=trial_no,
            total_trials=total_trials,
            label=video_label,
        )
    except Exception as exc:  # video is optional; never let it kill a trial
        print(f"  [warn] video logger failed ({exc}); continuing without video")
        logger = HUDLogger(
            model,
            log_every=10,
            video_path=None,
            seed=seed,
            trial=trial_no,
            total_trials=total_trials,
            label=video_label,
        )

    ok1 = ok2 = ok3 = False
    msg1 = "not run"
    msg2 = "not run"
    msg3 = "not run"
    diag1: dict[str, Any] = {}
    stage_wall: dict[str, float | None] = {"stage1": None, "stage2": None, "stage3": None}
    stage_reached = 1
    pipeline_error: str | None = None

    logger.set_stage(1)
    logger.add_hold_frames(
        data,
        f"{suite['short']}: initial randomised scene",
        [0.0, 0.0, ru.TABLE_Z],
        n_frames=20,
        uncertainty="NONE",
    )

    perceive_fn = vision_model.perceive_objects

    try:
        t0 = time.perf_counter()
        ok1, msg1, diag1 = stage1_sort.run_stage1(
            model,
            data,
            logger=logger,
            config=cfg,
            perceive_fn=perceive_fn,
            seed=seed,
            return_diagnostics=True,
        )
        stage_wall["stage1"] = round(time.perf_counter() - t0, 3)

        if not ok1:
            msg2 = "skipped: Stage 1 failed"
            msg3 = "skipped: Stage 1 failed"
        else:
            stage_reached = 2
            logger.set_stage(2)
            t0 = time.perf_counter()
            ok2, msg2 = stage2_flip.run_stage2(
                model,
                data,
                logger=logger,
                config=cfg,
                perceive_fn=perceive_fn,
            )
            stage_wall["stage2"] = round(time.perf_counter() - t0, 3)
            if not ok2:
                msg3 = "skipped: Stage 2 failed"
            else:
                stage_reached = 3
                logger.set_stage(3)
                t0 = time.perf_counter()
                ok3, msg3 = stage3_pack.run_stage3(
                    model,
                    data,
                    logger=logger,
                    config=cfg,
                    perceive_fn=perceive_fn,
                )
                stage_wall["stage3"] = round(time.perf_counter() - t0, 3)
    except Exception as exc:  # keep the 40-trial batch alive on unexpected errors
        pipeline_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        stage3_metrics = dict(cfg.get("stage3_metrics") or {})
        try:
            gt = evaluate_final_state(model, data)
        except Exception as exc:
            gt = {"gt_success": False, "error": f"GT evaluation failed: {exc}"}

        pipeline_success = bool(ok1 and ok2 and ok3 and pipeline_error is None)
        success = bool(pipeline_success and gt.get("gt_success", False))

        # A title card / result card makes the raw clip self-explanatory.
        if logger.writer is not None:
            if success:
                outro = f"SUCCESS: {suite['short']} delivered the sealed bin"
                outro_unc = "SUCCESS"
            else:
                first_failure = pipeline_error or (
                    msg1 if not ok1 else msg2 if not ok2 else msg3 if not ok3 else "final state check failed"
                )
                outro = f"FAILED: {first_failure}"
                outro_unc = "FAILED"
            logger.add_hold_frames(
                data, outro, [0.0, 0.0, ru.TABLE_Z], n_frames=30, uncertainty=outro_unc
            )

        logger.close()
        try:
            csv_path = logger.save_csv(trial_dir / "trajectory.csv")
        except Exception as exc:
            csv_path = None
            pipeline_error = pipeline_error or f"CSV save failed: {exc}"
        video_meta = logger.video_metadata()
        if video_meta is not None:
            video_meta = dict(video_meta)
            video_meta["path"] = _rel(video_meta["path"])
            video_meta["label"] = video_label

        final = {
            "success": success,
            "pipeline_success": pipeline_success,
            "stage_reached": stage_reached,
            "sim_time_s": round(float(data.time), 4),
            "error": pipeline_error,
            **gt,
        }
        stage3_ran = bool(ok1 and ok2)
        slip = _slip_metrics(cfg, stage3_metrics, ok3, stage3_ran)

        record: dict[str, Any] = {
            "suite": suite_key,
            "suite_label": suite["label"],
            "trial": trial_no,
            "seed": int(seed),
            "config": {k: v for k, v in cfg.items() if k != "stage3_metrics"},
            "reset": reset_info,
            "stages": {
                "stage1": {"ok": bool(ok1), "message": msg1, "wall_s": stage_wall["stage1"], "diagnostics": diag1},
                "stage2": {"ok": bool(ok2), "message": msg2, "wall_s": stage_wall["stage2"]},
                "stage3": {"ok": bool(ok3), "message": msg3, "wall_s": stage_wall["stage3"]},
            },
            "stage3_metrics": stage3_metrics,
            "slip": slip,
            "final": final,
            "timing": {
                "wall_time_s": round(time.perf_counter() - t_start, 3),
                "sim_time_s": round(float(data.time), 4),
            },
            "artifacts": {
                "trajectory_csv": _rel(csv_path),
                "trial_json": _rel(trial_dir / "trial.json"),
                "video": video_meta,
            },
            "error": pipeline_error,
        }

        _write_json(trial_dir / "trial.json", record)
        return record


# ---------------------------------------------------------------------------
# CSV / summary writers
# ---------------------------------------------------------------------------

def _trial_row(rec: dict[str, Any]) -> dict[str, Any]:
    stages = rec["stages"]
    final = rec["final"]
    slip = rec["slip"]
    reset = rec.get("reset") or {}
    diag1 = stages["stage1"].get("diagnostics") or {}

    return {
        "suite": rec["suite"],
        "trial": rec["trial"],
        "seed": rec["seed"],
        "stack_mode": reset.get("stack_mode", ""),
        "initial_flipped": int(bool(reset.get("is_flipped", False))),
        "success": int(bool(final.get("success", False))),
        "pipeline_success": int(bool(final.get("pipeline_success", False))),
        "gt_success": int(bool(final.get("gt_success", False))),
        "stage_reached": final.get("stage_reached"),
        "stage1_ok": int(bool(stages["stage1"]["ok"])),
        "stage2_ok": int(bool(stages["stage2"]["ok"])),
        "stage3_ok": int(bool(stages["stage3"]["ok"])),
        "stage1_wall_s": stages["stage1"].get("wall_s"),
        "stage2_wall_s": stages["stage2"].get("wall_s"),
        "stage3_wall_s": stages["stage3"].get("wall_s"),
        "sim_time_s": final.get("sim_time_s"),
        "wall_time_s": rec.get("timing", {}).get("wall_time_s"),
        "blackout_frames": diag1.get("blackout_frames", 0),
        "blackout_dur_s": diag1.get("blackout_dur_s", 0.0),
        "lid_place_err_mm": _mm(diag1.get("handover_xy_err_m")),
        "bin_xy_err_mm": _mm(final.get("bin_xy_err_m")),
        "lid_on_bin": int(bool(final.get("lid_on_bin", False))),
        "lid_xy_err_mm": _mm(final.get("lid_xy_err_m")),
        "lid_z_rel_mm": _mm(final.get("lid_z_rel_m")),
        "cargo_in_bin": final.get("cargo_in_bin_count"),
        "bigbox_upright": int(bool((final.get("cargo") or {}).get("obj_bigbox", {}).get("upright", False))),
        "alarm": int(bool(slip.get("alarm", False))),
        "regrasp": int(bool(slip.get("regrasp", False))),
        "disturbance_s": slip.get("disturbance_s"),
        "alarm_s": slip.get("alarm_s"),
        "alarm_delay_ms": slip.get("alarm_delay_ms"),
        "slip_detection": slip.get("detection"),
        "recovery_success": int(bool(slip.get("recovery_success", False))),
        "stage1_msg": stages["stage1"]["message"],
        "stage2_msg": stages["stage2"]["message"],
        "stage3_msg": stages["stage3"]["message"],
    }


def write_trials_csv(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_trial_row(rec) for rec in records]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRIAL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def summarize_suite(suite_key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    successes = sum(1 for r in records if r["final"].get("success"))
    pipeline_ok = sum(1 for r in records if r["final"].get("pipeline_success"))
    gt_ok = sum(1 for r in records if r["final"].get("gt_success"))

    stage_ok = {
        name: sum(1 for r in records if r["stages"][name]["ok"]) for name in ("stage1", "stage2", "stage3")
    }

    failures: dict[str, int] = {}
    for r in records:
        if r["final"].get("success"):
            continue
        if not r["stages"]["stage1"]["ok"]:
            failures["stage1"] = failures.get("stage1", 0) + 1
        elif not r["stages"]["stage2"]["ok"]:
            failures["stage2"] = failures.get("stage2", 0) + 1
        elif not r["stages"]["stage3"]["ok"]:
            failures["stage3"] = failures.get("stage3", 0) + 1
        else:
            failures["final_state_check"] = failures.get("final_state_check", 0) + 1

    det = {"TP": 0, "FN": 0, "FP": 0, "N/A": 0}
    for r in records:
        label = r["slip"].get("detection", "N/A")
        det[label] = det.get(label, 0) + 1
    det_total = det["TP"] + det["FN"] + det["FP"]
    tp_records = [r for r in records if r["slip"].get("detection") == "TP"]
    recovery_successes = sum(1 for r in tp_records if r["slip"].get("recovery_success"))

    return {
        "suite": suite_key,
        "label": SUITES[suite_key]["label"],
        "config": {**BASE_CONFIG, **SUITES[suite_key]["overrides"]},
        "perception": "vision_model.perceive_objects",
        "trials": n,
        "successes": successes,
        "success_rate": _rate(successes, n),
        "pipeline_successes": pipeline_ok,
        "pipeline_success_rate": _rate(pipeline_ok, n),
        "gt_successes": gt_ok,
        "gt_success_rate": _rate(gt_ok, n),
        "stage_success": stage_ok,
        "failure_stage_counts": failures,
        "mean_wall_s": _mean([r.get("timing", {}).get("wall_time_s") for r in records]),
        "mean_sim_s": _mean([r.get("timing", {}).get("sim_time_s") for r in records]),
        "mean_stage_wall_s": {
            name: _mean([r["stages"][name].get("wall_s") for r in records]) for name in ("stage1", "stage2", "stage3")
        },
        "mean_lid_place_err_mm": _mean(
            [
                _mm((r["stages"]["stage1"].get("diagnostics") or {}).get("handover_xy_err_m"))
                for r in records
            ]
        ),
        "mean_bin_xy_err_mm": _mean([_mm(r["final"].get("bin_xy_err_m")) for r in records]),
        "slip": {
            "enabled_trials": n,
            "alarm_count": sum(1 for r in records if r["slip"].get("alarm")),
            "regrasp_count": sum(1 for r in records if r["slip"].get("regrasp")),
            "counts": det,
            "detection_accuracy": _rate(det["TP"], det_total),
            "mean_alarm_delay_ms": _mean([r["slip"].get("alarm_delay_ms") for r in tp_records]),
            "recovery_successes": recovery_successes,
            "recovery_success_rate": _rate(recovery_successes, len(tp_records)),
        },
    }


# ---------------------------------------------------------------------------
# Overall summary, comparison C and vision evidence
# ---------------------------------------------------------------------------

def _vision_evidence() -> dict[str, Any]:
    meta = _read_json(vision_model.VISION_META) or {}
    eval_json = _read_json(vision_model.EVAL_DIR / "vision_eval.json") or {}
    training = meta.get("metrics") or _read_json(ROOT / "outputs" / "vision" / "train_metrics.json") or {}
    evidence: dict[str, Any] = {
        "weights": _rel(vision_model.VISION_WEIGHTS),
        "architecture": "TinyProposalCNN (5-channel RGB + proposal mask + height, multi-task)",
        "training": {
            key: training.get(key)
            for key in ("n_train", "n_val", "epochs", "val_acc", "val_obj_acc", "val_flip_acc", "val_top_acc")
            if key in training
        },
        "params": training.get("params"),
        "weight_bytes": training.get("weight_bytes"),
    }
    if eval_json:
        evidence["runtime_eval"] = {
            key: eval_json.get(key)
            for key in (
                "n_scenes",
                "detection_rate",
                "pos_error_m",
                "flip_accuracy",
                "top_accuracy",
            )
            if key in eval_json
        }
    return evidence


def _slip_evidence() -> dict[str, Any]:
    candidates = [
        ROOT / "outputs" / "slip" / "training.json",
        ROOT / "outputs" / "stage3" / "training.json",
    ]
    for path in candidates:
        data = _read_json(path)
        if data is not None:
            return {"path": _rel(path), **data}
    return {"path": None, "note": "Run train_slip.py to regenerate the slip classifier metrics."}


def _comparison_c(records_by_suite: dict[str, list[dict[str, Any]]], summaries: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    if "full" not in summaries or "comparison_c_threshold" not in summaries:
        return None
    ml = summaries["full"]["slip"]
    base = summaries["comparison_c_threshold"]["slip"]

    ml_by_seed = {r["seed"]: r for r in records_by_suite.get("full", [])}
    base_by_seed = {r["seed"]: r for r in records_by_suite.get("comparison_c_threshold", [])}
    paired = []
    for seed in sorted(set(ml_by_seed) & set(base_by_seed)):
        row: dict[str, Any] = {"seed": seed}
        for tag, rec in (("ml", ml_by_seed[seed]), ("threshold", base_by_seed[seed])):
            row[tag] = {
                "detection": rec["slip"].get("detection"),
                "alarm_delay_ms": rec["slip"].get("alarm_delay_ms"),
                "recovery_success": rec["slip"].get("recovery_success"),
                "success": rec["final"].get("success"),
            }
        paired.append(row)

    def pack(s: dict[str, Any]) -> dict[str, Any]:
        return {
            "detection_accuracy": s.get("detection_accuracy"),
            "recovery_success_rate": s.get("recovery_success_rate"),
            "mean_alarm_delay_ms": s.get("mean_alarm_delay_ms"),
            "counts": s.get("counts"),
        }

    ml_pack = pack(ml)
    base_pack = pack(base)
    delta = {
        "detection_accuracy": (
            None
            if ml_pack["detection_accuracy"] is None or base_pack["detection_accuracy"] is None
            else round(base_pack["detection_accuracy"] - ml_pack["detection_accuracy"], 4)
        ),
        "recovery_success_rate": (
            None
            if ml_pack["recovery_success_rate"] is None or base_pack["recovery_success_rate"] is None
            else round(base_pack["recovery_success_rate"] - ml_pack["recovery_success_rate"], 4)
        ),
    }
    return {
        "ml_suite": "full",
        "threshold_suite": "comparison_c_threshold",
        "ml": ml_pack,
        "threshold": base_pack,
        "delta_threshold_minus_ml": delta,
        "paired_trials": paired,
    }


def build_overall_summary(
    selected: list[str],
    records_by_suite: dict[str, list[dict[str, Any]]],
    summaries: dict[str, dict[str, Any]],
    seeds: list[int],
    out_root: Path,
) -> dict[str, Any]:
    videos = []
    for suite_key in selected:
        for rec in records_by_suite.get(suite_key, []):
            meta = rec.get("artifacts", {}).get("video")
            if meta:
                videos.append(
                    {
                        "suite": suite_key,
                        "seed": rec["seed"],
                        "path": meta.get("path"),
                        "fps": meta.get("fps"),
                        "speed": meta.get("speed"),
                        "frames": meta.get("frames"),
                        "duration_s": meta.get("duration_s"),
                        "codec": meta.get("codec"),
                    }
                )

    overall: dict[str, Any] = {
        "project": "AIR5058 Dual-Arm Sort & Flip - Member 4 final assembly",
        "generated_at": _now_iso(),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "mujoco": getattr(mujoco, "__version__", "unknown"),
        },
        "output_root": _rel(out_root),
        "seeds": seeds,
        "base_config": BASE_CONFIG,
        "suite_configs": {key: {**BASE_CONFIG, **SUITES[key]["overrides"]} for key in selected},
        "perception": "vision_model.perceive_objects",
        "suites": {key: summaries[key] for key in selected},
        "comparison_c": _comparison_c(records_by_suite, summaries),
        "vision": _vision_evidence(),
        "slip_classifier": _slip_evidence(),
        "videos": videos,
        "notes": [
            "Success requires all three stages to pass and the independent ground-truth final-state check to pass.",
            "trajectory.csv files use the frozen 13-column manual header.",
            "Videos are recorded from demo_cam at 20 fps on a simulation-time grid; 1x speed is drawn on every frame.",
            "GT object poses are read only after each trial, for evaluation; controllers only use perceive_objects().",
        ],
    }
    return overall


def write_overall_markdown(path: Path, overall: dict[str, Any]) -> Path:
    lines = [
        "# AIR5058 Dual-Arm Sort & Flip - Experiment Summary",
        "",
        f"Generated: {overall['generated_at']}  ",
        f"Perception: `vision_model.perceive_objects` (CPU CNN + depth back-projection)  ",
        f"Seeds: {', '.join(str(s) for s in overall['seeds'])}",
        "",
        "## Suite results",
        "",
        "| Suite | Trials | Success | Rate | Mean wall (s) | Mean sim (s) | Stage 1/2/3 pass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in overall["suites"].items():
        stage_ok = s["stage_success"]
        lines.append(
            f"| {s['label']} | {s['trials']} | {s['successes']} | {_pct(s['success_rate'])} | "
            f"{s['mean_wall_s'] if s['mean_wall_s'] is not None else 'n/a'} | "
            f"{s['mean_sim_s'] if s['mean_sim_s'] is not None else 'n/a'} | "
            f"{stage_ok['stage1']}/{stage_ok['stage2']}/{stage_ok['stage3']} |"
        )

    lines += [
        "",
        "## Slip-detector and recovery behaviour",
        "",
        "| Suite | TP | FN | FP | Detection acc. | Mean alarm delay (ms) | Recovery success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in overall["suites"].items():
        slip = s["slip"]
        counts = slip["counts"]
        lines.append(
            f"| {SUITES[key]['short']} | {counts['TP']} | {counts['FN']} | {counts['FP']} | "
            f"{_pct(slip['detection_accuracy'])} | "
            f"{slip['mean_alarm_delay_ms'] if slip['mean_alarm_delay_ms'] is not None else 'n/a'} | "
            f"{_pct(slip['recovery_success_rate'])} |"
        )

    if overall.get("comparison_c"):
        c = overall["comparison_c"]
        lines += [
            "",
            "## Comparison C: ML classifier vs fixed threshold",
            "",
            "| Detector | Detection acc. | Recovery success | Mean alarm delay (ms) |",
            "|---|---:|---:|---:|",
            f"| Random forest (`use_ml_slip=True`) | {_pct(c['ml']['detection_accuracy'])} | "
            f"{_pct(c['ml']['recovery_success_rate'])} | "
            f"{c['ml']['mean_alarm_delay_ms'] if c['ml']['mean_alarm_delay_ms'] is not None else 'n/a'} |",
            f"| Fixed threshold (`use_ml_slip=False`) | {_pct(c['threshold']['detection_accuracy'])} | "
            f"{_pct(c['threshold']['recovery_success_rate'])} | "
            f"{c['threshold']['mean_alarm_delay_ms'] if c['threshold']['mean_alarm_delay_ms'] is not None else 'n/a'} |",
            "",
            "Paired per-seed results are stored in `overall_summary.json` (`comparison_c.paired_trials`).",
        ]

    vision = overall.get("vision") or {}
    if vision.get("training"):
        t = vision["training"]
        lines += [
            "",
            "## Vision model",
            "",
            f"Validation object accuracy: {_pct(t.get('val_obj_acc'))}; "
            f"flip accuracy: {_pct(t.get('val_flip_acc'))}; top-object accuracy: {_pct(t.get('val_top_acc'))}.",
        ]

    if overall.get("videos"):
        lines += ["", "## Videos", ""]
        for v in overall["videos"]:
            lines.append(
                f"- `{v['path']}` - {v['duration_s']} s, {v['fps']} fps, {v['speed']}x, {v['codec']}"
            )

    lines += [
        "",
        "## Notes",
        "",
    ]
    lines += [f"- {note}" for note in overall.get("notes", [])]
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Suite driver
# ---------------------------------------------------------------------------

def run_suite(
    suite_key: str,
    seeds: list[int],
    out_root: Path,
    record_video: bool,
    video_trial: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    suite = SUITES[suite_key]
    suite_dir = out_root / suite_key
    suite_dir.mkdir(parents=True, exist_ok=True)

    video_path: Path | None = None
    video_label = ""
    if record_video and suite.get("record_video") and 0 <= video_trial < len(seeds):
        stem = str(suite["video_stem"]).format(seed=seeds[video_trial])
        video_path = out_root / "videos" / f"{stem}.mp4"
        video_label = str(suite["video_label"])

    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = summarize_suite(suite_key, records)
    for i, seed in enumerate(seeds):
        print(
            f"\n[{suite['short']}] trial {i + 1}/{len(seeds)} | seed={seed}"
            + (f" | recording -> {video_path.name}" if video_path is not None and i == video_trial else "")
        )
        try:
            rec = run_trial(
                suite_key,
                seed,
                trial_no=i + 1,
                total_trials=len(seeds),
                out_root=out_root,
                video_path=video_path if i == video_trial else None,
                video_label=video_label if i == video_trial else "",
            )
        except Exception as exc:  # last-resort guard: preserve the batch and the CSV row
            traceback.print_exc()
            rec = {
                "suite": suite_key,
                "suite_label": suite["label"],
                "trial": i + 1,
                "seed": seed,
                "config": {**BASE_CONFIG, **suite["overrides"]},
                "reset": {},
                "stages": {
                    "stage1": {"ok": False, "message": f"harness error: {exc}", "wall_s": None, "diagnostics": {}},
                    "stage2": {"ok": False, "message": "not run", "wall_s": None},
                    "stage3": {"ok": False, "message": "not run", "wall_s": None},
                },
                "stage3_metrics": {},
                "slip": {
                    "enabled": bool(BASE_CONFIG["enable_drop"]),
                    "alarm": False,
                    "regrasp": False,
                    "disturbance_s": None,
                    "alarm_s": None,
                    "alarm_delay_ms": None,
                    "detection": "FN" if BASE_CONFIG["enable_drop"] else "N/A",
                    "recovery_success": False,
                },
                "final": {
                    "success": False,
                    "pipeline_success": False,
                    "gt_success": False,
                    "stage_reached": 1,
                    "sim_time_s": None,
                    "error": str(exc),
                },
                "timing": {"wall_time_s": None, "sim_time_s": None},
                "artifacts": {"trajectory_csv": None, "trial_json": None, "video": None},
                "error": str(exc),
            }

        records.append(rec)
        summary = summarize_suite(suite_key, records)
        _write_json(suite_dir / "summary.json", summary)
        write_trials_csv(suite_dir / "trials.csv", records)

        final = rec["final"]
        slip = rec["slip"]
        outcome = "SUCCESS" if final.get("success") else f"FAILED at stage {final.get('stage_reached')}"
        delay = slip.get("alarm_delay_ms")
        slip_txt = slip.get("detection", "N/A")
        if delay is not None:
            slip_txt += f" ({delay:+.1f} ms)"
        print(
            f"  -> {outcome} | wall {rec.get('timing', {}).get('wall_time_s')} s | "
            f"sim {final.get('sim_time_s')} s | slip {slip_txt}"
        )
        if not final.get("success"):
            print(f"     {rec['stages']['stage1']['message']}")
            if rec["stages"]["stage2"]["message"] != "not run":
                print(f"     {rec['stages']['stage2']['message']}")
            if rec["stages"]["stage3"]["message"] != "not run":
                print(f"     {rec['stages']['stage3']['message']}")

    print(
        f"\n[{suite['short']}] {summary['successes']}/{summary['trials']} success "
        f"({_pct(summary['success_rate'])}) | mean wall {summary['mean_wall_s']} s"
    )
    return records, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite",
        choices=("all", *SUITE_ORDER),
        default="all",
        help="experiment group to run (default: all)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="maximum trials per suite (default: 10)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="override the official seed list",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="skip MP4 recording (all metrics still written)",
    )
    parser.add_argument(
        "--video-trial",
        type=int,
        default=0,
        help="zero-based trial index recorded in suites with video enabled",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"experiment output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete selected suite folders (and videos when --suite all) before running",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_pool = args.seeds if args.seeds else SEEDS
    n_trials = max(1, min(int(args.trials), len(seed_pool)))
    seeds = [int(s) for s in seed_pool[:n_trials]]
    selected = list(SUITE_ORDER) if args.suite == "all" else [args.suite]

    out_root = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for suite_key in selected:
            shutil.rmtree(out_root / suite_key, ignore_errors=True)
        if args.suite == "all":
            shutil.rmtree(out_root / "videos", ignore_errors=True)

    print("=" * 78)
    print("AIR5058 Dual-Arm Sort & Flip - Member 4 experiment runner")
    print(f"output      : {out_root}")
    print(f"suites      : {', '.join(selected)}")
    print(f"seeds       : {seeds}")
    print(f"perception  : vision_model.perceive_objects (trained CNN)")
    print(f"video       : {'off' if args.no_video else 'on (demo_cam, 20 fps, 1x)'}")
    print("=" * 78)

    records_by_suite: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for suite_key in selected:
        records, summary = run_suite(
            suite_key,
            seeds,
            out_root,
            record_video=not args.no_video,
            video_trial=int(args.video_trial),
        )
        records_by_suite[suite_key] = records
        summaries[suite_key] = summary

    overall = build_overall_summary(selected, records_by_suite, summaries, seeds, out_root)
    overall_json = out_root / "overall_summary.json"
    overall_md = out_root / "overall_summary.md"
    _write_json(overall_json, overall)
    write_overall_markdown(overall_md, overall)

    print("\n" + "=" * 78)
    print("OVERALL")
    for suite_key in selected:
        s = summaries[suite_key]
        print(
            f"  {SUITES[suite_key]['short']:<14} {s['successes']:>2}/{s['trials']:<2} "
            f"({_pct(s['success_rate']):>6}) | mean wall {s['mean_wall_s']} s | "
            f"slip det. {_pct(s['slip']['detection_accuracy'])} | "
            f"recovery {_pct(s['slip']['recovery_success_rate'])}"
        )
    print(f"\nSaved {overall_json}")
    print(f"Saved {overall_md}")
    if overall.get("videos"):
        for video in overall["videos"]:
            print(f"Video: {video['path']} ({video['duration_s']} s, {video['speed']}x)")
    print("=" * 78)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
