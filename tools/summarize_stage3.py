"""Combine the per-trial physical checks without rerunning any simulation."""

import csv
import json
from pathlib import Path


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/*/*.json")):
        trial = json.loads(path.read_text())
        m = trial["metrics"]
        delay = ""
        if "alarm_s" in m and "disturbance_s" in m:
            delay = round((m["alarm_s"] - m["disturbance_s"]) * 1000, 2)
        rows.append(
            {
                "source": trial["source"],
                "mode": trial["mode"],
                "seed": trial["seed"],
                "noise": trial["noise"],
                "passed": trial["passed"],
                "push_target": m.get("push_target", ""),
                "disturbance_s": round(trial["disturbance_s"], 4),
                "alarm": m.get("alarm", False),
                "delay_ms": delay,
                "regrasp": m.get("regrasp", False),
                "lift_mm": round(trial["max_lift_m"] * 1000, 2),
                "dual_contact_s": round(trial["dual_contact_s"], 4),
                "xy_error_mm": round(trial["xy_error_m"] * 1000, 2),
                "sim_s": round(trial["sim_s"], 4),
                "failed_checks": ",".join(
                    k for k, v in trial["checks"].items() if not v
                ),
                "message": trial["message"],
            }
        )
    if not rows:
        raise FileNotFoundError("Run verify_member3.py first")
    with (root / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for source, mode in sorted({(r["source"], r["mode"]) for r in rows}):
        group = [r for r in rows if (r["source"], r["mode"]) == (source, mode)]
        print(source, mode, sum(r["passed"] for r in group), "/", len(group))


if __name__ == "__main__":
    summarize(Path("outputs/stage3"))
