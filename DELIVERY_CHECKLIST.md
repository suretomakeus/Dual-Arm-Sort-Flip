# Delivery checklist — Member 4

Audit of the four Member 4 tasks in `AIR5058_Project_Execution_Manual.md`
(vision model, final assembly, experiments, packaging), plus the per-member code
reorganisation. Status is based on the artifacts in this folder, not on plans.

## 1. Verdict

| # | Task | Status | Evidence |
|---|---|---|---|
| 1 | Lightweight vision model + `perceive_objects()` | **Complete** | `weights/vision.pth`, `outputs/vision/`, `member4_vision/vision_model.py` |
| 2 | Final assembly (`main.py`, stage chain, logger, 13-column CSV) | **Complete** | `main.py`, 1-trial smoke test 100%, `tools/test_member2.py` 5/5 |
| 3 | Four experiment groups × 10 seeds + videos | **Complete** | `outputs/experiments/`, `overall_summary.md`, 3 MP4s |
| 4 | Packaging (`results_pack.zip`, code `.zip`, README, requirements, handoff) | **Complete** | root zips, `README.md`, `requirements.txt`, `HANDOFF_RESULTS.md` |
| 5 | Per-member code folders + change log | **Complete** | `member1_base_stage1/` … `member5_logging/`, `MEMBER_CODE_CHANGES.md` |

## 2. Task 1 — vision model

| Requirement | Result |
|---|---|
| Trained on ~500 auto-collected scenes | 500 scenes, 12,955 crops (11,395 train / 1,560 val) |
| Automatic labels (class / flipped / top) | Generated from segmentation + body poses during collection only |
| Lightweight CPU model | 217,944 parameters, 889 kB `weights/vision.pth`, 5-channel 48×48 multi-task CNN |
| Validation accuracy | object **99.2%**, flip **99.6%**, top **97.8%** |
| `perceive_objects(rgb, depth, cam_info)` | Implemented; returns metric XYZ, yaw, `is_top`, `is_flipped` for all five objects |
| Depth back-projection | Top-surface mask + pinhole intrinsics/extrinsics |
| No `data.xpos` at runtime | Controller sees only the perception callback; GT read after the trial for scoring |
| Runtime pose error (40 scenes) | lid 1.15 mm, cylinder 1.67 mm, bar 2.48 mm, bigbox 9.22 mm, bin 1.87 mm (mean) |

Evidence: `outputs/vision/train_metrics.json`, `outputs/vision/eval/vision_eval.json`,
`outputs/vision/training_curves.png`, `outputs/vision/eval/eval_*.png`,
`weights/vision_meta.json`, `outputs/experiments/overall_summary.json::vision`.

Reproduce: `python member4_vision/vision_model.py all --scenes 500 --epochs 30 --seed 2026`.
The 102 MB crop archive is intentionally not shipped.

## 3. Task 2 — final assembly

| Requirement | Result |
|---|---|
| `reset_for_stage(1) → stage1 → stage2 → stage3` | Implemented in `main.py` on one live scene |
| CNN injected through `perceive_fn` | `vision_model.perceive_objects` used by all stages |
| Member 5 logger contract | `member5_logging/logger_hud.py` (new drop-in; original file absent) |
| Fixed 13-column CSV | Verified in every `trajectory.csv`; header exactly matches the manual |
| Independent final-state check | Bin in shipping zone, lid closed/upright, three cargo items upright inside |
| Smoke test after reorganisation | `python main.py --suite full --trials 1 --seeds 101 --no-video` → **SUCCESS**, wall 16.9 s, slip TP +24 ms |

Evidence: `main.py`, `project_paths.py`, final run in `outputs/experiments/`,
`tools/test_member2.py` (5/5).

## 4. Task 3 — experiments

Official seeds: `101, 202, 303, 404, 505, 606, 707, 808, 909, 1010`.

| Suite | Switch | Success | Mean wall / sim | Slip | Recovery |
|---|---|---:|---:|---:|---:|
| Full | all on, `use_ml_slip=True` | **10/10** | 17.27 s / 105.26 s | 10 TP, 22.0 ms | 100% |
| Ablation A | `enable_filter=False` | **0/10** | 1.88 s / 3.60 s | N/A | N/A |
| Ablation B | `enable_recovery=False` | **0/10** | 15.57 s / 94.28 s | 10 TP, 22.0 ms | 0% |
| Comparison C | `use_ml_slip=False` | **10/10** | 15.50 s / 105.27 s | 10 TP, 46.0 ms | 100% |

* Full stage pass rates: **10/10/10**; scene coverage 6 `lid_on_bin` / 4
  `lid_on_bigbox`, 7 inverted / 3 upright cartons.
* Full mean lid error 49.9 mm (intentional offset + Stage 2 re-centering);
  final bin XY error 4.9 mm.
* Ablation A fails at Stage 1 by design (`lost target after camera dropout`).
  A trial that never reaches Stage 3 reports slip **N/A**, not FN.
* Ablation B detects all 10 slips but cannot regrasp
  (`Lost wall contact during transport`).
* Comparison C succeeds 10/10 but is slower; seed 505 is a 170 ms outlier
  (ML: 26 ms). Member 3 held-out classifier test: ML **30/30** vs threshold
  **26/30**.

Videos (all 864×480, H.264, 20 fps, 1× speed burned in):

| File | Duration | Content |
|---|---:|---|
| `videos/full_seed101_end_to_end.mp4` | 100.6 s | Uncut Full run, SUCCESS card |
| `videos/failure_ablation_a_no_filter_seed101.mp4` | 5.95 s | Stage 1 blackout failure |
| `videos/failure_ablation_b_no_recovery_seed101.mp4` | 90.2 s | Stage 3 slip / no-recovery failure |

Evidence: `outputs/experiments/{full,ablation_a_filter,ablation_b_recovery,comparison_c_threshold}/`
(trials.csv, summary.json, per-seed trajectory.csv + trial.json),
`outputs/experiments/overall_summary.{json,md}`.

## 5. Task 4 — packaging

| Item | Status / content |
|---|---|
| `README.md` | Clean-env install, one-command run, member-folder tree, vision/experiment commands |
| `requirements.txt` | Frozen CPU environment (Python 3.13, torch CPU, MuJoCo 4.1, mink, etc.) |
| `HANDOFF_RESULTS.md` | Numbers, CSV/plot mapping, video inventory, failure analysis for Member 5 |
| `MEMBER_CODE_CHANGES.md` | Every edit to Members 1-3/5 code, with rationale and verification |
| `DELIVERY_CHECKLIST.md` | This audit |
| `results_pack.zip` | All experiment CSVs/JSON, 3 videos, vision/slip metrics, docs; excludes `vision_dataset.npz` |
| `Dual-Arm-Sort-Flip-member4-final-code.zip` | Code, member folders, tools, assets, weights, docs; excludes `vision_dataset.npz` |
| Cold-start test | Code zip extracted to a clean folder → 1-trial Full run **SUCCESS** |

Delivery layout:

```text
main.py                          integration entry point
project_paths.py                 sys.path bootstrap for member folders
member1_base_stage1/             robot_utils.py, stage1_sort.py
member2_stage2/                  stage2_flip.py
member3_stage3/                  stage3_pack.py, slip_detector.py
member4_vision/                  vision_model.py
member5_logging/                 logger_hud.py
tools/                           QA, demo, training and packaging scripts
assets/  weights/  outputs/      shared frozen contracts
s1_end.npy  s2_end.npy           stage seams
```

## 6. Known limitations / notes

1. **Member 5 file was missing.** `logger_hud.py` is a new Member 4 replacement
   implementing the contract; it is not a modification of a delivered Member 5
   file.
2. **Vision dataset not shipped.** `outputs/vision/dataset/vision_dataset.npz`
   is 102 MB and regenerable; weights and all metrics are shipped.
3. **Comparison C still succeeds.** The sweep is scripted, so the fixed
   threshold also recovers 10/10; the quantitative separation is the 46 ms vs
   22 ms delay and the held-out 26/30 vs 30/30 classifier result.
4. **Ablation A has no slip metric.** It fails before Stage 3, so slip is
   reported as N/A rather than as a false negative.
5. **Videos are 1×, not 2×.** The manual allows the speed to be marked; the
   final files burn in `1x` and keep the full uncut trial.

## 7. Final sign-off commands

```bash
conda activate air5058
pip install -r requirements.txt
python main.py --suite full --trials 1 --seeds 101 --no-video   # smoke test
python main.py                                                  # full deliverable
python tools/verify_member1.py --base-only                      # member QA
python tools/verify_member2.py --mode both --trials 5
python tools/verify_member3.py --source seam --seeds 101
```

Expected: smoke test prints `SUCCESS`; full run prints four suite summaries with
Full 10/10, A 0/10, B 0/10, C 10/10.
