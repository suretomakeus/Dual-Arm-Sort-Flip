# HANDOFF_RESULTS.md — Member 4 → Member 5

**Project:** AIR5058 Dual-Arm Sort & Flip  
**Package:** Member 4 final assembly (`main.py`, `member4_vision/vision_model.py`, `member5_logging/logger_hud.py`)  
**Date:** 2026-12-14  
**Environment:** CPython 3.13.18 (conda `air5058`), CPU only, MuJoCo 4.1.0

This file is the numeric handoff for the report and the ≤5-minute English video.
All values below were produced in one clean run of

```bash
python main.py --suite all --trials 10 --fresh
```

on the ten official seeds `101, 202, 303, 404, 505, 606, 707, 808, 909, 1010`,
with the trained CNN (`weights/vision.pth`) as the only perception source.
Raw evidence is in `results_pack.zip` (same layout as `outputs/experiments/`).

---

## 1. Headline results

| Suite | Config | Success | Mean wall | Mean sim | Stage 1/2/3 |
|---|---|---:|---:|---:|---:|
| **Full system** | all disturbances on, ML slip + recovery | **10/10 (100%)** | 17.27 s | 105.26 s | 10/10/10 |
| **Ablation A** | `enable_filter=False` | **0/10 (0%)** | 1.88 s | 3.60 s | 0/0/0 |
| **Ablation B** | `enable_recovery=False` | **0/10 (0%)** | 15.57 s | 94.28 s | 10/10/0 |
| **Comparison C** | `use_ml_slip=False` (threshold) | **10/10 (100%)** | 15.50 s | 105.27 s | 10/10/10 |

Full-system quality metrics:

| Metric | Value |
|---|---:|
| Mean Stage-1 lid drop error (intentional +5 cm clearance offset) | 49.9 mm |
| Stage-2 recenter + final mean bin XY error | 4.9 mm |
| Slip alarms / true positives | 10 / 10 |
| Mean alarm delay after friction-drop onset | **22.0 ms** |
| Recovery success | **10/10 (100%)** |
| Independent GT final-state success | 10/10 |

Success is only counted when **all three stages pass and an independent
ground-truth check passes**: bin delivered to `zone_shipping`, lid closed and
upright, and cylinder, bar and bigbox all upright inside the bin. The ten Full
scenes cover 6 lid-on-bin / 4 lid-on-bigbox starts and 7 inverted / 3 upright
cartons.

---

## 2. Slip detector: learned vs fixed threshold (Member 3)

The same friction-drop disturbance (75% friction for 0.5 s) is injected in
Stage 3 for every seed. Detection semantics: TP = alarm at/after onset, FP =
alarm before onset, FN = no alarm. Trials that never reach Stage 3 are N/A.

| Detector | Trials | TP | FN | FP | Detection acc. | Mean alarm delay | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random forest (`use_ml_slip=True`, Full) | 10 | 10 | 0 | 0 | 100% | **22.0 ms** | 100% |
| Fixed threshold (`use_ml_slip=False`, C) | 10 | 10 | 0 | 0 | 100% | **46.0 ms** | 100% |

Member 3's held-out classifier test (180 windows, 150 train / 30 test, scene 42
held out) is the stronger discriminator: **ML 30/30 (100%)** vs **threshold
26/30 (86.7%, 4 false negatives)**. Use it in the report as the classifier
accuracy evidence; use the end-to-end delay above as the closed-loop evidence.
Source: `outputs/slip/training.json`, `outputs/slip/training.csv`,
`outputs/slip/trials.csv`.

Ablation B shows the consequence of *detecting but not recovering*: all 10
trials alarm correctly (100% TP, 22 ms mean delay), but with `enable_recovery=
False` there are 0 regrasps and the load is lost in Step 7. Mean final bin XY
error is 235.5 mm because the dropped bin is left on the table.

---

## 3. Vision model

`member4_vision/vision_model.py` + `weights/vision.pth` — a **217,944-parameter, 5-channel,
48×48 multi-task CNN**, trained from scratch on CPU.

| Item | Value |
|---|---:|
| Auto-collected scenes / crops | 500 / 12,955 |
| Train / validation crops | 11,395 / 1,560 |
| Training epochs | 30 |
| Object-class validation accuracy | **99.2%** |
| Flip (`is_flipped`) accuracy | **99.6%** |
| Top-object accuracy | **97.8%** |
| Weight file | 889 kB |

Held-out runtime pose error over 40 scenes (mean / max):
lid 1.15 / 2.50 mm; cylinder 1.67 / 2.00 mm; bar 2.48 / 11.22 mm;
bigbox 9.22 / 30.22 mm; bin 1.87 / 2.62 mm. Bin detection is 50% in
stage-1-only scenes because the lid covers it; Stages 2–3 see it after removal.

The 6-class confusion matrix (`vision_meta.json`): 381/382 background,
409/410 lid, 165/165 cylinder, 123/123 bar, 230/235 bigbox, 244/247 bin.

Evidence: `outputs/vision/train_metrics.json`,
`outputs/vision/eval/vision_eval.json`, `outputs/vision/training_curves.png`,
`outputs/vision/eval/eval_00.png … eval_11.png`, `weights/vision_meta.json`.

Retrain from scratch (the 107 MB crop archive is not shipped):

```bash
python member4_vision/vision_model.py all --scenes 500 --epochs 30 --seed 2026
```

---

## 4. Video inventory (for the edit)

All videos: **864×480, H.264 yuv420p, 20 fps, 1× speed burned into the HUD**.
They are recorded on a simulation-time grid with short holds at scene start and
on the final result card, so the MP4 duration is slightly longer than the
reported simulated time.

| File | Duration | Content |
|---|---:|---|
| `videos/full_seed101_end_to_end.mp4` | 100.6 s | Uncut end-to-end success, all three stages, final SUCCESS card |
| `videos/failure_ablation_a_no_filter_seed101.mp4` | 6.0 s | Stage 1 failure with filter off: blackout → lost target |
| `videos/failure_ablation_b_no_recovery_seed101.mp4` | 90.2 s | Full run then Step 7 load loss with recovery off |

Suggested edit: use the full video as the main demonstration (optionally cut at
step boundaries for the slide deck, but keep one uncut segment in the appendix);
use the 6 s A clip as the filter counter-example and the final 10 s of the B clip
as the recovery counter-example. The HUD already carries the step name,
disturbance status, seed/trial, and final result.

---

## 5. CSV/map for the required figures

| Required figure | Source |
|---|---|
| Dual-arm 3D trajectory | `experiments/<suite>/seed_<seed>/trajectory.csv`, `left_x/y/z`, `right_x/y/z` |
| Per-step error evolution | same file, `pos_error` vs `time` (filtered by `step_name`) |
| Full vs ablation vs baseline bars | `experiments/overall_summary.json` → `suites.*.success_rate`; trials in `overall_summary.json` → `comparison_c` |
| Vision confusion matrix | `weights/vision_meta.json` → `metrics.confusion_matrix` (± `outputs/vision/train_metrics.json`) |
| Slip confusion / delay | `experiments/full/trials.csv` and `comparison_c_threshold/trials.csv`, columns `slip_detection`, `alarm_delay_ms`, `recovery_success` |
| Disturbance timing | `trials.csv` columns `blackout_frames`, `blackout_dur_s`, `disturbance_s`, `alarm_s` |
| Success / failure table | `experiments/overall_summary.md` |

Every `trials.csv` uses a fixed header (suite, trial, seed, stack mode,
success/stage flags, wall/sim times, lid/bin errors, cargo checks, slip metrics,
stage messages). Every `trajectory.csv` uses the frozen 13-column manual header.

---

## 6. Failure analysis (report-ready bullets)

1. **Ablation A (no Kalman filter):** the forced 1.0–1.5 s camera blackout
   removes all CNN detections. Without the filter the controller cannot coast
   through the gap, so the lid target is lost in Stage 1. All 10 seeds fail at
   `t ≈ 3.6 s` simulated with the same message, proving the filter is necessary.
2. **Ablation B (no recovery):** the ML detector fires on every trial (10/10 TP,
   22 ms), but with recovery disabled the controller keeps carrying after the
   friction drop and reports `Lost wall contact during transport`. All 10 fail in
   Stage 3, with the bin left far from the shipping zone (mean XY error 235 mm).
3. **Stage 1 lid placement (fixed during integration):** the original 40 cm lid
   edge could rest on the parked 1.8 kg carton (seed 1010), leaving the lid
   tilted at `z = 0.798 m`. Final placement keeps the 40×30 cm orientation but
   offsets the drop **+5 cm in X**, clearing the carton by ~2.6 cm. Stage 2 then
   re-centers the lid with its own 3.5 cm gate. All ten seeds now land flat at
   `z = 0.7575 m`, tilt 0.0°, with zero carton disturbance.
4. **Stage 2 parcel grasp (fixed during integration):** rotating the lid 90°
   (an earlier attempted fix) made its 40 cm side block the parcel sweep toward
   `y = -0.27 m`; every dual-carry grasp then missed a pad. The final lid
   orientation avoids the corridor and the full suite is 10/10.
5. **Threshold vs learned slip detection:** the fixed threshold still catches
   the scripted drop end-to-end, but its mean alarm delay is 46 ms vs 22 ms for
   the random forest, including a 170 ms outlier on seed 505 (ML: 26 ms). On the
   held-out classifier test it misses 4/30 slips, while the random forest is
   30/30. This is the quantitative argument for the learned detector.
6. **Perception limitations:** the bin is only visible when the lid is off it;
   the bigbox pose error (~9 mm mean) comes from its top label; the bar has rare
   11 mm tails. All are inside the grasp/packing tolerances.

---

## 7. Reproduction and verification

```bash
conda create -n air5058 python=3.13 -y
conda activate air5058
pip install -r requirements.txt
python main.py --suite all --trials 10 --fresh
```

Fast checks:

```bash
python main.py --suite full --trials 1            # 1 full pipeline trial
python main.py --suite ablation_a_filter --trials 1
python main.py --suite ablation_b_recovery --trials 1
python main.py --suite comparison_c_threshold --trials 1
```

The runner prints one line per trial and writes `overall_summary.md` at the end.
The reference run in this package took ~10 minutes wall time on CPU; mean Full
trial wall time including Python startup is 17.3 s.

---

## 8. Caveats / honest notes

* Stage 1's reported lid error is intentionally ~5 cm because of the clearance
  offset; Stage 2 closes the loop and the *final* lid/bin alignment is checked
  independently against ground truth after Stage 3.
* Comparison C and Full use identical scenes, seeds, and recovery logic; only the
  detector changes. Any C-vs-Full difference is therefore detector-attributable.
* Videos are 1×; do not label them as sped up. If the final report video needs
  shorter clips, cut at HUD step boundaries and keep the uncut full video as
  supplementary material.
* `eval_plot.py` (Member 5) is not part of this package; the CSV/map in §5 gives
  the exact columns needed to generate every required plot.
