# AIR5058 Dual-Arm Sort & Flip — Group 15 Final Submission

**Group 15 members:** Ye Li (226040474), Zihao Liu (225010003), Zichen Lu (226040483), Junhao Li (226040572), Mingyu Gao (226040601).

The final report is included as `Final_Report.pdf` (LaTeX source in `report/Final_Report.tex`). The code package also includes the collision-free Step 3 aerial handover fix and its regression check in `tools/verify_member2.py`.

Integrated, CPU-only reproduction of the complete logistics pipeline: **overhead
RGB-D perception → lid removal → cylinder/bar sorting with aerial handover →
1.8 kg carton flip → compliant packing → lid closing → dual-arm shipping with
learned slip detection and recovery**.

This package is Member 4's deliverable: the trained lightweight vision CNN, the
one-command assembly (`main.py`), the full 10-trial benchmark, two ablations, the
slip-detector baseline comparison, the HUD/video logger, and all result artifacts.

The code is grouped by member ownership (`member1_base_stage1/` …
`member5_logging/`), with shared assets/weights/outputs kept at the root. Every
change made to another member's file is listed in
[`MEMBER_CODE_CHANGES.md`](MEMBER_CODE_CHANGES.md), and the task audit is in
[`DELIVERY_CHECKLIST.md`](DELIVERY_CHECKLIST.md).

---

## 1. Results at a glance

All ten official seeds (`101, 202, 303, 404, 505, 606, 707, 808, 909, 1010`)
were run on the integrated system. **Success requires all three stages to pass
and an independent ground-truth final-state check** (bin on the shipping zone,
lid closed, all three cargo items upright inside).

| Experiment | Config switch | Success | Mean wall / sim | Slip detection | Recovery |
|---|---|---:|---:|---:|---:|
| **Full system** | all on, `use_ml_slip=True` | **10/10 (100%)** | 17.3 s / 105.3 s | 100% (10 TP, 22 ms) | 100% |
| **Ablation A** — no visual filter | `enable_filter=False` | 0/10 | 1.9 s / 3.6 s | N/A | N/A |
| **Ablation B** — no slip recovery | `enable_recovery=False` | 0/10 | 15.6 s / 94.3 s | 100% (10 TP, 22 ms) | 0% |
| **Comparison C** — threshold baseline | `use_ml_slip=False` | 10/10 | 15.5 s / 105.3 s | 100% (10 TP, 46 ms) | 100% |

Full-system details: stage pass rate 10/10/10, mean lid-placement error 49.9 mm
(Stage 2 re-centers the lid before packing), mean final bin XY error 4.9 mm,
mean slip-alarm delay **22 ms**, all 10 recoveries succeeded. Scene coverage:
6 lid-on-bin / 4 lid-on-bigbox starts and 7 inverted / 3 upright cartons.
Vision validation: object 99.2%, flip 99.6%, top-object 97.8%. The authoritative
numbers, including Comparison C, are written to
[`outputs/experiments/overall_summary.md`](outputs/experiments/overall_summary.md).

---

## 2. Quick start (clean machine)

Tested with **CPython 3.13.18, Windows 11, CPU only**. No GPU is required.

```bash
conda create -n air5058 python=3.13 -y
conda activate air5058
pip install -r requirements.txt

# Full deliverable: 4 suites x 10 seeds, HUD videos, all CSVs and summaries
python main.py
```

Expected runtime: about **10–12 minutes** on a modern desktop CPU (trial 1 of the
Full, Ablation A and Ablation B suites is recorded; all other trials run without
video). Everything is written to `outputs/experiments/`, and the videos to
`outputs/experiments/videos/`.

Useful variants:

```bash
python main.py --no-video                  # metrics only (~9 min)
python main.py --suite full --trials 1     # 1-trial smoke test
python main.py --suite full --seeds 101 202 --fresh
python main.py --suite ablation_a_filter --trials 3
```

Re-running the full experiment overwrites existing trial folders; add
`--fresh` to delete the selected suites (and all videos for `--suite all`)
before starting.

---

## 3. System integration

`main.py` chains the three independently developed stages on one live MuJoCo
scene and injects the trained CNN everywhere:

```text
reset_for_stage(1)
      │
      ▼
stage1_sort.run_stage1   # depth noise + 1.0-1.5 s camera blackout,
      │                  # 3D Kalman filter, left arm moves lid to zone_handover
      ▼
stage2_flip.run_stage2   # cylinder to left slot, left→right aerial bar handover,
      │                  # dual-arm 180° flip of the 1.8 kg carton, packing
      ▼
stage3_pack.run_stage3   # compliant push-align, asymmetric lid closing,
      │                  # dual-arm shipping under friction-drop disturbance
      ▼
independent ground-truth evaluation (success / cargo / lid / bin pose)
```

Key properties:

* **No ground truth at runtime.** Every controller target comes from
  `vision_model.perceive_objects(rgb, depth, cam_info)`. `data.xpos` is read only
  after the trial, for scoring and CSV diagnostics.
* **Frozen 13-column CSV contract.** Every trial writes a `trajectory.csv` with
  exactly `time,step_name,left_x,left_y,left_z,right_x,right_y,right_z,
  target_x,target_y,target_z,pos_error,uncertainty`.
* **HUD + video.** `member5_logging/logger_hud.py` overlays the step name, disturbance state,
  robot targets, and final SUCCESS/FAILED card. Videos are rendered from
  `demo_cam` at **864×480, 20 fps, on a simulation-time grid, 1× speed** (the
  `1x` label is burned into every frame).
* **Config switches** (all in `main.py::BASE_CONFIG` / suite overrides):

| Switch | Effect |
|---|---|
| `enable_noise` | Stage 1 depth Gaussian noise (σ = 2–3 cm) + Bernoulli blackout |
| `enable_filter` | Stage 1 median-depth + 3D Kalman filtering |
| `enable_drop` | Stage 3 friction drop (75% for 0.5 s) during shipping |
| `enable_recovery` | Safe set-down + visual re-localisation + regrasp on alarm |
| `use_ml_slip` | Random-forest slip detector; `False` = fixed-threshold baseline |

---

## 4. Vision model (`member4_vision/vision_model.py` + `weights/vision.pth`)

A **217,944-parameter, 5-channel, 48×48 multi-task CNN** (object class + flip +
top-object heads), trained from scratch on CPU. It runs in a few milliseconds per
frame and uses only RGB-D input.

* **Automatic dataset**: 500 randomized scenes → 12,955 labeled crops
  (11,395 train / 1,560 validation). Labels are generated automatically from the
  simulator during collection only; runtime never touches `data.xpos`.
* **Proposals**: class-agnostic colour-family + depth-discontinuity masks
  (red/yellow/green/blue/purple hue families, a dark-rim band for the bin, and a
  neutral fallback), then a per-class source allowlist rejects confusable masks.
* **Metric pose**: top-surface pixel mask back-projected through the camera
  intrinsics/extrinsics; `pos` is the metric world XYZ, `z_top` is the detected
  top height, `yaw` comes from the mask's minimum-area rectangle.
* **Robustness**: per-frame table-depth estimation cancels the injected ±2.6 cm
  global depth bias; a 5×5 median blur plus a 1.8 cm height gate removes depth
  speckle. A camera blackout returns an empty detection list, which the Stage 1
  Kalman filter bridges.

| Validation metric | Value |
|---|---:|
| Object-class accuracy | **99.2%** |
| Flip (inverted parcel) accuracy | **99.6%** |
| Top-object accuracy | **97.8%** |

Runtime pose error over 40 held-out scenes (mean / max): lid 1.15 / 2.50 mm,
cylinder 1.67 / 2.00 mm, bar 2.48 / 11.22 mm, bigbox 9.22 / 30.22 mm, bin
1.87 / 2.62 mm. The bigbox error is dominated by its top-label mask; it is well
inside the grasp tolerance. The bin is only visible in ~50% of stage-1 scenes
because the lid covers it; Stage 2/3 detect it after the lid is removed.

Reproduce the model (the 107 MB crop archive is intentionally **not** shipped):

```bash
python member4_vision/vision_model.py collect --scenes 500 --seed 2026
python member4_vision/vision_model.py train --epochs 30 --seed 2026
python member4_vision/vision_model.py eval --eval-scenes 40 --seed 2026
# or all three:
python member4_vision/vision_model.py all --scenes 500 --epochs 30 --seed 2026
```

Evidence: `outputs/vision/train_metrics.json`,
`outputs/vision/eval/vision_eval.json`, `outputs/vision/training_curves.png`,
`weights/vision_meta.json`.

---

## 5. Experiment definition and metrics

Seeds are fixed across every suite, so differences are caused by the config
switch, not by scene luck. Each suite is defined in `main.py::SUITES`.

* **Full**: CNN perception + Kalman filter + ML slip detection/recovery, all
  disturbances on.
* **Ablation A** (`enable_filter=False`): Stage 1's forced camera dropout is not
  bridged; the tracker loses the lid and the trial fails in Stage 1. This is the
  intended demonstration that the filter is required.
* **Ablation B** (`enable_recovery=False`): the slip detector still alarms, but
  the controller is not allowed to regrasp; the load is lost in Stage 3.
* **Comparison C** (`use_ml_slip=False`): same scenes and recovery logic, but the
  fixed-threshold detector replaces the learned one. Detection accuracy and
  alarm delay are compared against the ML detector.

Slip accounting: a **TP** is an alarm at or after the friction-drop onset, an
**FP** is an alarm before onset, an **FN** is no alarm. Trials that fail before
Stage 3 are reported as **N/A**, not as false negatives.

---

## 6. Outputs

```text
outputs/experiments/
├── full/seed_<seed>/
│   ├── trajectory.csv        # fixed 13-column manual schema
│   └── trial.json            # stage diagnostics, slip metrics, GT final checks
├── full/trials.csv           # one row per trial (all metrics)
├── full/summary.json         # per-suite aggregate
├── ablation_a_filter/…       # same layout for each suite
├── ablation_b_recovery/…
├── comparison_c_threshold/…
├── videos/
│   ├── full_seed101_end_to_end.mp4              # uncut 1× end-to-end run
│   ├── failure_ablation_a_no_filter_seed101.mp4 # Stage 1 blackout failure
│   └── failure_ablation_b_no_recovery_seed101.mp4
├── overall_summary.json
└── overall_summary.md        # human-readable comparison table
```

The `trials.csv` columns include success/stage flags, wall and simulated time,
blackout statistics, lid/bin errors, cargo checks, alarm/regrasp flags, slip
detection class, and recovery success, followed by the three stage messages.

---

## 7. Package contents

```text
main.py                          one-command 4-suite runner
project_paths.py                 shared sys.path bootstrap for the member folders
member1_base_stage1/
  robot_utils.py                 IK/control/reset/camera utilities (Member 1)
  stage1_sort.py                 Stage 1 + lid placement fix (Member 1)
member2_stage2/
  stage2_flip.py                 Stage 2 (Member 2)
member3_stage3/
  stage3_pack.py                 Stage 3 (Member 3)
  slip_detector.py               ML/threshold slip detector (Member 3)
member4_vision/
  vision_model.py                dataset collection, CNN training/eval, perceive_objects
member5_logging/
  logger_hud.py                  HUD overlay + H.264 video + 13-column CSV (Member 5 contract)
tools/                           per-member QA, demo, training and packaging scripts
assets/                          MuJoCo scene, robots, textures
weights/vision.pth               trained CNN (889 kB)
weights/slip_clf.pkl             trained slip classifier
outputs/experiments/             final CSVs, summaries, videos
outputs/vision/                  training metrics, curves, evaluation JSON/PNGs
outputs/slip/                    Member 3 classifier metrics and trial evidence
requirements.txt                 frozen CPU environment
README.md                        this file
HANDOFF_RESULTS.md               results handoff for the report/video owner
MEMBER_CODE_CHANGES.md           every change made to Members 1-3/5 code
DELIVERY_CHECKLIST.md            vision / integration / experiment / packaging audit
```

All commands are launched from the repository root. Shared freeze contracts
(`assets/`, `weights/`, `s1_end.npy`, `s2_end.npy`, `outputs/`) stay at the
root; `project_paths.py` adds each member folder to `sys.path`, so the modules
keep their original flat imports. The QA/demo scripts in `tools/` use
`tools/_bootstrap.py` and are also run from the root, e.g.
`python tools/verify_member1.py` and `python tools/verify_member2.py`.

Not shipped in the code zip: `outputs/vision/dataset/vision_dataset.npz`
(107 MB; regenerate with the command in §4) and scratch debugging scripts.

---

## 8. Failure analysis and known behavior

* **Stage 1 lid / parked parcel collision (fixed).** With the original placement
  the 40 cm lid edge could rest on the parked 1.8 kg carton (seed 1010),
  leaving it tilted 4 cm high. The lid is now dropped with the same 40×30 cm
  orientation but shifted **+5 cm in X**, clearing the carton by ~2.6 cm; Stage 2
  then re-centers it with its own 3.5 cm gate after the parcel has moved away.
  This change was validated on all ten seeds: every lid lands flat at
  `z = 0.7575 m`, tilt 0.0°, and no carton is disturbed.
* **Stage 2 parcel grasp (fixed).** Rotating the lid 90° made its 40 cm side
  block the parcel sweep toward `y = -0.27 m`; every dual-carry grasp then
  missed a pad. The final orientation keeps the long side along X, which is
  compatible with the sweep corridor.
* **Ablation A** fails by design at Stage 1: the forced blackout removes the
  target for longer than the filter-less controller can coast, so the lid is
  never acquired. Reported failure message: lost target after camera dropout.
* **Ablation B** fails by design at Stage 3: the threshold/ML alarm fires, but
  recovery is disabled, so the cargo is dropped before the shipping zone.
* **Comparison C** succeeds on all ten seeds, but the fixed threshold is slower:
  mean alarm delay **46 ms vs 22 ms** for the learned detector, including a
  **170 ms** outlier on seed 505 (ML: 26 ms). Both detectors recover 10/10 in
  this scripted benchmark; the held-out Member 3 classifier test (180 windows,
  30 test scenes) scored ML 30/30 vs threshold 26/30, which is the clearer
  accuracy separation.
* **Bin visibility**: the overhead view only sees the bin rim when the lid is
  off it; this is why the bin detection rate is 50% in stage-1-only evaluation.

---

## 9. Troubleshooting

* **`ModuleNotFoundError: torch`** — install the CPU wheel explicitly:
  `pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`.
* **No video / ffmpeg error** — `imageio-ffmpeg` ships its own binary; make sure
  `imageio-ffmpeg==0.6.0` installed. The duplicate `-pix_fmt` warning is harmless.
* **Experiment folders already exist** — add `--fresh`, or delete
  `outputs/experiments/<suite>` manually.
* **Different machine** — only the official ten seeds are supported; custom
  seeds are accepted but are outside the reported benchmark.
