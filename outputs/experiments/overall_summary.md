# AIR5058 Dual-Arm Sort & Flip - Experiment Summary

Generated: 2026-12-13T17:45:43Z  
Perception: `vision_model.perceive_objects` (CPU CNN + depth back-projection)  
Seeds: 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010

## Suite results

| Suite | Trials | Success | Rate | Mean wall (s) | Mean sim (s) | Stage 1/2/3 pass |
|---|---:|---:|---:|---:|---:|---:|
| Full system (CNN perception + Kalman filter + ML slip recovery) | 10 | 10 | 100.0% | 17.2722 | 105.2562 | 10/10/10 |
| Ablation A: no visual filter (enable_filter=False) | 10 | 0 | 0.0% | 1.8839 | 3.6 | 0/0/0 |
| Ablation B: no slip recovery (enable_recovery=False) | 10 | 0 | 0.0% | 15.5667 | 94.2822 | 10/10/0 |
| Comparison C: fixed-threshold slip detector (use_ml_slip=False) | 10 | 10 | 100.0% | 15.502 | 105.2726 | 10/10/10 |

## Slip-detector and recovery behaviour

| Suite | TP | FN | FP | Detection acc. | Mean alarm delay (ms) | Recovery success |
|---|---:|---:|---:|---:|---:|---:|
| Full | 10 | 0 | 0 | 100.0% | 22.0 | 100.0% |
| Ablation A | 0 | 0 | 0 | n/a | n/a | n/a |
| Ablation B | 10 | 0 | 0 | 100.0% | 22.0 | 0.0% |
| Comparison C | 10 | 0 | 0 | 100.0% | 46.0 | 100.0% |

## Comparison C: ML classifier vs fixed threshold

| Detector | Detection acc. | Recovery success | Mean alarm delay (ms) |
|---|---:|---:|---:|
| Random forest (`use_ml_slip=True`) | 100.0% | 100.0% | 22.0 |
| Fixed threshold (`use_ml_slip=False`) | 100.0% | 100.0% | 46.0 |

Paired per-seed results are stored in `overall_summary.json` (`comparison_c.paired_trials`).

## Vision model

Validation object accuracy: 99.2%; flip accuracy: 99.6%; top-object accuracy: 97.8%.

## Videos

- `outputs\experiments\videos\full_seed101_end_to_end.mp4` - 100.6 s, 20 fps, 1.0x, H.264 (yuv420p)
- `outputs\experiments\videos\failure_ablation_a_no_filter_seed101.mp4` - 5.95 s, 20 fps, 1.0x, H.264 (yuv420p)
- `outputs\experiments\videos\failure_ablation_b_no_recovery_seed101.mp4` - 90.2 s, 20 fps, 1.0x, H.264 (yuv420p)

## Notes

- Success requires all three stages to pass and the independent ground-truth final-state check to pass.
- trajectory.csv files use the frozen 13-column manual header.
- Videos are recorded from demo_cam at 20 fps on a simulation-time grid; 1x speed is drawn on every frame.
- GT object poses are read only after each trial, for evaluation; controllers only use perceive_objects().
