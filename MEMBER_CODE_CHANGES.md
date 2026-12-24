# Member code changes — final assembly

This file lists **every edit Member 4 made to code owned by the other members**
in the final package. The comparison base is the code received from the member
folders (`Dual-Arm-Sort-Flip-main/`, `Dual-Arm-Sort-Flip-member2-stage2/`,
`Dual-Arm-Sort-Flip-member3-stage3/`). No controller algorithm, gain, threshold,
stage signature or CSV schema was changed except where explicitly stated below.

## 1. Summary

| Owner | File | Change type | Behaviour changed? |
|---|---|---|---|
| Member 1 | `member1_base_stage1/robot_utils.py` | path constant | no (asset lookup only) |
| Member 1 | `member1_base_stage1/stage1_sort.py` | **lid drop offset** + comments + demo output paths | **yes, Stage 1 placement** |
| Member 2 | `member2_stage2/stage2_flip.py` | import bootstrap only | no |
| Member 3 | `member3_stage3/stage3_pack.py` | import bootstrap only | no |
| Member 3 | `member3_stage3/slip_detector.py` | weights path only | no |
| Member 5 | `member5_logging/logger_hud.py` | **new file** (original was not delivered) | new implementation |

All other stage logic is byte-identical to the members' source after excluding
the path/bootstrap lines listed here.

## 2. Member 1 — base kit and Stage 1

### 2.1 `robot_utils.py`

The module moved into `member1_base_stage1/`, so the project root changed from
the file's own folder to its parent:

```diff
-PROJECT_ROOT = Path(__file__).resolve().parent
+PROJECT_ROOT = Path(__file__).resolve().parent.parent
 DEFAULT_SCENE_XML = PROJECT_ROOT / "assets" / "scene.xml"
```

This only keeps `assets/scene.xml` resolving to the repository-level shared
folder. IK, reset, camera, controller and logger code are unchanged.

### 2.2 `stage1_sort.py` — lid placement fix

The Stage 1 drop point is shifted **+5 cm in X** while keeping the original
40 cm (X) × 30 cm (Y) orientation:

```diff
-    place_hover = np.array([handover_site[0], handover_site[1], TABLE_Z + 0.25], dtype=float)
-    place_down = np.array([handover_site[0], handover_site[1], lid_handle_place_z], dtype=float)
+    place_xy = np.array([handover_site[0] + 0.05, handover_site[1]], dtype=float)
+    place_hover = np.array([place_xy[0], place_xy[1], TABLE_Z + 0.25], dtype=float)
+    place_down = np.array([place_xy[0], place_xy[1], lid_handle_place_z], dtype=float)
```

`place_quat` is unchanged (`yaw = 0.5π`). The extra comments document why the
long side must stay along X and why the drop is shifted.

**Problem fixed.** On seed 1010 the original drop let the 40 cm lid edge rest
on the parked 1.8 kg carton, leaving the lid tilted ~4 cm high. The +5 cm shift
clears the carton by ~2.6 cm; Stage 2 then re-centers the lid with its own
3.5 cm gate after the parcel has moved away.

**Validation.** All ten official seeds now land the lid flat: `z = 0.7575 m`,
tilt 0.0°, bigbox undisturbed. The resulting mean lid-placement error is
**49.9 mm**, which is intentional (the offset plus Stage 2 re-centering) and
does not affect packing success. Full system remains **10/10**.

**Rejected change (not in the package).** Rotating the lid 90° was tried to
avoid the carton, but it placed the 40 cm side across the Stage 2 parcel sweep
(`y = -0.27 m`), so every dual-carry grasp missed a pad. It was fully reverted;
the final file keeps the original orientation plus the X offset.

### 2.3 `stage1_sort.py` — direct-run output paths

Only the `__main__` demo changed, so it writes to the repository root instead
of into the member folder:

```diff
-        out_npy = Path(__file__).resolve().parent / "s1_end.npy"
+        out_npy = Path(__file__).resolve().parent.parent / "s1_end.npy"
-    csv_path = logger.save_csv(Path(__file__).resolve().parent / "outputs" / "stage1_demo_log.csv")
+    csv_path = logger.save_csv(Path(__file__).resolve().parent.parent / "outputs" / "stage1_demo_log.csv")
```

## 3. Member 2 — Stage 2

`member2_stage2/stage2_flip.py` only gained a self-contained import bootstrap
(`import sys`, `_REPO_ROOT`, `import project_paths`) so it can be launched
directly, e.g. `python member2_stage2/stage2_flip.py --seed 42`. The `--help`
text, `run_stage2`, grasp/flip/carry logic, thresholds, checkpoint format and
seam handling are untouched.

```python
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import project_paths  # adds member1..member5 folders
```

## 4. Member 3 — Stage 3 and slip detector

### 4.1 `stage3_pack.py`

Same import-only bootstrap as Stage 2 (`import sys`, `_REPO_ROOT`,
`import project_paths`). Packing, lid-closing, shipping, guard/watch logic and
the `run_stage3` contract are unchanged.

### 4.2 `slip_detector.py`

The trained classifier moved to the repository-level frozen `weights/` folder,
so only the path constant changed:

```diff
-WEIGHTS = Path(__file__).resolve().parent / "weights" / "slip_clf.pkl"
+WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "slip_clf.pkl"
```

Feature definitions, `STRIDE`, `Detector`, `FrictionDrop`, `Sensors` and the
fixed-threshold baseline are unchanged. Member 3's held-out result is preserved:
random forest **30/30**, threshold **26/30** (4 FN) on 30 test scenes.

## 5. Member 5 — HUD logger

Member 5's `logger_hud.py` was **not present** in the received member folders
(checked `Dual-Arm-Sort-Flip-member3-stage3/`; no file). To keep the frozen
contract runnable, Member 4 wrote a new drop-in implementation at
`member5_logging/logger_hud.py`:

* `HUDLogger` subclasses `robot_utils.CSVStepLogger`, so the CSV remains the
  exact 13-column manual schema.
* Adds the OpenCV HUD: stage, step name, disturbance badge, targets,
  `pos_error`, uncertainty, final SUCCESS/FAILED card.
* Records `demo_cam` MP4 at 864×480, 20 fps on a simulation-time grid with the
  `1x` speed label burned in.
* Supports the three disturbance badges (`SENSOR_NOISE`, `CAMERA_DROPOUT`,
  `SLIP_DISTURBANCE`) injected by the pipeline.

This is documented as a **new replacement file**, not as a modification of a
delivered Member 5 file.

## 6. Integration-only files (Member 4 owned)

* `main.py` — one-command 4-suite runner and stage chain; imports
  `project_paths` before the member modules.
* `project_paths.py` — adds `member1_base_stage1/` … `member5_logging/` to
  `sys.path`; keeps the original flat imports working.
* `tools/_bootstrap.py` and `tools/*` — per-member QA/demo scripts moved out of
  the root; each adds the repository root and member folders before importing.
  `tools/package_base_kit.py` now reads `member1_base_stage1/robot_utils.py`
  while keeping the base-kit zip layout flat.
* `README.md`, `HANDOFF_RESULTS.md` — paths/commands updated for the member
  folders.

## 7. Verification performed after the edits

| Check | Command | Result |
|---|---|---|
| Syntax | `python -m py_compile` on every moved module/tool | OK |
| Integration smoke test | `python main.py --suite full --trials 1 --seeds 101 --no-video` | **SUCCESS**, wall 16.9 s |
| Member 2 negative tests | `python tools/test_member2.py` | 5/5 OK |
| Direct vision entry | `python member4_vision/vision_model.py --help` | OK |
| Direct Stage 2 entry | `python member2_stage2/stage2_flip.py --help` | OK |
| QA entry points | `python tools/verify_member1.py --help`, `verify_member2.py --help`, `verify_member3.py --help` | OK |

No member stage contract, function signature, CSV column, seed, threshold or
metric definition was changed during the reorganisation.

## 8. Post-delivery fix — Step 3 aerial handover arm–arm collision

**Symptom.** During the Stage 2 Step 3 left→right aerial bar handover, the two
robot arms touched in the central shared workspace. A physics-step audit on
the original code recorded arm–arm contacts on seeds 101 and 202 (120 and 62
contact steps, maximum penetration 4.94 mm and 5.38 mm); the colliding pairs
were the left gripper coupler/driver against the right wrist links and right
gripper spring/coupler links.

**Cause.** `stage2_flip.py::_Stage2.bar()` presented the bar along world Y
(`yaw = pi/2`). The two grasp points were only 11 cm apart along Y, so both
wrists entered the same central corridor while the right arm descended and the
left arm withdrew.

**Fix (`member2_stage2/stage2_flip.py`).** Present the bar along world X with
the donor end always on the left and the receiver end always on the right:

```python
yaw = 0.0 if direction > 0 else np.pi
axis = direction * np.array([np.cos(yaw), np.sin(yaw), 0.0])  # always +X
left_point = center - 0.055 * axis + [0, 0, 0.006]
right_point = center + 0.055 * axis + [0, 0, 0.004]
```

The right arm then rotates the bar to the existing bin placement yaw using the
unchanged `place()` path. The 5.5 cm grasp offset and placement geometry are
preserved, so bin placement and `s2_end.npy` seam checks are unchanged.

**Regression guard (`tools/verify_member2.py`).** `AuditLogger` now counts any
contact between `left_*` and `right_*` robot bodies at every physics step and
`audit()` requires zero arm–arm contacts, reporting
`arm_arm_collision_free`, `arm_arm_contact_steps`,
`arm_arm_max_penetration_mm`, and `arm_arm_contact_pairs`.

**Verification (fallback RGB-D perception, noise + filter enabled).**

| Check | Result |
|---|---|
| Stage 2 reset seeds 101, 202, 303, 404, 505 | **5/5 PASS**, `arm_arm_contact_steps = 0`, max penetration 0.0 mm |
| Stage 2 `s1_end.npy` seam seed 101 | **PASS**, zero arm–arm contacts |
| Stage 3 reset seeds 101, 202 | **2/2 PASS**, zero arm–arm contacts |
| `tools/test_member2.py` | 5/5 tests OK |

## 9. Runtime motion-control collision safety layer

In addition to the geometric Step 3 handover fix, the shared motion-control
stack now contains a runtime arm–arm safety layer:

* `member1_base_stage1/robot_utils.py` provides `arm_arm_contacts(model, data)`
  (and `format_arm_arm_contacts`) to detect contacts between `left_*` and
  `right_*` robot bodies at any physics step. The root-level compatibility copy
  `robot_utils.py` is kept in sync.
* `move_arm()` and `move_dual_arms()` monitor the live state after each physics
  step and abort (returning failure) if the motion starts contact-free and a new
  arm–arm contact appears.
* `stage2_flip.Motion.run()` (used by both Stage 2 and Stage 3) performs:
  1. **Preflight planning check** — the planned joint trajectory is sampled in a
     scratch `MjData` and rejected with `Stage2Failure` *before any actuator
     command is sent* if a left–right arm contact would occur;
  2. **Runtime contact monitor** — the live physics state is checked every step
     and an unexpected contact aborts the motion immediately.
  Homing/retracting motions and states that already start in contact are exempt
  so the controller can always recover to the home configuration.

Negative-control check: commanding both end-effectors to the same point is
blocked during preflight with `Collision guard blocked planned arm-arm contact`
and `sim time` remains unchanged (no colliding step executed). Positive checks:
Stage 2 reset seeds 101/202, Stage 3 reset seeds 101/202, and the full CNN
pipeline smoke test (seed 101) all pass with zero arm–arm contacts.
