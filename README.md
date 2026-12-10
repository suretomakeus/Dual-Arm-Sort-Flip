# Dual-Arm Sort & Flip (AIR5058)

Autonomous dual-arm **6-DoF UR5e + Robotiq 2F-85** logistics workstation in MuJoCo (`Python >= 3.13`) performing lid removal, multi-object sorting, dual-arm mid-air handover, 1.8 kg carton 180° flipping, compliant alignment, lid closing, and slip-resilient shipping under visual and physical disturbances.

![Dual-Arm Workstation](outputs/scene_demo.png)

---

## Quick Start (`Python >= 3.13`)

```bash
conda create -n air5058 python=3.13 -y
conda activate air5058
pip install -r requirements_member1.txt

# 1. Inspect the 3D dual-arm scene interactively
python -m mujoco.viewer --mjcf=assets/scene.xml

# 2. Verify base kit, fallback_perceive(), 5-trial Stage 1 & Ablation A
python verify_member1.py
```

---

## Repository Structure & Team Ownership

To avoid merge conflicts, each member owns dedicated module files while sharing the frozen contract in `assets/scene.xml` and `robot_utils.py`:

| File / Folder | Owner | Responsibility | Status |
| :--- | :--- | :--- | :--- |
| `assets/` (`scene.xml`, `build_scene.py`, textures) | Member 1 | Dual UR5e + 2F-85 workstation, gantry camera, 5 objects | Ready |
| `robot_utils.py` | Member 1 | `move_arm`, `move_dual_arms`, `set_gripper`, `go_home`, `reset_for_stage(1/2/3)`, `fallback_perceive` | Ready |
| `stage1_sort.py` + `s1_end.npy` | Member 1 | Disturbance 1 (2–3 cm depth noise + 1.0–1.5 s blackout), 3D Kalman filter, Step 1 lid removal | Ready (**5/5 PASS**, Ablation **0/3**) |
| `stage2_flip.py` + `s2_end.npy` | Member 2 | Step 2–4: cylinder placement, dual-arm bar handover, dual-arm 180° bigbox flip | In Progress |
| `slip_detector.py` + `stage3_pack.py` + `weights/slip_clf.pkl` | Member 3 | Step 5–7: compliant push-align, lid closing, dual-arm shipping + slip classifier & recovery | In Progress |
| `vision_model.py` + `main.py` + `weights/vision.pth` | Member 4 | Lightweight CNN perception (`perceive_objects`), full integration & 10-trial / ablation / baseline experiments | In Progress |
| `logger_hud.py` + `eval_plot.py` | Member 5 | Unified 13-col CSV logging, HUD overlay, trajectory / ablation / confusion matrix plots | In Progress |

---

## Handoff Docs & Demo Results

- Full Member 1 visual showcase & benchmark tables: [`Member1_Delivery_Showcase.md`](Member1_Delivery_Showcase.md)
- Base workstation & control API handoff: [`HANDOFF_BASE.md`](HANDOFF_BASE.md)
- Stage 1 perception, Kalman filter & `s1_end.npy` seam handoff: [`HANDOFF_S1.md`](HANDOFF_S1.md)
- Stage 1 HUD demo video (with 1.4 s camera blackout): [`outputs/stage1_demo.mp4`](outputs/stage1_demo.mp4)

---

## Team Git Workflow (Conflict-Free)

1. Always pull before starting work: `git pull origin main`
2. Only edit your own module files; notify the group before modifying `assets/scene.xml` or `robot_utils.py`.
3. Commit and push cleanly:
   ```bash
   git add <your_files>
   git commit -m "feat(stage2): implement dual-arm flip"
   git push origin main
   ```
