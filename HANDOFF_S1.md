# HANDOFF_S1.md（成员 1 阶段 1 交接单 — Step 1 开盖移障 + 视觉抗噪）

## 1. 交付文件
- `stage1_sort.py`：阶段 1（视觉抗噪滤波 + Step 1 开盖移障）完整实现，包含 `VisualDisturbance1`（$\sigma = 2\text{--}3\text{ cm}$ 深度高斯噪声 + 伯努利 **1.0–1.5 s** 黑屏丢帧）、`SimpleKalmanFilter3D`（3D 卡尔曼滤波）与统一入口 `run_stage1()`。
- `s1_end.npy`：Stage 1 实测跑通后的真实接缝状态快照（`data.qpos`，`shape=(63,)`），供成员 2 直接加载做真实接缝联调。
- `verify_member1.py`、`record_stage1_demo.py`：一键复现底盘验证、5 次开盖实测、3 次消融实验 A 及 HUD 视频录制的脚本。
- `outputs/`：自动生成的可视化证据（`stage1_demo.mp4`、`scene_demo.png`、`stage1_perception_annotated.png`、`stage1_before_after.png`、`stage1_kalman_plot.png`、`stage1_trial1_log.csv`）。
- `HANDOFF_S1.md`：本交接说明文档。

## 2. 新增依赖
与 `HANDOFF_BASE.md` 完全一致，无新增额外 pip 包（见 `requirements_member1.txt`）。

## 3. 调用方式与支持的 config 开关
```python
import robot_utils as ru
from stage1_sort import run_stage1

model, data = ru.load_scene()
ru.reset_for_stage(model, data, stage_id=1, seed=101)
config = {
    "enable_noise": True,     # 干扰1：深度高斯噪声(sigma=2-3cm) + 伯努利1.0-1.5s黑屏丢帧
    "enable_filter": True,    # 抗干扰1：3D卡尔曼滤波平滑 + 黑屏期间跳过更新吃老本；False时直接用原始帧
    "enable_drop": True,      # 保留给阶段3
    "enable_recovery": True,  # 保留给阶段3
    "use_ml_slip": True,      # 保留给阶段3/4基线对比
}
# 成员4总装时直接把 perceive_fn 替换为训练好的小CNN接口即可：
ok, msg = run_stage1(model, data, logger=logger, config=config, perceive_fn=ru.fallback_perceive)
```
- **全流程真感知合规**：全程仅使用 `perceive_fn(rgb, depth, cam_info)` 返回的 3D 提手坐标与朝向 `yaw`，零读取 `data.xpos`；针对任意旋转角箱盖，左臂自动对齐夹爪开合轴垂直于提手窄边，掀盖后摆正放入 `zone_handover`。

## 4. 自测结果
- 自测命令：`python verify_member1.py`
- **完整版连续 5 次测试（`enable_noise=True, enable_filter=True`）**：**5 / 5（100% 成功）**，全面覆盖 `lid_on_bin`（盖在箱顶）与 `lid_on_bigbox`（压在大包裹顶上）两种随机堆叠顺序、任意提手朝向以及大包裹正放/反扣状态：
  - Trial 1 (`seed=101`, `lid_on_bin`, `flip=False`, 黑屏 **1.42 s**): **PASS** | 滤波误差 `5.1 mm` | 中转区落点误差 **`0.5 cm`**
  - Trial 2 (`seed=202`, `lid_on_bin`, `flip=False`, 黑屏 **1.42 s**): **PASS** | 滤波误差 `9.9 mm` | 中转区落点误差 **`0.4 cm`**
  - Trial 3 (`seed=303`, `lid_on_bigbox`, `flip=True`, 黑屏 **1.12 s**): **PASS** | 滤波误差 `9.5 mm` | 中转区落点误差 **`0.3 cm`**
  - Trial 4 (`seed=404`, `lid_on_bigbox`, `flip=True`, 黑屏 **1.32 s**): **PASS** | 滤波误差 `10.8 mm` | 中转区落点误差 **`0.1 cm`**
  - Trial 5 (`seed=505`, `lid_on_bin`, `flip=True`, 黑屏 **1.27 s**): **PASS** | 滤波误差 `5.8 mm` | 中转区落点误差 **`0.5 cm`**
- **消融组 A（`enable_noise=True, enable_filter=False`）**：**0 / 3（0% 成功）**——关闭卡尔曼滤波后遇 1.0–1.5 s 黑屏直接丢失目标导致任务失败。

## 5. 接缝说明（`s1_end.npy` 真实物体状态）
成员 2 可直接 `data.qpos[:] = np.load("s1_end.npy"); mujoco.mj_forward(model, data)` 无缝接入 Stage 2：
- `obj_lid`：`[0.080, -0.015, 0.757]`（已摆正平放于 `zone_handover`，提手朝上，方便成员 3 在 Step 6 右手封盖）
- `bin_container`：`[0.027, 0.334, 0.810]`（上方箱盖已彻底掀走，中空箱口完全敞开）
- `obj_cylinder`：`[0.322, 0.268, 0.790]`（桌右后侧，右臂 Step 2 直接抓取入箱左侧）
- `obj_bar`：`[-0.292, 0.291, 0.770]`（桌左后侧，左臂 Step 3 抓起空中交接给右臂）
- `obj_bigbox`：`[-0.225, -0.032, 0.790]`（桌左前侧，Step 4 双臂协同翻转入箱）
- **双臂状态**：已调用 `go_home()` 回到外收高抬待机位，左右夹爪全张开（`ctrl=0`），顶部相机无遮挡。

## 6. 报告英文素材（Stage 1: Robust RGB-D Perception, Visual Disturbance & Lid Removal）
In Stage 1 (Step 1), object 3D coordinates and lid handle orientation are estimated purely from the overhead RGB-D camera (`overhead_cam`, `640×480`, `fovy = 56°`) via pinhole depth back-projection (`p_c = [(u - c_x)d/f, -(v - c_y)d/f, -d]^T`, `p_world = R_cam p_c + t_cam`) without accessing simulator ground truth, achieving `0.1–0.8 mm` clean-frame localization error on the lid handle. Disturbance 1 emulates severe warehouse sensing degradation by injecting Gaussian depth noise (`σ_pix = 2.0 cm`, `σ_frame = 2.6 cm`), 2D registration jitter (`σ_xy = 3.5 px`), and a Bernoulli-triggered `1.0–1.5 s` camera blackout (`rgb = 0, depth = 0`). To maintain reliable perception, a lightweight 3D constant-position Kalman filter (`SimpleKalmanFilter3D`) with `12 cm` innovation gating fuses noisy frames via `K = P(P + R)^{-1}` and skips the measurement update during blackout windows while coasting on the converged estimate `x_hat`, paired with circular averaging of the handle yaw. Using the filtered pose, the left UR5e arm aligns its gripper jaws perpendicular to the `2.4 cm` handle width, lifts the `40×30 cm` lid (`obj_lid`) along a collision-free portal trajectory to `zone_handover`, and retracts cleanly via `go_home()`. Across five randomized trials spanning both stacking modes (`lid_on_bin` and `lid_on_bigbox`), random orientations, and `1.12–1.42 s` blackouts, Stage 1 achieves `100%` (`5/5`) success with `0.1–0.5 cm` placement error, whereas Ablation A (`enable_filter = False`) drops to `0%` (`0/3`) due to target loss during sensor dropout. Common unfiltered failure modes include aborted localization during blackouts or missed handle grasps caused by >2.5 cm depth bias.
