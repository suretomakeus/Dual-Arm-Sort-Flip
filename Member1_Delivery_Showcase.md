# 成员 1 交付总览与结果展示（Dual-Arm Sort & Flip）

> **核心结论**：成员 1 负责的**全组底层仿真工作站、共享控制与真感知底层（`base_kit.zip`）**以及 **Stage 1（视觉抗噪滤波 + Step 1 开盖移障，`stage1_sort.py` + `s1_end.npy`）**已全部完工并验收通过。在 **2–3 cm 深度高斯噪点 + 1.0–1.5 秒相机黑屏**下，左臂自动识别并掀开顶部箱盖 `obj_lid` 移至 `zone_handover` 连续 5 次 **5/5（100% 成功，落点误差仅 0.1–0.5 cm）**，关滤波消融实验 **0/3（0% 失败）**。

---

## 一、成员 1 完成的全部工作内容

### 1. 双臂物流工作站场景建模（`assets/scene.xml` + `assets/build_scene.py`）
- **双臂标准底座搭建**：基于 DeepMind 官方 `mujoco_menagerie` 的 6-DoF UR5e 与 Robotiq 2F-85，用 MuJoCo 4.1 `MjSpec.attach()` 程序化拼装并自动添加 `left_` / `right_` 前缀；两台手臂固定在工作台左右钢制底座上，间距 **`1.08 m`**（`x = ±0.54 m`），中间留出充足的双臂协作重叠区。
- **顶部相机支架与写实渲染**：工作台后方设铝型材龙门架，在距桌面 **`1.20 m`**（`z = 1.95 m`）处挂载 RealSense D435i 外壳与俯视 RGB-D 相机 `overhead_cam`（`fovy = 56°`）；桌面与包裹均配程序化木纹、瓦楞纸、条码与朝向贴图，并开启双光源实时阴影（`castshadow="true"`）。
- **5 个刚体物体与契约命名**：严格对齐执行手册 3.2 节，全部带 `<freejoint/>` 与高摩擦参数（`1.2 0.01 0.001`）：
  - `obj_lid`：40×30×1.5 cm 加强筋平板箱盖 + 顶部 2.4×9.6×4.0 cm 红色防滑提手（0.25 kg，无卡扣不卡死）
  - `obj_cylinder`：圆柱（r=3 cm, h=8 cm, 0.25 kg）
  - `obj_bar`：长条块（16×4×4 cm, 0.30 kg）
  - `obj_bigbox`：待翻转大包裹（24×16×8 cm, **1.80 kg**，配条码与顶面黄黑 `"THIS SIDE UP"` 朝向标签）
  - `bin_container`：中空五面收纳箱（40×30×12 cm，壁厚 **1.5 cm**，0.50 kg）
  - 末端与功能区 Site：`left_ee`、`right_ee`、`zone_handover`、`zone_shipping`；夹爪执行器：`left_gripper`、`right_gripper`。

### 2. 公共控制底层与全流程真感知兜底（`robot_utils.py`）
- **高精度双臂 IK 控制**：`move_arm()`、`move_dual_arms()` 采用 `mink` QP-IK（`FrameTask` + `PostureTask` + 非臂自由度 `DampingTask`）加阻尼最小二乘（DLS）自动兜底，结合余弦轨迹插值与 `data.qfrc_bias` 实时重力前馈补偿（消除重负载 PD 下垂），并在每一步 `mj_step` 自动挂钩 `logger.log(...)`。
- **夹爪与归位封装**：`set_gripper(arm, open_ratio)` 控制夹爪开合与力学稳定；`go_home()` 将双臂平滑收回外侧高抬安全待机位并全张开夹爪，确保顶部相机视野无遮挡。
- **全流程真感知兜底接口**：内置 `capture_rgbd()`、`pixel_to_world()` 与 `fallback_perceive()`，仅凭 `overhead_cam` 的 RGB + 深度图反投影识别全部 5 个物体（含 `obj_lid` 提手中心与朝向 `yaw`、`obj_bigbox` 反扣判定 `is_flipped`），零偷读 `data.xpos`，供 1/2/3 号开发期直接使用（总装时可一键替换为 4 号小 CNN）。
- **3 个并行开发存档点**：`reset_for_stage(model, data, 1/2/3)` 全程用 `mj_name2id` 动态查询关节地址，无硬编码下标，分别解锁 Stage 1（随机位置/角度 + `lid_on_bin`/`lid_on_bigbox` 随机堆叠 + 50% 大包裹反扣）、Stage 2（箱盖已在中转区、其余 ±5 cm 随机偏移）和 Stage 3（物体在箱内放歪、箱盖在中转区待封盖）。

### 3. Stage 1：视觉抗噪滤波与 Step 1 开盖移障（`stage1_sort.py` + `s1_end.npy`）
- **干扰 1 注入**：按 `config["enable_noise"]` 对俯视深度图叠加 $\sigma = 2\text{--}3\text{ cm}$ 高斯噪声与像素抖动，并按伯努利分布触发 **1.0–1.5 秒** 全黑屏丢帧（图像与深度全 0）。
- **3D 卡尔曼滤波抗干扰**：`SimpleKalmanFilter3D` 对有效带噪帧做卡尔曼加权平滑（带 12 cm 异常值门控）并做提手朝向圆平均；黑屏丢帧期间跳过观测更新、沿用收敛后的稳定估计值 $\hat{x}$，稳定穿越 1.0–1.5 s 黑屏；`config["enable_filter"]=False` 时直接输出原始观测，支持清晰消融对比。
- **门字形开盖与接缝存档**：左臂自动将夹爪开合轴对齐至垂直于 2.4 cm 窄提手，执行“悬停 → 垂直下探 → 夹紧 → 垂直抬起 → 平移摆正 → 下放松爪 → 撤离 → `go_home()`”轨迹将 `obj_lid` 平稳放入 `zone_handover`，并导出真实接缝状态快照 `s1_end.npy`。

---

## 二、最终可视化结果展示

### 1. 双臂工作站 3/4 视角（1.08 m 底座间距 + 1.20 m 顶部相机龙门架 + `obj_lid`）
![双臂工作站 3/4 视角](outputs/scene_demo.png)

### 2. 顶部相机 `overhead_cam` 实时检测与顶层箱盖 `[TOP]` 判定
![顶部相机实时检测](outputs/stage1_perception_annotated.png)

### 3. Step 1 开盖移障前后对比（箱盖摆正至中转区 + 箱口敞开 + 双臂归位）
![Stage 1 开盖前后对比图](outputs/stage1_before_after.png)

### 4. 3D 卡尔曼滤波抗 2–3 cm 噪点与穿越 1.4 s 相机黑屏曲线
![卡尔曼滤波抗噪与黑屏曲线](outputs/stage1_kalman_plot.png)

> 动态效果可直接播放同目录下的演示视频：[`outputs/stage1_demo.mp4`](outputs/stage1_demo.mp4)（`960×720`, 30 fps, 14.2 s，含实时 HUD 字幕与右下角顶部相机黑屏画中画）。

---

## 三、实测验收数据（`python verify_member1.py`）

### 1. 底盘与 `fallback_perceive()` 干净帧精度

| 检查项 | 实测指标 | 结果 |
| :--- | :--- | :--- |
| 场景编译与契约命名 | `nq=63, nv=58, nu=14, nbody=49`，纯相对路径 | **通过** |
| 干净帧 3D 反投影误差 | `obj_lid`: **0.1–0.8 mm** / `obj_bar`: **0.4–0.6 mm** / `obj_cylinder`: **1.8–2.0 mm** / `bin_container`: **2.6–15.3 mm** | **毫米级** |
| 单臂 / 双臂 IK 精度 | 单臂 **6.7 mm**；双臂左 **0.9 mm** / 右 **10.5 mm** | **通过** |

### 2. Stage 1 连续 5 次随机实测 vs 消融实验 A

| 实验组 | 轮次 / 随机种子 | 堆叠模式 | 大包裹反扣 | 实际黑屏时长 | 滤波误差 | 中转区落点误差 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **完整版** (`enable_filter=True`) | Trial 1 (`seed=101`) | `lid_on_bin` | 否 | **1.42 s** | 5.1 mm | **0.5 cm** | **PASS** |
| **完整版** (`enable_filter=True`) | Trial 2 (`seed=202`) | `lid_on_bin` | 否 | **1.42 s** | 9.9 mm | **0.4 cm** | **PASS** |
| **完整版** (`enable_filter=True`) | Trial 3 (`seed=303`) | `lid_on_bigbox` | **是 (180°)** | **1.12 s** | 9.5 mm | **0.3 cm** | **PASS** |
| **完整版** (`enable_filter=True`) | Trial 4 (`seed=404`) | `lid_on_bigbox` | **是 (180°)** | **1.32 s** | 10.8 mm | **0.1 cm** | **PASS** |
| **完整版** (`enable_filter=True`) | Trial 5 (`seed=505`) | `lid_on_bin` | **是 (180°)** | **1.27 s** | 5.8 mm | **0.5 cm** | **PASS** |
| **消融组 A** (`enable_filter=False`) | Trial 1–3 (`101/202/303`) | 混合 | 混合 | **1.12–1.42 s** | 黑屏丢目标 | — | **0/3 FAIL** |

---

## 四、队友快速对接指引

- 底盘接口说明与英文报告素材：[`HANDOFF_BASE.md`](HANDOFF_BASE.md)
- Stage 1 接口、真实接缝 `s1_end.npy` 状态说明与英文报告素材：[`HANDOFF_S1.md`](HANDOFF_S1.md)
- 依赖版本清单（Python 3.13.17 验证）：[`requirements_member1.txt`](requirements_member1.txt)
- 本地一键预览与复现：
  ```bash
  pip install -r requirements_member1.txt
  python -m mujoco.viewer --mjcf=assets/scene.xml   # 3D 交互查看场景
  python verify_member1.py                          # 复现底盘检查 + 5次测试 + 消融实验
  ```
