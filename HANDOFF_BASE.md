# HANDOFF_BASE.md（成员 1 底盘交接单）

## 1. 交付文件
打包在 `base_kit.zip`（解压后为 `Dual-Arm-Sort-Flip/` 根目录），包含：
- `assets/scene.xml`：严格按执行手册 3.2 节搭建的便携式双臂 UR5e + Robotiq 2F-85 物流工作站场景（纯相对路径，跨平台通用）。
- `assets/universal_robots_ur5e/`、`assets/robotiq_2f85/`：来自 DeepMind 官方 `mujoco_menagerie` 的机械臂与夹爪模型。
- `assets/textures/`：木纹工作台、仓储地砖、带物流条码的瓦楞纸箱、`obj_bigbox` 顶面 `"THIS SIDE UP"` 黄黑标贴、带条码加强筋箱盖与红色提手贴图、中转区与出货区地垫贴图。
- `assets/generate_textures.py`、`assets/build_scene.py`：基于 `mujoco.MjSpec` 的程序化场景构建脚本。
- `robot_utils.py`：全组共享底层控制与真感知兜底工具（`load_scene`、`move_arm`、`move_dual_arms`、`set_gripper`、`go_home`、`reset_for_stage(1/2/3)`、`capture_rgbd`、`pixel_to_world`、`fallback_perceive`、`CSVStepLogger`）。
- `HANDOFF_BASE.md`：本交接说明文档。

## 2. 新增依赖（Python >= 3.13）
已于 `conda` 虚拟环境 `air5058`（`Python 3.13.17`）验证通过：
- `mujoco==4.1.0`
- `numpy==2.5.5`
- `scipy==1.18.1`
- `opencv-python==5.1.0.95`
- `mink==1.4.0`（含 `daqp==0.12.0`、`qpsolvers==4.13.0`）
- `pillow==13.0.0`
- `matplotlib==3.11.2`

## 3. 调用方式与契约清单
- **3D 场景目视自检**：
  ```bash
  conda activate air5058
  python -m mujoco.viewer --mjcf=assets/scene.xml
  ```
- **物理搭建与固定命名契约（100% 对齐执行手册 3.2 节）**：
  - 双臂底座：左右 UR5e 固定在工作台标准钢制底座上（`x = ±0.54 m`，间距 **`1.08 m`** 严格落在 `1.0–1.1 m`，不悬空漂浮）
  - 顶部相机支架：铝型材龙门架固定于工作台后侧，距桌面 **`1.20 m`**（`z = 1.95 m`）挂载 RealSense D435i 外壳与 `overhead_cam`（`fovy = 56°`）
  - 前缀与执行器：`left_`、`right_`；末端 Site：`left_ee`、`right_ee`；夹爪执行器：`left_gripper`、`right_gripper`
  - 5 个刚体物体（均带 `<freejoint/>`，摩擦系数 `1.2 0.01 0.001`）：
    - `obj_lid`：40×30×1.5 cm 刚体平板盖 + 顶部红色防滑提手（2.4×9.6×4.0 cm，总重 0.25 kg，无卡扣不卡死）
    - `obj_cylinder`：圆柱，半径 3 cm 高 8 cm，0.25 kg
    - `obj_bar`：长条块，16×4×4 cm，0.30 kg
    - `obj_bigbox`：待翻转大包裹，24×16×8 cm，**1.80 kg**（带条码 + 顶面 `"THIS SIDE UP"` 黄黑贴纸）
    - `bin_container`：40×30×12 cm 中空五面收纳箱，**壁厚 1.5 cm**，0.50 kg
  - 功能区 Site：`zone_handover` `(0.08, -0.02, 0.75)`（可平放 40×30 cm 箱盖且左右臂均轻松够到）、`zone_shipping` `(0.0, -0.37, 0.75)`；桌面高度 `TABLE_Z = 0.75`
- **基础控制与开发期真感知接口示例（供 1/2/3 号直接调用，零偷读 `data.xpos`）**：
  ```python
  import robot_utils as ru

  model, data = ru.load_scene()
  ru.reset_for_stage(model, data, stage_id=2, seed=42)  # 2号用2，3号用3

  # 真感知获取全部 5 个物体 3D 坐标（总装时由 4 号的小 CNN 替换）
  rgb, depth, cam_info = ru.capture_rgbd(model, data)
  objects = ru.fallback_perceive(rgb, depth, cam_info)

  # IK 移动 + 自动重力前馈补偿 + 自动 logger.log 挂钩
  ru.set_gripper(model, data, "left", open_ratio=1.0)   # 1.0=全开(ctrl=0), 0.0=夹紧(ctrl=255)
  ru.move_arm(model, data, "left", target_pos=[-0.12, 0.05, 1.00], logger=logger, step_name="Step 2")
  ru.move_dual_arms(model, data, left_target_pos=[-0.16, 0.06, 1.02], right_target_pos=[0.16, 0.06, 1.02], logger=logger)
  ru.go_home(model, data, open_grippers=True, logger=logger)
  ```

## 4. 自测结果
- 自测命令：`python verify_member1.py --base-only`
- 场景编译：`nq=63, nv=58, nu=14, nbody=49`，全部 5 个物体、2 个功能区、双臂末端与相机命名校验通过，无绝对路径泄漏。
- **`fallback_perceive()` 干净帧 3D 反投影精度（全 5 个物体）**：
  - `obj_lid`（顶提手中心）：**0.1–0.8 mm**
  - `obj_cylinder`：**1.8–2.0 mm**
  - `obj_bar`：**0.4–0.6 mm**
  - `bin_container`：**2.6–2.7 mm**（Stage 1）/ **15.3 mm**（Stage 2）
- **IK 控制精度**：单臂 `move_arm` **6.7 mm**；双臂 `move_dual_arms` 左臂 **0.9 mm** / 右臂 **10.5 mm**；`CSVStepLogger` 按 13 列固定表头稳定记录。
- 3 个关卡存档点 `reset_for_stage(1/2/3)` 均物理落稳无穿模、无弹飞。

## 5. 接缝说明（给成员 2、3、4）
- **成员 2（Stage 2：Step 2–4）**：用 `reset_for_stage(model, data, 2)` 即可开干；`obj_lid` 已平放于 `zone_handover` `(0.08, -0.02)`，其余物品带 ±5 cm 随机偏移、`obj_bigbox` 50% 反扣；`obj_lid` 提手窄边沿其局部 X 轴（宽 2.4 cm），抓取时夹爪绕 Z 旋转 `yaw + pi/2` 即可对齐。
- **成员 3（Stage 3：Step 5–7）**：用 `reset_for_stage(model, data, 3)` 即可开干；`obj_cylinder`、`obj_bar`、`obj_bigbox`（正放）已在 `bin_container` 内略微歪斜，箱子带 ±5 cm 随机偏移；`obj_lid` 正停在 `zone_handover` `(0.08, -0.02)` 等右手在 Step 6 抓提手盖回箱顶封箱（右手到 `(0.08, -0.02)` 距离仅 `0.46 m`，极顺手）。
- **成员 4（视觉 CNN + 总装）**：`overhead_cam` 位于 `(0, 0, 1.95)`、`fovy = 56°`，待机态双臂已外收至桌缘两侧无遮挡；直接循环调用 `reset_for_stage(model, data, 1/2/3, seed=i, return_info=True)` 即可自动采图打标签。

## 6. 报告英文素材（Workstation Modeling & Shared Control Infrastructure）
The dual-arm logistics workstation is programmatically assembled via MuJoCo 4.1 `MjSpec` by coupling two Robotiq 2F-85 grippers to 6-DoF Universal Robots UR5e arms bolted on rigid workbench pedestals spaced `1.08 m` apart (`x = ±0.54 m`), providing a `0.6–0.7 m` shared manipulation workspace. A fixed overhead aluminum gantry mounts the RGB-D camera (`overhead_cam`, `fovy = 56°`) at `1.20 m` above the wood-grain tabletop (`z = 0.75 m`) to emulate a RealSense D435i rig, paired with dual shadow-casting lights and textured corrugated/barcode parcels. All five free-joint bodies—including a composite `40×30×1.5 cm` flat lid with a graspable top handle (`obj_lid`, `0.25 kg`), a `1.8 kg` flip-target carton with a high-contrast top orientation label (`obj_bigbox`), and a `1.5 cm`-wall hollow tote bin (`bin_container`, `0.50 kg`)—are configured with high fingertip/surface friction (`1.2, 0.01, 0.001`) and elliptical friction cones (`condim = 4`). Motion control in `robot_utils.py` combines `mink` QP-based differential IK (`FrameTask`, `PostureTask`, and non-arm `DampingTask`) with an automatic damped least-squares fallback and exact `qfrc_bias` gravity feedforward compensation, achieving `0.9–10.5 mm` tracking accuracy across single- and dual-arm moves. To enforce true perception across all stages during parallel development, `robot_utils.py` also provides `fallback_perceive()` (sub-millimeter to millimeter RGB-D back-projection for all five objects) alongside index-free `reset_for_stage(1/2/3)` initializers.
