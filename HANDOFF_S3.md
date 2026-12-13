# 成员 3 交接单 · Steps 5–7

在仓库根目录运行。开发与验证使用成员 1 的场景、控制与感知工具，以及成员 2 交接包中的代码和 `s2_end.npy`。文件指纹见 `outputs/stage3/sha256.txt`。未修改前两段，也未核对远端最新分支。

## 1. 交付文件

| 文件 | 用途 |
|---|---|
| `stage3_pack.py` | 右手推齐、左手扶箱与右手封盖、双臂出货与一次闭环恢复 |
| `slip_detector.py`、`weights/slip_clf.pkl` | 干扰、传感器滑窗、随机森林及固定阈值 |
| `train_slip.py` | 从 MuJoCo 重新采样并训练，覆盖本地同名权重与训练记录 |
| `verify_member3.py`、`summarize_stage3.py`、`test_member3.py` | 物理验收、汇总、回归测试 |
| `record_stage3_demo.py` | 从接缝种子 202 重新运行并渲染 2× 视频，需系统 FFmpeg |
| `outputs/stage3/` | 训练数据、混淆矩阵、逐次验收 JSON、轨迹 CSV、汇总和校验值。视频单独提供 |

## 2. 依赖与运行环境

使用 Python 3.13。实测 Linux、CPython 3.13.5、MuJoCo 4.1.0、NumPy 2.5.5、SciPy 1.18.1、opencv-python-headless 5.1.0.95、scikit-learn 1.10.0。无显示器的 Linux 测试使用 `MUJOCO_GL=egl`，需要可用的 EGL 驱动。Windows 默认可直接运行。

- 已装好成员 1 环境时，只需执行 `python -m pip install -r requirements_member3.txt`。新增 scikit-learn，建议沿用训练版本。仅加载可信来源的 pickle。
- 独立复现包可在新的虚拟环境中执行 `python -m pip install -r requirements_stage3_standalone.txt`。这是第三段的最小依赖集。不要同时安装两种 OpenCV 发行包。
- 第三段复用了 `stage2_flip.py` 的 `_Stage2`、`Motion`、`solve`、`Stage2Failure`，并依赖 `stage1_sort.py` 和 `robot_utils.py`。合并时需保留这些实现。运行不需要前两段的演示视频。
- 复现演示可执行 `python record_stage3_demo.py`，生成 `outputs/stage3/stage3_demo.mp4`。成片只用于展示，仿真中由实时控制器完成动作。

## 3. 入口与开关

独立加载成员 2 的存档可用以下代码。总装时直接使用第二段成功返回的 model、data、logger 和 config，跳过建模与加载存档两行。

```python
import robot_utils as ru
from stage2_flip import load_checkpoint
from stage3_pack import run_stage3

model, data = ru.load_scene()
load_checkpoint(model, data, "s2_end.npy")
logger = ru.CSVStepLogger(model, log_every=10)
config = dict(seed=202, enable_noise=True, enable_filter=True, enable_drop=True,
              enable_recovery=True, use_ml_slip=True, stage3_metrics={})
ok, message = run_stage3(model, data, logger, config, ru.fallback_perceive)
print(ok, message, config["stage3_metrics"])
logger.save_csv("outputs/stage3/my_run.csv")
```

- 五个布尔开关默认均开启。前两个沿用成员 2 的 RGB-D 扰动与滤波。关闭 `enable_drop` 保留检测但不注入摩擦变化。关闭 `enable_recovery` 仍记录报警，不执行重抓。关闭 `use_ml_slip` 则仅用固定夹宽阈值，无需权重。
- `seed` 控制视觉干扰与降摩擦时刻。`stage3_metrics` 可选，传入空字典后会写入接触力、干扰和报警的仿真时间、重抓状态。`slip_weights` 可指定其他相同格式的受信权重。并行测试时每个进程独立加载模型，避免共享摩擦参数。
- 视觉回调签名为 `perceive_fn(rgb, depth, cam_info)`。俯视相机 640×480，世界坐标单位为米。需识别收纳箱、圆柱、长条和箱盖，尤其是**盖好后的红色提手**。`obj_lid.pos` 为提手抓取中心，`yaw` 是盖板绕 Z 的弧度角，与成员 1 相同。开箱时在检测框附近用箱沿深度轮廓细化中心和角度。盖好后箱壁被遮挡，沿用箱沿朝向，用提手中心加 3 mm 的 Y 向补偿估计箱心，实际起吊还需两侧指垫接触箱壁。
- 日志沿用 13 列格式，双臂段目标是规划中点，单手到中点的距离含半个夹持间距。画出货落点误差时采用 JSON 的 `xy_error_m`。HUD 可用 `SLIP_DISTURBANCE`、`Safe lowering`、`Regrasp` 标出关键片段。

## 4. 自测与证据

```bash
python -m unittest -v test_member3
python verify_member3.py --source seam --seeds 202
python verify_member3.py --source reset
python verify_member3.py --source seam --modes full no_recovery threshold clean
python summarize_stage3.py
```

默认串行。机器有足够内存时可加 `--jobs 2`。测试会覆盖对应的逐次结果，可通过 `--out` 指定其他目录。全组默认种子均为 101、202、303、404、505，全部打开视觉噪声与滤波。每次接缝试验均从同一个存档开始，变化的是干扰。随机组每次重新生成箱内布局。

| 开局 | 实验 | 通过数 | 报警次数 | 平均报警延迟 | 平均落点误差 |
|---|---|---:|---:|---:|---:|
| 随机重置 | 随机森林与恢复 | 5/5 | 5/5 | 22.0 ms | 4.53 mm |
| 真实接缝 | 随机森林与恢复 | 5/5 | 5/5 | 24.4 ms | 4.96 mm |
| 真实接缝 | 报警后不恢复 | 0/5 | 5/5 | 24.4 ms | 259.98 mm |
| 真实接缝 | 固定阈值与恢复 | 5/5 | 5/5 | 38.8 ms | 4.78 mm |
| 真实接缝 | 不降摩擦，保留视觉噪声 | 5/5 | 0/5 | — | 1.75 mm |

计时从摩擦开始下降到第二次连续阳性。落点误差为全部试次结束时箱心与出货目标的水平距离。真实接缝中长条沿箱体局部 Y 方向平均移动约 45.9 mm，箱底离桌的峰值高度平均为 51.8 mm。关闭恢复后仍监测到打滑，双侧箱壁接触丢失，控制器中止搬运。两个检测器在这 5 次配对试验中均完成重抓，随机森林平均提前 14.4 ms 报警。样本量不足以推断它的送达率更高。详见 `outputs/stage3/trials.csv`。

验收同时检查接触、盖板、离桌、落点、箱内三件货物范围及正立、归位、摩擦还原。接缝组另查长条中心距箱心的局部 Y 偏移在 40–59 mm。随机组的圆柱常已贴近箱角，检查指垫接触与货物稳定，不要求最小移动量。送达容差为水平 25 mm，盖板和箱体中心的水平偏差需小于 15 mm。恢复组还要求发生干扰后报警、放回桌面、重抓。失败场景也保留在汇总中。

### 分类器

运行 `python train_slip.py --jobs 2` 可重新生成 `weights/slip_clf.pkl`、`outputs/stage3/training.csv` 和 `training.json`。使用 6 个实际抓起后的仿真状态，每个状态分出 30 条随机时长和采样时刻不同的搬运片段，共 180 个滑窗，正常和滑动各 90 个。相同起始状态的片段相关，不能解读成 180 次独立全流程。

采集时仅离线标注器比较箱体与双手中点的相对高度，20–46 ms 内下降超过 0.15 mm 记为打滑。控制器不读取物体真值，模型输入也不含干扰开关、时刻、仿真标签或物体坐标。每 4 个物理步取一次样，6 个样本覆盖 40 ms。特征为夹宽极差、关节执行器力矩极差、左右对应关节力矩差的极差、两手速度差峰值与竖直速度峰值。随机森林含 32 棵树，最大深度 5，叶节点最少 2 个样本。基线只检查夹宽极差是否超过 0.10 mm。在线连续两个窗口阳性才触发恢复。

按起始场景分组，接缝和 101、202、404、505 共 150 个窗口训练，种子 42 的 30 个窗口留出评估。混淆矩阵按行记录真值，按列记录预测，均按正常、打滑排序。

| 检测器 | TN | FP | FN | TP | 准确率 | 打滑召回率 |
|---|---:|---:|---:|---:|---:|---:|
| 随机森林 | 15 | 0 | 0 | 15 | 100% | 100% |
| 固定阈值 | 15 | 0 | 4 | 11 | 86.7% | 73.3% |

留出数据只覆盖一个起始场景，采样窗口围绕干扰时刻。离线单窗结果不等于全程连续检测效果。部分在线试验与训练共用初始布局，以上数字不能证明在新场景中的泛化优势。

## 5. 接缝与限制

- Step 5 按视觉识别的布局选取推齐对象。真实接缝中左侧为圆柱，右臂用指垫侧面推长条靠近端壁。独立重置中圆柱在右侧，沿最近端壁方向轻推。若重置时箱盖部分压在箱沿下，先拉开，再重新定位。指垫法向力指数平滑系数为 0.18，长条和圆柱分别在平滑值超过 35 N 和 22 N 时停止，瞬时读数超过 65 N 也会撤回。这些是停止条件，单步接触峰值可能超过阈值。两手末端间距低于 125 mm 时中止动作。
- Step 6 左手倾斜抵住箱壁并保持关节目标，右手夹住提手，抬高、转正、平移、放下。Step 7 双腕各内倾约 16°，用同一时间参数控制两臂，首次搬运目标间距 420 mm，重抓 418 mm。全程只通过执行器移动机械臂，不焊接或改写物体位姿。
- 首次水平搬运时刻服从 U(0.2T, 0.8T)。8 个高优先级指垫碰撞几何的滑动摩擦系数降至原来的 25%，持续 0.5 s，退出时也会还原。报警后制动下放、松开、撤离、重新拍摄，再夹紧出货。每次最多一次恢复。二次搬运只监测真实箱壁接触，连续 40 ms 丢失接触即停止，不再次注入干扰。
- 交接状态为箱子与三件物品在出货区、盖板就位、双臂回到 HOME。目标来自 `zone_shipping`，本场景箱体中心预期约为 (0, −0.370, 0.810) m，盖板中心约为 (0, −0.370, 0.877) m。若盖板严重滑移，提手不能可靠代表箱心。
- 数据来自附件所带的 `fallback_perceive`。成员 4 替换 CNN 后须复测。指垫力和位置容差只针对当前 MuJoCo 模型，未做实机验证。

## 6. 英文方法要点

以下七句供组员理解方法和准备答辩。按课程要求，英文报告须自行改写，视频须真人配音。

The right gripper nudges the visible item toward an end wall and stops when the contact force exceeds a limit.
The left hand braces the bin while the right hand aligns the lid by its handle.
Both arms follow a synchronized path, and the controller checks that the finger pads touch the bin walls.
We reduce fingertip friction by 75% for half a second at a random point in the middle 60% of the transfer.
A random forest uses 40 ms windows of gripper width, actuator torque and end-effector velocity.
Two consecutive positive predictions trigger a controlled set-down, a new visual estimate and one regrasp.
A displaced lid can bias the estimated bin center, so the evaluation checks the final positions of both bodies separately.
