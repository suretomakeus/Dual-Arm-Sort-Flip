# 成员 2 交接单 · Steps 2–4

基于成员 1 的提交 `c5d5801`，分支为 `member2-stage2`。成员 3 可直接从仓库根目录加载 `s2_end.npy`，无需重跑前两段。

## 1. 交付文件

- `stage2_flip.py` 提供右臂圆柱入箱、空中交接、双臂翻正与装箱、归位和存档加载。
- `s2_end.npy` 保存真实接缝组首次成功试验的 `data.qpos`，对应种子 101。
- `verify_member2.py` 独立评测中间接触、最终朝向和空间位置。
- `outputs/stage2/{reset,seam}/verification.json` 保存分组结果，旁边的 CSV 每 10 个仿真步采样一次。双臂轨迹的单个目标列记录规划中点，共享日志中的最近手到中点距离包含夹持间距，不能作为单臂跟踪误差。
- [真实接缝终态俯视图](outputs/stage2/seam/s2_end_overhead.png) 与本交接单。

## 2. 依赖

沿用 `requirements_member1.txt`，无新增 pip 包。实测 Python 3.13.9、MuJoCo 4.1.0、NumPy 2.5.5、SciPy 1.18.1、opencv-python 5.1.0.95。沿用原场景、相机、关节和夹爪参数。

## 3. 调用方式

在仓库根目录、已装好依赖的 Python 环境中执行。成员 3 接续时使用以下代码，加载后不要再次 reset。

```python
import robot_utils as ru
from stage2_flip import load_checkpoint

model, data = ru.load_scene()
load_checkpoint(model, data, "s2_end.npy")
# 将 model 和 data 传给第三段
```

成员 4 串联时直接传入第一段末态。若单独复现，先用 `load_checkpoint(model, data, "s1_end.npy")` 加载。

```python
from stage2_flip import run_stage2

logger = ru.CSVStepLogger(model, log_every=10)
config = {"enable_noise": True, "enable_filter": True, "seed": 101}
ok, message = run_stage2(model, data, logger, config, ru.fallback_perceive)
if not ok:
    raise RuntimeError(message)
```

- `enable_noise` 使用成员 1 的深度、像素抖动及黑屏干扰。两项开关默认开启。`enable_filter` 控制桌沿配准、深度多帧融合及已知支撑平面修正。黑屏时保持关节并等待恢复。
- `enable_drop`、`enable_recovery`、`use_ml_slip` 留给第三段。此处不注入外力。
- 本次使用 `ru.fallback_perceive`。替换感知函数时需要保留物体名、米制世界坐标 `pos`、长条和箱盖的 `yaw`（弧度，同成员 1 约定）及大包裹 `is_flipped`。桌沿配准针对当前 640×480 俯视相机。换相机或 CNN 后需重测。
- 控制通过感知回调定位，接触反馈判断夹持。物体真值只供验收脚本评测。若长条紧贴箱壁，先在低处推开空箱。翻转前先沿桌面整理包裹，必要时重新居中箱盖。翻正后放回桌面复查，仍反扣时再试一次，再换竖直夹持搬运入箱。

## 4. 自测结果

```powershell
python verify_member2.py --mode reset --output-dir outputs/stage2/reset
python verify_member2.py --mode seam --output-dir outputs/stage2/seam
```

两组均启用噪声与滤波。随机组使用原始 `reset_for_stage(model, data, 2, seed=...)` 的偏移和朝向分布。接缝组每次加载同一个 `s1_end.npy`，只改变干扰种子。

| 开局 | 种子 | 全流程通过 | 其中需要翻转 |
| --- | --- | --- | --- |
| 随机 | 101、202、303、404、505 | 5/5 | 202、303、404，3/3 |
| 真实接缝 | 101、202、303、404、505 | 5/5 | 存档已经正放，跳过翻转 |

验收记录双臂同时接触长条和包裹时的离桌高度。反扣样本还须观察到双臂接触下包裹在空中转至侧立。最终按箱体局部坐标检查三件物体的外包范围、左右分区、包裹正面朝上（偏差小于 15°）、箱盖到中转点的水平距离及双臂归位。结果只代表上述场景和种子。

## 5. 真实接缝

单位为米，坐标是物体中心，箱盖提手高于盖板中心。

| 物体 | X | Y | Z |
| --- | ---: | ---: | ---: |
| 箱盖 | 0.0799 | -0.0146 | 0.7575 |
| 收纳箱 | 0.0267 | 0.3344 | 0.8095 |
| 圆柱 | -0.1053 | 0.2945 | 0.8045 |
| 长条 | 0.1651 | 0.3374 | 0.7845 |
| 大包裹 | 0.0312 | 0.3292 | 0.8044 |

双臂已回 HOME，夹爪张开。存档只含关节位置，加载函数会清除速度、更新正向运动学并初始化重力补偿。实际场景中圆柱在左、包裹居中且标签朝上、长条在右。后续动作仍应使用实时感知。

## 6. 英文方法要点（供成员 5 人工改写）

The controller obtains object locations from overhead RGB-D detections.
Table edges provide registration references for averaging six valid depth frames under noise.
The donor releases the bar after both receiver pads make contact.
A damped least-squares solver generates joint waypoints for both arms, with a shared time parameter for coordinated motion.
For an inverted parcel, opposing fingertips compress its sides, lift it and roll it through 180 degrees about a horizontal axis.
The controller checks the label again before changing grasp for transport.
A narrow gap beside the bin can obstruct bar pickup, and yellow shipping stripes can confuse the label detector.
The controller addresses these cases by moving the empty bin when needed and masking table-height pixels in the fallback detector.
