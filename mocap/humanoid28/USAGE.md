# Humanoid28 Mocap 数据使用说明（临时）

> 面向下游（DeepMimic 复现 / RSI / 奖励构造）的快速上手。
> 格式契约详见 `clip/CORECLIP28_SPEC.md`，npz 字段详见
> `data/core/README.md`。

## 有什么

| 层 | 路径 | 说明 |
|---|---|---|
| PHC bundle | `mocap/humanoid28/phc/combatbench_core_v1.pkl` | 172 条 30fps 运动学 retarget 结果（GMR/mink IK），canonical 交换格式 |
| CoreClip npz | `mocap/humanoid28/data/core/*.npz` | 172 条 **30Hz** sim 原生状态序列，`set_core_state` 直接可喂 |
| 视频 | `mocap/humanoid28/data/core/videos/` | 真 env（battle_humanoid28.xml）运动学回放，审片用 |
| manifest | `mocap/humanoid28/phc/manifest.json` | dof_names/dof_axis/关键点名单/质量分级 |

形态：MimicKit DeepMimic 系 humanoid，28 hinge DOF + pelvis freejoint
（nq=35）。**关节字段是原始弧度，不是归一化值**——和 humanoid21
的 `joint_pos_norm` 不同，别混用。

## 怎么用

### 1. 回放 / RSI 采样

```python
from mocap.humanoid28.clip import CoreClip
from envs.humanoid28.simulator import Humanoid28Simulator

clip = CoreClip.load('mocap/humanoid28/data/core/accad_m2ma_punches_e1_jab_left.npz')

sim = Humanoid28Simulator()
sim.reset()
st = clip.state(k)                        # dict: root_pos/root_rot/
                                          # root_vel_local/root_angular_vel_local/
                                          # joint_pos/joint_vel —— 完整物理状态
sim.set_core_state({'robot_a': st})       # 任一帧当起始帧直接落位
```

每帧都是物理自洽状态（速度在 30Hz 网格差分得出），RSI 直接抽。
**采样前屏蔽坏 seed**：

```python
bad = set(clip.meta['rsi_bad_frames'])    # >0.6rad 单帧跳变 + 首尾各2帧
ok = [k for k in range(clip.T) if k not in bad]
```

### 2. 关键点（r_kp 奖励 / 摔倒判定）

```python
kp = clip.keypoint(k)      # {name: (3,)} 世界系绝对位置
names = clip.meta['keypoint_names']
# pelvis torso head right_foot left_foot right_hand left_hand
```

与 env 的 `body_xpos` 同模型同口径。DeepMimic 式 root-relative
奖励自行减根/转机体系。

### 3. 参考动作（PD 目标）

`ref_action` = `joint_pos`（弧度，`meta.ref_action_semantics =
"pd_target_rad"`）。注意 MimicKit 的扩展 action bounds 允许 PD
目标超出机械限位。

### 4. 质量过滤

```python
clip.meta['phc_quality_level']   # 'L1' 干净 / 'L1_veto' 有 veto issue
clip.meta['phc_issues']          # ['frame_jump', ...]
clip.meta['labels'], clip.meta['split']
```

分布：75 L1 / 97 L1_veto（veto 主因 frame_jump，踢腿/跑步高速段）。

## 怎么重新生成

```bash
cd /data1/mono/things/combatbench

# 1. AMASS smplx -> PHC（GMR/mink IK + 肘部 bias + 足底校准，~20min）
mocap/gmr/.venv/bin/python mocap/humanoid28/gmr/build_core.py

# 2. PHC 质量分级（写回 issues/quality_level）
mocap/gmr/.venv/bin/python mocap/humanoid28/gmr/check_phc.py \
    mocap/humanoid28/phc/combatbench_core_v1.pkl

# 3. PHC 30fps -> CoreClip 30Hz（恒等重采样 + 速度差分 + FK 关键点）
python3 -m mocap.humanoid28.clip phc2core --bundle core

# 4. 渲视频
python3 -m mocap.humanoid28.clip play-env \
    --dir mocap/humanoid28/data/core --outdir mocap/humanoid28/data/core/videos
```

清单来源：`mocap/humanoid21/gmr/build_core.py:clip_list()`（h21/h28
共用 172 条，单一事实源）。

## 坑位

- **本机 EGL 坏**——clip 包在 import 前已 pin `MUJOCO_GL=osmesa`；
  自己起 mujoco 渲染前也要保证这个变量在首次 import 前设好
- **h28 无腱约束**——h21 的 hamstring tendon 检查/约束在此形态不存在
- **PHC→CoreClip 是单向派生**——PHC 是 canonical，npz 可随时重转，
  别手改 npz
- 数据产物（phc/、data/core/*.npz、videos/）全部 gitignored，
  删了按上面四步重建即可
