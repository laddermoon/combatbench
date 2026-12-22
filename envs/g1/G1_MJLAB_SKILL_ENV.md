# G1 MJLab Skill Environment 使用说明

> 状态：单机器人技能训练基础环境已实现并通过 parity/performance validation
> 代码位置：`envs/g1/mjlab_skill/`
> 共享代码：`envs/g1/mjlab_common/`
> 设计文档：`G1_MJLAB_SKILL_ENV_DESIGN.md`
> 关联规范：`G1_OBSERVATION_V1.md`、`DATASPEC.md`

---

## 1. 环境定位

G1 Skill Environment 是 G1 Combat Environment 的非战斗、单机器人、无围栏训练配套环境。

用途：

- 站立/平衡/行走/转身/起身等基础技能训练；
- 分阶段训练或 curriculum 的早期阶段；
- 验证 skill policy 与 combat 动力学、本体观测的一致性。

它不是：

- 比赛评测环境；
- combat round runner；
- command-following locomotion benchmark；
- 带 reward shaping 的完整技能任务。

---

## 2. 世界组成

每个 vectorized world：

```text
world
├── ground   flat ground
└── robot    MJLab Unitree G1, floating base, 29 actuated joints
```

明确没有：

- opponent robot；
- arena walls / ceiling；
- HP / damage；
- combat extras；
- winner / finish_reason；
- 出界或犯规逻辑。

机器人初始状态：

```text
position: (0, 0, 0.76)
yaw:      0
pose:     MJLab G1 knees-bent keyframe
velocity: zero
```

---

## 3. 接口 contract

### 3.1 Observation

```python
obs["actor"].shape == (num_envs, 97)
```

`obs["actor"]` 严格使用 `G1_OBSERVATION_V1.md` actor v1 的本体感知前 97 维：

| slice | dim | 内容 |
|---|---:|---|
| `[0:3]` | 3 | base linear velocity, pelvis body frame |
| `[3:6]` | 3 | base angular velocity, pelvis body frame |
| `[6:9]` | 3 | projected gravity |
| `[9:38]` | 29 | joint position relative to default pose |
| `[38:67]` | 29 | joint velocity |
| `[67:96]` | 29 | last applied raw action |
| `[96:97]` | 1 | base height |

parity contract：

```text
skill_obs["actor"] == combat_obs["actor_a"][0:97]
```

实现上两边都调用 `mjlab_common/proprioception.py` 的同一个 helper，不允许复制两套计算逻辑。

### 3.2 Action

```python
action.shape == (num_envs, 29)
```

动作语义与 combat 完全一致：

```text
joint_target = default_joint_pos + action * G1_ACTION_SCALE - encoder_bias
```

规则同样冻结为：

- 不 clip；
- 不 tanh；
- 不 squash；
- 只要求 shape 正确且 finite。

### 3.3 Reward

base env 返回明确的 zero placeholder reward：

```text
reward = 0
```

这不是推荐训练目标。具体技能任务应在 task config 中组合 reward terms。

### 3.4 Termination

base env 只有 timeout truncation：

```text
30 s / 1500 control steps
```

注意 MJLab 接口语义：timeout 是 truncation，因此终端 step 通常表现为：

```python
time_out=True
terminated=False
```

如果具体技能需要 fall termination、成功提前终止或安全终止，应在 task-level config 中添加。

---

## 4. 物理和控制配置

| 项目 | 值 |
|---|---:|
| physics dt | 0.005 s |
| physics frequency | 200 Hz |
| decimation | 4 |
| control dt | 0.02 s |
| control frequency | 50 Hz |
| episode length | 30 s |
| max control steps | 1500 |
| impratio | 10 |
| action backend | MJLab `JointPositionAction` |
| action clipping | none |

contact capacity 配置：

```python
nconmax = 160
njmax = 400
nccdmax = 160
```

这些是容量配置，不是动力学参数。当前 stress benchmark 中 `num_envs=256` 的 per-world contact max 为 31，远低于 160。

---

## 5. 最小使用示例

```python
import sys
sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")

import torch
from mjlab_skill import make_g1_skill_env

env = make_g1_skill_env(
    num_envs=1,
    device="cuda:0",
    seed=0,
    auto_reset=False,
)
obs, _ = env.reset()
print(obs["actor"].shape)  # torch.Size([1, 97])

action = torch.zeros((1, 29), device="cuda:0")
obs, reward, terminated, time_out, extras = env.step(action)
```

并行训练用法：

```python
env = make_g1_skill_env(
    num_envs=256,
    device="cuda:0",
    seed=0,
    auto_reset=True,
)
obs, _ = env.reset()
action = torch.zeros((256, 29), device="cuda:0")
obs, reward, terminated, time_out, extras = env.step(action)
```

---

## 6. 工具脚本

### 6.1 Contract validation

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/validate_skill_env.py \
  --device cuda:4 \
  --out runs/skill_contract_validation.json
```

检查内容：

- actor shape `(num_envs,97)`；
- reset 后 last action 清零；
- reset base height 为 0.76；
- action echo；
- reward 恒为 0；
- 20 步 zero action finite；
- 无 combat entities/extras；
- synthetic timeout truncation；
- `num_envs=2` smoke。

### 6.2 Combat parity validation

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/compare_skill_combat_parity.py \
  --device cuda:5 \
  --steps 40 \
  --out runs/skill_combat_parity.json
```

该脚本会：

1. audit 29 维 action target names/ids/scale/offset；
2. audit decimation、physics timestep、impratio；
3. 将 combat robot_a 对齐到 skill spawn；
4. 将 robot_b 移到 arena 内但无法接触 robot_a 的位置；
5. 对两边输入完全相同的动作序列；
6. 比较 97 维 observation、root state、joint state。

### 6.3 Parallel benchmark

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/benchmark_skill_parallel.py \
  --num-envs 256 \
  --steps 200 \
  --warmup-steps 20 \
  --device cuda:4 \
  --seed 7 \
  --policy random \
  --out runs/skill_parallel_benchmark/result_n256.json
```

### 6.4 Demo video

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/skill_rollout_video.py \
  --device cuda:5 \
  --steps 150 \
  --policy punch \
  --out runs/skill_demo
```

---

## 7. 当前实现边界

1. base env 没有 command input，因此不能直接训练通用 command-following policy；
2. base env 没有内置技能 reward；
3. base env 不默认判倒地；
4. 当前没有冻结 per-step extras/metrics contract；MJLab 默认 extras 主要是 log 信息；
5. 当前不是 CombatBench Humanoid21 `EnvRuntime` 接口；
6. 视频画面偏暗，但机器人和地面接触过程可见；
7. throughput benchmark 使用随机 raw actions，不包含真实神经网络 policy inference 开销。

---

## 8. 环境变更记录

详见 `G1_ENV_CHANGES.md`(权威变更表)。

- **CH-001(2026-12-18 生效)**: 手部视觉替换为与碰撞胶囊逐参数一致的胶囊
  (纯视觉,物理逐位不变;胶囊继承 visual 默认外观,与 torso 一致);
  脚底滑动摩擦 0.6 → 1.0(**物理变更**,前后 clipviz/评测指标不可直接比较,
  `G1_FOOT_MU=0.6` 可回退)。验证: `tests/verify_hand_capsule_visual.py`、
  `tests/verify_foot_friction.py`。
- **CH-002(2026-12-21 生效)**: 手部碰撞 condim 1→3(手-身体摩擦);skill 场景下
  手-地本已有摩擦,此变更对 getup 等 clip 无实质影响。`G1_HAND_CONDIM=1` 可回退。
