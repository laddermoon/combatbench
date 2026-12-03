# G1 MJLab Combat DATASPEC

> 状态：v1 implementation contract  
> 适用代码：`envs/g1/mjlab_combat/`  
> 配套观测规范：`G1_OBSERVATION_V1.md`（frozen）

本文档定义当前双 G1 combat 仿真环境的程序接口。它冻结环境输入、结构化输出、比赛状态 extras、伤害映射和终止语义；不冻结训练用 critic observation。

---

## 1. 构造接口

推荐入口：

```python
from mjlab_combat import make_g1_combat_env

env = make_g1_combat_env(
    num_envs=1,
    device="cuda:0",
    seed=0,
    render_mode="rgb_array",  # 或 None
    auto_reset=False,          # 比赛评测建议 False
)
obs, extras = env.reset()
obs, reward, terminated, time_out, extras = env.step(action)
```

`num_envs` 表示并行战斗场数。每个 world 内都有：

```text
arena
robot_a
robot_b
```

而不是把 robot_a/robot_b 拆到不同 world。

---

## 2. 固定时间与物理参数

| 名称 | 值 |
|---|---:|
| physics dt | 0.005 s |
| physics frequency | 200 Hz |
| decimation | 4 |
| control dt | 0.02 s |
| control frequency | 50 Hz |
| round duration | 30 s |
| max control steps | 1500 |
| initial HP | 100 |
| `impratio` | 10 |
| solver/contact resources | `nconmax=320`, `njmax=800`, `nccdmax=320` |

初始位置：

| entity | root position | yaw |
|---|---|---:|
| `robot_a` | `(-1, 0, 0.76)` | 0，面向 `+x` |
| `robot_b` | `(+1, 0, 0.76)` | π，面向 `-x` |

arena 为世界原点处的圆形固定场地。

---

## 3. 动作输入 contract

`env.step(action)` 接受单个拼接动作：

```python
action.shape == (num_envs, 58)
```

布局固定为 A first：

| slice | 维度 | 控制对象 |
|---|---:|---|
| `[0:29]` | 29 | `robot_a` |
| `[29:58]` | 29 | `robot_b` |

两个 29 维子动作分别进入 MJLab `JointPositionAction`：

```python
JointPositionActionCfg(
    actuator_names=(".*_joint",),
    scale=G1_ACTION_SCALE,
    use_default_offset=True,
)
```

语义：

- action 是 dimensionless raw action；
- joint order 与 `G1_OBSERVATION_V1.md` 中 29 个 joint 的顺序一致；
- `use_default_offset=True` 表示零动作对应 G1 knees-bent default pose；
- v1 正式评测不额外 clip 到 `[-1, 1]`，也不做 tanh/squash；
- adapter/runner 原样传递 policy 输出的 finite raw action，只做 shape 和 finite 校验；
- `last_applied_action` observation 反映 action manager 中实际 latch 的 raw action，因此它与 policy 实际送入环境的动作一致。

---

## 4. Observation contract

环境返回字典：

```python
obs = {
    "actor_a": Tensor[num_envs, 152],
    "actor_b": Tensor[num_envs, 152],
    "critic":  Tensor[num_envs, 339],
}
```

### 4.1 actor observations

`actor_a` 和 `actor_b` 是 frozen v1 标准观测，完整定义见：

```text
envs/g1/G1_OBSERVATION_V1.md
```

要点：

- 单帧；
- deterministic；
- noise-free；
- 双方 schema 相同；
- 无镜像变换；
- 不包含 foot contact force；
- 本体感知 97 维，其中前 96 维沿用 MJLab velocity actor 顺序，第 97 维为 `base_height`；
- arena 4 维；
- opponent 48 维；
- match state 3 维。

### 4.2 critic observation

`obs["critic"]` 当前是 **v0 privileged placeholder**，维度 339，不属于线上比赛 actor contract。

组成：

```text
actor_a(152) + actor_b(152) + privileged(35) = 339
```

privileged 包含双方 root pose/velocity、HP、damage/hit bookkeeping 和 normalized remaining time。该 schema 可在训练设计中继续修改，不影响 `g1-combat-actor-obs-v1`。

---

## 5. Reward contract

当前环境返回 MJLab 的单 scalar reward：

```python
reward.shape == (num_envs,)
```

唯一 reward term：

```python
zero_sum_damage_reward_a =
    damage_taken_by_robot_b_in_this_control_step
  - damage_taken_by_robot_a_in_this_control_step
```

因此 reward 是 **robot_a-centric zero-sum reward**：

- 正值：A 本步净占优；
- 负值：B 本步净占优；
- B 侧训练 adapter 可取负。

注意：

1. reward 不是比赛胜负本身；正式比赛评测必须优先使用 `extras["combat"]` 的 winner/HP/finish_reason；
2. damage 已按 physics substep 做时间积分，因此 reward 不再乘 control dt；
3. v1 不包含站立、姿态、能耗、靠近对手等 shaping reward。

---

## 6. 伤害规则实现

### 6.1 有效攻击部位

攻击方仅限 hand/foot collision geoms：

| 类别 | geom names |
|---|---|
| hands | `left_hand_collision`, `right_hand_collision` |
| feet | `left_foot1..7_collision`, `right_foot1..7_collision` |

左右脚各 7 个 foot collision geoms，合计每机器人 16 个 attack geoms。

### 6.2 有效受击部位

受击方仅限 head/torso collision geoms：

| 类别 | geom names | weight |
|---|---|---:|
| head | `head_collision` | 3.0 |
| torso | `torso_collision`, `pelvis_collision` | 1.0 |

### 6.3 有效伤害接触

只有以下跨机器人接触产生伤害：

```text
attacker hand/foot  <->  defender head/torso
```

以下均不产生伤害：

- self-contact；
- robot-arena contact；
- hand-hand / foot-foot；
- hand/foot 对 arm/leg；
- torso/head 作为攻击部位的撞击。

### 6.4 伤害公式

每个 physics substep 对每个有效 contact 独立积分：

```text
force = || translational contact force[:3] ||
damage = part_weight * (min(force, 1200) / 100)^2 * 0.005
```

实现使用 MuJoCo Warp `mjwarp.contact_force` 读取逐 contact force，并按显式 geom whitelist 分类；不是使用高层 ContactSensor 的聚合 force history。

HP 语义：

- HP 初始为 100；
- HP 下限 clamp 到 0；
- `damage_taken_*_total` 不 clamp，可超过 100，用于统计总承受伤害；
- 伤害按 physics substep 实时累计；
- KO 只在 control-step 边界判定。

---

## 7. Termination / truncation contract

每个 episode 是一个 round。

| 条件 | 返回 | extras finish code |
|---|---|---|
| 任一 HP <= 0 | `terminated=True` | `FINISH_KO=1` |
| 达到 1500 control steps / 30s | `time_out=True` | `FINISH_TIMEOUT=2` |
| 未结束 | both False | `FINISH_NONE=0` |

若同一 control step 同时 KO 和 timeout，KO 优先。

比赛评测建议构造环境时设置：

```python
auto_reset=False
```

这样 terminal transition 返回的是终端状态，调用方明确控制 reset。若使用默认 `auto_reset=True`，MJLab 会在 terminal step 内自动 reset，返回 observation 是新 episode 的初始观测；但 `extras["combat"]` 仍保留刚刚结束 round 的 terminal HP/winner/finish 信息。

---

## 8. `extras["combat"]` contract

每次 `step()` 后，`extras["combat"]` 包含以下 per-world tensors：

| key | shape | 含义 |
|---|---|---|
| `hp_a` | `(num_envs,)` | A 当前 HP，clamp 到 `[0,100]` |
| `hp_b` | `(num_envs,)` | B 当前 HP，clamp 到 `[0,100]` |
| `damage_taken_a` | `(num_envs,)` | A 本 round 累计承受伤害 |
| `damage_taken_b` | `(num_envs,)` | B 本 round 累计承受伤害 |
| `damage_taken_a_step` | `(num_envs,)` | A 当前 control step 承受伤害 |
| `damage_taken_b_step` | `(num_envs,)` | B 当前 control step 承受伤害 |
| `hit_count_taken_a` | `(num_envs,)` | A 累计有效 contact-substep 计数 |
| `hit_count_taken_b` | `(num_envs,)` | B 累计有效 contact-substep 计数 |
| `hit_count_taken_a_step` | `(num_envs,)` | A 当前 control step 有效 contact-substep 计数 |
| `hit_count_taken_b_step` | `(num_envs,)` | B 当前 control step 有效 contact-substep 计数 |
| `finish_reason_code` | `(num_envs,)` | 0 none / 1 KO / 2 timeout |
| `winner_code` | `(num_envs,)` | -1 ongoing / 0 draw / 1 robot_a / 2 robot_b |

`hit_count` 统计的是有效伤害 contact 在每个 physics substep 的出现次数，不是去重后的“招式次数”。

胜负规则：

- episode 未结束：`winner_code=-1`；
- KO 或 timeout 后 HP 高者胜；
- HP 差值绝对值不超过 `1e-6` 判定平局；
- 若双方同 step KO，仍按 HP 比较，通常平局。

## 8.1 单局 evaluation adapter（内部开发便捷接口，不改变环境 contract）

`mjlab_combat.evaluation.run_g1_combat_round` 是早期内部单环境评测适配器：

- policy A/B 分别接收 `(152,)` actor observation；
- policy A/B 分别返回 `(29,)` action；
- adapter 按 A-first/B-second 拼接成 `(1,58)` 环境动作；
- adapter 强制 `num_envs=1`、`auto_reset=False`；
- terminal 结果从 `extras["combat"]` 和 damage sensor 汇总到 `RoundResult`；
- 可选写出 MP4 和 per-step trace；
- adapter 不 clip、不 tanh、不 squash action；这是 v1 正式评测动作规则，而不是可配置比赛语义。

该 adapter 是内部开发便利层，不是正式参赛提交接口；正式比赛 runner 使用 `SUBMISSION_CONTRACT.md` 的批量 `infer_batch(obs, reset)` 协议。G1-native RoundRunner/MatchRunner 用法见 `G1_SUBMISSION_RUNNERS.md`。本环境不对齐 Humanoid21 `EnvRuntime`。

---

## 8.2 Kinematic replay 数据边界

正式 round/match runner 可写 `g1-combat-replay-v1` `.npz`，用于把数据生成与视频渲染分离。该文件是比赛数据/调试数据，不是环境 `step()` 返回值的一部分。

核心数组：

| array | shape | 含义 |
|---|---|---|
| `root_pose_a/b` | `(T+1,7)` | `x,y,z,qw,qx,qy,qz`，含 reset 初始帧 |
| `joint_pos_a/b` | `(T+1,29)` | control-step 边界关节位置 |
| `action_a/b` | `(T,29)` | 原样 policy action，未 clip |
| `hp_a/b` | `(T+1,)` | HP trace；match round 中包含 carry-over initial HP |
| `damage_taken_a/b` | `(T+1,)` | 当前 round 内累计伤害 |
| `terminated/time_out` | `(T,)` | 每步 terminal flags |

`meta_json` 记录 format version、control/physics dt、seed、joint names、finish/winner 等。该格式刻意不存裸 MJLab `qpos` 索引布局，也不存渲染像素；离线 renderer 可通过 root pose + joint positions 重建视觉状态。固定相机 debug replay renderer 见 `scripts/render_replay_fixed.py`。平台 broadcast camera、品牌墙面、overlay/scorebug 不属于仿真核心 contract。

---

## 9. Reset 语义

`env.reset()` 后：

- HP 恢复 100；
- damage/hit counters 清零；
- episode step counter 清零；
- `last_applied_action` 为零；
- `remaining_time_norm=1`；
- 双方回到固定 spawn pose；
- v1 无初始位置随机化。

---

## 10. 当前非目标/限制

v1 环境明确不包含：

- env 内建 match-level 状态机；多回合 orchestration 由外层 `mjlab_combat.match_runner` 负责；
- Humanoid21 `EnvRuntime` 兼容 adapter；
- 犯规、倒地判负、出界判负；
- self-play/league/training framework；
- actor observation mirror transform；
- combat-specific actuator/collision redesign；
- foot contact force actor observation；
- 高保真视觉材质、平台官方转播包装或动态转播相机。

这些限制是设计决策，不是实现遗漏。

碰撞参数注意：当前沿用 MJLab G1 `FULL_COLLISION` 配置，foot collision geoms 为 `condim=3`，其他 collision geoms 多为 `condim=1`；这与 Humanoid21 XML 中普遍 `condim=3` 的接触约束维度不完全等价，是 v1 已接受的动力学差异。
