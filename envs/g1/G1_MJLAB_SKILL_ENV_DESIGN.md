# G1 MJLab Skill Environment 设计文档

> 状态：设计已批准；base environment 已实现并通过验收
> 文档版本：`g1-skill-env-design-v1`
> 依赖规范：`G1_OBSERVATION_V1.md`、`DATASPEC.md`、`MJLAB_COMBAT_DESIGN_PLAN.md`  
> 目标：设计一个**非战斗、无围栏、单机器人**的 G1 技能训练环境，用于分阶段训练中的基础技能学习。

---

## 1. 目标和定位

G1 Skill Environment 是 G1 Combat Environment 的训练配套环境。

它的定位不是比赛评测环境，而是：

1. 训练基础运动技能，例如站立、平衡恢复、下蹲、起身、行走、转身、跳跃、受扰恢复；
2. 训练可迁移到 combat 策略中的低层运动能力；
3. 作为分阶段训练/curriculum 的早期阶段；
4. 作为 combat 环境的动力学和本体观测对齐测试环境。

它明确不是：

- combat round evaluation 环境；
- match runner 环境；
- opponent-aware 策略训练环境；
- 通用 locomotion benchmark；
- 命令追踪任务集合的冻结定义。

---

## 2. 核心设计原则

### 2.1 动力学必须与 combat 环境一致

这是本环境存在的核心价值。

“动力学一致”定义为：

1. 同一个 MJLab Unitree G1 robot model；
2. 同一组 29 个 actuated joints；
3. 同一套 position-PD actuator 参数；
4. 同一套 `G1_ACTION_SCALE`；
5. 同一套 `use_default_offset=True` 动作语义；
6. 同一套 joint ordering；
7. 同一套 physics/control 频率；
8. 同一套 `impratio`、collision、friction、solver 相关配置；
9. 同一套 raw action contract：不 clip、不 tanh、不 squash；
10. 同一套初始 knees-bent default pose 定义。

不允许因为“训练更方便”而静默修改：

- actuator stiffness/damping；
- effort limit；
- armature；
- joint range/soft limit；
- collision condim/friction；
- action scale；
- control frequency；
- physics timestep。

如果未来为了训练修改其中任何一项，必须作为显式 experiment variant，不得称为 combat-compatible skill environment。

### 2.2 本体观测必须与 combat actor 的本体模块一致

Skill actor observation 只有本体感知，维度为 97。

它必须严格等于 combat actor v1 的前 97 维：

```text
skill_obs == combat_actor_obs_v1[0:97]
```

不是“语义近似一致”，而是索引、单位、坐标系、joint 顺序、reset 语义全部一致。

### 2.3 核心环境不包含任务 shaping

基础环境只提供：

- 单机器人物理世界；
- 动作接口；
- 本体观测；
- timeout；
- 基础 extras/metrics。

它不应该内置某个特定技能 reward，因为站立、行走、跳跃、受扰恢复等任务的 reward 不同。

任务 reward 应放在独立 skill task config 中组合，而不是写死进 base environment。

### 2.4 无围栏，但地面接触参数保持 combat 一致

环境没有 combat circular arena 的墙面和天花板。

保留一个平坦地面，地面的 contact/friction/solver 参数与 combat arena ground 一致，确保足底接触动力学尽量一致。

### 2.5 核心环境保持低决策负担

v1 不引入：

- 地形生成；
- 复杂 domain randomization；
- command curriculum；
- reference motion；
- multi-skill scheduler；
- adversarial disturbance；
- mirror transform；
- history stacking。

这些都可以作为后续训练 wrapper 或 task config。

---

## 3. 世界组成

每个 vectorized world：

```text
world
├── ground   fixed flat ground entity
└── robot    MJLab Unitree G1, floating base, 29 actuated joints
```

没有：

- arena walls；
- ceiling；
- opponent robot；
- combat damage sensor；
- HP system；
- hit detection；
- win/loss logic。

### 3.1 地面

地面应是一个简单 flat plane。

建议物理参数继承 combat arena ground：

```xml
condim="3"
friction="1.0 0.005 0.0001"
solref="0.02 1"
solimp="0.9 0.95 0.001"
```

建议单独提取为：

```text
ground_flat.xml
```

不要直接复用 `arena_circular.xml`，因为后者包含 wall/ceiling 几何。

### 3.2 机器人初始状态

核心默认初始状态：

```text
position: (0, 0, 0.76)
yaw:      0
pose:     MJLab G1 knees-bent keyframe
velocity: zero
```

与 combat robot_a/robot_b 使用同一个 knees-bent keyframe。

v1 核心环境不做初始状态随机化。训练任务可以在 event manager / reset hook 中增加：

- root xy/yaw randomization；
- joint noise；
- velocity noise；
- push disturbance；
- friction randomization。

这些不属于 base contract。

---

## 4. 物理和控制配置

必须与 combat 环境一致：

| 项目 | 值 |
|---|---:|
| physics dt | 0.005 s |
| physics frequency | 200 Hz |
| decimation | 4 |
| control dt | 0.02 s |
| control frequency | 50 Hz |
| default episode length | 30 s |
| default max control steps | 1500 |
| impratio | 10 |
| action type | joint position residual |
| action backend | MJLab `JointPositionAction` |
| action offset | default joint pose |
| action clipping | none |
| tanh/squash | none |

建议 contact resource 初值：

```python
nconmax = 160
njmax = 400
nccdmax = 160
```

理由：单机器人 contact 数通常显著低于双机器人 combat；适当降低 resource 可以减少内存和 launch 开销。`nconmax/njmax/nccdmax` 是容量配置，不是动力学参数；只要未 overflow，它们不改变仿真结果。

但在 implementation milestone 中必须通过 parallel contact stress benchmark 验证。如果 per-world contact max 接近上限，应调高，而不是允许 overflow。

---

## 5. Action contract

每个机器人动作：

```text
action.shape = (29,)
```

MJLab vectorized 环境中：

```text
action.shape = (num_envs, 29)
```

joint ordering 与 combat 环境和 `G1_OBSERVATION_V1.md` 完全一致。

语义：

```text
joint_target = default_joint_pos + action * G1_ACTION_SCALE - encoder_bias
```

动作规则与 combat v1 一致：

1. 不 clip；
2. 不 tanh；
3. 不 squash；
4. adapter/runner 只做 shape 和 finite 校验；
5. `last_applied_action` observation 等于实际送入 action manager 的 finite raw action。

---

## 6. Observation contract

### 6.1 名称和维度

建议 canonical key：

```python
obs["actor"]
```

维度：

```text
97
```

不建议使用 `actor_a`，因为环境中只有一个机器人。若后续需要兼容 combat 训练 pipeline，可以在 adapter 层 alias 成 `actor_a`，不要在本环境中维护两套 key。

### 6.2 冻结布局

| slice | 维度 | 名称 | 定义 |
|---|---:|---|---|
| `[0:3]` | 3 | `base_lin_vel` | `imu_in_pelvis` site velocimeter 线速度，body frame，m/s |
| `[3:6]` | 3 | `base_ang_vel` | `imu_in_pelvis` site gyro 角速度，body frame，rad/s |
| `[6:9]` | 3 | `projected_gravity` | 世界重力方向投影到 pelvis body frame |
| `[9:38]` | 29 | `joint_pos_rel` | `joint_pos - default_joint_pos` |
| `[38:67]` | 29 | `joint_vel` | joint velocity |
| `[67:96]` | 29 | `last_applied_action` | 当前实际 latch/执行中的 raw action |
| `[96:97]` | 1 | `base_height` | pelvis body origin 的世界 z 坐标 |

完整语义不在本文档复制定义，直接引用 `G1_OBSERVATION_V1.md` 第 4 节。

### 6.3 与 combat observation 的 parity 规则

在相同机器人状态、相同动作历史和相同 reset 条件下，必须满足：

```text
skill_obs["actor"] == combat_obs["actor_a"][0:97]
```

对 robot_b 同理，因为双方本体观测定义相同。

实现上不允许复制粘贴两套容易漂移的代码。应该把本体观测计算拆成共享 helper，例如：

```text
mjlab_combat/proprioception.py
  base_proprio_observation(entity, action_term) -> Tensor[num_envs, 97]
```

然后：

- combat `actor_a/actor_b` 调用它并拼接 arena/opponent/match；
- skill `actor` 直接返回它。

### 6.4 不包含的信息

actor 标准观测不包含：

- opponent observation；
- arena center distance/direction；
- HP；
- round remaining time；
- foot contact force；
- body contact force；
- command velocity；
- target pose；
- skill phase；
- curriculum level。

这会带来一个重要限制：**command-conditioned skill 不能在不改变 observation contract 的情况下训练。**

例如“按给定 vx/vy/yaw_rate 行走”需要 command input。v1 skill env 不提供这种输入。可以训练固定任务，例如“向前走”“保持站立”“从扰动中恢复”，因为任务目标隐含在 reward 中；但不能训练一个通用 command-following policy。

如果未来需要 command-conditioned skill，应定义新的 observation variant，例如：

```text
g1-skill-command-obs-v1 = proprio 97 + command 3
```

不要在 v1 中静默追加维度。

---

## 7. Reward 设计

### 7.1 Base environment reward

基础环境不提供任务 reward。

实现上如果 MJLab `RewardManager` 需要至少一个 term，可以定义明确的 zero placeholder：

```text
zero_reward = 0
```

它只是接口占位，不代表推荐训练目标。

### 7.2 Skill task reward 层

技能训练应在单独 task config 中组合 reward terms。建议建立可复用 reward library，而不是为每个任务复制环境。

候选 reward channels：

| channel | 方向 | 用途 |
|---|---|---|
| `alive` | 正向 | 保持 episode 存活 |
| `upright` | 正向 | 躯干/pelvis 维持竖直 |
| `base_height_track` | 正向 | 维持目标高度 |
| `base_lin_vel_track` | 正向 | 固定速度行走 |
| `base_ang_vel_track` | 正向 | 固定转身 |
| `joint_pos_track` | 正向 | 跟踪参考姿态 |
| `stand_still` | 正向 | 原地站立 |
| `fall_penalty` | 负向 | 倒地惩罚 |
| `action_rate` | 负向 | 平滑动作 |
| `joint_acc` | 负向 | 降低抖动 |
| `energy` | 负向 | 降低能耗 |
| `self_collision` | 负向 | 减少非足地碰撞 |
| `foot_slip` | 负向 | 降低脚底滑动 |
| `impact` | 负向/分析 | 控制冲击 |

这些 reward 不冻结为 base contract。每个技能实验应该明确记录：

- 使用哪些 reward terms；
- 权重；
- termination 条件；
- observation corruption；
- domain randomization。

### 7.3 与 combat transfer 的关系

技能策略不一定直接作为 combat actor 使用，因为 observation 维度不同：

```text
skill actor: 97
combat actor: 152
```

可能的使用方式包括：

1. 初始化 combat policy 的 proprio encoder/trunk；
2. 作为低层 skill controller，由 combat high-level policy 调用；
3. 在 combat actor 中只前向使用前 97 维并 zero-pad 后 55 维继续 finetune；
4. 通过 behavior cloning 把技能行为蒸馏到 combat actor。

本文档不冻结具体 transfer 方法，但要求 observation 前 97 维严格对齐，避免无谓迁移成本。

---

## 8. Termination 设计

### 8.1 Base environment

建议 base termination 只有 timeout：

```text
timeout = episode_length_s / control_dt steps
```

默认：

```text
30s / 1500 steps
```

### 8.2 不默认 fall termination

base skill env 不默认因倒地终止。

理由：

1. combat v1 也不判倒地；
2. 倒地后的恢复可能是重要技能；
3. fall termination 是训练 curriculum/shaping 决策，不是物理世界规则；
4. 某些技能，例如起身、翻滚、地面恢复，需要倒地后继续仿真。

### 8.3 无出界终止

由于本环境没有围栏和比赛边界，base env 不存在 out-of-bounds termination。机器人可以在无限平面上远离初始点；是否限制活动范围属于具体 skill task 的训练设计，不属于 base contract。

### 8.4 Skill-specific termination

具体技能 config 可以增加：

- fall termination；
- unsafe orientation termination；
- joint limit termination；
- excessive velocity termination；
- target reached early success termination；
- stuck/no-progress termination。

这些不应写进 base contract。

---

## 9. Extras / metrics contract

基础环境不需要 combat extras。

建议至少暴露：

| key | shape | 含义 |
|---|---|---|
| `base_height` | `(num_envs,)` | pelvis z |
| `base_lin_vel` | `(num_envs,3)` | 与 actor 相同的 pelvis/body frame 线速度 |
| `base_ang_vel` | `(num_envs,3)` | 与 actor 相同的 pelvis/body frame 角速度 |
| `uprightness` | `(num_envs,)` | pelvis body up vector 与世界 z 的 dot |
| `episode_time` | `(num_envs,)` | 当前 episode 时间 |
| `num_contacts` | `(num_envs,)` | 可选调试指标 |

不建议在 v1 冻结过多 metrics。训练 task 可以自行扩展。

---

## 10. Reset / randomization contract

核心 reset：

1. 机器人回到 `(0,0,0.76)`、yaw 0；
2. joints 回到 knees-bent keyframe；
3. velocity 清零；
4. `last_applied_action` 清零；
5. episode counter 清零；
6. observation deterministic/noise-free。

核心 v1 不做：

- friction randomization；
- mass randomization；
- actuator randomization；
- observation noise/bias；
- action delay；
- initial pose randomization；
- external pushes。

训练时可以显式启用 corruption/event terms，但这些属于 training variant，不属于标准 base env。

因为本环境主要面向训练，factory 默认值建议为 `auto_reset=True`；parity validation、视频录制和手动评测可以显式传 `auto_reset=False`。

---

## 11. 推荐模块结构

建议新增独立包：

```text
envs/g1/mjlab_skill/
├── __init__.py
├── env.py             # make_g1_skill_env
├── env_cfg.py         # make_g1_skill_env_cfg
├── scene_cfg.py       # ground + single robot
├── observations.py    # actor proprio observation wiring
├── rewards.py         # reusable skill reward terms,非 base contract
└── terminations.py    # timeout + optional skill terminations
```

共享代码建议：

```text
envs/g1/mjlab_combat/proprioception.py
```

或更中立地抽到：

```text
envs/g1/mjlab_common/
├── robots.py
├── proprioception.py
└── sim_config.py
```

推荐第二种，但会牵涉 combat 代码轻量 refactor。为了降低第一版风险，也可以先只提取 `proprioception.py`，robot config 少量复制后通过 parity tests 防漂移。

新增地面模型：

```text
envs/g1/ground_flat.xml
```

新增验证脚本：

```text
scripts/validate_skill_env.py
scripts/compare_skill_combat_parity.py
```

---

## 12. Parity validation 设计

这是本环境最重要的 validation。

### 12.1 Observation parity

构造对齐状态：

1. combat env 中只关注 `robot_a`；
2. 将 combat `robot_b` 移动到远处，确保它不会与 `robot_a` 接触；
3. skill env 中机器人与 combat `robot_a` 使用完全相同的 root pose、joint pos、joint vel、action history；
4. 两边输入相同 action sequence；
5. 比较：

```text
skill_obs["actor"] - combat_obs["actor_a"][0:97]
```

验收建议：

```text
max_abs_error < 1e-6
```

如果实现确实共享同一计算 helper，理论上应接近 bitwise 或浮点严格一致。

### 12.2 Dynamics parameter audit

在做 trajectory parity 前，先做结构化参数审计。以下参数必须在 skill env 和 combat env 中完全一致：

- physics timestep、decimation、control dt；
- actuator stiffness/damping/effort limit/armature；
- joint ordering、joint range、soft limit；
- `G1_ACTION_SCALE`；
- collision condim/friction/priority；
- ground friction/solref/solimp；
- default keyframe joint positions。

参数审计应精确相等，而不是误差比较。

### 12.3 Dynamics trajectory parity

在相同初始状态和相同 zero/random action sequence 下比较。combat fixture 同样应把 `robot_b` 移到远处，避免对手接触污染 parity test：

- root position；
- root quaternion；
- joint positions；
- joint velocities；
- base height；
- contact count。

建议先做 20 control steps 的 short-horizon test。由于 skill/combat 的完整 model 尺寸不同，浮点 reduction 顺序可能不同，接触运动会放大微小差异；不建议要求 bitwise equality，也不建议用 30s 长时程做 hard parity gate。初始阈值可以设为：

```text
qpos max error   < 1e-4
qvel max error   < 1e-3
root z error     < 1e-4
```

实现时应记录实际误差分布。如果误差远超阈值，优先检查 configuration mismatch，而不是简单放宽阈值。

### 12.4 Combat-negative checks

skill env 中必须确认：

- 无 opponent entity；
- 无 combat damage sensor；
- 无 HP extras；
- 无 winner/finish_reason combat extras；
- 无 wall/ceiling collision geom；
- action dim 是 29 而不是 58；
- actor obs dim 是 97 而不是 152。

### 12.5 Smoke rollouts

至少执行：

1. zero policy 100 steps；
2. random policy 100 steps；
3. `num_envs=2` parallel smoke；
4. 可选 30s zero-policy video。

检查：

- obs finite；
- reward shape `(num_envs,)`；
- terminated/time_out shape 正确；
- timeout 在 1500 steps 触发；
- 视频视角能看到机器人。

---

## 13. 与 combat 环境的明确差异

| 项目 | Combat env | Skill env |
|---|---|---|
| robots | 2 | 1 |
| action dim | 58 | 29 |
| actor obs dim | 152 | 97 |
| arena walls | 有 | 无 |
| ceiling | 有 | 无 |
| ground | circular arena ground plane | flat ground plane |
| HP/damage | 有 | 无 |
| opponent obs | 有 | 无 |
| match state | 有 | 无 |
| win/loss | 有 | 无 |
| base reward | combat zero-sum damage | zero placeholder |
| default termination | KO + timeout | timeout only |
| 主要用途 | 比赛评测/对战训练 | 技能训练/curriculum |

机器人自身动力学和控制模型必须一致；差异只允许存在于世界组成和任务语义。

---

## 14. 实现里程碑

### M1：共享 proprioception extraction

- 从 combat observation 实现中提取 97 维本体观测 helper；
- combat contract validation 继续通过；
- combat actor 152 维输出不发生变化。

### M2：flat ground + single-robot scene

- 新增 `ground_flat.xml`；
- 编译单机器人 scene；
- 确认无 wall/ceiling；
- reset/zero-step 成功。

### M3：skill env config

- action 29 维；
- `obs["actor"]` 97 维；
- timeout termination；
- zero reward placeholder；
- parallel num_envs 支持。

### M4：parity validation

- observation parity；
- short-horizon dynamics parity；
- combat-negative checks；
- 结果写入 validation summary/detail。

### M5：smoke/video/benchmark

- zero/random rollout；
- 单机器人演示视频；
- parallel throughput/contact benchmark；
- 与 combat benchmark 对比。

---

## 15. 推荐默认决策

以下是我建议直接采用的低决策负担默认项：

1. 环境名：`mjlab_skill`；
2. observation key：`obs["actor"]`；
3. observation version：`g1-skill-actor-obs-v1`；
4. obs 定义为 combat actor v1 前 97 维，不独立发明；
5. spawn：原点、yaw 0、knees-bent；
6. episode length：30s；
7. base termination：timeout only；
8. base reward：zero placeholder；
9. core 不做 randomization/corruption；
10. core 不支持 command-conditioned skill；
11. action 不 clip，与 combat 完全一致。

---

## 16. 仍需用户确认的开放问题

这些不是实现 blocker，但会影响后续训练框架设计。

### Q1：是否需要 command-conditioned locomotion skill？

如果需要“给定 vx/vy/yaw_rate 追踪”的通用运动技能，则当前“只有本体观测”不够，需要额外 command observation variant。

推荐：v1 不做；先训练固定技能。

### Q2：技能 reward 是要放在这个环境包里，还是完全放在训练实验层？

推荐：环境包提供 reward term library，但 base env 不启用；具体实验在训练层组合。

### Q3：是否需要默认 fall termination？

推荐：不要默认开启。因为 combat 不判倒地，而且倒地恢复本身是重要技能。

### Q4：迁移到 combat 时希望怎样使用 skill policy？

候选：权重初始化、低层 controller、zero-pad finetune、蒸馏。这个不影响环境实现，但会影响训练接口设计。

---

## 17. 非目标

v1 skill env 明确不做：

- opponent modeling；
- combat damage/HP；
- 围栏/出界；
- match/round runner；
- command observation；
- terrain curriculum；
- reference motion tracking framework；
- foot contact force actor observation；
- history stacking；
- mirror transform；
- action clipping；
- combat-specific actuator/collision 修改。

---

## 18. 验收标准

本环境实现后，最低验收标准为：

1. `obs["actor"]` shape 为 `(num_envs, 97)`；
2. 97 维布局与 combat actor v1 前 97 维完全一致；
3. action shape 为 `(num_envs, 29)`；
4. 无 opponent、无 wall、无 ceiling、无 HP/damage；
5. zero/random policy 能完成至少 100 steps；
6. timeout termination 正常；
7. observation parity test 通过；
8. short-horizon dynamics parity test 通过；
9. parallel `num_envs=2` smoke 通过；
10. 能录制一段单机器人演示视频。
