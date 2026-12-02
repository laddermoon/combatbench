# G1 Combat Benchmark（MJLab）方案与实施计划

> 类型：方案 / 计划
> 状态：v0.1，待评审
> 日期：2026-12-02
> 范围：`envs/g1`

本文档是 G1 Combat Benchmark 的 canonical 设计计划。`bootstrip.md` 保留为早期草稿笔记；后续实施以本文为准。

---

## 0. 一页结论

目标是：**参照 Humanoid21 CombatBench 的规则和 benchmark 思路，基于 MJLab / MuJoCo Warp 建立一个新的双 G1 格斗仿真环境**。

第一版不做训练，不做 self-play，不追求完全复刻 Humanoid21 的动力学；优先完成：

1. 从 `battle_circular_v2.xml` 拆出圆形竞技场 `arena_circular.xml`；
2. 在同一个 MJLab scene 中放入 `arena`、`robot_a`、`robot_b` 三个 Entity；
3. 两个 G1 使用 MJLab 已验证的 position-PD 控制；
4. 环境底层接受拼接动作 `[action_a, action_b]`，维度 `58`；
5. 环境输出结构化 observation groups：
   - `obs["actor_a"]`
   - `obs["actor_b"]`
   - `obs["critic"]`
6. 按 Humanoid21 的纯 HP 规则实现伤害、KO、超时、胜负信息；
7. 为下游训练层保留稳定的 reward channel / metrics / extras 接口。

需要明确接受的第一版偏差：

| Humanoid21 原规则/实现 | G1 Benchmark 第一版 | 说明 |
|---|---|---|
| physics 500Hz (`dt=0.002`) | physics 200Hz (`dt=0.005`) | 沿用 MJLab G1 已验证配置 |
| policy/control 20Hz | policy/control 50Hz (`decimation=4`) | 第一版先保稳定性；后续可测 `decimation=10` |
| Humanoid21 归一化目标位置 + 显式 PD/motor actuation | G1 position-PD actuator | 动力学不等价，是新 benchmark |
| Humanoid21 21 DOF | G1 29 DOF | 新动作空间 |
| Humanoid21 collision 配置 | G1 locomotion collision 配置 | 第一版不做 combat-specific collision |

这些偏差是第一版工程取舍，不否定后续做 fidelity 对齐实验。

---

## 1. 目标与非目标

### 1.1 目标

- 建立一个可并行仿真的双 G1 combat 环境。
- 保留 Humanoid21 的核心竞赛语义：纯血量、有效部位打击、KO、限时、平局。
- 使用 MJLab 的 Scene/Entity/Action/Observation/Reward/Termination 抽象。
- 形成清晰、稳定、可扩展的下游训练接口。
- 建立 spike/benchmark 证据链，避免仅凭直觉迁移。

### 1.2 非目标

第一版明确不做：

- 训练框架实现；
- self-play / league / population；
- observation/action 镜像变换；
- torque control 或 combat-specific actuator；
- 手、前臂、躯干的 `condim` 提升；
- 犯规、倒地判负、出界判负；
- 高保真贴图/视觉还原；
- humanoid21 动力学等价复刻。

这些都可以成为后续实验，但不进入 v1 定义。

---

## 2. 已冻结的关键决策

| 编号 | 决策 | 第一版结论 | 后续 revisit 触发条件 |
|---|---|---|---|
| A | benchmark 定位 | 参照 Humanoid21 建 **G1 Benchmark**，有价值的部分借鉴 | 如果需要严格复现 Humanoid21，则另开 migration 项目 |
| B | 控制模型 | 沿用 MJLab G1 position-PD control | 打击表现过软/过硬、训练不稳或联系真机控制时需要评估 torque/ actuator model |
| C | collision | 保留 G1 locomotion collision；启用完整 self-collision；A/B 全 body 可碰撞 | 推搡/缠斗明显滑、穿插、卡顿或接触成本过高时 |
| D | hit/damage 规则 | 沿用 Humanoid21 的纯 HP 打击规则 | 若 G1 接触几何导致伤害分布异常，先做几何映射修正，不轻易改规则 |
| E | episode/胜负规则 | 沿用原规则：KO/timeout/HP 判定 | 如果墙面/场地导致异常策略，再评估额外规则 |
| F | 镜像 symmetry | 第一版不做 | 做 shared-policy self-play 前必须重新设计 |
| G | 训练层 | 第一版只做环境，不管训练 | 环境 smoke/benchmark 合格后进入训练适配 |
| H | 仿真频率 | `timestep=0.005`，`decimation=4` | 接触漏检、伤害噪声或规则保真不足时测试 `dt=0.002/decimation=10` |
| I | contact/constraints 资源 | 尽量满足双 G1 contact 需求 | 以 overflow、吞吐、显存占用实测为准 |

补充冻结项：

- arena 作为 fixed non-articulated Entity，名字为 `"arena"`；
- 第一版 arena 只保留几何和 friction/contact 参数，贴图后置；
- 保留结构化 observation groups，不只输出一个大拼接 observation；
- 环境底层统一接受 `[A, B]` 拼接动作；
- 训练/评估适配层负责把 `policy_a` / `policy_b` 输出拼接成环境动作。

---

## 3. 总体架构

### 3.1 世界模型

一个 vectorized world 表示一场双人格斗：

```text
world i
├── arena        fixed non-articulated Entity
├── robot_a      Unitree G1, floating base, 29 actuated joints
└── robot_b      Unitree G1, floating base, 29 actuated joints
```

MJLab/MuJoCo Warp 并行的是多个独立 world：

```text
num_envs = 并行战斗场数
```

而不是把 robot_a/robot_b 拆成两个独立物理环境。

### 3.2 控制流

```text
policy_a(obs_a) -> action_a  (num_envs, 29)
policy_b(obs_b) -> action_b  (num_envs, 29)

adapter:
action = cat([action_a, action_b], dim=-1)  # (num_envs, 58)

env.step(action)
├── action[0:29]  -> robot_a JointPositionAction
├── action[29:58] -> robot_b JointPositionAction
├── MuJoCo position actuators / PD control
├── physics substeps: 4 × dt=0.005
├── combat damage aggregation
├── termination / reward / metrics
└── structured observations
```

### 3.3 建议代码布局

后续实施时建议采用以下布局（可按实际实现微调）：

```text
envs/g1/
├── MJLAB_COMBAT_DESIGN_PLAN.md       # 本文档
├── bootstrip.md                      # 草稿笔记，非 canonical
├── arena_circular.xml                # 从 humanoid21 拆出的竞技场
├── mjlab_combat/
│   ├── __init__.py
│   ├── env_cfg.py                    # ManagerBasedRlEnvCfg 组装入口
│   ├── scene_cfg.py                  # arena + dual G1 scene
│   ├── robots.py                     # robot_a/robot_b EntityCfg factory
│   ├── actions.py                    # 双 JointPositionAction 配置
│   ├── observations.py               # actor_a/actor_b/critic terms
│   ├── rewards.py                    # reward terms / channels
│   ├── terminations.py               # KO/timeout
│   ├── combat_state.py               # HP/damage/hit bookkeeping
│   ├── damage.py                     # 接触分类与伤害积分
│   └── metrics.py                    # winner、HP、伤害、hit events
├── spikes/
│   ├── INSTALL.md                    # 已验证依赖组合
│   ├── SPIKE_STATUS.md               # spike 状态
│   └── ...                           # 后续 spike 脚本
├── tests/
└── runs/
```

如果 custom MJLab task 注册机制要求不同布局，以 MJLab 实际插件/注册机制为准，但环境代码不应侵入 MJLab 上游源码。

---

## 4. Arena 拆分方案

### 4.1 输入

源文件：

```text
envs/humanoid21/battle_circular_v2.xml
```

输出：

```text
envs/g1/arena_circular.xml
```

### 4.2 保留内容

第一版保留：

- ground plane；
- ceiling plane；
- 24 段圆形 wall planes；
- ground/wall/ceiling 的：
  - `condim`
  - `friction`
  - `solref`
  - `solimp`
  - `priority`（如存在）
- 必要的 visual 尺寸和几何位姿。

arena 几何参数要点：

- 场地内切半径约 `3.44m`；
- ceiling 高度约 `6.10m`；
- wall 使用 plane 半空间围合圆形区域。

### 4.3 不保留内容

不迁移：

- humanoid `body_a` / `body_b`；
- humanoid default class；
- humanoid actuator；
- humanoid tendon；
- humanoid contact exclude；
- 与 humanoid mesh/texture 强绑定的资产。

texture/material 第一版可省略或用简单纯色替代。跑通物理后再恢复贴图。

### 4.4 XML 结构要求

为了适配 MJLab Entity，建议把静态几何包在一个固定 body 中：

```xml
<mujoco model="arena_circular">
  <worldbody>
    <body name="arena" pos="0 0 0">
      <geom name="ground" .../>
      <geom name="ceiling" .../>
      <geom name="wall_00" .../>
      ...
    </body>
  </worldbody>
</mujoco>
```

如果 MJLab 对 fixed entity 的 spec 处理要求不同，也可以用 `SceneCfg.spec_fn` 合入；但默认优先尝试 fixed non-articulated Entity。

### 4.5 physics option 不留在 arena 里

原 humanoid21 XML 的：

```xml
<option timestep="0.002" impratio="10" />
```

不直接照搬到 arena。MJLab 中应通过 `SimulationCfg` 显式配置：

```python
timestep = 0.005
# impratio 是否保留 10 需要单独验证
```

`impratio` 是第一版需要测试的物理参数，不应无意识继承。

---

## 5. G1 机器人与控制方案

### 5.1 机器人模型

使用 MJLab 内置 Unitree G1：

- 29 actuated joints；
- floating base；
- 使用 MJLab 已配置的电机/关节 armature/effort limit；
- 使用 `G1_FULL_COLLISION` 或等价配置，启用完整 self-collision；
- robot_a/robot_b 使用同一物理模型，保证公平。

需要单独生成两份 EntityCfg，避免共享 mutable config 造成覆盖：

```python
robot_a_cfg = make_g1_robot_cfg(...)
robot_b_cfg = make_g1_robot_cfg(...)
```

### 5.2 底层控制

沿用 MJLab G1 position-PD control：

```text
policy action -> joint position residual -> target joint position -> MuJoCo position actuator -> torque
```

概念上：

```text
q_target = q_default + action * G1_ACTION_SCALE
tau ≈ kp * (q_target - q) - kd * qdot
```

第一版不改成 torque control，不引入额外 actuator delay，不改 stiffness/damping。

### 5.3 动作接口

每个机器人 29 维，环境输入 58 维：

```text
action.shape == (num_envs, 58)
action[:, 0:29]  -> robot_a
action[:, 29:58] -> robot_b
```

顺序固定为 **A 在前，B 在后**，写入 DATASPEC 后不得随意改变。

环境内部配置两个 action terms：

```python
"robot_a_joint_pos": JointPositionActionCfg(entity_name="robot_a", ...)
"robot_b_joint_pos": JointPositionActionCfg(entity_name="robot_b", ...)
```

### 5.4 初始状态

按 Humanoid21 规则语义：

- 双方初始距离：2m；
- 相向而立；
- `robot_a` 位于 `x=-1.0`；
- `robot_b` 位于 `x=+1.0`；
- `robot_b` yaw 旋转 180°；
- 双方初始速度为 0。

G1 root 高度必须使用 G1 默认站立高度/keyframes，不可照抄 humanoid21 的 `z=1.282`。MJLab G1 的合理初始 root z 约为 `0.76~0.79`，最终以 compile 后无初始穿插、能稳定站立为准。

第一版建议：

- 不做初始姿态随机化；
- 不做倒伏初始化；
- 不做镜像 joint pose；
- 只保留小的 reset noise（如 MJLab 默认事件有必要）。

---

## 6. Combat 规则迁移方案

### 6.1 核心规则

沿用 CombatBench 规则 V1.0 的纯血量语义：

- 双方初始 HP：100；
- 有效打击减少对方 HP；
- 任一方 HP <= 0：KO，回合结束；
- 回合时长：30s；
- timeout 时 HP 高者胜；
- HP 相同为平局；
- 不判倒地；
- 不判犯规；
- 不判出界；
- 不限制缠抱、压制、地面战。

环境中的一个 episode 对应 **一个 round**。原规则中的 6 rounds/match 属于 match runner 语义，不在 v1 env 内实现。

### 6.2 有效攻击部位

只允许攻击方的：

- hand；
- foot。

G1 初版候选映射：

| 类别 | G1 geom/body 候选 |
|---|---|
| left hand attack | `left_hand_collision` |
| right hand attack | `right_hand_collision` |
| left foot attack | `left_foot*_collision` |
| right foot attack | `right_foot*_collision` |

注意：

- forearm/elbow 不算有效攻击部位；
- knee/shin 不算有效攻击部位；
- torso/head 撞击不掉血。

实施时必须建立显式 whitelist，不用模糊 substring 依赖偶然命名。

### 6.3 有效受击部位

只允许受击方：

- head；
- torso。

G1 初版候选映射：

| 类别 | G1 collision geom 候选 |
|---|---|
| head | `head_collision` |
| torso | `torso_collision`、`pelvis_collision` |

需要做一次 collision coverage audit：G1 的 waist/pelvis/torso 碰撞体是否覆盖 Humanoid21 语义中的胸、腹、腰上部、腰下部。如果存在未被 `torso_collision` / `pelvis_collision` 覆盖的腰部接触区域，需要记录差异；第一版不优先改模型。

### 6.4 有效伤害接触

一次接触造成伤害，当且仅当：

```text
attack_part(robot_x) contact target_part(robot_y)
x != y
```

以下接触不产生伤害：

- 同一机器人 self-contact；
- robot vs ground；
- robot vs wall；
- hand vs hand；
- foot vs foot；
- hand/foot vs arm/leg；
- torso/head 作为攻击方的接触。

双向接触分别结算：A 手打 B 头与 B 手打 A 躯干可以同时发生。

### 6.5 伤害公式

沿用 Humanoid21 实现：

```text
damage = part_weight × (min(force, MAX_DAMAGE_FORCE) / force_scale)^2 × dt
```

默认参数：

```text
force_scale = 100 N
MAX_DAMAGE_FORCE = 1200 N
part_weight[head] = 3.0
part_weight[torso] = 1.0
dt = physics timestep
```

第一版 `dt=0.005`。公式按真实时间积分；若接触力恒定，同样持续时间内理论总伤害与 500Hz 版本一致。但 200Hz 会降低对极短暂接触的采样分辨率，这是已接受的 v1 偏差。

### 6.6 伤害积分时机

Humanoid21 的关键语义是：

> 伤害按 physics substep 实时累计，KO 在 action-step 边界判定。

MJLab 第一版必须保留这个语义。候选实现方式：

1. 使用 ContactSensor 的 per-substep `force_history` 聚合；
2. 自定义一个 physics-step-level damage tracker；
3. 如 MJLab 原生抽象不足，再评估直接读取 MuJoCo Warp contact/force 数据。

这是本项目最重要的技术风险之一。Spike A 已确认：

- `contact.geom` 可得；
- `d.cfrc_ext` 可得；
- contact 数组中没有直接名为 `force` 的字段；
- 但 MJLab ContactSensor 声称可以提供 contact force/history。

因此必须先完成 damage spike，再实现正式 env。

### 6.7 HP 与事件状态

每个 world 至少维护：

```text
health_a: (num_envs,)
health_b: (num_envs,)
damage_taken_a: (num_envs,)
damage_taken_b: (num_envs,)
step_damage_taken_a: (num_envs,)
step_damage_taken_b: (num_envs,)
step_hit_count_a: (num_envs,)
step_hit_count_b: (num_envs,)
```

terminations/extras 至少包含：

```text
finish_reason: "ko" | "timeout"
winner: "robot_a" | "robot_b" | "draw"
loser: "robot_a" | "robot_b" | "draw"
health_a
health_b
damage_taken_a
damage_taken_b
```

MJLab termination 是 per-world done，这符合 combat episode 语义。

---

## 7. Observation 设计

### 7.1 结构化 groups

环境必须输出结构化 observation groups：

```python
obs["actor_a"]  # (num_envs, actor_obs_dim)
obs["actor_b"]  # (num_envs, actor_obs_dim)
obs["critic"]   # (num_envs, critic_obs_dim)
```

第一版可以把它们拼接用于简单 baseline，但不能在环境层丢失结构。

### 7.2 actor_a / actor_b 的设计原则

`actor_a` 和 `actor_b` 使用相同 schema，但各自从自己的视角观察世界：

- 自身 proprioception；
- opponent 相对状态；
- HP/time/arena 状态；
- 不包含只能在仿真中获得的对方 privileged 信息。

第一版不做镜像变换。`actor_b` 不需要左右交换，只需要按 B 自身坐标/实体索引计算同类特征。

### 7.3 actor 初版候选 terms

每个 actor 的候选 observation terms：

| 类别 | 内容 | 说明 |
|---|---|---|
| own joints | joint pos rel、joint vel rel | 29 + 29 |
| own base | angular velocity、projected gravity | 3 + 3 |
| action memory | last action | 29 |
| opponent root | 相对位置、相对朝向、相对速度 | 在自己 root frame 下表示 |
| opponent key bodies | 手/脚/头/躯干相对位置 | 维度待 DATASPEC 锁定 |
| arena | 到中心/墙的距离或自身 xy | 防止对场地完全无感 |
| combat state | 自己 HP、对方 HP、剩余时间 | 归一化 |
| contact summary | 可选，最近受力/被击信息 | v1 可先省略 |

具体维度在第一版实现前写入单独 `DATASPEC.md` 并冻结。

### 7.4 critic 初版候选 terms

critic 可以包含 privileged 全局信息：

- 双方完整 joint pos/vel；
- 双方 root pos/quat/lin vel/ang vel；
- 双方关键 body world pos/vel；
- 双方 HP、累计伤害、step 伤害；
- 双方接触力摘要；
- 剩余时间；
- 双方与场地中心/墙关系。

critic 不应用 actor noise。

### 7.5 observation history

第一版默认 **不启用 observation history stacking**。理由：

- 先减少维度与接口复杂度；
- G1 tracking/velocity 的默认实现也未启用 observation history；
- `joint_vel` 与 `last_action` 已提供部分动态信息。

后续若需要，可用 MJLab `ObservationTermCfg(history_length=N)` 做实验。若启用，必须注意 MJLab 是 term-major flatten ordering。

### 7.6 noise/delay

第一版只做环境，不强制实现 noise/delay。接口上保留：

- actor group 可 `enable_corruption=True`；
- critic group `enable_corruption=False`；
- encoder bias、IMU noise、delay 后续再实验。

---

## 8. Reward 与实验扩展接口

虽然第一版不训练，但环境需要为训练层留下稳定接口。

### 8.1 原则

1. 核心战斗规则和 reward shaping 分离；
2. 原子 reward terms 全部向量化，shape 为 `(num_envs,)`；
3. 默认 scalar reward 只用于兼容标准 PPO；
4. 逐项 reward 通过稳定 channel/term 名暴露；
5. 实验优先选择/加权已有 reward terms，不随意发明同名不同语义的 terms。

### 8.2 核心 combat reward channels

建议最低限度保留：

```text
damage_dealt_a
damage_dealt_b
damage_taken_a
damage_taken_b
hit_head_dealt_a/b
hit_torso_dealt_a/b
ko_win_a/b
timeout_score_a/b
```

原始纯 HP 规则下，最自然的 zero-sum scalar reward 是：

```text
combat_reward_a = damage_dealt_a - damage_taken_a
combat_reward_b = -combat_reward_a
```

这里 `damage_dealt_a` 等价于 `damage_taken_b`，命名需要在实现中避免重复累计。

### 8.3 可选 shaping channels

以下不属于核心规则，默认关闭或不计入核心胜负：

```text
action_rate
joint_limit
self_collision
energy
posture
movement
engagement
```

它们可以作为后续训练 shaping 实验，但必须在 experiment config 中显式启用。

### 8.4 实验扩展接口建议

实验不应该直接改环境内部任意字段，而应通过工厂函数组合：

```python
make_g1_combat_env_cfg(
    reward_preset="core",
    reward_weights={...},
    observation_preset="base",
    episode_length_s=30.0,
    num_envs=...,
    device=...,
)
```

长期建议建立 reward term library，实验只做：

- 选择启用哪些 terms；
- 配置权重；
- 选择是否进入 scalar aggregation；
- 选择是否作为独立 critic channel。

---

## 9. Termination 与回合语义

### 9.1 环境 termination

第一版只有两个核心 termination：

1. `ko`：任一方 HP <= 0；
2. `timeout`：达到 30s。

不做：

- fall termination；
- out-of-bounds termination；
- foul termination；
- bad orientation termination。

### 9.2 胜负判定

- KO 时：HP <= 0 的一方输，另一方胜；
- 双方同一步 KO：可判 draw，需在实现中明确；
- timeout：HP 高者胜；
- timeout 且 HP 完全相等：draw。

浮点 HP 比较要定义 tolerance，建议如 `1e-6`，并写入 DATASPEC。

### 9.3 round/match 边界

环境 episode = 单个 round。六回合 match、总分、policy 轮换、录像和排行榜属于外层 evaluation/match runner，不进入 v1 env。

---

## 10. 实施计划

### M0：依赖与工程基线锁定

**目标**：任何后续脚本都能在同一依赖环境下复现。

任务：

- 固化 `envs/g1/.venv` 依赖安装方式；
- 将 `spikes/INSTALL.md` 中已验证组合整理成可执行安装命令或 lock 文件；
- 确认 `torch==2.8.0+cu126`、`warp-lang==1.17.0`、mjlab/mujoco 版本；
- 写一个最小 import smoke test。

验收：

- `.venv/bin/python` 能 import mjlab/mujoco/warp/torch；
- CUDA device 可用；
- 不再依赖手工记忆安装步骤。

### M1：arena 拆分与单场景编译

**目标**：生成 `arena_circular.xml` 并能作为 fixed Entity 编译。

任务：

- 从 `battle_circular_v2.xml` 提取 ground/ceiling/walls；
- 去除 humanoid 资产、tendon、actuator、contact exclude；
- 用固定 body 包裹 arena；
- 第一版省略贴图；
- 单独 compile 验证。

验收：

- MuJoCo 可直接 compile；
- MJLab SceneCfg 能 attach；
- arena 位置、尺寸、墙面朝向正确；
- 不包含多余 humanoid elements。

### M2：双 G1 scene smoke

**目标**：`arena + robot_a + robot_b` 能稳定编译和 step。

任务：

- 建立 scene config；
- 两个 G1 使用独立 EntityCfg；
- 设置初始距离 2m、B 朝向 A；
- 接入双 `JointPositionActionCfg`；
- 输入 zero action / random action 做 smoke。

验收：

- compile 无错误；
- 初始状态无穿插；
- `qpos/qvel` 数值有限；
- action shape 为 `(num_envs, 58)`；
- zero/random action 运行若干秒不 NaN；
- 两个机器人之间确实可发生碰撞。

### M3：contact/damage spike

**目标**：验证在 MJLab/MuJoCo Warp 中能按规则获得逐子步接触力并映射到攻击/受击部位。

任务：

- 建立 G1 attack/target geom whitelist；
- 验证 ContactSensor 是否能提供 per-contact force/history；
- 若不足，评估 `cfrc_ext` 或自定义 contact 读取；
- 构造可控接触场景校验伤害分类。

验收：

- hand/foot → head/torso 能产生伤害；
- hand/foot → arm/leg 不产生伤害；
- torso/head → 任意部位不产生伤害；
- self/ground/wall contact 不产生伤害；
- head 伤害权重是 torso 的 3 倍；
- `MAX_DAMAGE_FORCE=1200` 生效；
- 一个 action step 内的多个 physics substeps 都能累计。

### M4：正式 env config

**目标**：完成可实例化的 `ManagerBasedRlEnvCfg`。

任务：

- scene/actions/observations/rewards/terminations/events/metrics 全部接入；
- 实现 HP/damage state；
- 输出 `actor_a/actor_b/critic`；
- 定义 extras schema；
- 写最小 env smoke script。

验收：

- `env.reset()` / `env.step()` 正常；
- observation keys 和 shapes 固定；
- reward/metrics 都是 `(num_envs,)` 或明确文档化 shape；
- KO/timeout 终止正确；
- reset 后 HP/damage/history 状态清零正确。

### M5：规则与数值审计

**目标**：证明环境行为符合规则语义，而不是只是能跑。

测试用例至少包括：

- 低力轻碰伤害显著受抑制；
- 高力重击伤害显著放大；
- 头部伤害是躯干 3 倍；
- KO 在 action-step 边界触发；
- timeout HP 高者胜；
- HP 相同判 draw；
- 倒地不判负；
- 出墙/靠墙本身不判负；
- 非有效部位不掉血。

输出：

- `DATASPEC.md`；
- `RULE_MAPPING.md` 或在本文追加 mapping audit；
- benchmark/spike 结果快照。

### M6：性能 benchmark

**目标**：获得双 G1 combat scene 的基础性能数据。

测量：

- `num_envs=1/16/64/256`（按显存调整）；
- physics steps/sec；
- policy steps/sec；
- 显存占用；
- contact 数量分布；
- 是否出现 contact/constraint overflow。

验收：

- 有数字快照，不设硬性 pass/fail；
- 能解释主要性能瓶颈；
- `nconmax/njmax/nccdmax/contact_sensor_maxmatch` 有初版推荐值。

### M7：视觉与资产补全（可选）

**目标**：恢复 arena 视觉效果。

任务：

- 恢复 floor/wall/ceiling texture；
- 给 robot_a/robot_b 做队伍颜色区分；
- 添加固定 camera 或跟踪 camera；
- 录像 smoke。

验收：

- 不改变物理结果；
- 便于人工检查 combat 行为。

---

## 11. 验证与 benchmark 指标

参照 Humanoid21 `BENCHMARK.md` 的思路，输出数字而非简单 pass/fail。

### 11.1 控制质量

由于直接使用 MJLab G1 已验证控制配置，v1 不重造完整控制 benchmark，但至少记录：

- zero action 站立保持时间；
- random action 下是否 NaN/发散；
- action rate 与关节限位触发频率；
- 双方 position actuator ctrl/force 范围占用。

### 11.2 接触与伤害质量

记录：

- robot-robot contact 数量；
- hand/foot attack contact 占比；
- 有效伤害接触占比；
- 每 step 伤害分布；
- force 是否频繁触顶 1200N；
- 头部/躯干伤害比例。

### 11.3 吞吐

记录：

- physics steps/sec；
- env steps/sec；
- 每 env 每秒采样成本；
- GPU 显存；
- CPU/GPU 利用率。

### 11.4 稳定性

最低测试：

- zero action 30s；
- random uniform action 60s；
- random action + 双机器人碰撞 60s；
- 多 env 并行 reset/step 交错。

判断：

- 无 NaN/Inf；
- 无进程崩溃；
- qpos/qvel/force 不出现非物理指数发散。

---

## 12. 主要风险与缓解

### R1：per-contact force 语义不满足逐子步伤害

这是最高优先级技术风险。

缓解：

- 先做 M3 spike；
- 优先验证 MJLab ContactSensor history；
- 不足时评估 `cfrc_ext`、MuJoCo native contact sensor 或自定义数据读取；
- 不把正式 env 建立在未验证假设上。

### R2：200Hz/50Hz 与原 500Hz/20Hz 行为差异

影响：

- 短暂接触采样；
- 动作爆发力；
- 战斗节奏；
- 规则严格复现性。

缓解：

- 文档明确 v1 偏差；
- benchmark 后做 `dt=0.002/decimation=10` 对比实验；
- reward/规则尽量按真实时间积分，降低频率耦合。

### R3：G1 locomotion collision 不适合 combat

表现可能是：

- 推搡滑；
- 缠斗不粘；
- 手部碰撞太小；
- 接触力分布不真实。

缓解：

- v1 先记录数字和可视化现象；
- 不急着改 condim；
- 若确认影响规则，再做 combat-specific collision experiment。

### R4：position-PD 产生过大接触力

表现可能是：

- 轻微动作就造成高伤害；
- force 频繁打到 1200N cap；
- 动作看起来僵硬。

缓解：

- 统计 force 分布；
- 与 Humanoid21 对照；
- 必要时调 action scale 或做 actuator response 实验，但不默认改 G1 参数。

### R5：arena plane 迁移后出现碰撞方向错误

墙面 plane 是无限半空间，位姿/xyaxes 错误会导致场地不可用。

缓解：

- M1 单独做几何可视化；
- 在圆形内/外做 contact 单元测试；
- 对照原 XML 数值，不手改。

### R6：G1 初始站姿不能直接战斗

表现：

- zero action 倒地；
- 双方初始接触或穿插；
- reset 后立刻产生伤害。

缓解：

- 使用 MJLab G1 默认 keyframe/default joint pos；
- reset 后做静止稳定性测试；
- 初始伤害在 reset 后清零；
- 初始间距 2m。

---

## 13. 当前优先任务清单

按顺序执行：

1. **锁定依赖环境**：把 `spikes/INSTALL.md` 的解法落成可重复安装/验证脚本。
2. **拆 arena**：生成 `arena_circular.xml`，先无贴图。
3. **写 dual-G1 scene spike**：验证三个 Entity 能编译、初始无穿插、能 step。
4. **写 damage spike**：验证 attack/target 分类和 per-substep force 获取。
5. **冻结 observation/action/reward/extras schema**：形成 `DATASPEC.md`。
6. **实现正式 env cfg**：完成 `env.reset/step` smoke。
7. **做规则 audit 与性能 benchmark**。

---

## 14. 后续才考虑的事项

以下事项明确后置，不阻塞 v1：

- shared-policy self-play；
- observation/action mirroring；
- multi-critic PPO；
- population/league；
- torque control；
- combat-specific collision；
- actuator delay/noise；
- domain randomization；
- 20Hz 控制对齐；
- 500Hz 物理对齐；
- 贴图和高保真可视化；
- match runner / leaderboard。

---

## 15. 本方案的成功定义

v1 成功不是“训练出会打架的 G1”，而是：

1. 双 G1 + circular arena 能稳定并行仿真；
2. action/observation/reward/termination 接口清晰稳定；
3. Humanoid21 的核心 HP 规则被忠实映射到 G1 contact geometry；
4. 伤害、KO、timeout、胜负有可审计结果；
5. 有性能与物理质量数字；
6. 下游训练层可以基于此 env 做 frozen opponent、baseline combat 或 self-play 实验，而不需要重改环境语义。
