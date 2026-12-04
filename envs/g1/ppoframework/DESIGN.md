# ppoframework MVP 设计说明

## 1. 设计目标

目标不是“用 RSL-RL 替换 CombatBench PPO”，而是：

> 保留 CombatBench 在复杂 reward、multi-critic、curriculum、self-play、实验调试上的表达能力，同时把执行形态对齐到主流 fixed-step vectorized on-policy RL。

因此系统分三层：

```text
┌────────────────────────────────────────────┐
│ Experiment Control Plane                   │
│ curriculum / exploration / population      │
│ 每次 update 运行一次，Python 灵活          │
└────────────────────────────────────────────┘
                    ↓ fixed tensors / params
┌────────────────────────────────────────────┐
│ Tensor Transition Plane                    │
│ fixed-step stream [T,B,A,...] / [C,T,N]    │
│ rollout -> reward -> storage -> GAE -> PPO │
└────────────────────────────────────────────┘
                    ↓ explicit low-frequency export
┌────────────────────────────────────────────┐
│ Semantic Debug Plane                       │
│ episode segments / future dumpkit viewer   │
│ Python + D2H 只允许在这里出现              │
└────────────────────────────────────────────┘
```

核心原则：

- **Episode 不再是训练热路径的数据原子**；它是 boundary mask 和 episode id 派生出的语义视图。
- **multi-agent 是 tensor schema，不是 Python object graph**。
- **reward 不在 env 内提前 scalarize**；env 输出 evidence，composer 输出 multi-channel reward tensors。
- **控制面可以灵活，数据面必须固定形状**。

## 2. 三个正交轴

### 2.1 Agent axis

```text
B = num physical env rows
A = num agents per row
N = B * A learner rows
```

环境/reward composer 层使用显式 `[B,A,...]`：

```text
obs               [B,A,O]
critic_obs        [B,A,Z]
actions           [B,A,D]
transition_valid  [B,A]
terminated        [B,A]
truncated         [B,A]
episode_id        [B,A]
```

进入 storage/learner 后按 env-major order flatten：

```python
row = env_id * A + agent_id
```

因此：

```text
[T,N,O]
[T,N,D]
[C,T,N] per-channel tensors
```

这和 RSL-RL 的 `[T,num_envs]` 形态对齐，只是 `num_envs` 被扩展为 physical rows × agents。

### 2.2 Reward-channel axis

channel 是一等公民：

```text
rewards         [C,B,A] -> [C,T,N]
active_mask     [C,B,A] -> [C,T,N]
bootstrap_mask  [C,B,A] -> [C,T,N]
actor_weight    [C,B,A] -> [C,T,N]
continue_mask   [C,B,A] -> [C,T,N]   # optional composer logical recurrence boundary
values          [C,T,N]
next_values     [C,T,N]
```

每个 channel 独立：

- critic；
- gamma / gae_lambda；
- GAE；
- active-frame normalization；
- terminal/bootstrap semantics。

actor 只看到组合后的 `combined_adv[T,N]`。

### 2.3 Policy axis

policy population 与 agent 轴正交：

```python
PolicyPopulation.policies[K]
policy_assignments[B,A] -> policy id
```

MVP 约束：exactly one trainable policy。其他 policy 可以是 frozen opponent/reference。action selection 不做逐行 Python 分支，而是：

1. 每个 population policy 对完整 `[N,O]` batch  vectorized inference；
2. stack 成 `[K,N,D]`；
3. 用 assignment integer tensor `gather` 选择动作和 logp。

这样第一版牺牲少量重复 inference 换固定形状和简单正确性。后续可以按 policy 分 bucket 优化。

## 3. Episode boundary / termination semantics

这是从 episode-driven 迁移到 stream-driven 最关键的部分。

每步 env 必须返回：

- `next_obs`：下一步 action 使用的 observation；若 row reset，则为 post-reset observation；
- `final_obs`：reset 前的 post-transition observation；
- `terminated`：true terminal，不 bootstrap；
- `truncated`：timeout/artificial cutoff，应 bootstrap；
- `env_done`：物理 row 是否 reset；
- `episode_id`：transition 所属 episode。

GAE 使用两套独立 mask：

### bootstrap_mask `[C,T,N]`

控制 TD residual 中 `V(s')` 是否计入：

- continuing：1
- terminated：通常 0
- truncated：通常 1
- 可由 composer 按 channel 覆盖

### continuation mask：physical stream × logical channel

Advantage recurrence 使用 effective per-channel continuation：

```python
delta_t = r_t + gamma * V(s_{t+1}) * bootstrap_t - V(s_t)
A_t     = delta_t + gamma * lambda * continuation_t * A_{t+1}
```

必须区分两个概念：

- `bootstrap_t=0`：当前 transition 后不用 `V(s')`；通常表示 true terminal/logical terminal。
- `continuation_t=0`：未来 reward/advantage 不允许向前泄漏过这个点；timeout/truncation 或 logical task completion 都可能需要。

物理 episode stream 先计算：

```python
stream_continues[B,A] = (~agent_boundary) & (~env_done)
```

reward composer 可额外给出 `continue_mask[C,B,A]`。例如命令/技能在 t 时刻逻辑完成，但物理 episode 继续：

- logical completion：`bootstrap=0, continuation=0`
- logical timeout/truncation：通常 `bootstrap=1, continuation=0`
- ordinary dense servo channel：通常不额外切，仍跟随物理 stream

storage 恰好合成一次：

```python
effective_continue[C,T,N] = composer_continue * physical_stream_continue
```

这保证 timeout 既可以正确 bootstrap final state，又不会把下一个 episode 的 advantage 泄漏回来；同时也能表达 legacy `trim_clip` 的“物理 episode 继续、channel 逻辑任务结束”。

## 4. PPO 更新语义

`compute_training_targets()` 流程：

1. 对每个 channel 独立 vectorized GAE；
2. 对 channel 的 active 且 actor_weight 非零 frames 做 z-score/std normalization；
3. 计算每个 critic 的 explained variance；
4. confidence = `sqrt(clamp(EV,0,1))`；
5. actor weights per-frame L1 normalize；
6. `combined_adv = sum_c aw_norm_c * conf_c * norm_adv_c`；
7. 可选 fixed-sigma winsorize；
8. actor loss 使用 sample_weight 加权，并把 mean effective sample weight normalize 为 1；
9. 可选 uncertainty floor：`relu(floor-U)^2 * floor_weight`；
10. 可选 dual clip；
11. actor target KL early-stop 不阻止 critic regression 完成剩余 epochs。

这些是对旧框架核心资产的 tensorized MVP 迁移，而不是 RSL-RL 原生能力。

## 5. Experiment semantic plane

`Experiment` 是刻意的非主流研究语义层，但它不是训练流程的替代实现。边界是：

```text
Experiment 定义研究意图
Runner    执行主流 fixed-step rollout/update
Composer  把 reward/curriculum 语义编译成 tensor
```

### 5.1 组合根

```python
Experiment(
  reward_composer=...,
  curriculum=...,
  population_controller=...,
  evaluators=[...],
  instrumentation=...,
)
```

五类职责分开：

1. **RewardComposer**：稳定定义 reward channels、evidence compilation、active/bootstrap semantics；
2. **CurriculumController**：每次 update 输出 `UpdateControl`；
3. **PopulationController**：每次 update 输出 `[B,A]` policy assignments，并可维护 opponent mixture/snapshot 状态；
4. **Evaluator**：低频评估实验指标；
5. **InstrumentationPlan**：低频 dump/debug/export 调度。

这比单一 `ExperimentPPO` god object 更接近主流 dependency-injection/composition 形态，同时保留复杂实验所需的一等语义。

### 5.2 结构化 UpdateControl

```python
@dataclass(frozen=True)
class UpdateControl:
  reward_params: Mapping[str, Any]
  ppo_overrides: Mapping[str, Any]
  exploration: ExplorationSpec
```

含义：

- `reward_params` 传给 tensor reward composer；
- `ppo_overrides` 只 patch `PPOConfig` 字段；
- `ExplorationSpec` 显式表达 uncertainty floor / entropy / target KL 等探索控制，减少 magic keys。

runner 每次 update 调用一次：

```python
control = experiment.control_for_update(update_index)
```

然后把结果固化成普通 dict/tensor，热路径不再调用实验 Python 逻辑。

### 5.3 哪些语义属于 Experiment？

属于：

- reward channel activation / actor weight curriculum；
- per-channel terminal/bootstrap semantics；
- self-play opponent current/frozen/mixture；
- 实验特有 eval metrics；
- dump 内容和频率的声明；
- structured exploration schedule。

不属于：

- per-step rollout loop；
- PPO minibatch/update mechanics；
- checkpoint 的基础实现；
- per-frame Python object processing；
- env physics/control细节。

### 5.4 reward phase semantics 的约束

允许并鼓励：

```text
同一 channel 定义不变，但 active_mask / actor_weight 随 phase 改变
```

不推荐：

```text
同一个 channel name 在不同 phase 偷偷改变数学定义
```

后者会让 critic target 非平稳、dump 难以解释、实验复现混乱。若确实需要不同语义，优先拆成多个 channel，或把 phase 显式编码进 critic input/reward machine。

## 6. G1 MJLab adapter

`adapters/mjlab_combat.py` 做三件事：

1. 将 MJLab 的 `actor_a/actor_b` observation pack 成 `[B,2,152]`；
2. 将 centralized critic observation `[B,339]` 加 role one-hot 变成 `[B,2,341]`；
3. 使用 `auto_reset=False` 创建底层 env，由 adapter 手动 row reset，以捕获 timeout bootstrap 所需的 pre-reset final observation。

当前 reward composer 只有：

```text
r_damage_A = zero_sum_damage_reward_a
r_damage_B = -zero_sum_damage_reward_a
```

这是链路验证，不是完整实验设计。下一步应把 hit/posture/fall/ring/curriculum reward evidence 迁移到 tensor composer。

## 7. Semantic export

`semantic.export_episode_segments()` 将 storage chunk 重建为 per-env/per-agent 的 chunk-local episode segments。

它是刻意的慢路径：

- Python loop；
- D2H copy；
- CPU tensors；
- 只用于 debugging/viewer/eval。

它当前不是完整 dumpkit parity。后续应增加：

- terminal final obs；
- reward evidence frames；
- scheduled dump request/hypothesis metadata；
- viewer-compatible因果链格式；
- gradsig payload export。

## 8. 性能判断与已知取舍

当前 MVP 已经消除了以下热路径问题：

- `List[Episode]` materialization；
- per-frame Python reward construction；
- NumPy CPU GAE/buffer；
- rollout 与 learner 之间的大型 object graph搬运。

但仍有明确的 performance debt：

1. **每步 double critic evaluation**：为了精确 final-state truncation bootstrap，当前每步同时评估 pre-state values 和 post-transition next_values。后续优化方向是复用下一步 pre-state value，只对 boundary rows 计算 final-state correction。
2. **population full-batch inference**：每个 policy 都对所有 rows inference，再 gather。population 大时浪费，可按 assignment bucket 优化。
3. **同步 runner**：env step 与 learner update 串行。物理 env 是瓶颈时问题不大；大规模吞吐需要 distributed/asynchronous learner。
4. **target KL `.item()`**：每个 minibatch 有 host sync。这是主流实现也常见的控制同步，但极致性能版本可以改成每 epoch 或异步 early-stop。
5. **没有 CUDA graph capture 层**：MJLab/MuJoCo Warp 自身已有大量 GPU kernel，但 runner 的 PyTorch inference/update 还没做 graph capture。

## 9. 推荐迁移路线

### Phase 0：当前 MVP

- fixed schema；
- toy env；
- G1 adapter；
- multi-channel PPO；
- semantic export skeleton。

### Phase 1：reward migration parity

选择一个旧实验，把 `build_trajectories()` 中 2-3 个 reward channel 迁移成 tensor composer，并与旧 Python implementation 做 golden parity：

```text
same episode input -> same rewards/active/bootstrap/actor_weight
```

这是最重要的一步，因为它验证“experiment 训练信号构造逻辑也能 tensorize”。

### Phase 2：sampling context / exploration parity

把旧 policy 的 sampling context、uncertainty、truncated normal、exploration intent 完整接入 actor interface。当前 `GaussianActor` 只是 MVP policy。

### Phase 3：dumpkit semantic parity

让 semantic export 可以还原旧 `Trajectory/ChannelData` 等价信息，再接 viewer/gradsig/scheduled dump。

### Phase 4：performance hardening

- value bootstrap 优化；
- population bucketing；
- minibatch pipeline / cuda graph；
- benchmark rollout steps/sec、update samples/sec、end-to-end samples/sec；
- 与旧 framework 和 RSL-RL baseline 对比。

### Phase 5：扩展 learner topology

- heterogeneous agents；
- multiple independent trainable learners；
- league population store；
- centralized critic variants；
- distributed learner。

## 10. 架构判断

这个 MVP 的核心不是代码量，而是 contract 是否选对：

- 如果 `[B,A]` / `[C,T,N]` schema 站稳，multi-agent multi-critic 就能和主流 fixed-step pipeline 共存；
- 如果 final/timeout/bootstrap contract 站稳，episode stream 就不会牺牲正确性；
- 如果 RewardComposer 成为 tensor-native experiment interface，旧框架最有价值的实验表达能力就能盘活；
- 如果 Semantic Plane 保持低频导出，dumpkit/viewer 的优势就不需要以牺牲训练吞吐为代价保留。
