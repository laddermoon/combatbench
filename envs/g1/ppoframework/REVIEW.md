# ppoframework 建设过程 Review

> 类型：复盘 / review 材料  
> 日期：2026-12-06  
> 范围：`envs/g1/ppoframework` 从动机、设计讨论、实现、验证、实际使用到当前战略反思的完整过程  
> 状态快照：截至 2026-12-06 15:12 CST 左右

---

## 0. 一页结论

`ppoframework` 是旧 humanoid21/`baseline/framework/ppo` 技术线之后，为 G1/MJLab 时代重新设计的一个 **GPU-native、fixed-step、multi-agent、multi-critic PPO 原型**。

它已经完成了几件真实有价值的事情：

1. **把旧框架中最核心的 credit semantics 翻译成了 fixed-step tensor 语义**：
   - multi-critic；
   - per-channel gamma/lambda；
   - termination/truncation 区分；
   - per-channel bootstrap 与 logical continuation；
   - multi-agent population routing；
   - curriculum/evaluator 等实验语义。

2. **用三个 legacy-inspired toy cases 验证了这些语义不是纸面设计**：
   - sparse outcome + dense guidance；
   - step/time-budget command stream；
   - frozen-opponent zero-sum pursuit。
   三个 case 都出现了明确学习提升，并在此过程中暴露了多个框架 bug。

3. **在 SMP/MimicKit 复现中第一次被用于真实 G1 训练链路**：
   - 512 env、fixed-step GPU rollout 跑通；
   - 暴露并修复了 `PolicyPopulation` 静默解冻 fixed action std 的严重 bug；
   - 通过 controlled ablation 查明 PPO NaN 的数值/架构根因；
   - corrected exact MimicKit architecture + fixed std 的 500-update validation 已无 NaN 完成。

但与此同时，最重要的战略结论也变得很清楚：

> **我们不应该继续把 `ppoframework` 扩展成一个通用训练框架。**

它当前最合理的定位是：

```text
executable prototype / executable specification / regression testbed
```

而不是：

```text
future production training framework
```

真正下一步不应该继续“完善框架”，而应该尽快回答一个研究问题：

> 在 combat 任务里，multi-critic credit semantics 是否确实优于 scalarized reward + standard PPO？

如果答案是肯定的，再从一个已知可训练的具体 runner 做最小 multi-critic patch；如果答案是否定的，应果断回到主流 scalar PPO。

---

## 1. 背景：为什么要做这个新东西

### 1.1 旧框架留下的正面资产

旧 `baseline/framework/ppo` 不是纯粹失败品。它长期积累了几类有价值的研究语义：

- multi-critic reward channels；
- per-channel gamma/lambda；
- per-channel termination/bootstrap；
- trajectory segmentation / `trim_clip` 类 logical credit boundary；
- curriculum 通过 actor weight 改变不同 reward channel 对 actor 的影响；
- experiment-level evaluator/acceptance，而不是只看训练 reward；
- self-play / frozen opponent / population 方向；
- 对训练/部署一致性的敏感。

这些语义与 CombatBench 的核心问题确实相关，尤其是：

- combat 多目标 reward；
- sparse outcome 与 dense shaping 的 credit horizon 差异；
- 接触/打击/防守/平衡之间的干扰；
- self-play/opponent distribution；
- 实验因果链和可验收性。

### 1.2 旧框架的主要问题

旧框架的问题不是“所有东西都错”，而是它逐渐长成了一个研究操作系统：

- `trainer.py` 约 2178 行；
- `loop.py` 约 1454 行；
- `experiment.py` 约 1625 行；
- dumpkit/viewer/policy zoo/exploration system 等大量周边机制。

其中许多能力不是 CombatBench 的差异化研究问题，而是主流框架已经成熟解决的基础设施：

- rollout 收集；
- PPO update loop；
- checkpoint/logging；
- action distribution；
- reproducibility；
- debugging 基础设施。

因此，新工作的初始动机不是“再造一个更大的框架”，而是：

> 把执行形态对齐主流 fixed-step vectorized PPO，同时只保留 CombatBench 真正差异化的 multi-credit / experiment semantics。

### 1.3 初始设计原则

最初的设计原则可以概括为：

```text
Experiment-centric control
RSL-style data plane
GPU-resident hot path
```

也就是三层分离：

```text
Experiment Control Plane
  curriculum / population / evaluation / instrumentation

Tensor Transition Plane
  fixed-step [T,B,A] / [C,T,N] stream
  rollout -> reward -> storage -> GAE -> PPO

Semantic Debug Plane
  low-frequency episode segment export / debugging
```

关键边界：

- episode 不再是训练热路径的数据原子；
- multi-agent 是 tensor schema，不是 Python object graph；
- reward 不在 env 内提前 scalarize；
- 控制面可以灵活，数据面必须固定形状。

---

## 2. 过程时间线

### 2.1 代码提交主线

| 时间 | commit | 内容 |
|---|---|---|
| 2026-12-04 12:17 | `1659f3e1` | 建立 GPU-native multi-agent PPO framework MVP |
| 2026-12-04 13:46 | `8ef53e50` | 结构化 experiment semantics layer，拆分 curriculum/population/eval/instrumentation |
| 2026-12-04 17:14 | `5e328aa8` | 加入三个 legacy-inspired validation cases，并修复验证中暴露的框架问题 |
| 2026-12-05 10:32 | `d868eb05` | 为 SMP 对齐 MimicKit PPO update semantics |
| 2026-12-05 10:38 | `f382cb3f` | 对齐 SMP minibatch/clipping 行为 |
| 2026-12-06 01:17 | `d49eeb88` | 修复 SMP PPO NaN 根因：fixed std 被解冻、actor/critic 架构不匹配，并加入数值诊断 |

相关但不在 `ppoframework/` 内的 SMP 侧后续：

- `08a1910e`：rollout loader 自动推断 corrected/legacy actor architecture；
- `3dcf9f9a`：启动 corrected final RSI/GSI；
- `76d91737`：量化 SMP rollout/reference dynamics；
- 后续若干 SMP 行为诊断与 review commits。

### 2.2 规模变化

截至 2026-12-06：

- core framework（`types/envs/rewards/gae/storage/models/population/ppo/runner/experiment/semantic`）：约 **2012 行 Python**；
- adapters/examples/legacy cases/tests：约 **1715 行 Python**；
- 全部 `ppoframework` Python 文件合计约 **3786 行**；
- 测试：`16 passed`。

这个规模远小于旧框架，但已经明显超过“最小 multi-critic patch”。这本身就是后文战略警惕的来源之一。

---

## 3. 关键设计讨论与结论

### 3.1 fixed-step stream 取代 episode-as-atom

旧框架以 Python `Episode`/`Trajectory` 为训练热路径原子，适合灵活切片，但不适合 GPU-native vectorized rollout。

新框架采用：

```text
obs               [B,A,O]
critic_obs        [B,A,Z]
actions           [B,A,D]
transition_valid  [B,A]
terminated        [B,A]
truncated         [B,A]
episode_id        [B,A]
```

进入 learner 后 flatten：

```text
N = B * A
[T,N,O], [T,N,D], [C,T,N]
```

这与 RSL-RL fixed-step runner 形态对齐，同时保留 multi-agent axis。

### 3.2 reward 不在 env 内提前 scalarize

环境输出 evidence，reward composer 输出 multi-channel tensors：

```text
rewards         [C,B,A]
active_mask     [C,B,A]
bootstrap_mask  [C,B,A]
actor_weight    [C,B,A]
continue_mask   [C,B,A]
```

这条边界是 `ppoframework` 最重要的设计之一。它让 reward decomposition 成为显式研究对象，而不是 env 内部不可拆分的标量。

### 3.3 per-channel bootstrap / continuation 是必要的 credit semantics

验证过程中发现，仅有 physical episode boundary 不够。

需要区分：

- `bootstrap_mask`：当前 transition 后是否使用 `V(s')`；
- `continuation_mask`：未来 reward/advantage 是否允许向前泄漏。

GAE 语义为：

```text
delta_t = r_t + gamma * V(s') * bootstrap_t - V(s_t)
A_t     = delta_t + gamma * lambda * continuation_t * A_{t+1}
```

这能表达三类边界：

- true terminal：通常 `bootstrap=0, continuation=0`；
- timeout/truncation：通常 `bootstrap=1, continuation=0`；
- logical task/command completion：物理 episode 继续，但 channel credit 被切断。

这就是旧 `trim_clip` 在 fixed-step tensor stream 中的正确对应物。

### 3.4 Experiment 应该是组合根，不是 god object

第二阶段把 `Experiment` 组织成：

```text
Experiment =
  RewardComposer
  + CurriculumController
  + PopulationController
  + Evaluator
  + InstrumentationPlan
```

设计意图是：

- runner/storage/PPO 仍按主流 fixed-step 执行；
- experiment 只在低频控制面定义研究语义；
- 不再像旧 `ExperimentPPO` 一样同时控制 job 构造、trajectory slicing、update、eval、state、artifact 等所有事情。

这是一个正确方向，但也需要持续警惕：即使是“轻量组合根”，也可能重新长成框架层。

### 3.5 shared backbone + multi-head critic 的讨论

用户提出：多个 critic 是否应该共享 backbone、多个 value heads？

讨论结论：

- 这不是闭门造车；在 multi-critic 前提下，它是自然的 multi-task/value approximation 选择；
- 潜在好处：计算效率、表征复用、稀疏 channel 冷启动；
- 潜在风险：channel 间梯度干扰、critic 误差相关、sparse outcome 被 dense channels 淹没。

关键约束：

> 共享的是状态表征，不是回报定义。

即使共享 backbone，也必须保持：

- 每个 head 独立输出 `V_c(s)`；
- 每 channel 独立 gamma/lambda；
- 每 channel 独立 bootstrap/continuation；
- 每 channel 独立 GAE/normalization/EV；
- actor 侧再组合 advantages。

但当前战略结论是：

> 在还没有证明 multi-critic 本身必要之前，不应该先优化 multi-critic 的网络结构。

因此 shared-backbone 是后续 ablation，不是当前优先级。

### 3.6 旧框架非标特性复盘：什么该留，什么该去

对旧 `baseline/framework/ppo` 的非标特性做了系统复盘，核心结论如下。

#### 应该保留的核心语义

- multi-critic reward channels；
- per-channel gamma/lambda；
- per-channel bootstrap/termination；
- logical continuation / `trim_clip` 语义；
- active/inactive channel；
- actor weight 作为 curriculum 接口；
- evidence -> reward composer 的边界；
- population/frozen opponent routing；
- evaluator/acceptance metrics；
- 轻量 semantic export；
- per-channel reward/EV/loss 等少量高信号诊断。

#### 可选或降级为 ablation 的机制

- per-frame actor weight：有用但不是所有实验必需；
- actor weight L1 normalization：设计优雅但收益未单独证明；
- confidence weighting：理论合理但 sparse outcome EV 容易退化，建议默认关闭、仅作 ablation；
- sample weight/importance：默认不用；
- 多一种 advantage normalization 方法：保留一种简单默认即可。

#### 应该放弃的旧机制

- uncertainty floor / floor_weight；
- complex explore_factor / SamplingContext；
- reference-policy delta exploration；
- TruncNorm/MoG/bounded-std 八格 policy zoo；
- CPU multi-process rollout/UDS inference server；
- dumpkit/viewer/metric catalog/gradsig 全套重型观测系统；
- bit-identical replay/zero-padding/schema migration；
- dual clip/winsorize/gauss_rank/action_bound 等非核心 PPO 变体作为框架默认能力；
- negative actor_weight；
- trajectory importance 作为常规能力；
- CLI magic param patch 体系。

总原则：

> 保留 credit semantics，放弃 machinery。  
> 实验报告作为知识资产保留，代码不迁移。

### 3.7 “我们是不是又在造框架？”的反思

这是整个过程后半段最重要的 meta 讨论。

结论是：

- 不应该做通用训练框架；
- 但如果 multi-critic credit assignment 是研究假设，仍然需要一个最小实验内核；
- 正确策略不是从零再造，而是从成熟/可用 runner 做最小语义 patch。

关于“直接拿 RSL-RL 改吧改吧是不是 low”的讨论结论是：

> 不 low。成熟代码拿来改往往比重新发明更可靠。

RSL-RL 核心其实很小：

- `on_policy_runner.py` 约 249 行；
- `ppo.py` 约 488 行；
- `rollout_storage.py` 约 357 行。

但当前不建议立刻再 fork 一份 RSL-RL 重写成第五个训练栈，因为 repo 里已经存在多套 PPO 路径：

1. 旧 `baseline/framework/ppo`；
2. 新 `ppoframework`；
3. `mjlab_robostriker/stage2/runner.py`；
4. `mjlab_robostriker/stage3/runner.py`。

真正风险不是“是否抄 RSL”，而是多套半成品训练栈并存。

因此形成的建议是：

> 不要先造框架再等实验；先做一个能回答研究问题的最小实验分叉。框架只允许在实验胜利之后作为副产品出现。

---

## 4. 实际实现了什么

### 4.1 核心模块

当前目录结构：

```text
ppoframework/
├── types.py          # AgentSpec / MultiAgentStep / MultiChannelRewardBatch 等契约
├── envs.py           # MultiAgentVecEnv protocol + [B,A] <-> [N] 工具
├── rewards.py        # RewardComposer 接口与默认 mask 构造
├── storage.py        # fixed-shape rollout storage
├── gae.py            # multi-channel GAE / normalization / combination
├── ppo.py            # multi-critic PPO update + diagnostics / MimicKit options
├── models.py         # Gaussian actor / critic MLP / MimicKit architecture options
├── population.py     # PolicyPopulation + assignment routing
├── experiment.py     # Experiment 组合根 / UpdateControl / Evaluator / Instrumentation
├── runner.py         # fixed-step on-policy runner
├── semantic.py       # low-frequency episode segment export
├── adapters/
│   └── mjlab_combat.py
├── legacy_cases/
│   ├── outcome_reach.py
│   ├── step_budget.py
│   └── frozen_tag.py
├── examples/
│   ├── toy_selfplay_env.py
│   ├── train_toy.py
│   ├── train_legacy_case.py
│   └── train_g1_combat.py
└── tests/
```

### 4.2 已实现能力

- fixed-step / fixed-shape rollout stream；
- `[B,A]` multi-agent schema，learner flatten 为 `[T,B*A]`；
- per-channel critic / GAE / normalization；
- termination/truncation 区分；
- timeout 用 pre-reset final observation bootstrap；
- per-channel logical continuation mask；
- fixed-roster self-play / frozen opponent routing；
- curriculum/update control 接口；
- low-frequency semantic episode segment export；
- checkpoint save/load；
- toy multi-agent training；
- G1 MJLab combat minimal adapter；
- SMP single-agent `[B,1,...]` adapter 使用同一训练内核。

### 4.3 已存在但应视为非核心/待删减或冻结的能力

这些能力已经出现在代码里，但从战略复盘看不应当继续视为核心：

- confidence weighting 默认开启；
- actor weight L1 normalization作为固定语义；
- dual clip / winsorize / sample weight / uncertainty floor；
- generic per-update PPO override；
- 为 MimicKit 对齐加入的多种 optimizer/minibatch/action-bound/adv-clipping 选项；
- opt-in NaN debugger 的大量诊断分支。

它们对调试和复现曾经有价值，但使 config surface 增大。后续如果严格控制框架，应标记为 experimental/diagnostic 或删除未使用路径。

---

## 5. Legacy-inspired validation cases

### 5.1 三个用例的目的

这三个用例不是逐行复现旧 humanoid21 实验，而是验证新框架能否表达旧实验线路里真正有价值的训练语义。

| case | 收割语义 | 主要验证点 |
|---|---|---|
| `outcome_reach` | sparse terminal outcome + dense guidance/constraint | true terminal vs timeout；terminal quality score；curriculum actor weight |
| `step_budget` | direction/time-budget command stream | 闭环 residual command obs；per-command sparse outcome；logical continuation cut |
| `frozen_tag` | frozen opponent / zero-sum adversarial semantics | population assignment；frozen scripted opponent；trainable mask |

详细结果见 `LEGACY_VALIDATION.md`。

### 5.2 首轮训练结果

配置：`64 envs × 2 agents × 96 steps/update`，40 updates。三个 run 并发在同一 GPU 上，timing 只作量级参考。

| case | update 1 eval | update 39 eval | 40 updates wall |
|---|---:|---:|---:|
| `outcome_reach` | success 0.031, min_dist 0.558 | success 1.000, min_dist 0.047, success_time 12.7 | 58.8 s |
| `step_budget` | completion 0.344, progress_ratio 0.463 | completion 0.676, progress_ratio 0.809 | 53.2 s |
| `frozen_tag` | capture 0.031, min_dist 0.980 | capture 1.000, min_dist 0.073 | 81.9 s |

结论：

- 三个 case 都出现了明确学习提升；
- `step_budget` 未饱和，适合作为后续 regression case；
- `frozen_tag` 验证了 population routing/frozen opponent/trainable mask；
- 这些是 toy dynamics 的框架验证，不是 humanoid physics benchmark。

### 5.3 验证中暴露并修复的问题

1. 缺少 per-channel continuation mask；
2. frozen population 参数没有真正 `requires_grad=False`；
3. binary 0/1 sparse outcome 会让 critic EV 退化；
4. `step_budget` completion 初版错误奖励 overshoot；
5. critic value 计算重复，后改为 final/next critic batch 合并与 carry；
6. semantic export 最初看不到 logical recurrence boundary；
7. 缺少 rollout/PPO/update wall-time 和 frames-per-second 指标。

这部分是 legacy validation 的最大价值：**不是证明旧实验对，而是用小实验暴露新框架语义缺口。**

---

## 6. SMP/MimicKit 复现中的真实使用

### 6.1 为什么这很重要

`ppoframework` 第一次真正进入 G1 训练，不是 combat multi-critic 实验，而是 SMP/MimicKit pure motion-prior PPO 复现。

这件事有两面性：

- 正面：它让框架从 toy validation 进入真实 MJLab/G1 数值环境，暴露了 toy case 无法发现的问题；
- 负面：它主要使用的是 single-agent/single-channel scalar PPO，并没有验证 multi-critic 的核心研究价值。

因此 SMP 结果不能被解读为“multi-critic combat framework 已验证”，只能被解读为：

> fixed-step GPU PPO kernel 在真实 G1 任务上经受了一轮数值/工程压力测试。

### 6.2 为对齐 MimicKit 而加入的改动

SMP 复现要求与 MimicKit PPO 对齐，发现原先默认 PPO 与参考差异很大：

- Adam vs SGD momentum；
- actor/critic epochs 不分；
- actor/critic minibatch 数不同；
- value clipping 差异；
- action-bound penalty；
- normalized advantage clipping；
- observation normalization；
- fixed action std；
- target-KL early-stop 差异。

因此加入了：

- `optimizer_type` / `sgd_momentum`；
- separate critic epochs/minibatches；
- `adv_clip`；
- `action_bound_weight`；
- optional no grad clipping；
- streaming observation normalization；
- exact MimicKit actor/critic trunk 选项；
- opt-in numerical debugger。

这些改动对复现是必要的，但也再次说明：**生产任务会不断把框架 config surface 拉大。**

### 6.3 NaN 根因调查

SMP RSI/GSI final 训练中反复出现 actor NaN/Inf。最终证明不是随机 CUDA 错误，也不是环境输入一开始就坏，而是 PPO 更新内部数值/优化失控。

失败链条：

```text
小 std Gaussian policy 对 mean 位移极度敏感
→ 多 epoch SGD+momentum 使 importance ratio 大幅偏离 1
→ surrogate/action-bound loss 出现大梯度
→ actor mean 越过/远离动作归一化边界
→ action-bound 二次 penalty 与 momentum 发生过冲振荡
→ actor mean 或 Gaussian log-prob 在 float32 中溢出
→ 后续梯度/参数变成 Inf/NaN
```

两个关键实现根因：

1. **fixed action std 被静默解冻**  
   `train_policy.py` 设置了 `actor.log_std.requires_grad_(False)`，但 `PolicyPopulation` 初始化时对 trainable policy 所有参数执行 `requires_grad_(True)`，又重新打开。checkpoint 证实 log_std 漂移。

2. **actor/critic trunk 与 MimicKit 不一致**  
   原实现错误使用 `[1024,1024]+ELU+默认 init`；MimicKit 实际是 `[1024,512]+ReLU+zero hidden bias`，actor output 使用小范围 uniform init/zero bias。错误 trunk 是独立的不稳定放大器。

详细证据链见 `envs/g1/baseline/smp/NAN_ROOT_CAUSE.md`。

### 6.4 修复后的 validation

关键结果：

- exact MimicKit trunk + fixed std，3 seeds × 150 updates 无 NaN；
- median ratio max 约 5.6，mean 通常 <0.5；
- fixed+exact GSI 500/500 updates 完成，无 NaN/Inf；
- fixed std 在 checkpoint 中严格不变；
- legacy actor + fixed std 仍可复现完整 mean 越界→action-bound→momentum 过冲→logp Inf 链条；
- action-bound 是放大器，不是初始不稳定性的必要条件。

这说明 `ppoframework` 在这次使用中不仅是一个训练器，也成了一个 controlled numerical debugging testbed。

### 6.5 corrected final 训练状态快照

截至 2026-12-06 15:12 CST 左右，corrected final 仍在训练中，尚未完成 5000 updates：

- RSI：约 update 1400+；
- GSI：约 update 2000+；
- 两边 `actor.log_std` 与 `log(0.05)` 的 maxdiff 均为 0；
- 初期/中期无 non-finite rows；
- 近 100 updates 中位吞吐：
  - RSI rollout 约 12.6k learner frames/s，PPO 约 45.8k frames/s；
  - GSI rollout 约 21.0k learner frames/s，PPO 约 46.7k frames/s；
- 近 100 updates median episode length：
  - RSI 约 61 control steps；
  - GSI 约 71 control steps；
- 近 100 updates actor grad norm max 仍在 11–12 左右，`max_grad_norm=10` 作为保险丝存在。

早期 preview 显示：

- corrected policy 不再是修复前那种近似静止站立；
- 动力学幅度接近或显著高于旧 final；
- 但目前仍容易在约 1 秒左右因非足端 contact termination 倒地；
- 也就是说当前主要短板是 balance/survival，而不是 motion diversity 完全消失。

这些结果不能作为最终验收，但能说明 corrected training 没有立即落入“低速度静止站立”的局部最优。

---

## 7. 当前真正证明了什么，还没有证明什么

### 7.1 已经证明/较高置信

1. fixed-step tensorized multi-agent schema 可以工作；
2. multi-channel GAE/bootstrap/continuation 语义可以实现并通过 regression tests；
3. logical completion 可以在物理 episode 不结束时正确切 credit；
4. frozen opponent/population routing 可以形成学习信号；
5. toy legacy cases 能学习；
6. G1 SMP 512-env fixed-step training 在工程上可行；
7. framework-level `requires_grad` 处理错误可以造成严重静默训练偏差；
8. PPO 数值稳定性对 fixed std、actor trunk、ratio/momentum 极敏感；
9. lightweight numerical diagnostics 对定位 first-nonfinite 很有价值。

### 7.2 尚未证明

1. multi-critic 是否在 combat 中优于 scalarized reward；
2. per-channel logical continuation 是否在真实 combat/curriculum 中带来可测收益；
3. confidence weighting 是否有正收益；
4. actor_weight L1 normalization 是否有必要；
5. shared-backbone multi-head critic 是否优于 independent critics；
6. population/self-play 机制是否足够支撑真实 combat 训练；
7. `ppoframework` 是否应该成为未来生产训练内核。

### 7.3 最重要的未回答问题

> scalar reward + standard PPO baseline 在 combat 上到底能做到什么？

如果这个问题没有答案，就无法证明 multi-critic machinery 是必要的。

---

## 8. 对当前状态的诚实评估

### 8.1 正面评价

`ppoframework` 不是旧框架的简单重演。它有几个明显进步：

- 数据平面已经是主流 fixed-step tensor 形态；
- 代码规模远小于旧框架；
- 核心语义有测试；
- legacy validation cases 小而有效；
- 能在真实 G1 SMP 训练中承受 512-env scale；
- 通过实际训练暴露并修复了重要 bug。

### 8.2 负面评价

但它也确实出现了旧路的早期征兆：

1. `PPOConfig` 已开始积累多种 legacy/复现选项；
2. SMP 复现把 MimicKit-specific 语义带入通用 PPO 层；
3. multi-critic combat 尚未验证，框架却先被用于 scalar single-agent reproduction；
4. G1 combat adapter 仍非常薄，只接了 zero-sum HP damage；
5. 实验语义层虽然目前克制，但仍可能继续膨胀；
6. 框架存在本身会诱导我们继续“完善框架”，而不是做 decisive experiment。

### 8.3 一句话评价

> 它已经是一个有价值的 executable prototype，但还没有资格被称作必要的生产框架。

---

## 9. 建议的未来决策

### 9.1 立即冻结 feature expansion

建议对 `ppoframework` 采取以下纪律：

- 不再加 shared-backbone critic；
- 不再加 exploration 机制；
- 不再加 policy distribution zoo；
- 不再加 dumpkit/viewer；
- 不再加复杂 population/league；
- 不再为想象中的未来实验抽象接口。

### 9.2 把当前框架标记为 prototype/testbed

建议在心里甚至文档中把它的定位改成：

```text
ppoframework = executable specification + regression testbed
```

而不是：

```text
production training framework
```

它可以继续用于：

- 检验 credit semantics；
- 做小规模 controlled ablation；
- 作为未来最小 patch 的参考实现。

### 9.3 下一步优先做 scalar baseline

在 combat/RoboStriker 主线里，先建立稳定 baseline：

```text
scalar reward
+ standard PPO
+ concrete production runner
```

当前最现实的具体 runner 很可能是 `mjlab_robostriker/stage3/runner.py`，因为它已经包含：

- latent residual hierarchy；
- frozen opponent/self-play sync；
- AMP；
- observation normalization；
- checkpoint/logging。

### 9.4 multi-critic 只做最小实验分叉

如果要验证 multi-critic，应从具体可训练 runner 做最小 patch：

```text
reward: [T,N]   -> [T,N,C]
value:  [T,N]   -> [T,N,C]
GAE:    scalar  -> per-channel
actor advantage: weighted sum of per-channel normalized advantages
```

除此之外不改：

- actor；
- hierarchy；
- AMP；
- opponent 机制；
- checkpoint/logging；
- action distribution；
- exploration 机制。

### 9.5 decisive experiment

优先回答：

```text
scalar weighted reward + standard PPO
vs
multi-critic + same env/actor/opponent/budget
```

比较：

- sample efficiency；
- final combat metrics；
- stability across seeds；
- balance/energy/damage tradeoff；
- critic diagnostics是否提供真实帮助。

如果 multi-critic 没有明显优势，应放弃 custom training stack，回归主流 scalar PPO。

### 9.6 stop-loss / feature gate

建议任何进一步框架改动都满足：

1. 哪个具体实验没有它就跑不了？
2. 它是否直接服务 combat/credit/self-play？
3. 它的 ablation 是什么？
4. 它是否会让 active kernel 超过约 1500–2000 行核心代码？

答不上来就不加。

---

## 10. 适合 review 时讨论的问题

1. `ppoframework` 是否应该长期保留为 prototype/testbed，还是在 decisive experiment 后删除/归档？
2. 当前 PPO 中哪些 MimicKit/legacy options 应该被移出核心路径？
3. confidence weighting 是否应立即默认关闭？
4. actor_weight L1 normalization 是否应该改为 optional ablation？
5. combat 的第一个 scalar-vs-multi-critic decisive experiment 应该选哪个任务？
6. 这个实验应该在 Stage3 latent-residual runner 上做，还是在更简单的 direct G1 combat env 上做？
7. 如果 multi-critic 证明无效，是否完全回归 scalar reward？
8. 如果 multi-critic 证明有效，最小生产内核应该保留哪些语义？

---

## 11. 关键 artifacts

### 11.1 本目录

- `README.md`：使用方式与当前能力说明；
- `DESIGN.md`：最初架构契约；
- `LEGACY_VALIDATION.md`：legacy-inspired validation case 结果；
- `CONTEXT.md`：目录级 AI context；
- `tests/`：regression tests。

### 11.2 相关 SMP 文档

- `envs/g1/baseline/smp/NAN_ROOT_CAUSE.md`：PPO NaN 根因完整报告；
- `envs/g1/baseline/smp/SMP_IMPLEMENTATION_DETAIL.md`：SMP 实现过程日志；
- `envs/g1/baseline/smp/SMP_SUMMARY.md`：SMP 正确路径与坑位总结。

### 11.3 验证命令

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench \
  python3 -m pytest -q ppoframework/tests --import-mode=importlib
```

截至本文写入时结果：`16 passed`。

---

## 12. 最终复盘结论

这次新框架建设并不是无用功。它完成了两件旧框架没有做到的事情：

1. 把 CombatBench 的 multi-credit 语义成功翻译成了现代 fixed-step tensor 形式；
2. 在真实 G1 SMP 训练中经受了数值和规模压力测试，暴露了重要实现 bug。

但它也再次验证了一个更重要的 meta 教训：

> 框架一旦有雏形，就会不断吸引我们投入“框架正确性”和“机制完备性”，而不是投入最能证伪研究假设的实验。

所以最终应该带走的不是“继续建设这个框架”的结论，而是：

```text
保留 credit semantics
冻结 framework expansion
用 scalar baseline 校准
用最小 multi-critic patch 做 decisive experiment
让实验结果决定框架是否配存在
```

如果未来 review 时发现我们又在做通用 exploration、policy zoo、viewer、复杂 population infrastructure，那就说明已经再次偏离了这个结论。
