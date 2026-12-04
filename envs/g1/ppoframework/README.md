# ppoframework MVP

GPU-native, fixed-step, multi-agent, multi-critic PPO framework prototype for G1 CombatBench.

目标一句话：

> **Experiment-centric control, RSL-style data plane, GPU-resident hot path.**

这个目录不是旧 `baseline/framework/ppo` 的机械迁移，而是一个新的 MVP：对外尽量对齐 RSL-RL / Isaac Lab 风格的一体化 vectorized rollout + PPO runner，对内保留旧 CombatBench PPO 框架里经过实验验证有价值的语义资产。

## 当前状态

已实现并验证：

- fixed-step / fixed-shape rollout stream，不再以 `Episode` 作为训练热路径原子；
- 显式 multi-agent tensor schema：`[B,A,...]`，learner 内部 flatten 为 `[T,B*A,...]`；
- multi-critic reward channels：独立 critic、独立 GAE、独立 normalization；
- per-frame actor weight L1 normalization、confidence weighting、winsorization、dual-clip、sample weight、uncertainty floor 的核心机制；
- truncation / termination 区分：timeout 使用 pre-reset final observation bootstrap，terminal 不 bootstrap；
- row-level auto-reset 后仍可跨 episode boundary 连续采样，不泄漏 value recurrence；
- per-channel logical continuation masks：物理 episode 继续时，单个 reward channel 的命令/技能逻辑任务仍可正确切 credit（legacy `trim_clip` 的 fixed-step 表达）；
- fixed-roster self-play / frozen-opponent policy population routing；
- experiment composition root：`Experiment = RewardComposer + CurriculumController + PopulationController + Evaluator + InstrumentationPlan`；
- 低频 semantic episode segment export，用于 debug/viewer/dumpkit 方向；
- checkpoint save/load；
- toy multi-agent env 训练闭环；
- G1 MJLab combat adapter 与最小训练入口。

已验证命令见下文“验证”。

## 文件结构

```text
ppoframework/
├── types.py          # AgentSpec / MultiAgentStep / MultiChannelRewardBatch 等核心契约
├── envs.py           # MultiAgentVecEnv protocol + [B,A] <-> [N] 工具
├── rewards.py        # RewardComposer 接口与默认 mask 构造
├── storage.py        # fixed-shape GPU rollout storage
├── gae.py            # vectorized multi-channel GAE / normalization / combination
├── ppo.py            # multi-critic PPO update
├── models.py         # MVP Gaussian actor / critic MLP
├── population.py     # PolicyPopulation + assignment-based routing
├── experiment.py     # Experiment 组合根 / UpdateControl / Evaluator / Instrumentation
├── runner.py         # OnPolicyRunner：collect fixed steps + update + checkpoint
├── semantic.py       # 低频 semantic episode segment export
├── adapters/
│   └── mjlab_combat.py   # G1 MJLab combat adapter + reward composer
├── legacy_cases/   # 旧实验语义启发的框架验证用例（非逐行复现）
├── examples/
│   ├── toy_selfplay_env.py
│   ├── train_toy.py
│   ├── train_legacy_case.py
│   └── train_g1_combat.py
└── tests/
```

## 快速运行

### 1. Toy multi-agent smoke training

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  python3 ppoframework/examples/train_toy.py \
  --device cuda:0 --num-envs 32 --num-steps 64 --num-updates 10
```

一次本机验证结果中，`mean_reward` 从约 `-0.591` 提升到 `-0.256`。这只是机制 smoke，不是严格 benchmark。

### 2. G1 combat minimal training

使用 g1 项目 venv：

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  .venv/bin/python ppoframework/examples/train_g1_combat.py \
  --device cuda:0 --num-envs 16 --num-steps 128 --num-updates 10
```

注意：当前 G1 adapter 的 reward composer 只接了 zero-sum HP damage channel。它能验证训练链路，但不是完整 combat reward 设计。

### 3. Legacy-inspired validation cases

这三个用例不是旧实验的逐行复现，而是把旧实验中最有框架验证价值的语义抽成小尺寸 GPU tensor 任务：

- `outcome_reach`：稀疏终局 outcome channel + dense guidance/constraint；检验 true terminal vs timeout、终局质量分、curriculum actor weight。
- `step_budget`：方向+时间预算命令流；检验 closed-loop residual command observation、多 dense channel、per-command outcome channel，以及物理 episode 不结束时 outcome channel 的 logical continuation cut。
- `frozen_tag`：zero-sum pursuit/evasion；检验 policy population routing、frozen opponent、trainable mask 和 adversarial reward。

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  python3 ppoframework/examples/train_legacy_case.py \
  --case step_budget --device cuda:0 --num-envs 64 \
  --num-steps 96 --num-updates 40 \
  --checkpoint /tmp/step_budget.pt --json-out /tmp/step_budget.json
```

`--case` 可选 `outcome_reach|step_budget|frozen_tag`。输出 JSON 含完整 history、eval metrics 和 rollout/PPO timing。`--no-confidence` 可做 legacy confidence weighting ablation。

### 4. Tests

由于 monorepo 根目录本身也是 package，测试建议使用 `--import-mode=importlib` 并同时加入两个 PYTHONPATH：

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench \
  python3 -m pytest -q ppoframework/tests --import-mode=importlib
```

当前验证结果：`15 passed`。

## 核心使用方式

```python
from ppoframework import Experiment, GaussianActor, CriticMLP
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig
from ppoframework.adapters.mjlab_combat import G1CombatVecEnv, G1CombatRewardComposer

env = G1CombatVecEnv(num_envs=16, device="cuda:0", seed=0)
composer = G1CombatRewardComposer()
actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim).to("cuda:0")
critics = {
  ch.name: CriticMLP(env.agent_spec.critic_obs_dim).to("cuda:0")
  for ch in composer.channels
}
experiment = Experiment(reward_composer=composer)
runner = OnPolicyRunner(
  env=env,
  actor=actor,
  critics=critics,
  experiment=experiment,
  runner_cfg=RunnerConfig(num_steps_per_update=128, num_updates=100),
  ppo_cfg=PPOConfig(num_epochs=4, num_minibatches=4),
)
history = runner.learn()
runner.save_checkpoint("checkpoint.pt")
```

## 与旧框架资产的对应关系

| 旧框架资产 | 新 MVP 对应 |
|---|---|
| `RewardChannel` / `ChannelData` | `RewardChannelSpec` + `[C,T,N]` channel tensors |
| `build_trajectories()` | `RewardComposer.compose()` tensor contract |
| multi-critic GAE | `compute_multichannel_gae()` |
| masked z-score / std | `normalize_advantages()` |
| per-frame actor weight L1 normalize | `combine_advantages()` |
| EV confidence weighting | `confidence = sqrt(clamp(EV,0,1))` in `compute_training_targets()` |
| winsorization | `adv_winsorize_sigma` / quantile utility |
| dual clip | `PPOConfig.dual_clip_c` |
| sample weights | `MultiChannelRewardBatch.sample_weight` |
| uncertainty floor | `PPOConfig.uncertainty_floor*` + per-update experiment override |
| experiment/curriculum hooks | `Experiment` + `CurriculumController` + structured `UpdateControl` |
| `policy_a_bp/policy_b_bp` | `PolicyPopulation` + `policy_assignments[B,A]` |
| `trim_clip` / trajectory cut | per-channel `continue_mask[C,B,A]` + storage 合成 effective recurrence mask |
| `Episode` | `semantic.export_episode_segments()` 低频调试导出 |

## Experiment 抽象的边界

`Experiment` 是非主流但有意的研究语义层。它不负责 rollout loop、storage layout 或 PPO update；这些仍由 runner/learner 主流组件执行。它只组合五类实验语义：

1. `RewardComposer`：稳定定义 reward channels、active/bootstrap masks 和 evidence compilation；
2. `CurriculumController`：每个 update 输出结构化 `UpdateControl`，控制 reward params、PPO overrides 和 exploration；
3. `PopulationController`：控制 self-play/frozen/mixture opponent 的 `[B,A]` policy assignment；
4. `Evaluator`：低频实验指标评估；
5. `InstrumentationPlan`：低频 dump/debug/export 调度。

不建议让同名 reward channel 在不同 phase 偷偷改变数学定义；优先拆成多个 channel，再用 active mask / actor weight 做 phase curriculum。

## 当前 MVP 限制

这些是刻意保留的边界，不是隐藏问题：

1. **固定 homogeneous agent roster**：所有 agent 的 actor obs/critic obs/action 维度相同。G1 双机对称 combat 正好适用。
2. **单 trainable learner**：支持 frozen opponent / reference policy routing，但尚不支持多个独立 trainable learners。
3. **同步单进程 runner**：还没有 distributed learner / asynchronous rollout。
4. **MLP diagonal Gaussian actor**：recurrent policy、CNN/policy images、复杂 action distribution 还没接入。
5. **critic bootstrap 已做 carry 优化但仍未 fuse env/reward**：post-transition final/next critic batch 会合并评估并复用下一步 pre-step value；剩余主要开销是小批量场景下的 Python/kernel launch，而不是价值重复计算。
6. **semantic export 不是完整 dumpkit parity**：已经能导出 chunk-local per-agent segments，但还没有 frame recorder、causal chain viewer、scheduled dump、gradsig 全套资产。
7. **G1 reward 还很薄**：adapter 只把 zero-sum HP damage 包装成 channel；真正有价值的 posture/contact/curriculum reward composer 还没迁移。

## 设计文档

更详细的架构契约和迁移路线见 `DESIGN.md`；legacy-inspired 验证用例结果见 `LEGACY_VALIDATION.md`。
