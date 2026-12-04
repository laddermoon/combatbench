# CONTEXT.md — ppoframework

## Purpose

GPU-native multi-agent multi-critic PPO framework MVP for G1 CombatBench. 目标是盘活旧 `baseline/framework/ppo` 的 experiment-centric / multi-critic / curriculum / self-play / debug 资产，同时把执行形态对齐到 RSL-RL 风格 fixed-step vectorized rollout，并让训练热路径 GPU-resident。

## Mental model

三层架构：

1. **Experiment Semantic Plane**：`Experiment` 组合 `RewardComposer`、`CurriculumController`、`PopulationController`、`Evaluator`、`InstrumentationPlan`；每个 update 输出结构化 `UpdateControl` 和 `policy_assignments[B,A]`。
2. **Tensor Transition Plane**：训练热路径。env/reward 用 `[B,A,...]`，storage/learner flatten 成 `N=B*A` 后的 `[T,N,...]`；reward channel 是 `[C,T,N]`。
3. **Semantic Debug Plane**：`semantic.py` 低频导出 chunk-local episode segments。这里允许 Python/D2H；热路径不允许。

关键语义：`terminated` 不 bootstrap，`truncated` 用 pre-reset `final_obs` bootstrap；row reset 会切断所有 agent 的 GAE recurrence。`bootstrap_mask` 和 per-channel `continue_mask` 是正交的：前者控制 TD 中是否用 `V(s')`，后者控制未来 advantage 是否向前泄漏。composer 可在物理 episode 继续时切断某 channel 的逻辑任务 recurrence，这是 legacy `trim_clip` 的 fixed-step 表达。Episode 是导出的语义视图，不是训练数据原子。

## Entry points

- `README.md` — 用法、验证命令、旧资产映射、当前限制。
- `DESIGN.md` — 详细 contract 和迁移路线；改架构前先读。
- `types.py` / `storage.py` — tensor schema 和 mask 语义。
- `gae.py` / `ppo.py` — multi-channel GAE、confidence、advantage combination、PPO update。
- `runner.py` — fixed-step collect/update loop、population routing、checkpoint。
- `experiment.py` — Experiment 组合根；实验语义层，不拥有 rollout/PPO 执行细节。
- `adapters/mjlab_combat.py` — G1 MJLab adapter；使用底层 `auto_reset=False` 并手动 row reset。
- `legacy_cases/` — 旧实验语义启发的框架验证用例：`outcome_reach`、`step_budget`、`frozen_tag`。
- `examples/train_legacy_case.py` — 运行这些验证用例并输出 timing/eval JSON。
- `examples/toy_selfplay_env.py` — 最小 multi-agent correctness/smoke env。

## Verified commands

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench \
  python3 -m pytest -q ppoframework/tests --import-mode=importlib
# verified: 15 passed
```

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  python3 ppoframework/examples/train_toy.py \
  --device cuda:0 --num-envs 32 --num-steps 64 --num-updates 10
# verified: mean_reward 约 -0.591 -> -0.256（机制 smoke，不是 benchmark）
```

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  .venv/bin/python ppoframework/examples/train_g1_combat.py \
  --device cuda:0 --num-envs 16 --num-steps 128 --num-updates 10
```

## Gotchas

- 不要把 per-frame/per-episode Python object materialization 加回 rollout hot path。
- 不要把 reward scalarize 到 env 内；env 应输出 evidence，composer 输出 multi-channel tensors。
- 当前 MVP 只支持 homogeneous fixed roster 和 exactly one trainable policy；frozen opponents 可以存在。
- 不要让同名 reward channel 在不同 phase 偷偷改变数学定义；优先拆 channel，再用 active_mask/actor_weight 做 curriculum。
- post-transition critic evaluation 已合并 final/next 宽 batch，并 carry 下一步 values；不要退回每步两次独立 critic batch。
- `semantic.py` 是慢路径；不要从 PPO update 或 rollout collect 自动调用。
- pytest 需要上面的双 PYTHONPATH 和 `--import-mode=importlib`，否则 monorepo 根 package 会触发错误导入。

## Next work

当前已实现 legacy-inspired validation cases。下一步优先：把这些用例扩展到多 seed benchmark；做 G1 adapter 的 reward channel parity；补 sampling context/exploration parity、dumpkit semantic parity、bootstrap performance optimization。
