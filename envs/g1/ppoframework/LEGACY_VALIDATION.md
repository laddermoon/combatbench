# Legacy-inspired framework validation cases

## 目的

这三个用例用于验证新 GPU-native multi-agent PPO framework 的表达能力，而不是逐行复现旧 humanoid21 实验，也不声称这些 toy dynamics 能代表真实机器人物理。

它们收割的是旧实验线路中的**训练语义资产**：

1. sparse terminal outcome + dense guidance/constraint 的多 critic 组合；
2. direction/time-budget command following 的闭环残差观测与 per-command outcome；
3. frozen opponent / zero-sum adversarial population routing；
4. termination / truncation / logical task completion 三类不同 credit boundary；
5. 用 evaluator 而不是训练内 reward 判断能力；
6. 用 update wall time / frames-per-second 记录训练效率。

## 用例

| case | 收割的旧实验语义 | 主要验证点 |
|---|---|---|
| `outcome_reach` | `v1_skill` 的结果导向终端结算思想，但改成可持续学习的 outcome+guidance 组合 | true terminal 不 bootstrap；timeout bootstrap；terminal quality score；curriculum 改变 actor weight |
| `step_budget` | `v2_stepcmd/stepbudget` 的闭环残差命令、时间预算、连续命令流 | dense servo channels；per-command sparse outcome；物理 episode 继续时 outcome channel 的 logical continuation cut |
| `frozen_tag` | attack/self-play 方向的最小对抗语义 | population assignment；frozen opponent；trainable mask；zero-sum reward |

运行：

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
  python3 ppoframework/examples/train_legacy_case.py \
  --case step_budget --device cuda:0 --num-envs 64 \
  --num-steps 96 --num-updates 40 \
  --checkpoint /tmp/step_budget.pt --json-out /tmp/step_budget.json
```

## 首轮验证结果

配置：`num_envs=64, num_steps=96, num_updates=40, seed=0`。每个 update 是 `96*64*2=12288` learner frames。三个 run 当时并发在同一 GPU 上，timing 只适合作为量级 smoke，不是严肃 benchmark。

| case | eval 起点（update 1） | eval 终点（update 39） | 40 updates wall |
|---|---:|---:|---:|
| `outcome_reach` | success 0.031, min_dist 0.558, success_time 46.7 | success 1.000, min_dist 0.047, success_time 12.7 | 58.8 s |
| `step_budget` | completion 0.344, progress_ratio 0.463 | completion 0.676, progress_ratio 0.809 | 53.2 s |
| `frozen_tag` | capture 0.031, min_dist 0.980 | capture 1.000, min_dist 0.073 | 81.9 s |

观察：

- `outcome_reach` 在约 20 updates 内从基本不成功到 deterministic eval success 1.0，之后 success time 继续下降。
- `step_budget` 单调改善但未到饱和；这正好说明它不是 trivial dense-reward toy，能继续作为 regression case。
- `frozen_tag` 在约 19 updates 达到 capture_rate 1.0，说明 frozen opponent routing、trainable mask 和 zero-sum channel都能形成学习信号。
- `frozen_tag` 每 update 更慢，主要因为 MVP population inference 对每个 policy 都跑全 batch 再按 assignment gather；这验证了 DESIGN 中已声明的性能权衡，后续可 bucket-by-policy 优化。

## Confidence-weighting ablation（单 seed，30 updates）

| case | confidence on | confidence off |
|---|---:|---:|
| `outcome_reach` | success 1.0, success_time 12.95 | success 1.0, success_time 11.86 |
| `step_budget` | completion 0.679, progress_ratio 0.813 | completion 0.583, progress_ratio 0.670 |

这只是单 seed 初步证据，不能得出普遍算法结论。但它表明 framework 已能把旧框架的 confidence weighting 作为可控实验变量，而不是隐藏在训练器实现里。

## 在验证过程中发现并修复的框架问题

1. **缺少 per-channel continuation mask**
   原框架只有物理 stream continuation。`trim_clip`/命令完成这类“物理 episode 继续，但 channel 逻辑任务结束”的语义无法表达。现在 `MultiChannelRewardBatch.continue_mask[C,B,A]` 会与 physical stream mask 在 storage 中恰好合成一次，GAE 使用 `[C,T,N]` recurrence boundary。

2. **frozen population 参数没有真正 freeze**
   `PolicyPopulation(..., trainable=False)` 原来只记录 flag，没有设置 `requires_grad=False`。测试暴露后已修复。

3. **binary sparse outcome 会导致 critic EV 退化**
   `gamma=1` 且 reward 只有 0/1 时，任务解决后 outcome return 几乎恒为 1，EV 失去意义并可能让 confidence 把 outcome channel 完全关掉。`outcome_reach` 已改成 terminal quality score（更快完成得分更高）。这也是旧实验复盘中的重要设计教训：outcome 应该表达质量/时间/程度，而不只是成功 bits。

4. **step budget 的 completion 最初错误奖励 overshoot**
   初版把 progress ratio clamp 到 1.2，导致“超过目标距离”也可能高分；eval 出现 completion 高但 raw progress_ratio 约 3 的不一致。已改为 target-distance score：overshoot 与 undershoot 都受罚。

5. **critic value 计算重复**
   初版每步分别评估 pre-step value 和 post-transition bootstrap value。现在 post-transition final/next critic inputs 合并成一个宽 batch，并把 next-stream value carry 到下一帧，保持 truncation semantics 不变。新增测试验证 carried value 与 stored observation 对齐。

6. **semantic export 看不到 logical recurrence boundary**
   `EpisodeSegment` 现在导出每个 channel 实际被 GAE 使用的 `continue_mask` 以及 physical `stream_continue`，便于未来 dumpkit/viewer 检查 `trim_clip` 类语义。

7. **缺少训练效率指标**
   stats 现在包含 `time/rollout_s`、`time/ppo_s`、`time/update_wall_s`、`time/rollout_frames_per_s`、`time/ppo_frames_per_s`、`time/e2e_frames_per_s`。

## 当前解释边界

- 这些是 framework validation cases，不是 humanoid physics benchmark。
- 当前结果主要是单 seed；不能用来证明 curriculum/confidence 的普遍收益。
- 小模型、小 batch 场景仍受 Python/kernel launch overhead 支配；不能直接把 frames/s 外推到 MJLab G1。
- `step_budget` 的 dense critic EV 仍不稳定，说明 multi-critic confidence/curriculum 交互值得继续研究，而不是隐藏在 scalar reward 里。

## Regression tests

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench \
  python3 -m pytest -q ppoframework/tests --import-mode=importlib
```

当前结果：`15 passed`。
