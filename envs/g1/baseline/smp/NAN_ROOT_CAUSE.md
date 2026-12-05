# SMP PPO NaN Root-Cause Report

日期：2026-12-05  
范围：`envs/g1/baseline/smp` 的 RSI/GSI pure-SMP PPO 训练中反复出现的 actor NaN/Inf 崩溃。

## 结论摘要

这次 NaN 不是随机 CUDA 错误，也不是环境、motion history、obs normalizer 或 checkpoint 一开始就坏了。它是 PPO 更新内部的数值/优化失控，触发链条为：

```text
小 std Gaussian policy 对 mean 位移极度敏感
→ 多 epoch SGD+momentum 使 importance ratio 大幅偏离 1
→ surrogate/action-bound loss 出现大梯度
→ actor mean 越过/远离动作归一化边界
→ action-bound 二次 penalty 与 momentum 发生过冲振荡
→ actor mean 或 Gaussian log-prob 在 float32 中溢出
→ 后续梯度/参数变成 Inf/NaN
```

但上述数学敏感性只是“火药”。真正把系统推到失控区的是两个实现级缺陷叠加：

1. **框架 bug：固定的 action std 被意外解冻**  
   `train_policy.py` 明明设置了 `actor.log_std.requires_grad_(False)`，但 `PolicyPopulation` 初始化时对所有参数执行 `requires_grad_(True)`，把它重新打开。于是 MimicKit 的 `FIXED std=0.05` 在我们的实现里实际上变成了可学习 std。已修复。

2. **SMP actor/critic trunk 与 MimicKit 不一致，显著放大了 PPO mean/ratio 漂移**  
   MimicKit `fc_2layers_1024units` 的实际语义是 **ReLU + `[1024,512]` + zero bias**；我们原先错误地使用了 **ELU + `[1024,1024]` + PyTorch 默认 bias/init**。即使 fixed std 修复后，错误 trunk 仍可在几十 updates 内爆炸；正确 trunk + fixed std 则稳定得多。已将 SMP 默认架构改为 MimicKit exact semantics。

`max_grad_norm` 可以是有价值的工程保险丝，但它不是根因解释；不能用 clipping 掩盖上述两个实现 bug。

## 证据链

### 1. 崩溃前输入和 checkpoint 都是 finite

检查了 RSI/GSI rollout storage、motion/history、obs normalizer、崩溃前 checkpoint：

- `obs/actions/log_probs/values/rewards` finite；
- obs normalizer mean/std finite；
- 崩溃前 checkpoint 的 actor 参数和 optimizer momentum finite；
- 所以第一处坏值不是环境输入或数据文件带来的。

### 2. 旧代码路径下第一处非有限值出现在 PPO actor update 内部

高压 stress run（提高 LR 以加速复现）抓到：

```text
stage=actor_after_eval
tensor=new_logp
finite_count=0 / 2048
inf_count=2048
nan_count=0
```

也就是说 actor mean 当时仍可以是 finite，但 Gaussian log-prob 的平方残差项已经先在 float32 中溢出。

GSI 晚期复现抓到：

```text
stage=actor_after_eval
tensor=mean
finite_count=0 / 59392
inf_count=59392
```

以及故意恢复 learnable-std bug 后抓到：

```text
stage=actor_after_backward
bad_grads=["actor.log_std"]
grad_maxabs≈7.98e29
```

这说明存在两条相连但略有先后的失败路径：

- mean 网络先爆，导致 log-prob 溢出；
- trainable log_std 提供额外的不稳定梯度通道，并可能成为第一个非有限梯度。

### 3. 固定 std 确实没有固定：checkpoint 中 log_std 持续漂移

理论上所有维度应恒等于：

```text
log(0.05) = -2.995732
```

实际 checkpoint：

| run | checkpoint | log_std max abs deviation | std range |
|---|---:|---:|---:|
| `policy_gsi_final` | u3500 | 0.1904 | 0.0413–0.0519 |
| `policy_rsi_final` | u5000 | 0.3212 | 0.0363–0.0484 |
| `nan_dbg_gsi3500_s0` | u3680 | 0.1835 | 0.0416–0.0526 |

这直接证明 `log_std` 被训练了。根因代码在 `ppoframework/population.py`：population 构造时对 trainable policy 的所有参数重新 `requires_grad_(True)`。

### 4. 故意恢复 learnable-std bug 后迅速复现爆炸

从接近原崩溃点的 `nan_dbg_gsi3500_s0/checkpoint_u003680.pt` 恢复，显式允许 log_std 训练：

```text
runs/nan_dbg_learnstd_repro3680
```

35 个 completed updates 内爆炸。崩溃 update 的逐 minibatch 记录显示：

```text
update 3713:
  mean 从约 1.5 增至 3–6
  action-bound loss 从约 0.002 增至 3+
  logratio_min 达到约 -5e4

update 3714:
  mb0: mean_maxabs≈6.75, bound_loss≈9.82
  mb1: mean≈12.2,  grad≈1.77e4
  mb2: mean≈67.1,  grad≈1.83e5
  mb3: mean≈205,   grad≈1.12e6
  mb4: mean≈4.83e4, grad≈1.66e10
  下一 backward: actor.log_std grad 非有限
```

这基本把“mean 越界 → action-bound 二次 penalty → momentum/大梯度过冲 → 数值溢出”的最后一环直接拍下来了。

### 5. fixed-std 修复有效，但错误 trunk 仍能独立造成爆炸

修复 `PolicyPopulation` 后，`log_std` 在 checkpoint 中严格保持不变：

```text
nan_dbg_legacy_fixedstd_s0 final checkpoint:
logstd maxdiff = 0.0
```

但错误架构 `[1024,1024]+ELU` 仍不稳定：

| configuration | seeds/updates | median ratio max | p90 ratio max | worst outcome |
|---|---:|---:|---:|---|
| legacy trunk + trainable std（旧 bug） | seed0, 150u | 141.8 | 1321.4 | ratio max 5737, grad max 2616 |
| legacy trunk + fixed std | seed0, 150u | 31.9 | 101.0 | ratio max 13159, grad max 755 |
| legacy trunk + fixed std | seed1, 150u | 99.8 | 559.1 | ratio max 10540, grad max 5417 |
| legacy trunk + fixed std | seed2 | 234.9 | 3195.2 | **update64 crash**, grad max 5.5e10 |
| exact MimicKit trunk + fixed std | seeds0–2, 150u | ≈5.6 | ≈8.5 | bounded early spike, no crash |

所以 fixed std 是必要修复，但不是唯一因素；错误 trunk 是独立的强放大器。

### 6. fixed-std + 错误 trunk 的完整崩溃序列

`runs/nan_dbg_legacy_fixedstd_s2` 在 update64 崩溃，`log_std` 全程精确冻结在 `-2.995732`。关键过程：

```text
update62: mean≈1.3–1.6，bound_loss 很小，尚可控
update63: ratio spike 后 mean 增至 3.7–4.7，action-bound penalty 激活
update64:
  mb0:  mean≈4.67,  bound_loss≈0.595, grad≈192
  mb2:  surrogate/ratio spike, grad≈7880
  mb10: bound_loss≈40.7, grad≈6390
  mb16: mean≈39.6,  bound_loss≈2340
  mb19: mean≈186,   param_norm 已从约31涨到131
  mb20: mean≈1.34e5, bound_loss≈1.73e10, grad≈5.53e10
  下一 eval: new_logp 出现 Inf，debugger fail
```

这证明即使完全冻结 std，错误 trunk + 小 std + 多 epoch momentum PPO 仍可以走完整失控链。也就是说：**错误架构不是无关紧要的超参差异，而是能让同样的 PPO 数值机制从“尖锐但可恢复”变成“反复发散”的根因之一。**

### 7. 正确 MimicKit trunk + fixed std 的对照结果

`nan_dbg_exact_fixedstd_s0..s2`：

```text
median per-update ratio max ≈5.4–5.7
p90 ≈8.3–8.7
mean_maxabs 通常 <0.5
action-bound violation 基本为 0
3 个 seed 均完成 150 updates，无 NaN/Inf
```

仍有早期 update2 附近的 transient spike（例如 ratio max 157 或 559），但它是有界、一次性的初始化瞬态，随后迅速回到个位数/十几的 ratio 区间。它不应与 recurrent runaway 混为一谈。

## 为什么 trainable log_std 危险

对角 Gaussian 的 log-prob 大致为：

```text
logp(a) = -0.5 * sum(((a - mean) / std)^2) - sum(logstd) + const
```

当 `std=0.05` 时，`1/std²=400`。mean 每个维度只移动 `0.05`，单维 squared term 就变化约 1；29 维叠加后 log-ratio 很容易达到几十甚至几百。

如果 std 还被训练：

1. std 变小会进一步放大 `1/std²`；
2. logprob/ratio 对 mean 和 residual 的敏感度更高；
3. logstd 本身还引入额外梯度通道；
4. ratio 爆炸时 logstd 梯度可以和 mean 梯度一起被 momentum 放大；
5. 形成正反馈。

这解释了为什么旧实现中即使 std 只从 0.05 漂到约 0.041–0.052，也会让已经尖锐的 PPO 更新更容易失控。

## 为什么错误 trunk 危险

MimicKit 的实际 actor/critic trunk 是：

```text
Linear(97→1024) + ReLU + Linear(1024→512) + ReLU
zero-initialized hidden biases
actor output: uniform[-0.01,0.01], zero bias
```

原实现错误为：

```text
Linear(97→1024) + ELU + Linear(1024→1024) + ELU
PyTorch 默认 bias/init
actor output: 默认初始化后再乘 0.01
```

粒度消融显示：

- 只修 output init、保留错误 trunk：仍然不稳定；
- 只修 trunk：显著稳定；
- 只改 zero bias：基本无效，甚至很快爆炸；
- width `[1024,512]` 或 ReLU 单独都能明显缓解，二者组合最稳定。

因此 trunk mismatch 是主要架构放大因素，zero bias 不是关键；output init 正确是必要的复现细节，但不能单独修复错误 trunk。

最初的联合消融把 actor/critic trunk 一起切换；后续拆分实验证明主要数值放大路径在 actor trunk（见“额外分解实验”）。critic 架构仍属于 MimicKit 复现 contract，应一并修正。

## 已实施修复

1. `ppoframework/population.py`  
   trainable population 不再强行 re-enable 参数梯度；只冻结显式标记为 frozen 的 population member。这样策略内部的 parameter-level freeze（例如 fixed log_std）会被保留。

2. `ppoframework/tests/test_runner.py`  
   新增回归测试：trainable population 必须保留显式 frozen parameter。

3. `smp/train_policy.py`  
   SMP 默认架构改为 MimicKit exact semantics；`--legacy-arch` 仅用于 debug/ablation。

4. `ppoframework/ppo.py`  
   增强 opt-in NaN debugger：
   - per-minibatch incremental JSONL（崩溃前记录不丢）；
   - mean/ratio/logratio/grad/action-bound/logstd/param norm；
   - first-nonfinite dump。

5. `smp/train_policy.py`  
   新增 `--learn-action-std` 仅用于复现/消融旧 bug；正常 SMP 训练不应使用。

## 不应误判为根因的因素

- **环境 contact/termination**：失败 update 的输入 storage finite；
- **obs normalizer**：finite，且 fixed-std 错误架构仍可复现崩溃；
- **checkpoint 初始损坏**：崩溃前 checkpoint finite；
- **grad clipping 缺失**：MimicKit 本身也不 clip； clipping 是保险丝而非根因；
- **GSI 特有数据损坏**：RSI 也发生同类 ratio/grad 失控，GSI 只是更易在晚期触发；
- **随机 CUDA nondeterminism**：同一类崩溃可按配置/seed 重复诱发，且有明确逐 minibatch 数值链。

## 额外分解实验

### actor trunk 是主要架构放大器，不是 critic 先坏

在 fixed std 下进一步拆分 actor/critic：

| actor | critic | 150u 结果 |
|---|---|---|
| legacy `[1024,1024]+ELU` | exact `[1024,512]+ReLU` | median ratio max `68.1`，p90 `506.8`，max `2663`，mean max `1.98`，grad max `882` |
| exact `[1024,512]+ReLU` | legacy `[1024,1024]+ELU` | median ratio max `5.7`，p90 `8.8`，max `16.0`，mean max `0.38`，grad max `27.4` |

因此架构导致数值不稳定的主要路径在 **actor mean 网络本身**：错误 actor trunk 即使搭配正确 critic 仍持续大 ratio；正确 actor trunk 即使搭配错误 critic 也保持低 ratio/low mean。critic 架构仍应修正以忠实复现 MimicKit，但它不是这股 NaN 不稳定性的主要放大器。

### action-bound 是放大器，不是初始不稳定性的必要条件

`legacy actor + fixed std + action_bound_weight=0` 仍然在 83 个 updates 内失控并导致环境 observation NaN：

```text
runs/nan_dbg_legacy_fixedstd_nobound_s2
median ratio max ≈329
p90 ≈2788
max ≈21111
grad max ≈35268
mean max ≈62582
最终在 rollout 中触发:
ValueError: NaN/Inf detected in observation actor/proprio_obs_v1
```

这说明 PPO surrogate/ratio/momentum 本身已经足够把错误 actor 推到极端；MimicKit 的 action-bound penalty 不是“错误奖励”或根因。它的二次 penalty 在 mean 越界后会显著加速数值溢出，但即使完全移除它，底层不稳定仍存在。

## fixed std + exact architecture 的 500-update GSI validation

`runs/nan_validate_exact_fixedstd_gsi500` 已完整完成 500/500 updates，无 NaN/Inf；final checkpoint 中 `actor.log_std` 与初始 `log(0.05)` 的 maxdiff 精确为 0，actor 参数全部 finite：

```text
median per-update ratio max ≈5.59
p90 ≈9.31
after update5:
  max ratio ≈59.3
  max actor grad norm ≈18.0
  max mean magnitude ≈1.2
last 10 updates:
  mean ratio max ≈6.7
  max ratio max ≈11.0
  mean magnitude ≈0.84 以下
action-bound loss 最大约 0.017，长期基本不激活
```

唯一较大的 spike 仍在 update2 初始化瞬态（ratio max≈884），但它没有造成持续漂移；从 update5 后系统一直处于有界范围。这与 legacy actor 的 recurrent runaway 形成鲜明对比。

## 当前剩余风险

1. 正确架构 + fixed std 仍保留 MimicKit 固有的高敏感 PPO 动力学，早期可出现 bounded ratio spike；这不是 NaN，但说明系统没有很大安全边际。
2. 500-update GSI validation 强于短程 smoke，但还不能数学上保证 5000-update 永远不会遇到极端 batch；因此正式训练保留 optional grad clipping 作为保险丝是合理的，只是不能再把它当成根因修复。
3. 行为质量问题（稳定站立但拳击动作少）是独立问题，不能用本次 NaN 修复自动解释或解决。

## 关键 artifact

```text
runs/nan_dbg_learnstd_repro3680/nan_debug/ppo_debug_u003714.jsonl
runs/nan_dbg_learnstd_repro3680/nan_debug/nan_dump_u003714_actor_after_backward.json
runs/nan_dbg_legacy_fixedstd_s2/nan_debug/ppo_debug_u000064.jsonl
runs/nan_dbg_legacy_fixedstd_s2/nan_debug/nan_dump_u000064_actor_after_eval.json
runs/nan_dbg_exact_fixedstd_s0..s2
runs/nan_dbg_actorlegacy_criticexact_s0
runs/nan_dbg_actorexact_criticlegacy_s0
runs/nan_dbg_legacy_fixedstd_nobound_s2
runs/nan_validate_exact_fixedstd_gsi500
```
