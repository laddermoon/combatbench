# CombatBench G1 SMP Review

日期：2026-12-06 15:09 CST  
范围：`envs/g1/baseline/smp`  
状态：**prior 已完成；实现链路已闭环；NaN 根因已修复；corrected RSI/GSI formal training 正在进行，尚未最终验收。**

---

## 1. 任务目标

### 1.1 原始目标

在 CombatBench 的 MJLab G1 单机器人 skill environment 中，参考 MimicKit 复现 **SMP / Score-Matching Motion Priors**：

1. 使用 RoboStriker boxing motion data 训练一个可复用的 motion diffusion prior；
2. 冻结该 prior；
3. 在 pure-SMP 设置下，用 prior 提供的 SDS reward 训练 PPO control policy；
4. 让 policy 在**不逐帧跟踪某条 reference clip**的情况下，产生自然、类似拳击数据分布的运动。

### 1.2 已确认的验收边界

当前任务采用以下验收口径：

- **必须完成 Stage A**：训练 boxing TinyMDM motion diffusion prior；
- **必须完成 Stage B**：用冻结 prior 的 SDS reward 在 G1 skill env 中训练 pure-SMP PPO policy；
- actor observation 坚持 frozen **97 维本体感知**，不改成论文式 full-body privileged state；
- RSI 作为工程 debug milestone；
- **GSI 是 final requirement 的一部分**，因为它体现“policy 训练阶段不再依赖原始 motion data”的模块化价值；
- 不要求本阶段完成 downstream combat/location/steering task；
- 不把 SuperMimic-style per-clip completion 作为 SMP 主验收指标。

### 1.3 非目标

以下内容不是当前阶段目标：

- 逐帧跟踪 86 条 clips；
- 训练 combat opponent interaction；
- 使用额外 task reward 强迫 punch/footwork；
- 迁移整个 MimicKit Isaac/Newton runtime。

---

## 2. 一句话现状

**技术链路已经打通，数值根因已经定位并修复；当前真正的剩余问题不是“能不能跑”，而是 corrected pure-SMP policy 能否在 5000 updates 后同时保持平衡和 boxing-like 动态性。**

---

## 3. 已经完成的工作

### 3.1 数据与运动学契约

已完成 RoboStriker 数据到 SMP/MimicKit 语义的对齐：

- 数据：86 clips = 43 original + 43 mirrored；
- 88,312 frames，约 29.44 分钟；
- 50 Hz，与 G1 skill env 控制频率一致；
- SMP compact frame：`root_pos(3) + root_expmap(3) + joint_pos(29) = 35`；
- SMP 内部四元数统一为 `xyzw`，只有写回 MuJoCo/MJLab 时转换 `wxyz`；
- G1 FK 与 RoboStriker `body_pos_w/body_quat_w` 对齐，position error 约 `1e-6 m` 量级；
- key bodies 采用近似 5-point 映射：
  `torso_link + left/right_wrist_yaw_link + left/right_ankle_roll_link`。

关键 parity 已通过：

- 同一个 RSI window reset 后，live env 提取的 SMP feature 与离线 feature max diff 为 `0.0`；
- 修复 soft-limit clipping bug 后，RSI 物理 joint pose 写入误差为 `0.0`。

### 3.2 SMP motion feature / history contract

已实现 MimicKit-style history/feature：

- history `H=10`；
- `global_obs=False`；
- `root_height_obs=True`；
- per-frame dim `204`；
- flat history dim `2040`；
- 不使用 joint velocity feature；
- 特征包含 root pose/velocity、joint rotation tan/norm、key-body relative positions。

### 3.3 Motion diffusion prior

已完成 unconditional multi-clip TinyMDM prior 训练：

```text
runs/prior_full_200k/train_done.json
runs/prior_full_200k/model_iter_0200000.pt
```

训练规模：

```text
200000 iterations
用时约 4578 秒
```

final prior 50-step DDIM 评估关键结果：

| 指标 | generated | reference |
|---|---:|---:|
| root height mean | 0.740 | 0.751 |
| root speed mean | 0.304 | 0.354 |
| root angular speed mean | 0.936 | 1.058 |
| joint range outside frac mean | 0.0015 | - |
| finite | true | true |

解释：prior 生成结果的 root height/speed/angular speed 与 reference 同量级，joint range violation 很低。仍需注意：这只是分布级 sanity check，不等于证明 prior 具有完整 mode coverage。

### 3.4 MJLab SMP env wrapper

已实现 `G1SMPVecEnv`：

- frozen 97-dim actor/critic proprioception；
- 10-frame raw-state SMP history；
- RSI reset；
- GSI reset；
- 10s timeout truncation；
- 非足端地面接触 termination；
- contact sensor `history_length=4`，覆盖完整 4-substep decimation window；
- timeout 是 truncation/bootstrap，contact 是 true terminal/no bootstrap；
- partial row reset 可在 fixed-step PPO rollout 中跨 episode boundary。

### 3.5 SDS reward 与 PPO 对齐

已实现 frozen-prior SDS reward：

- diffusion steps `[22,15,8]` ensemble；
- streaming `DiffNormalizer`；
- `r_smp = exp(-6 * normalized_mean_sds)`；
- reward 在 rollout 后由 `SMPRewardComposer` 计算，而不是 base env 直接返回。

PPO 已尽量对齐 MimicKit：

- actor/critic trunk：`[1024,512] + ReLU + zero bias`；
- actor output：`uniform[-0.01,0.01]` 且 bias zero；
- fixed action std `0.05`；
- SGD lr `1e-4`，momentum `0.9`；
- actor 5 epochs / 8 minibatches；
- critic 2 epochs / 16 minibatches；
- PPO clip `0.2`；
- norm advantage clip `4`；
- action bound weight `10`；
- value clipping disabled；
- actor/critic 共享 streaming observation normalizer，且 normalizer 在 PPO update 后才更新。

corrected formal runs 额外使用：

```text
max_grad_norm = 10
```

这只是工程保险丝，不是 NaN 根因修复。

### 3.6 NaN 根因彻底定位与修复

这是本阶段最重要的底层成果。结论是：**NaN 不是随机 CUDA/环境问题，而是 PPO 更新动力学失控，由两个实现级 bug 叠加触发。**

#### 根因 1：fixed action std 被意外解冻

`train_policy.py` 原本显式设置了：

```python
actor.log_std.requires_grad_(False)
```

但 `PolicyPopulation` 对 trainable policy 的所有参数重新执行 `requires_grad_(True)`，把 fixed std 又解冻了。结果所谓 fixed `std=0.05` 实际一直在被 PPO 训练。

证据：

- 旧 GSI u3500 std 漂到 `0.0413–0.0519`；
- 旧 RSI u5000 std 漂到 `0.0363–0.0484`；
- 故意恢复 bug 后，35 个 updates 内再次爆炸；
- 第一个坏梯度明确是 `actor.log_std`。

#### 根因 2：actor/critic trunk 与 MimicKit 不一致

错误实现使用：

```text
[1024,1024] + ELU + 默认 PyTorch init/bias
```

MimicKit 实际是：

```text
[1024,512] + ReLU + zero bias
actor output uniform[-0.01,0.01], bias zero
```

 controlled ablation 证明主要放大路径在 actor trunk，而不是 critic 或 environment。

#### 修复验证

`runs/nan_validate_exact_fixedstd_gsi500`：

```text
500/500 updates 完成
无 NaN/Inf
actor.log_std maxdiff = 0
median per-update ratio max ≈5.59
```

详细证据链见：

```text
NAN_ROOT_CAUSE.md
```

### 3.7 行为动力学评估工具

已新增两类行为质量工具：

1. `scripts/rollout_policy.py` 自动输出：
   - root linear/angular speed；
   - root XY path/net displacement；
   - joint velocity；
   - action amplitude/temporal diff；
   - torso、双腕、双踝 displacement/path length/xyz range；
   - `sds_last100_mean`。

2. `scripts/analyze_reference_dynamics.py` 输出 reference baseline：
   - `runs/reference_dynamics.json`

reference 10s window 关键量级：

| 指标 | reference mean | reference p50 |
|---|---:|---:|
| root XY path | 2.86 m | 1.79 m |
| wrist path | 6.94 m | 6.60 m |
| ankle path | 2.79 m | 1.39 m |
| frame-level root speed | 0.337 m/s | 0.214 m/s |
| frame-level joint velocity meanabs | 0.781 rad/s | 0.699 rad/s |

修复前 RSI final 的典型值：

| 指标 | pre-fix RSI final |
|---|---:|
| root speed mean | 0.0168 m/s |
| joint velocity meanabs | 0.0709 rad/s |
| wrist path | 2.20 / 2.83 m |

这说明旧 final 虽然 SDS 低、能 timeout survival，但动力学上确实偏“稳定站立/缓慢漂移”，不是理想 boxing behavior。

---

## 4. 当前状态快照

### 4.1 已完成 artifact

| artifact | 状态 |
|---|---|
| `runs/prior_full_200k/train_done.json` | 已完成 |
| `runs/prior_full_200k/model_iter_0200000.pt` | 已存在 |
| `runs/prior_eval_final/eval_ddim50.json` | 已存在 |
| `runs/reference_dynamics.json` | 已存在 |
| `runs/nan_validate_exact_fixedstd_gsi500/train_done.json` | 已完成，500/500 无 NaN |

### 4.2 corrected formal training 正在运行

修复前结果已归档到：

```text
runs/pre_nanfix_final_artifacts/
```

当前 canonical corrected runs：

```text
runs/policy_rsi_final
runs/policy_gsi_final
```

截至 2026-12-06 15:09 左右：

| run | 进度 | 状态 | GPU | 最新 SDS | 最近20轮 SDS mean | episode len mean | non-finite rows |
|---|---:|---|---|---:|---:|---:|---:|
| RSI | 1302/5000 | running | GPU2 | 0.240 | 0.247 | 62.9 steps | 0 |
| GSI | 1921/5000 | running | GPU5 | 0.244 | 0.230 | 67.8 steps | 0 |

注：control step 为 0.02s，因此 60–68 steps 约等于 1.2–1.4s；`episode len mean` 是该 update 内已完成 episode 的平均长度，理论上 timeout 上限为 500 steps。

其他稳定性指标：

- RSI：KL max `0.0245`，ratio max `34.8`，actor mean max `1.279`；
- GSI：KL max `0.0322`，ratio max `43.2`，actor mean max `1.390`；
- 两个 independent watcher 都在运行，训练结束后会自动生成正式 `video_eval/rollout.mp4`；
- 当前还没有：
  - `runs/policy_rsi_final/train_done.json`
  - `runs/policy_gsi_final/train_done.json`
  - corrected 正式 `video_eval/rollout.mp4`

### 4.3 corrected policy 初期 preview

已经评估过两个早期 checkpoint：

```text
runs/policy_rsi_final/video_preview_u350/rollout.mp4
runs/policy_gsi_final/video_preview_u500/rollout.mp4
```

两者约 1 秒后因 contact termination 结束，说明 balance/survival 还没学会；但它们**不是静止站立**：

| 指标 | RSI u350 | GSI u500 | reference frame-level mean |
|---|---:|---:|---:|
| root speed mean | 0.847 m/s | 0.892 m/s | 0.337 m/s |
| joint velocity meanabs | 0.592 rad/s | 0.811 rad/s | 0.781 rad/s |

视觉上也有弯腰、重心转移、手臂摆动和倒地过程。解释：

- 好消息：corrected training 没有立即坍缩成静态站姿；
- 坏消息：当前还不会稳定生存，episodes 很短；
- 这仍是训练早期现象，不能据此判定最终失败或成功。

---

## 5. 接下来的计划

### 5.1 等 corrected RSI/GSI formal training 完成

首先不做干预，让当前 corrected runs 继续跑完：

```text
runs/policy_rsi_final
runs/policy_gsi_final
```

需要检查：

1. 是否完成 5000/5000 updates；
2. 是否全程无 NaN/Inf；
3. `actor.log_std` 是否全程固定；
4. ratio/grad/mean 是否保持有界；
5. episode length 是否增长；
6. SDS 是否下降；
7. watcher 是否生成正式视频。

### 5.2 正式视频与动力学验收

训练完成后比较四类对象：

1. corrected RSI final；
2. corrected GSI final；
3. pre-fix old final；
4. RoboStriker reference dynamics。

重点指标：

- survival / termination type；
- root height；
- SDS mean / last100 mean；
- root speed；
- joint velocity；
- wrist/ankle path length；
- root XY path vs net displacement；
- action amplitude 和 temporal variation。

视频仍需要人工检查，因为纯数值指标不能完全判断“像不像拳击”。

### 5.3 若行为仍偏静态，做 reward/prior 诊断

如果 corrected policy 最终仍然低动力学，应按以下顺序定位，而不是直接加 task reward：

1. **static-pose SDS test**：构造静止或近似静止 history，量化其 SDS 是否异常低；
2. **reference/noise/random/dynamic对照**：比较 reference、static、random、rollout 的 SDS 分布；
3. **prior mode coverage**：检查 diffusion samples 是否覆盖多种拳击 mode，还是只生成少数平滑模式；
4. **SDS normalizer/reward scale**：检查 normalized SDS 是否让静态姿势得到过高 reward；
5. **history/feature 语义复查**：尤其 root velocity、heading frame、key body 映射；
6. **GSI quality**：检查生成初始状态是否偏向某些低动态姿势；
7. **pure-SMP exploitation**：判断 PPO 是否在不违反 SDS 太多的情况下利用“少动但稳定”的局部最优。

### 5.4 可能的后续干预

只有在上述诊断后，才决定是否需要：

- 调整 SDS loss scale / normalizer；
- 改 diffusion sampler 或 inference steps；
- 增加 key bodies 或 motion feature 项；
- 改变 GSI sampling 分布；
- 延长/缩短 episode；
- 调整 contact termination；
- 在严格标记为偏离 pure-SMP 的前提下加入额外 shaping reward。

---

## 6. 当前认为的主要卡点 / 风险

### 6.1 最大卡点：行为质量还没有被证明

目前尚未证明 corrected pure-SMP policy 能同时做到：

- 不摔倒；
- 长时间生存；
- 保持拳击数据那样的动态性；
- 不坍缩成静态站姿或缓慢漂移。

这是当前最重要的开放问题。

### 6.2 pure-SMP reward 可能允许低动态局部最优

已有证据表明，旧 policy 可以在 SDS 较低的情况下保持低速度/低关节活动。这说明 SDS scalar 可能对“轻微晃动、缓慢漂移、防守站姿”过度宽容。是否真的如此，需要 static-pose SDS test 定量确认。

### 6.3 prior mode coverage 尚未充分证明

final prior 的生成统计与 reference 接近，但这不代表它覆盖了所有拳击模式。风险包括：

- 生成样本偏平滑；
- 只覆盖部分常见 mode；
- 多 clip 分布被平均化；
- DDPM/DDIM inference steps 影响高频动作。

### 6.4 数据规模较小

当前 boxing 数据约 29.44 分钟、86 clips。相比 SMP 论文/大型 motion dataset，这个数据量较小，可能限制 prior 泛化和 mode diversity。

### 6.5 GSI 物理一致性仍有风险

GSI 已能生成有限、合理高度/关节范围的 initial windows，但生成 history 反解到物理初始状态本质上仍有风险：

- 生成态可能轻微不自洽；
- 速度/姿态可能不完全满足接触和动力学连续性；
- 某些样本可能导致开局即不稳定。

### 6.6 `max_grad_norm=10` 是显式工程偏离

corrected formal runs 使用 gradient clipping 作为保险丝。它不是 NaN 根因修复，但确实偏离 MimicKit 原始无 clipping 配置。需要保留这个事实，避免把工程稳定化误认为算法复现的一部分。

### 6.7 评价标准仍不完全硬量化

目前已经加入动力学指标，但“像不像拳击”仍需要视频人工判断。后续应尽量形成 hard gate，例如：

- timeout survival rate；
- root/joint/key-body dynamics 不低于 reference 某个分位比例；
- SDS 不高于阈值；
- 多样性/mode coverage 不低于基线。

---

## 7. 关键文档和代码入口

### 文档

- `DESIGN.md`：设计决策与验收边界；
- `NAN_ROOT_CAUSE.md`：NaN 根因完整证据链；
- `SMP_IMPLEMENTATION_DETAIL.md`：详细过程日志；
- `SMP_SUMMARY.md`：正确路径与坑位总结；
- `SMP_REVIEW.md`：本文档。

### 核心代码

- `smp/motion_lib.py`：RoboStriker motion loading / sampling；
- `smp/features.py`：SMP motion features；
- `smp/train_prior.py`：TinyMDM prior training；
- `smp/env_wrapper.py`：MJLab SMP env wrapper；
- `smp/rewards.py`：SDS reward；
- `smp/gsi.py`：generative state initialization；
- `smp/train_policy.py`：pure-SMP PPO training；
- `scripts/rollout_policy.py`：policy video + dynamics evaluation；
- `scripts/analyze_reference_dynamics.py`：reference dynamics baseline；
- `scripts/launch_final_after_prior.sh`：corrected formal training launcher；
- `scripts/watch_one_final_policy.sh`：独立 evaluation watcher。

### 关键 artifact

- prior：`runs/prior_full_200k/model_iter_0200000.pt`
- prior eval：`runs/prior_eval_final/eval_ddim50.json`
- reference dynamics：`runs/reference_dynamics.json`
- corrected RSI：`runs/policy_rsi_final`
- corrected GSI：`runs/policy_gsi_final`
- pre-fix archive：`runs/pre_nanfix_final_artifacts/`

---

## 8. 最近关键提交

```text
2f289645 docs(g1): record early corrected SMP rollout dynamics
69c08c33 docs(g1): document SMP behavior dynamics diagnostics
76d91737 feat(g1): quantify SMP rollout and reference dynamics
791b35bd docs(g1): record corrected SMP final training launch
3dcf9f9a chore(g1): launch corrected SMP final policies
08a1910e fix(g1): infer SMP rollout actor architecture
9d56bb36 docs(g1): document validated SMP NaN root cause
d49eeb88 fix(g1): resolve SMP PPO NaN instability root causes
```

---

## 9. 总结判断

到目前为止，项目已经不再处于“实现不明/训练莫名崩溃”的阶段。已经完成三件底层工作：

1. **SMP 数据、feature、env、reward、prior、PPO 链路全部打通；**
2. **NaN 根因被彻底定位并修复，且有 controlled ablation 与 500-update validation 支撑；**
3. **行为质量不再只依赖主观视频，已有 reference-vs-rollout 动力学量化工具。**

当前最核心的未完成事项是：

> 等 corrected RSI/GSI 跑完，并用正式视频 + 动力学指标判断 pure-SMP 是否真的能学到“既稳定又有拳击动态”的 policy。

当前最核心的卡点是：

> 即使数值训练稳定，pure-SMP reward 是否足以避免低动态/站立式局部最优仍未被证明；如果最终行为仍不合格，需要系统诊断 SDS、prior mode coverage 和 reward exploitation，而不是直接诉诸额外 task reward。
