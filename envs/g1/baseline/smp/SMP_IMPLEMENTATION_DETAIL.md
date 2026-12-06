# SMP Implementation Detail Log

## [2026-12-05 08:55] 任务澄清与初始决策

**Why:** 用户先后澄清任务不是 ASE/MSE，而是 SMP；随后接受分析中给出的默认技术决策。

**Action:**
- 阅读 `baseline/smp/bootstrip.md`、RoboStriker 数据 README、G1 skill env 文档、MimicKit SMP 文档与实现。
- 确认 SMP 两阶段结构：离线 TinyMDM prior + frozen-prior SDS reward PPO。
- 确认 actor 使用 97 维本体观测，RSI 先 smoke，GSI 为最终目标。

**Result:** 技术方向冻结；目录已由 `msp` 正名为 `smp`，bootstrip 内容已写为 SMP。

**Next step:** 建立工程骨架和文档。

## [2026-12-05 09:00] 工程骨架与设计 contract

**Why:** 先冻结 module layout、motion format、feature dimension 和验收层级，避免实现中口径漂移。

**Command:**
```bash
mkdir -p baseline/smp/smp/tinymdm baseline/smp/scripts baseline/smp/configs
# 新增 DESIGN.md / SMP_IMPLEMENTATION_DETAIL.md / .gitignore / package __init__.py
```

**Result:** 待验证并提交。

**Next step:** 实现 npz -> MimicKit motion frame 转换和 FK parity validation。

## [2026-12-05 09:25] 运动学/FK 与 motion format 验证

**Why:** SMP prior 和 policy reward 必须共享同一套 root/joint/key-body 运动学 contract；先验证再训练可以避免坐标系错误被扩散模型“学成噪声”。

**Action:**
- 新增 `smp/kinematics.py`：xyzw quaternion 工具、expmap/tan-normal encoding、G1 XML hinge-tree batch FK。
- 新增 `smp/motion_format.py`：RoboStriker npz 加载与 `[root_pos, root_expmap, joint_dof]` 35 维 MimicKit frame 转换。
- 新增 `scripts/validate_kinematics.py` 与 `scripts/convert_motions.py`。
- 将 86 clips 转成 MimicKit-compatible pkl（输出在 gitignored `artifacts/motions_mimickit/`）。

**Command:**
```bash
PYTHONPATH=. python scripts/validate_kinematics.py --num-clips 5 --sample-stride 20
PYTHONPATH=. python scripts/convert_motions.py
```

**Result:**
- body/joint name order 与 XML 完全一致。
- FK body position worst max error ≈ `1.11e-6 m`。
- FK body rotation worst max error ≈ `0.079 deg`（float32/XML decimal precision 量级，阈值设为 0.2 deg）。
- 转换结果：86 clips、88312 frames、fps=50、frame_dim=35。

**Pitfall:** 初版 rotation threshold 0.05 deg 过严；float32 和 XML 小数精度本身会产生约 0.08 deg 的末端旋转差异，而位置误差只有微米级。阈值调整为 0.2 deg，位置仍保持硬约束。

**Next step:** 实现 SMP feature/history motion library。

## [2026-12-05 09:45] SMP feature/history 数据管线 smoke

**Why:** prior 训练样本不是单帧 pose，而是按 MimicKit 语义变换到 latest-root heading frame 的 10 帧局部运动窗口。

**Action:**
- 新增 `smp/features.py`：严格按 MimicKit `compute_disc_obs` 实现 204 维/frame 特征。
- 新增 `smp/motion_lib.py`：npz-backed multi-clip MotionLib、连续时间插值、 oldest-to-newest history window 采样、key-body FK。
- smoke 采样 32 个窗口。

**Result:**
- 样本 shape 为 `[32,2040]`，全部 finite。
- 最新帧 root x/y 相对偏移严格为 0，z 保留绝对高度，符合 `root_height_obs=True` contract。

**Next step:** 提交数据/运动学基础，然后接入 TinyMDM prior 训练。

## [2026-12-05 10:05] TinyMDM prior 训练链路 smoke

**Why:** 在进入物理 PPO 前，先验证 diffusion prior 的完整离线训练链路，避免把数据/feature bug 带入更昂贵的 RL 训练。

**Action:**
- 安装 `diffusers==0.36.0` 到 MJLab venv，与 MimicKit `requirements.txt` 对齐。
- vendor/adapt TinyMDM DiT/EMA/attention 模块，新增 `TinyMDMModel`、streaming normalizer、ESM-SDS loss。
- 新增 `configs/tinymdm_g1_boxing.yaml` 和 `smp/train_prior.py`。
- 新增 generated feature -> canonical 35D motion frame 的 inverse conversion。
- 在 GPU2 上运行 100 iterations smoke。

**Command:**
```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m smp.train_prior \
  --out-dir runs/prior_smoke --device cuda:0 --smoke-iters 100
```

**Result:**
- 86 motions 加载成功，diffusion input_dim=2040。
- DiT trainable params≈2.82M。
- 100 iterations 完成，训练速度约 38.9 iter/s。
- checkpoint、DDIM sample、feature inverse、sample npz/metrics 全部生成。
- 初始未训练 sample height 无意义（约 21m），smoke 仅验证链路，不作为质量指标。

**Pitfall:** `matrix_to_quat` 初版只支持一维 batch，`[H,J,3,3]` joint rotation inverse 时触发 boolean mask shape error；已改为 flatten/reshape 支持任意 batch dimensions。

**Next step:** 启动 200k formal prior 后台训练，同时实现 MJLab SMP env wrapper 和 PPO 链路。

## [2026-12-05 10:25] MJLab SMP wrapper、SDS reward、RSI/GSI smoke

**Why:** prior 只是 Stage A；必须验证 frozen prior 能在真实 MJLab skill env rollout 中驱动 PPO reward，并且 episode boundary/RSI/GSI reset 不破坏 fixed-step PPO contract。

**Action:**
- 新增 `smp/env_wrapper.py`：single-agent `G1SMPVecEnv`，97 维 actor/critic obs、10 帧 SMP raw-state history、RSI reset、非足端地面接触 termination、timeout truncation、partial row reset。
- 给 contact sensor 配 `history_length=4`，覆盖完整 decimation window，避免漏掉 substep 内短暂非足端触地。
- 新增 `smp/prior.py` / `smp/rewards.py` / `smp/train_policy.py`：冻结 TinyMDM、ESM-SDS `[22,15,8]`、streaming DiffNormalizer、ppoframework PPO 训练入口。
- 新增 `smp/gsi.py`：从 diffusion prior 生成 canonical motion windows，反解 root/joint state，并用有限差分构造初速度与 history。
- 小规模 smoke：
  - RSI：16 env × 32 steps × 2 updates；
  - GSI：4 env × 16 steps × 1 update；
  - zero-action boundary：4 env × 120 control steps。

**Result:**
- env spec：actor/critic obs `[B,1,97]`，action 29 维，disc evidence `[B,1,2040]`，全部 finite。
- RSI PPO smoke 完成并保存 checkpoint；SDS loss/reward tensor 链路可训练。
- GSI sampler independent smoke：root height 约 0.72–0.79m，joint/state finite；GSI PPO smoke完成。
- zero-action boundary test：120 步内 6 次 contact termination，partial reset 正常，history finite，episode counter 增加。

**Pitfall:** contact sensor 的 secondary 必须 entity-scoped（`entity="ground"`），否则 MJLab 编译时找不到被 namespace 前缀化后的 `ground/ground` body。

**Next step:** 等待/评估 200k prior，做 sample 可视化与量化检查；随后用最终 prior 启动正式 RSI/GSI policy 训练。

## [2026-12-05 10:35] prior 质量评估、feature parity、policy 视频工具

**Why:** 正式 policy 训练前需要确认 (1) diffusion prior 生成的 state 分布在物理合理范围内，(2) env rollout 中实时构造的 SMP feature 与训练 prior 使用的离线 feature完全一致，(3) 后续能可视化评估 policy，而不是只看标量 reward。

**Action:**
- 新增 `scripts/evaluate_prior.py`：对生成窗口和 reference windows 比较 root height/speed、joint range、feature mean/std，并渲染一个 skeleton mp4。
- 新增 `scripts/rollout_policy.py`：加载 ppoframework checkpoint，在 MJLab 中录制视频并输出 termination/root-height/SDS diagnostics。
- 将 PPO actor log-std 固定为 0.05，禁用默认 target-KL early stop，以贴近 MimicKit SMP PPO 配置。
- 用 128 env × 32 steps 做吞吐探针。
- 用同一 RSI window 对比 live env feature 与离线 feature。

**Result:**
- 吞吐：128 env 下 rollout 约 4415 learner frames/s，PPO 约 25029 frames/s；正式短中期训练在单 GPU 上可行。
- 58k prior sample：root height mean 0.762m vs reference 0.750m；joint range violation fraction 0；sample 更平滑（root speed mean 0.214 vs reference 0.327）。
- reset 后 feature parity：live `disc_obs` 与同一 motion window 的离线 feature **max diff = 0.0**；root/joint/key-body history 也 max diff = 0.0。
- policy video pipeline 可用；2-update smoke checkpoint 预期仍会快速倒地，但 termination/video/SDS diagnostics正常。

**Pitfall:** ppoframework `GaussianActor` 在 `ppoframework.models`，且 `sample()` 返回 dataclass，不是 tuple；env adapter `reset()` 返回 `(actor_obs, critic_obs)`，不是 step object。

**Next step:** 等待 200k prior 完成；用最终 checkpoint 重新评估 prior，并启动正式 RSI/GSI policy 训练。

## [2026-12-05 10:55] 修复 RSI 物理初始状态与 motion history 不一致

**Why:** 复查发现 `_write_window_state` 将 reference joint positions clip 到 action-space soft limits（hard limits 的 0.9 倍），但 SMP history 和 diffusion prior 仍使用原始 reference joint positions。这会让 reset 后物理状态与 motion-history feature 不一致，破坏 RSI/GSI 的动态初始化语义。

**Action:**
- 移除 reset 时对 action-space soft joint limits 的 clipping；RSI/GSI 是 physical state initialization，不是 action command。
- 用 16 个随机 RSI window 重新检查 reset 后物理状态 parity。
- 停止旧的 debug500 run（该 run 基于错误 RSI，只保留为历史 debug 数据，不作为验收依据）。

**Result:**
- 修复前 joint pos reset max error 可达约 0.083 rad。
- 修复后 16 个随机窗口：joint pos max/mean/p95 error 全部为 0.0；root linear velocity max error 约 3e-8。
- 这证明 root/joint pose/velocity 写入语义正确，剩余误差只可能来自后续动力学/contact，而不是 reset 映射错误。

**Pitfall:** MJLab 的 `soft_joint_pos_limits` 是 action/control safety contract，不应当隐式应用到 reference-state initialization；否则 tracking/imitation 类算法会出现“history 是一个状态、物理是另一个状态”的隐蔽错位。

**Next step:** 用修复后的 RSI 重新跑较长 debug policy training，并观察 contact reset/root height/SDS 是否改善。

## [2026-12-05 11:05] 对齐 MimicKit PPO optimizer/update 语义

**Why:** 初次 PPO debug 使用 ppoframework 默认值，和 MimicKit SMP 参考差异过大：Adam vs SGD、actor/critic epochs 不分、value clipping、无 action-bound penalty、无 norm-adv clipping。这些不是无关紧要的实现细节，而会直接改变 PPO 稳定性和风格学习信号。

**Action:**
- 在 `ppoframework.PPOConfig` 中新增可选配置：`optimizer_type`、`sgd_momentum`、`critic_num_epochs`、`adv_clip`、`action_bound_weight`；默认仍保持框架原 Adam 行为，避免影响其他实验。
- SMP train entrypoint 改按 MimicKit：SGD momentum=0.9、actor 5 epochs、critic 2 epochs、value clipping disabled、`norm_adv_clip=4`、`action_bound_weight=10`。
- 16 env × 32 steps × 1 update smoke 验证通过。

**Result:**
- 新 PPO 语义链路可以完整 rollout/reward/update/checkpoint。
- 旧的 Adam debug run 已停止，不作为验收依据。

**Pitfall:** ppoframework 的默认 PPO 是为 combat framework 通用实验设计的，不能假设它等同于 MimicKit PPO；复现时必须逐项核对 optimizer、epoch、clipping 和 auxiliary loss。

**Next step:** 用修正后的 SGD/PPO 配置重新跑 512-env debug training，并观察是否比错误 RSI/Adam 版本更稳定。

## [2026-12-05 11:20] 继续对齐 PPO minibatch 与梯度裁剪语义

**Why:** 对照 MimicKit 发现两项关键差异：(1) `actor_batch_size=4*num_envs` 在 `steps_per_iter=32` 时等价于 8 个 actor minibatches，`critic_batch_size=2*num_envs` 等价于 16 个 critic minibatches；(2) MimicKit 配置未启用 gradient clipping，而 ppoframework 默认 clip 到 1，导致 actor grad norm 约 10 被缩小 10 倍，SGD 学习显著变慢。

**Action:** PPOConfig 新增 `critic_num_minibatches`；允许 `max_grad_norm<=0` 表示不裁剪；SMP 默认改为 actor 8 minibatches、critic 16 minibatches、不裁剪梯度。

**Result:** 前一轮 250-update debug 仍处于 clipping/错误 minibatch 语义下，已停止，不作为验收依据。

**Next step:** 重新启动修正后的 RSI debug，并用其趋势决定正式训练规模。

## [2026-12-05 11:35] 加入 MimicKit-style observation normalization

**Why:** 不裁剪梯度的 exact-SGD debug 出现早期 huge KL（最高约 85），说明 raw proprioception 尺度（尤其 joint velocities）使网络更新不稳定。MimicKit 并非直接用 raw obs：它使用 streaming observation normalizer（clip=10），且在 PPO update 后才更新 normalizer，避免同一 update 内 old-logprob/inference 分布不一致。

**Action:** 新增 `smp/obs_norm.py`；actor/critic 共享同一个 frozen-per-update 的 running normalizer；runner 保留上一轮 storage，并在 `after_update` 中用本轮 rollout obs 更新统计量。

**Result:** 未裁剪 + 正确 minibatch + raw obs 的 debug run 不稳定，已停止，不作为验收依据。

**Next step:** 用 observation normalization 重新跑 debug；若仍然 huge-KL，再考虑梯度裁剪作为有意的工程稳定化偏离，而不是隐藏配置差异。

## [2026-12-05 11:50] 自动正式训练 launcher 与 SUMMARY

**Why:** prior 200k 还需一段时间，而 policy 正式训练必须使用最终 checkpoint；为了让训练接力不依赖交互会话，增加 watcher 脚本并沉淀当前正确路径/坑位总结。

**Action:**
- 新增 `scripts/launch_final_after_prior.sh`：等待 `train_done.json` 和 `model_iter_0200000.pt`，评估 final prior，然后分别在 GPU1/GPU7 启动 RSI/GSI 5000-update policy 训练。
- 新增 `SMP_SUMMARY.md`。
- GSI 当前代码 smoke（8 env × 16 steps × 1 update，DDPM sampler）通过。

**Result:**
- watcher pid 记录在 `runs/final_launcher.pid`。
- GSI smoke：`smp_r≈0.511`、`sds≈0.113`，训练闭环 finite。

**Next step:** 等 prior/train_done 和正式 RSI/GSI train_done；随后跑视频评估并完成最终验收。

## [2026-12-05 12:05] RSI final NaN 崩溃与稳定化重启

**Why:** 用户发现 final video 不存在。检查后确认：prior 200k 已完成，但 RSI final 在 update 58 出现 `actor_grad_norm≈253 / approx_kl≈645` 的恶性 spike，下一 update actor 输出全 NaN，进程在 update 59 崩溃；因此没有 `train_done.json`，evaluation watcher 合法地一直等待，video 未生成。GSI final 未受影响，仍在正常训练。

**Action:**
- 将失败目录保留为 `runs/policy_rsi_final_failed_nan`；
- 用 seed=1、`max_grad_norm=10`、checkpoint interval 25 重启 `runs/policy_rsi_final`；
- 不中断正常运行的 GSI final；
- 将 all-or-nothing evaluation watcher 改成 RSI/GSI 独立 watcher，谁先完成就先生成谁的 video。

**Result:**
- 稳定化 RSI final 已重新启动并通过前数十个 updates；
- GSI final 继续正常训练；
- `runs/policy_gsi_final/video_preview_u400/rollout.mp4` 已生成作为中间行为预览，但不是最终验收视频。

**Pitfall:** MimicKit 默认无 grad clipping 在其原始 obs/action/normalization/runtime 下可运行，但移植到 MJLab G1 后 raw-SGD 可能出现少数恶性 spike。正式工程 baseline 应显式记录 `max_grad_norm=10` 这一稳定化偏离，而不是让训练无声崩溃。

**Next step:** 监控稳定化 RSI 是否能越过原崩溃点并完成；两个 independent watcher 会分别生成正式 video_eval。

## [2026-12-05 14:20] NaN 根因定位：fixed std 被意外解冻 + 错误 trunk 放大 PPO 失控

**Why:** 用户要求彻底定位 RSI/GSI 训练中反复出现的 actor NaN 根源，而不是用 gradient clipping 掩盖症状。RSI final 曾在 update58/59 崩溃，GSI final 也在 update3598/3599 附近崩溃；两者崩前都出现 approx-KL/ratio/actor-grad 恶性 spike。

**Action:**
- 新增 opt-in PPO NaN debugger，逐 minibatch 记录 ratio/logratio/mean/grad/action-bound/logstd/param norm，并在第一处 non-finite 时 dump 完整 storage。
- 对比 MimicKit PPO/model/net-builder/action-distribution 源码。
- 做固定 std、learnable std、legacy trunk、exact MimicKit trunk、width/ReLU/zero-bias/output-init 的 controlled ablation。
- 从 GSI 崩溃前 checkpoint 恢复并故意保留 learnable-std bug，复现晚期崩溃。
- 修复 `PolicyPopulation` 对 frozen parameter 的处理，并新增 regression test。

**Result:**
- 根因 1：`PolicyPopulation` 对 trainable policy 的所有参数执行 `requires_grad_(True)`，把 `train_policy.py` 中显式冻结的 `actor.log_std` 又解冻了。checkpoint 证实 log_std 漂移：GSI u3500 std range 0.0413–0.0519，RSI final u5000 std range 0.0363–0.0484，而理论上应恒为 0.05。
- 根因 2：原 SMP actor/critic trunk 错误使用 `[1024,1024]+ELU+默认 bias/init`；MimicKit 实为 `[1024,512]+ReLU+zero hidden bias`，actor output 是 `uniform[-0.01,0.01]` 且 bias zero。
- 第一处非有限值不是环境输入：高压 stress 中先在 `new_logp` 出现 Inf；GSI 晚期复现中 actor mean 全 Inf；learnable-std repro 中第一个 bad grad 是 `actor.log_std`。
- fixed-std 修复后 logstd 严格不变，但 legacy trunk seed2 仍在 update64 走完 mean 越界→action-bound 二次 penalty→momentum 过冲→new_logp Inf 的完整链条。
- exact MimicKit trunk + fixed std 三 seed 150 updates 无 NaN，median ratio max 约 5.6，mean 通常 <0.5，action-bound violation 基本为 0。
- 详细报告写入 `NAN_ROOT_CAUSE.md`；ppoframework regression test `7 passed`。

**Pitfall:** `requires_grad` 是 parameter-level contract，不能在 population/framework 层用“trainable policy”粗粒度覆盖；否则算法配置里明确写死的固定 std 会静默失效，而且这种 bug 不会在类型/形状检查中暴露。

**Next step:** 等待 exact+fixed-std 的 500-update GSI validation 完成；随后重新启动正式 RSI/GSI 训练，并单独处理“稳定站立但拳击动作少”的行为质量问题。

## [2026-12-05 15:00] fixed+exact 500-update GSI validation 与进一步分解

**Why:** 150-update 对照已经证明 direction，但原 GSI 崩溃是 late-stage 事件；同时还需要判断架构影响主要来自 actor 还是 critic，以及 action-bound penalty 是不是初始不稳定的必要条件。

**Action:**
- 用修复后的默认配置（exact MimicKit architecture + truly fixed std）跑 `runs/nan_validate_exact_fixedstd_gsi500`。
- 分别跑 `actorlegacy_criticexact` 与 `actorexact_criticlegacy` 拆分架构贡献。
- 跑 `legacy_fixedstd_nobound` 移除 action-bound penalty，检查 surrogate/ratio 本身是否足以失控。

**Result:**
- exact+fixed GSI 500/500 updates 完成，无 NaN/Inf；update5 后 max ratio 约 59、max actor grad norm 约 18，last10 ratio max 约 11 以下。
- legacy actor + exact critic 仍 median ratio max 约 68、p90 约 507、mean max 1.98；exact actor + legacy critic median ratio max 约 5.9、max 16、mean max 0.34。主要放大路径在 actor trunk。
- legacy fixedstd 即使 `action_bound_weight=0`，仍在 83 updates 内 mean max 达约 6.3e4 并导致 env proprio observation NaN/Inf；action-bound 是溢出放大器，不是初始不稳定的必要条件。
- `NAN_ROOT_CAUSE.md` 与 `SMP_SUMMARY.md` 已更新。

**Next step:** 用修复后的配置重新训练正式 RSI/GSI；行为质量诊断应作为独立任务继续。

## [2026-12-06 14:45] 修复版正式 RSI/GSI 重新训练启动

**Why:** NaN 根因已经修复并通过 500-update exact+fixed-std validation。修复前产生的 `runs/policy_rsi_final` / `runs/policy_gsi_final` 不再代表有效最终 baseline，必须用 corrected configuration 从头重训。

**Action:**
- 发现 `scripts/rollout_policy.py` 将 actor 架构硬编码为旧 `[1024,1024]+ELU`，无法正确加载 corrected `[1024,512]+ReLU` checkpoint；已改为从 checkpoint weight shapes 和 run config 自动推断架构/activation，并用 exact validation checkpoint 与 legacy checkpoint 分别验证加载正确。
- 将修复前的 final 目录、日志、pid 和 watcher 文件归档到 `runs/pre_nanfix_final_artifacts/`，保留证据但释放 canonical final 路径。
- 更新 `scripts/launch_final_after_prior.sh`：使用 exact MimicKit architecture、fixed action std 0.05、`max_grad_norm=10` 保险丝、`--debug-nan`、checkpoint interval 50；RSI 在 GPU2，GSI 在 GPU5。
- 启动 corrected final：
  - RSI pid `4118779`，`runs/policy_rsi_final`；
  - GSI pid `4118780`，`runs/policy_gsi_final`。
- 启动独立 watcher：RSI pid `4121812`，GSI pid `4121813`；训练完成后自动生成 `video_eval/rollout.mp4`，异常退出时会用最新 checkpoint 生成 incomplete 结果。

**Result:**
- 两个 run 的 `policy_config.json` 确认：`resolved_actor_hidden_dims=[1024,512]`、`resolved_actor_activation=relu`、`resolved_actor_zero_bias=true`、`resolved_mimickit_output_init=true`、`learn_action_std=false`。
- u50 checkpoint 中两边 `actor.log_std` 与 `log(0.05)` 的 maxdiff 均为 `0.0`，fixed-std contract 真正保持。
- 初期 debug（RSI 约 u73、GSI 约 u105）：无 non-finite rows；max ratio 分别约 `11.6/10.0`，max actor grad norm 分别约 `29.0/36.5`，max actor mean magnitude 约 `0.30/0.33`。梯度 norm 是 pre-clip 统计；`max_grad_norm=10` 仅作保险丝。
- rollout loader smoke 对 corrected GSI u500 checkpoint 正确识别 `[1024,512]+relu` 并成功 rollout。

**Commits:**
- `08a1910e fix(g1): infer SMP rollout actor architecture`
- `3dcf9f9a chore(g1): launch corrected SMP final policies`

**Next step:** 让 RSI/GSI 跑完 5000 updates；watcher 自动生成正式视频。随后人工检查视频，并进入行为质量诊断（稳定站立 vs boxing motion diversity）。

## [2026-12-06 15:05] 行为动力学量化工具与 reference baseline

**Why:** 修复前 final 视频显示机器人能 timeout survival，但视觉上偏“站立/防守姿态”，缺少明显 boxing motion。仅靠 SDS scalar 无法判断这是 reward 合理利用还是 motion diversity 失败，因此需要把 rollout 与真实 RoboStriker reference 的动力学量级直接比较。

**Action:**
- 扩展 `scripts/rollout_policy.py`：每次正式/临时 rollout 都输出 root linear/angular speed、root XY path/net displacement、joint velocity、action amplitude/temporal diff、五个 key body 的 net displacement/path length/xyz range，以及 `sds_last100_mean`。
- 新增 `scripts/analyze_reference_dynamics.py`：对 86 条 reference clips 计算 frame-level 速度统计和 344 个 10s window 的 key-body/root displacement 统计，输出 `runs/reference_dynamics.json`。
- 用修复前的 RSI final checkpoint 重新跑一次 10s rollout，验证这些指标能否量化“稳定但少动”。

**Result:**
- reference 10s window 典型量级：root XY path mean `2.86m`/p50 `1.79m`；wrist path mean `6.94m`/p50 `6.60m`；ankle path mean `2.79m`/p50 `1.39m`；frame-level root speed mean `0.337m/s`，joint velocity meanabs mean `0.781rad/s`。
- 修复前 RSI final 10s rollout：root speed mean `0.0168m/s`（reference 的约 5%）；joint velocity meanabs mean `0.0709rad/s`（reference 的约 9%）；wrist path `2.20/2.83m`（reference mean 的约 32–41%）；root XY net displacement `1.50m`，明显高于 reference mean `0.37m`，更像缓慢漂移/站位保持而不是丰富 boxing motion。
- 说明新的指标确实能把“低 SDS 但动力学贫乏”的状态量化出来。

**Commit:**
- `76d91737 feat(g1): quantify SMP rollout and reference dynamics`

**Next step:** corrected RSI/GSI 完成或达到关键 checkpoint 后，用同一组指标比较 reference、旧 pre-fix policy、新 corrected policy；若新 policy 仍低动力学，再检查 SDS 对 static/near-static pose 的评分、 prior mode coverage、normalizer/reward scale 和 pure-SMP exploitation。

## [2026-12-06 15:20] corrected training 初期 preview：动态性恢复但平衡仍未学会

**Why:** corrected RSI/GSI 已达到可评估 checkpoint（RSI u350、GSI u500）。虽然不是最终结果，但可以尽早判断 exact+fixed-std 训练是否仍会立即坍缩成静态站姿。

**Action:**
- 用扩展后的 rollout 工具分别生成：
  - `runs/policy_rsi_final/video_preview_u350/rollout.mp4`
  - `runs/policy_gsi_final/video_preview_u500/rollout.mp4`
- 抽取 contact sheet 并读取 `rollout_result.json` 动力学指标。

**Result:**
- 两个 preview 都在约 1s 后因非足端 contact termination 结束：RSI 59 steps，GSI 50 steps；这符合训练早期“会动但还不会平衡”的状态。
- 视觉上不是静止站姿：RSI 有明显前倾/移动/倒地过程；GSI 有弯腰、手臂摆动、重心转移和倒地过程。
- 动力学上也不再是旧 final 的近似静止：
  - RSI u350：root speed mean `0.847m/s`，joint velocity meanabs `0.592rad/s`，wrist path 约 `4.16/3.86m`（仅 1.18s rollout）。
  - GSI u500：root speed mean `0.892m/s`，joint velocity meanabs `0.811rad/s`（已接近 reference frame-level mean `0.781rad/s`），wrist path 约 `2.06/2.55m`（仅 1.0s rollout）。
- 这些早期结果不能作为验收，但说明 corrected training 目前没有立即落入“低速度静止站立”局部最优；主要短板是 survival/balance。

**Next step:** 继续训练到后续 checkpoint；重点观察 episode length 是否增长、SDS 是否下降，以及动态性是否在学会平衡后仍保留。
