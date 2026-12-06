# CombatBench G1 SMP Summary

## The Correct Path

### 1. 数据与运动学契约

- 数据源：`envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226/*.npz`
- 共 86 clips（43 original + 43 mirrored），50 Hz，约 88k frames。
- SMP frame 使用 MimicKit-style compact format：
  `root_pos(3) + root_expmap(3) + joint_pos(29) = 35`。
- 所有 SMP 内部四元数均为 **xyzw**；只有写回 MuJoCo/MJLab 时转 **wxyz**。
- G1 FK 来自 MJCF XML 的 hinge-chain 实现，已用 RoboStriker `body_pos_w/body_quat_w` 验证：
  position error 约 `1e-6 m` 量级，rotation error 约 `0.08 deg` 量级。

验证命令：

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/smp
PYTHONPATH=. /data1/mono/things/combatbench/envs/g1/.venv/bin/python scripts/validate_kinematics.py
```

### 2. SMP motion feature contract

- history：`H=10`，oldest → latest。
- `global_obs=False`：XY 和水平速度等量使用 latest root heading inverse frame。
- `root_height_obs=True`：Z 保留绝对高度。
- per-frame layout：
  1. root pos obs，3 维；
  2. root rotation tan/norm，6 维；
  3. joint rotations tan/norm，`29*6=174` 维；
  4. key-body relative positions，`5*3=15` 维；
  5. root linear velocity，3 维；
  6. root angular velocity，3 维。
- per-frame dim `204`；flat history dim `2040`。
- key bodies：`torso_link + left/right_wrist_yaw_link + left/right_ankle_roll_link`。
- 不使用 joint velocity feature（`disc_dof_vel_obs=False`）。

关键 parity 结果：同一个 RSI window reset 后，live env 提取的 `disc_obs` 与离线 feature 计算的 max diff 为 `0.0`。修复 soft-limit clipping 后，物理 joint pose 写入误差也为 `0.0`。

### 3. 训练 motion diffusion prior

入口：

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/smp
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench/envs/g1/baseline/smp \
CUDA_VISIBLE_DEVICES=<gpu> /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  -m smp.train_prior --out-dir runs/prior_full_200k --device cuda:0
```

配置：`configs/tinymdm_g1_boxing.yaml`

- TinyMDM DiT，2 layers，4 heads，head dim 64；
- diffusion timesteps 50；
- epsilon prediction，L1 loss，squaredcos_cap_v2；
- EMA enabled；
- batch 512，lr 2e-4；
- 200k iterations；
- prior 是 unconditional multi-clip prior。

评估命令：

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench/envs/g1/baseline/smp \
CUDA_VISIBLE_DEVICES=<gpu> /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  scripts/evaluate_prior.py \
  --prior-model runs/prior_full_200k/model_iter_0200000.pt \
  --device cuda:0 --num-samples 256 --inference-steps 50 --sampler ddim \
  --out runs/prior_eval_final/eval_ddim50.json --render
```

中间质量参考（108k checkpoint）：

- reference SDS mean 约 `0.021`；feature-noise SDS mean 约 `2.1`，说明 SDS 有清晰区分度；
- 10-step DDIM samples 偏平滑；50-step DDIM samples 的 root speed 分布更接近 reference；
- generated root height 约 `0.74–0.76m`，与 reference 接近；
- joint range violation 接近 0。

### 4. pure-SMP PPO policy 训练

入口：

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench/envs/g1/baseline/smp \
CUDA_VISIBLE_DEVICES=<gpu> /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  -m smp.train_policy \
  --prior-model runs/prior_full_200k/model_iter_0200000.pt \
  --out-dir runs/policy_rsi_final \
  --device cuda:0 \
  --num-envs 512 --num-steps 32 --num-updates 5000 \
  --checkpoint-interval 50 \
  --max-grad-norm 10 \
  --mimickit-exact-arch --action-std 0.05 --debug-nan \
  --initialization rsi
```

GSI 版本：

```bash
# 同上，但替换/追加：
--out-dir runs/policy_gsi_final \
--initialization gsi \
--gsi-buffer-size 4096 --gsi-batch-size 256 \
--gsi-sampler ddpm --gsi-inference-steps 10
```

关键语义：

- actor/critic observation 都是 frozen 97-dim proprioception；
- base env reward 恒为 0，SDS reward 在 rollout 后由 `SMPRewardComposer` 计算；
- fixed diffusion steps `[22,15,8]`；
- `r_smp = exp(-6 * normalized_mean_sds)`；
- 使用 streaming `DiffNormalizer`（mean absolute error per diffusion timestep）；
- episode length 10s；
- 非足端地面接触 termination；contact sensor `history_length=4` 覆盖完整 decimation window；
- timeout 是 truncation/bootstrap，contact 是 true terminal/no bootstrap。

PPO 对齐 MimicKit：

- actor/critic trunk 使用 MimicKit `fc_2layers_1024units` 真实语义：`[1024,512] + ReLU + zero hidden bias`；
- fixed action std 0.05（必须在 parameter 层真正冻结，不能被 population/framework 重新 requires_grad）；
- actor output 使用 MimicKit 语义：`uniform[-0.01,0.01]` 且 bias zero；
- SGD lr 1e-4，momentum 0.9；
- gamma 0.99，GAE lambda 0.95；
- PPO clip 0.2；
- actor 5 epochs / 8 minibatches；
- critic 2 epochs / 16 minibatches；
- norm advantage clip 4；
- action bound weight 10；
- critic value clipping disabled；
- actor/critic 共享 MimicKit-style streaming observation normalizer，normalizer 在 PPO update 后才更新；
- corrected formal runs 额外使用 `max_grad_norm=10` 作为工程保险丝；这是显式记录的稳定化偏离，不是 NaN 根因修复。

### 5. 评估 trained policy

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench/envs/g1/baseline/smp \
CUDA_VISIBLE_DEVICES=<gpu> /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  scripts/rollout_policy.py \
  --checkpoint runs/policy_rsi_final/checkpoint_latest.pt \
  --prior-model runs/prior_full_200k/model_iter_0200000.pt \
  --out-dir runs/policy_rsi_final/video_eval \
  --device cuda:0 --steps 500
```

输出：

- `rollout.mp4`
- `rollout_result.json`：termination、root height、SDS mean/max、unnormalized SMP reward、推断出的 actor hidden dims/activation。

`rollout_policy.py` 不再硬编码旧 `[1024,1024]+ELU` actor；它会从 checkpoint weight shapes 和同目录 `policy_config.json` 自动推断 corrected `[1024,512]+ReLU` 或 legacy architecture，可用 `--actor-activation` 手动覆盖。

每次 rollout 还会输出行为动力学指标：root linear/angular speed、root XY path/net displacement、joint velocity、action amplitude/temporal diff、五个 key body 的 net displacement/path length/xyz range、以及 `sds_last100_mean`。这些指标用于判断 policy 是否真的产生 boxing-like motion，而不是只生存/站立。

reference 动力学 baseline 可用下面命令生成：

```bash
PYTHONPATH=/data1/mono/things/combatbench/envs/g1:/data1/mono/things/combatbench/envs/g1/baseline/smp \
/data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  scripts/analyze_reference_dynamics.py \
  --out runs/reference_dynamics.json
```

当前 86 clips、344 个 10s windows 的关键参考量级：

- root XY path：mean `2.86m`，p50 `1.79m`；
- wrist path：mean `6.94m`，p50 `6.60m`；
- ankle path：mean `2.79m`，p50 `1.39m`；
- frame-level root speed：mean `0.337m/s`；
- frame-level joint velocity meanabs：mean `0.781rad/s`。

修复前 RSI final 的对应量级明显偏低：root speed mean `0.0168m/s`、joint velocity meanabs mean `0.0709rad/s`、wrist path `2.20/2.83m`。这说明“低 SDS + timeout survival”仍可能对应动力学贫乏的站立/缓慢漂移行为，不能只凭 SDS scalar 验收。

### 6. 当前 corrected formal training 安排

`runs/prior_full_200k` 已完成。修复前的 final runs、日志和 watcher 状态已归档到：

```text
runs/pre_nanfix_final_artifacts/
```

当前 canonical `runs/policy_rsi_final` 与 `runs/policy_gsi_final` 是 NaN 根因修复后的重新训练，不再是旧结果。`scripts/launch_final_after_prior.sh` 使用：

- exact MimicKit architecture；
- fixed action std 0.05；
- `max_grad_norm=10` 保险丝；
- `--debug-nan` per-minibatch diagnostics；
- checkpoint interval 50；
- RSI：GPU2；
- GSI：GPU5。

两个 independent watcher 分别等待对应训练结束：

- 训练正常完成：用 `checkpoint_latest.pt` 生成 `video_eval/rollout.mp4`；
- 训练异常退出：用最新 checkpoint 生成 incomplete 标记的视频，避免无声等待。

检查方式：

```bash
ps -p $(cat runs/policy_rsi_final.pid) -o pid,stat,etime,cmd
ps -p $(cat runs/policy_gsi_final.pid) -o pid,stat,etime,cmd
ps -p $(cat runs/watch_rsi_final.pid) -o pid,stat,etime,cmd
ps -p $(cat runs/watch_gsi_final.pid) -o pid,stat,etime,cmd
tail -f runs/policy_rsi_final.log
tail -f runs/policy_gsi_final.log
```

## Pitfalls & Solutions

### Issue: `msp` / `ase` / `mse` 命名混乱

- **Symptom:** 最初任务路径和正文出现过 `msp/ase/mse`。
- **Root cause:** 任务书拼写多次修正。
- **Solution:** 以 `baseline/smp` 为 canonical 目录；`bootstrip.md` 保留原始输入但不作为模块名。

### Issue: MuJoCo wxyz 与 MimicKit xyzw 混用

- **Symptom:** 姿态/速度/feature 会出现隐性翻转或 rotation mismatch。
- **Root cause:** MuJoCo 使用 wxyz，MimicKit/SMP 内部工具使用 xyzw。
- **Solution:** 所有 SMP 内部统一 xyzw，仅在 `write_root_state_to_sim` 和读取 MJLab root quaternion 的边界转换。

### Issue: contact sensor 找不到 `ground`

- **Symptom:** 编译时报 `unrecognized name 'ground' of object`。
- **Root cause:** MJLab entity-scoped body 名称会变成 `ground/ground`；secondary match 若不指定 entity，会按 literal MuJoCo name 查找。
- **Solution:** secondary 使用 `ContactMatch(..., entity="ground")`。

### Issue: substep 内短暂触地被漏检

- **Symptom:** 非足端接触只检查 control-step 末端 force，可能漏掉 decimation 中间触地。
- **Root cause:** control dt 是 4 个 physics substeps。
- **Solution:** contact sensor 配 `history_length=4`，同时检查 current force 和 force history。

### Issue: RSI 物理状态与 motion history 不一致

- **Symptom:** reset 后 joint pos 最大误差约 `0.083 rad`。
- **Root cause:** 错误地把 reference joint states clip 到 action-space soft limits（hard limit 的 0.9 倍），但 motion history 仍存原始 reference states。
- **Solution:** RSI/GSI 是 physical state initialization，不做 soft-limit clipping；修复后 16 个随机窗口 joint pos max/mean/p95 error 全为 `0.0`。

### Issue: ppoframework 默认 PPO 不等于 MimicKit PPO

- **Symptom:** 初期训练几乎无进步或出现巨大 KL spike。
- **Root cause:** ppoframework 默认 Adam、同 actor/critic epochs、4 minibatches、value clipping、grad clipping、无 action-bound loss；MimicKit配置完全不同。
- **Solution:** 增加显式配置并对齐 MimicKit：SGD momentum、分 epoch/minibatch、无 value clipping、action-bound penalty、norm-adv clip、observation normalization。

### Issue: raw proprioception 导致 SGD 更新不稳定

- **Symptom:** 不裁剪梯度时 early KL spike 可达数十。
- **Root cause:** raw joint velocities/action/height 尺度差异大；MimicKit 实际使用 streaming observation normalizer。
- **Solution:** actor/critic 共享 `ObsNormalizer(clip=10)`；rollout/update 期间 frozen，PPO update 后批量更新统计量。debug 中 SDS 随后从约 `0.23` 降到约 `0.19–0.20`，EV 升到约 `0.83`。

### Issue: PPO actor NaN/Inf 反复崩溃

- **Symptom:** RSI/GSI 训练中先出现 `approx_kl`、ratio、actor grad 恶性 spike，随后 actor 输出全 NaN/Inf，进程崩溃。
- **Root cause:** 两个实现缺陷叠加：(1) `PolicyPopulation` 把显式冻结的 `actor.log_std` 重新 `requires_grad_(True)`，导致所谓 fixed std 实际被训练；(2) actor/critic trunk 错用 `[1024,1024]+ELU+默认 bias/init`，而 MimicKit 实为 `[1024,512]+ReLU+zero bias`，错误 actor trunk 显著放大 ratio/mean runaway。
- **Solution:** 修复 population 的 frozen-parameter preservation；SMP 默认改为 exact MimicKit architecture；增加 opt-in per-minibatch NaN diagnostics。详细证据见 `NAN_ROOT_CAUSE.md`。
- **Lesson:** `max_grad_norm` 可以作为保险丝，但不能当根因修复；必须先修正 action-std freeze 和 architecture contract。

### Issue: prior 生成样本偏平滑

- **Symptom:** 10-step sampler 的 root speed mean 低于 reference。
- **Root cause:** 少步 DDIM/DDPM sampling 会平均掉部分高频动作。
- **Solution:** prior 质量评估使用 50-step DDIM；GSI 默认仍保留 MimicKit reference 的 DDPM 10 steps，可通过 CLI 调整。

## Current Status Note

200k prior 已完成。修复前产生过 video/metrics 的 RSI/GSI final artifacts 已归档到 `runs/pre_nanfix_final_artifacts/`，只能作为历史 baseline 和 NaN 证据，不能作为 corrected SMP 验收结果。

数值根因修复后：

- `runs/nan_validate_exact_fixedstd_gsi500` 已完成 500/500 updates 且无 NaN/Inf；
- corrected formal RSI/GSI 已从头重新训练；
- u50 checkpoint 确认两边 `actor.log_std` 完全固定；
- 初期 per-minibatch diagnostics 无 non-finite rows，ratio/mean 均保持有界。

仍需等待 corrected RSI/GSI 跑完 5000 updates 并人工检查正式视频；随后单独处理“能稳定站立但拳击动作不够丰富”的行为质量问题。
