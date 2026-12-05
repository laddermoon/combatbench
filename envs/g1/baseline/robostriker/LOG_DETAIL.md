# RoboStriker MJLab 移植 Detail Log

## [2026-12-03 00:29] 启动 Phase0 数据/索引/坐标对齐验证

**Why:** 用户确认开工，并确认采用 MJLab/rsl_rl 扩展路线、直接对齐 upstream noise/DR、本地 TensorBoard、自行选择除 GPU3/GPU5 外的空闲 GPU。Phase0 目标是在训练前确认原版 boxing npz 的 joint/body ordering、坐标系、quaternion/velocity 语义，避免后续 reward/reset 全部建立在错误索引上。

**Initial evidence:**

- 原版 npz：`/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226`
- 86 files = 43 original + 43 mirror，`fps=50`，总时长约 1766s。
- npz 不存 joint/body names；`csv_to_npz.py` 直接 dump Isaac `robot.data.joint_pos` 和 `robot.data.body_pos_w`，因此输出顺序是 Isaac/PhysX articulation 顺序，不是输入 csv joint list 顺序。
- MJLab G1 joint order 已用 `mjlab_skill` env 查询，为左右腿各 6、waist 3、左右臂各 7 的 MJCF tree order；body order也是 `pelvis -> left leg -> right leg -> waist -> left arm -> right arm`。
- 抽查 `kangning-001.npz` 的 body z 分布显示低位脚部 body 不在 MJCF ankle indices，说明 body ordering 很可能不同，必须提取 Isaac ordering。

**Next step:** 使用 Isaac Lab 环境实例化 upstream `G1_CYLINDER_CFG`，导出真实 `joint_names/body_names`，并与 MJLab names 对齐生成显式 mapping。

## [2026-12-03 00:36] Isaac/PhysX ordering 提取成功

**Why:** npz 是 upstream `csv_to_npz.py` 直接 dump 的 Isaac `robot.data` 数组，必须知道 Isaac/PhysX 的真实 joint/body order，才能映射到 MJLab/MJCF order。

**Command:**

```bash
OMNI_KIT_ACCEPT_EULA=YES \
ROS_PACKAGE_PATH=/data1/dev/robostriker/data/assets_gdrive/assets \
CUDA_VISIBLE_DEVICES=6 \
/data1/dev/robostriker/envs/isaaclab-py310/bin/python \
  envs/g1/baseline/robostriker/scripts/extract_isaac_ordering.py \
  --headless \
  --output envs/g1/baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json
```

**Result:**

- 输出：`artifacts/phase0/isaac_g1_ordering.json`
- Isaac/PhysX order 与 MJLab/MJCF order **不同**。例如 Isaac joint order 前几个是：
  `left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll, right_hip_roll, ...`
- MJLab/MJCF order 是：
  左腿 6 个、右腿 6 个、waist 3 个、左臂 7 个、右臂 7 个。
- body order 也同样不同；脚部低位 body 在 npz/Isaac indices 14/15/18/19 附近，和 MJCF ankle indices 5/6/11/12 不一致。
- Isaac 进程写完 JSON 后在 shutdown 阶段高 CPU 卡住；结果是完整的，手动结束了该提取进程。不影响 GPU3/GPU5 原样复现任务。

**Next step:** 用该 mapping 将 npz frame 写入 MJLab G1，验证 body pose/velocity 是否一致。

## [2026-12-03 00:49] MJLab FK/mapping 验证通过

**Why:** ordering 不能只靠名字推断，必须实际把 npz 的 root+joint state 写入 MJLab G1，并比较 forward kinematics。

**Command:**

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=6 .venv/bin/python \
  baseline/robostriker/scripts/validate_motion_mapping.py \
  --mapping-json baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json \
  --output baseline/robostriker/artifacts/phase0/mapping_validation.json
```

**Result:**

`kangning-001.npz` 多个采样帧结果：

- body link position error: max `< 1e-6 m`
- body link quaternion error: max `0.056 deg`、mean `0.001 deg`
- body angular velocity error: max `< 2.1e-5 rad/s`
- npz `body_lin_vel_w` 与 MJLab **COM linear velocity** 对齐：max `0.036 m/s`、mean `0.0087 m/s`
- npz `body_lin_vel_w` 若错误地与 MJLab link-origin velocity 比较，max error `0.619 m/s`

**Conclusion:**

1. joint/body reorder mapping 正确。
2. npz position/quaternion 是 **link frame**。
3. npz linear/angular velocity 是 **center-of-mass frame velocity**（angular velocity 与 link/COM 不区分时数值一致）。
4. 后续 tracking reward 中 velocity target 应对齐 MJLab `body_com_lin_vel_w`，不能误用 `body_link_lin_vel_w`。
5. quaternion 均为 wxyz，无需额外坐标系旋转；不需要 Y-up/Z-up 转换。

**Next step:** 实现 MJLab 侧 RoboStriker multi-motion loader/command，并按 upstream Stage1 的当前帧+4个未来帧 command contract 输出训练观测。

## [2026-12-03 01:00] Stage1 multi-motion tracking env 接口验证通过

**Why:** Phase0 已证明单帧 npz→MJLab mapping 正确；下一步需要把 86 条轨迹接入 upstream-style Stage1 task，并确认 observation/action/checkpoint 接口与 RoboStriker upstream 对齐。

**Implemented:**

- 新 package：`envs/g1/mjlab_robostriker/`
  - `motion.py`：加载 86 个原版 npz，按 Isaac→MJCF joint/body mapping 显式重排，按 tracked body subset 存储，支持 multi-frame gather 与 trajectory/bin adaptive sampling。
  - `mdp/commands.py`：`RoboStrikerMotionCommand`，多轨迹 adaptive sampling、RSI reset perturbation、trajectory wrap/resample、当前帧+未来4帧 command。
  - `mdp/observations.py`：当前帧+未来4帧 anchor pos/ori relative observation。
  - `env_cfg.py`：基于 MJLab G1 tracking env，替换 command/observation，保留 upstream-aligned action、noise、push、friction/COM/encoder-bias randomization、rewards、terminations。
- velocity reward/reset 读取 MJLab `body_com_*`，与 Phase0 npz velocity 语义一致。
- validation script：`scripts/validate_stage1_env.py`
- training launcher：`scripts/train_stage1.py`，本地 TensorBoard，不使用 W&B。

**Command:**

```bash
cd /data1/mono/things/combatbench/envs/g1
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_stage1_env.py --num-envs 8 --steps 32 --device cuda:0
```

**Result:** `artifacts/phase1/stage1_env_validation.json`

- actor obs shape: `[N,428]` ✅，与 upstream Stage1 checkpoint actor input 一致
- critic obs shape: `[N,554]` ✅，与 upstream privileged critic input 一致
- command shape: `[N,290]` = 5 frames × 29 joint pos + 5 frames × 29 joint vel ✅
- action shape: `[N,29]` ✅
- motion count: 86 trajectories ✅
- future-frame command current frame joint pos/vel error: exactly `0.0` ✅
- rollout observations finite ✅
- zero-action rollout rewards/terminations均无 NaN；频繁 early termination 是 zero action 下的预期现象，不是接口错误。

**Next step:** 用 rsl_rl 跑小规模 smoke training，确认 runner/TensorBoard/checkpoint pipeline 能闭环。

## [2026-12-03 01:04] Stage1 smoke training pipeline 跑通

**Why:** 接口 shape 正确不等于 PPO runner 可训练；需要验证 rsl_rl wrapper、reset rollout、reward manager、checkpoint 和 TensorBoard 全链路。

**Command:**

```bash
cd /data1/mono/things/combatbench/envs/g1
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/train_stage1.py --smoke --run-name smoke0
```

**Result:**

- run dir: `baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_00-50-09_smoke0/`
- 4 iterations 正常完成；collection/learning 均运行。
- TensorBoard event file 已生成：`events.out.tfevents.*`
- checkpoints 已生成：`model_0.pt`, `model_2.pt`, `model_3.pt`
- 约 2000 env steps/s（64 envs smoke 配置，含 Python/compile warm-up；非正式性能指标）。
- 初始 mean reward 为负、mean episode length 约 6.7 control steps、主要 termination 是 `ee_body_pos`，符合随机初始策略/仅4轮更新的状态；该 smoke 只证明训练链路，不证明收敛。

**Conclusion:** Stage1 最小训练闭环已打通。下一阶段可以开始更长 smoke（数百到数千 iteration）并检查 motion tracking error/reward 是否下降，以及录制 deterministic replay 视频。

**Next step:** 提交当前 Stage1 implementation/validation artifacts，然后运行较长 smoke training 并检查 TensorBoard曲线与视频证据。

## [2026-12-03 01:20] 修正 future-frame/end-of-clip 细节并确认 upstream 实际语义

**Why:** 初步 Stage1 实现后复核 upstream `commands.py`，发现两个容易误移植的细节：一是注释与代码对 `num_future_frames` 的解释不一致；二是 clip 尾部 padding 行为不是简单的最后一帧填充。

**Findings:**

1. upstream Stage1 配置值是 `num_future_frames=4`，但代码语义是 `1 + num_future_frames`，即**当前帧+未来4帧=共5帧**。这解释了 upstream checkpoint 的 actor input `428`：
   - command `5*29*2=290`
   - future anchor pos `5*3=15`
   - future anchor ori `5*6=30`
   - 其余 proprio/action `93`
   - 合计 `428`。
2. upstream 尾部行为：若当前 env 的完整 future window 不足，则该 env 的 position/orientation observation/command全部重复**当前帧**，velocity command全部置零；不是仅把越界帧替换为最后一帧。
3. upstream bin-to-time sampling 无 jitter：`time_step = floor(bin / bin_count * (T-1))`。已移除初版实现中额外加入的 jitter。

**Changes:**

- `mjlab_robostriker/mdp/commands.py`：实现 upstream end-of-clip command semantics。
- `mjlab_robostriker/mdp/observations.py`：实现相同 end-of-clip anchor pos/ori semantics。
- `mjlab_robostriker/motion.py`：移除 bin sampling jitter。
- `README.md`：修正 future-frame 语义说明，避免后续 Stage2 按注释误解。

**Validation:** 更新 `stage1_env_validation.json` 后全部检查通过：

- normal current-frame joint pos/vel error = 0
- end-of-clip repeated-position error = 0
- end-of-clip velocity max abs = 0
- actor/critic/command/action shape 仍为 `428/554/290/29`

**Next step:** 提交修正，然后运行较长 smoke training，重点看 tracking error、episode length、reward 曲线是否随训练改善。

## [2026-12-03 01:28] 修正 reward 语义：upstream undesired-contacts 替代 MJLab self-collision 成本

**Why:** smoke300 中途复核 upstream reward config，发现 MJLab 内置 tracking task 虽然大部分 reward/termination 与 upstream 一致，但最后一个 contact penalty 不一致：MJLab 使用 `self_collision_cost` weight `-10`，RoboStriker upstream 使用 `undesired_contacts` weight `-0.1`、threshold `1.0`，排除双脚踝和双手腕。继续用错误 reward 训练会偏离 Stage1 目标，因此停止了第一轮 smoke300（仅作为废弃调试运行，不作为证据）。

**Changes:**

- 新增 `mjlab_robostriker/mdp/rewards.py::undesired_contacts`。
- 新增 `undesired_contact` ContactSensor：primary 为 robot 所有 body，排除：
  `left/right_ankle_roll_link`、`left/right_wrist_yaw_link`；secondary 为 terrain；`reduce=netforce`。
- reward term 替换为 `undesired_contacts`，weight `-0.1`，threshold `1.0`。
- 新增 `rollout_stage1_video.py`，可加载 rsl_rl checkpoint 并用 play env 录 video。

**Validation:** 更新后的 `stage1_env_validation.json` 全部通过；reward terms 现在为 upstream 对齐的 9 项，其中第 9 项是 `undesired_contacts(-0.1)`。

**Known upstream-randomization nuance:** MJLab tracking base 使用 foot geom friction + encoder bias 来表达关节/接触不确定性；upstream Isaac 版本还包括更广泛的 rigid-body material/default joint position randomization。当前先保留 MJLab/CombatBench 侧 encoder-bias 语义，后续若做严格 ablation，需要单独评估是否再叠加 upstream-style default-joint/material randomization，避免双重随机化。

**Next step:** 重新运行 300-iteration smoke training，并用最终 checkpoint 录制 rollout video。

## [2026-12-03 01:38] 300-iteration smoke training 与 rollout video 完成

**Why:** 验证修正后的 upstream-aligned reward 下，Stage1 PPO 是否能表现出正常早期学习趋势，并产出 TensorBoard/视频/接口三类证据。

**Command:**

```bash
cd /data1/mono/things/combatbench/envs/g1
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/train_stage1.py \
  --num-envs 1024 --max-iterations 300 --save-interval 100 \
  --run-name smoke300_contactfix
```

**Result:**

- run dir: `runs/stage1/robostriker_stage1/2026-12-03_01-07-11_smoke300_contactfix/`
- 300 iterations 完成，checkpoint: `model_299.pt`
- 训练吞吐约 18k env steps/s（1024 envs）
- TensorBoard summary: `artifacts/phase1/smoke300_tensorboard_summary.json`
- mean reward: `-0.4609 -> +0.1589`
- mean episode length: `6.51 -> 15.49` control steps
- body linear/angular velocity error均下降；anchor/body pose error绝对值仍高，符合短 smoke 未收敛状态。

**Video command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage1_video.py \
  --checkpoint baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_01-07-11_smoke300_contactfix/model_299.pt \
  --steps 300 \
  --out baseline/robostriker/artifacts/phase1/smoke300_rollout
```

**Video result:**

- `stage1_rollout.mp4`, 301 frames, 6s, 50fps
- montage 检查确认机器人保持站立并尝试拳击/手臂动作，而非空白渲染或立即倒地
- mean reward/step in deterministic play rollout: `0.076`
- 4 次 early termination；这仍反映 smoke checkpoint 未收敛，不是最终质量结论。

**Conclusion:** Stage1 smoke 训练证据链已闭环：接口测试、TensorBoard 曲线、checkpoint、video 均存在。可以进入更长 Stage1 训练或开始 Stage2 latent distillation 设计/实现。

**Next step:** 提交 RESULTS/artifacts。后续建议先跑更长 Stage1（例如数千 iteration）确认 tracking error持续下降，同时并行设计 Stage2 latent distillation 数据接口。

## [2026-12-03 09:05] Stage2 latent distillation 初版实现与 smoke 通过；long3000 Stage1 后台运行中

**Why:** 用户批准“后台跑更长 Stage1，同时开始 Stage2”。启动 long3000 时因 shell 后台化/相对路径问题意外产生两个重复训练进程；为避免两个进程争抢 GPU6 和写混杂日志，保留较早启动的 python PID `2069473`，终止较晚重复的 python PID `2070016`，并手工将 pid 文件修正为真正的 python 进程。

**Long Stage1:**

- command intent: `num_envs=2048, max_iterations=3000, save_interval=250, run_name=long3000`
- active python pid: `2069473`
- run dir: `runs/stage1/robostriker_stage1/2026-12-03_08-57-15_long3000/`
- duplicate discarded run dir: `runs/stage1/robostriker_stage1/2026-12-03_08-57-30_long3000/`
- 约 8 分钟时已完成 `model_250.pt`，iteration time 约 1.26s，ETA 约 1h05m。

**Stage2 implementation:** 新增 MJLab 版 Stage2 latent distillation 初版：

- `mjlab_robostriker/env_cfg_stage2.py`
  - teacher obs: Stage1 reference-command observations, dim `428`
  - student/policy obs: deployable proprioception, dim `90`
  - encoder obs: privileged single-frame obs with history length 2, shape `(2,554)`
  - prior obs: deployable proprioception with history length 10, shape `(10,90)`
- `mjlab_robostriker/stage2/models.py`
  - continuous latent `z_dim=32`
  - VAE-style encoder/prior, upstream default non-inverse KL
  - student input `student_obs + z`
  - teacher MLP loaded from Stage1 checkpoint `actor_state_dict.mlp.*`
  - teacher observation normalizer loaded from Stage1 `obs_normalizer.*` and frozen
- `mjlab_robostriker/stage2/runner.py`
  - on-policy distillation rollout: encoder-posterior-conditioned student acts in env
  - behavior cloning loss to frozen teacher deterministic actions
  - encoder/prior KL loss with warmup/annealing
  - latent temporal regularization
  - TensorBoard logging and checkpoint save
- `baseline/robostriker/scripts/train_stage2.py`
- `baseline/robostriker/scripts/validate_stage2_env.py`

**Validation command:**

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_stage2_env.py --num-envs 8 --steps 20
```

**Validation result:** all passed; artifact `artifacts/phase1/stage2_env_validation.json`:

- teacher `[N,428]`
- policy `[N,90]`
- encoder `[N,2,554]`
- prior `[N,10,90]`
- finite observations, no NaN/Inf.

**Smoke command:**

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/train_stage2.py \
  --teacher-checkpoint baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_01-07-11_smoke300_contactfix/model_299.pt \
  --smoke --device cuda:0 --run-name smoke4
```

**Smoke result:** run dir `runs/stage2/robostriker_stage2_latent/2026-12-03_09-03-40_smoke4/`; summary artifact `artifacts/phase1/stage2_smoke4_summary.json`.

4-iteration smoke metrics:

| iteration | behavior loss | KL loss | mean reward | mean episode length |
|---:|---:|---:|---:|---:|
| 0 | 0.07668 | 0.08479 | 0.313 | 6.92 |
| 1 | 0.06006 | 0.04826 | 0.430 | 8.75 |
| 2 | 0.04953 | 0.04199 | 0.629 | 11.37 |
| 3 | 0.04221 | 0.07698 | 0.766 | 13.54 |

**Interpretation:** smoke 只验证 distillation optimization path。behavior loss 连续下降，说明 student/encoder/prior 参数确实在被优化；mean reward/episode length 不应当作质量结论，因为 teacher 本身只是 300-iteration smoke checkpoint，远未收敛。

**Caveat:** 当前 Stage2 实现是 upstream 主路径 continuous-latent 版本，不含 FSQ/VQ/ablation variants；还没有实现 Stage2 play/video inference 脚本。下一步应等待 long3000 Stage1 产出更强 teacher 后运行较长 Stage2 distillation，并补 inference/video 验收。

## [2026-12-03 09:12] Stage2 prior-conditioned inference/video 脚本完成

**Why:** Stage2 smoke 不能只证明 loss 下降，还需要证明 checkpoint 能按部署路径加载并用 prior/decoder 在仿真中 rollout。新增 `rollout_stage2_video.py`，支持三种 latent mode：

- `prior-mean`：确定性 prior 均值，归一化到单位球后输入 student/decoder；默认部署式评估。
- `prior-sample`：prior 采样后归一化。
- `encoder`：oracle/debug upper bound，使用 privileged encoder posterior。

**Why normalize prior z in rollout:** upstream `normalize_z=True` 使 encoder posterior 输入 student 时被归一化，但 upstream prior_encode 返回时未做相同归一化；play 代码中尝试对 prior z normalize 且写法可疑。为使 inference 输入分布与 student 训练输入一致，MJLab 侧显式使用 `F.normalize(z, dim=-1)`。后续若做严格 ablation，应单独评估这个 upstream 边界语义。

**Validation command:**

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage2_video.py \
  --checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_09-03-40_smoke4/model_3.pt \
  --steps 60 --device cuda:0 \
  --out baseline/robostriker/artifacts/phase1/stage2_smoke_rollout \
  --latent-mode prior-mean
```

**Result:**

- video: `artifacts/phase1/stage2_smoke_rollout/stage2_rollout.mp4`
- montage: `artifacts/phase1/stage2_smoke_rollout/stage2_rollout_montage.png`
- result json: `artifacts/phase1/stage2_smoke_rollout/stage2_rollout_result.json`
- 60 control steps / 1.2s / fps 50
- no termination/truncation
- mean reward/step `0.0625`
- anchor pos error mean `0.1188m`, max `0.402m`
- prior-mean latent L2 norm `~1.0`
- montage 目视检查：机器人保持站立并产生连续上肢/躯干动作；由于这是 4-iteration student + 300-iteration weak teacher，动作质量不代表最终能力。

**Conclusion:** Stage2 工程闭环已打通：env interface、distillation training、checkpoint save/load、prior-conditioned inference、video artifact。后续必须用 long3000 或更长 Stage1 teacher 重新跑较长 distillation，才能讨论真实 tracking/combat 质量。

## [2026-12-03 09:55] long3000 Stage1 完成并生成最终 rollout 视频

**Result:** long3000 已完成，最终 checkpoint `model_2999.pt`。训练约 55 分钟，3000/3000 iterations。

关键 TensorBoard first->last：

- mean reward `-0.4917 -> 23.52`
- mean episode length `7.12 -> 464.8` control steps（上限 500）
- body pos error `1.4807 initial anomaly -> 0.0651`
- body rot error `0.6036 -> 0.2596`
- body lin vel error `1.292 -> 0.677`
- body ang vel error `7.849 -> 2.774`
- joint pos error `1.932 -> 0.899`
- ee_body_pos termination `260.1 -> 0.2917`
- anchor pos error `0.0684 -> 0.6575`（训练指标仍存在异常/需分析； deterministic rollout 中明显更低）

最终 300-step deterministic rollout：

- artifacts: `artifacts/phase1/long3000_rollout/stage1_rollout.mp4`, montage, result json
- no termination/truncation
- reward sum `26.424`, mean reward/step `0.0881`
- anchor pos error mean `0.1839m`, max `0.3641m`
- montage 目视：机器人稳定站立，连续做出 boxing guard/punch 动作，明显优于 smoke300。

**Interpretation:** long3000 已具备作为 Stage2 teacher 的初步质量；但是训练聚合的 anchor x-y error 偏高，可能反映 reference root translation tracking 仍弱或指标/训练分布影响。下一步用该 teacher 做 Stage2 较长 distillation，同时保存这一问题作为后续 ablation 重点。

## [2026-12-03 10:58] 启动 formal30k Stage1 续训与 Stage2 verify1000 同步训练

**Why:** 用户判断 long3000 视频已有效果但 update 数不足，要求按 30000-update 总量正式续训 Stage1；同时用 Stage1-3000 checkpoint 作为 teacher 启动 Stage2 pipeline/学习能力验证，Stage2 此次不是正式训练。

**Stage1 launch:** GPU6，PID `2306906`。

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
nohup /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  /data1/mono/things/combatbench/envs/g1/baseline/robostriker/scripts/train_stage1.py \
  --num-envs 2048 --max-iterations 27000 --save-interval 500 \
  --run-name formal30k_resume3000 \
  --resume /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_08-57-15_long3000/model_2999.pt \
  > /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage1_formal30k_launch.log 2>&1 < /dev/null &
```

- run dir: `runs/stage1/robostriker_stage1/2026-12-03_10-52-18_formal30k_resume3000/`
- pid file: `runs/stage1_formal30k.pid`
- 说明：`model_2999.pt` 已包含约 3000 次更新；为保持总训练量约 30000 updates，本次追加 27000 iterations。MJLab/rsl_rl resume 后 iteration label 从 2999 继续，因此日志终点显示约 29999。

**Stage1 early health:** 启动后日志从 iteration 31xx/32xx 继续，mean reward 约 `24-26`，mean episode length 约 `455-470`，与 long3000 末段连续，说明 actor/critic/optimizer/iteration 都成功 resume。

**Stage2 launch:** GPU2，PID `2307422`。

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
nohup /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  /data1/mono/things/combatbench/envs/g1/baseline/robostriker/scripts/train_stage2.py \
  --teacher-checkpoint /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_08-57-15_long3000/model_2999.pt \
  --num-envs 1024 --max-iterations 1000 --save-interval 100 \
  --run-name verify1000_teacher3000 --device cuda:0 \
  > /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage2_verify1000_launch.log 2>&1 < /dev/null &
```

- run dir: `runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/`
- pid file: `runs/stage2_verify1000.pid`

**Stage2 early health:** 到 iteration 86 时：

- behavior loss `0.37221 -> ~0.065`
- rollout mean reward `0.291 -> ~23`
- rollout mean episode length `6.49 -> ~390`
- throughput 约 `20k env steps/s`

这说明 Stage2 pipeline 在强一些的 Stage1-3000 teacher 下具有明确学习能力。注意 rollout reward/episode length 是 encoder-posterior-conditioned student 的训练 rollout 指标，不等价于最终 prior/decoder 部署质量；后续仍需用 `rollout_stage2_video.py --latent-mode prior-mean` 验收。

## [2026-12-03 11:20] RoboStriker motion conversion/render 数据资产落地

**Why:** 用户指出 Stage1 使用的 Isaac/PhysX-order 数据到 MJLab/MJCF-order 的转换过程和转换结果都具有独立资产价值，要求落到 `envs/g1/baseline/data/robostriker`，数据资产不进 git，并且每条 clip 都渲染成视频。

**Technical assets added:**

- `envs/g1/baseline/data/robostriker/scripts/convert_isaac_npz_to_mjlab.py`
- `envs/g1/baseline/data/robostriker/scripts/render_reference_clips.py`
- `envs/g1/baseline/data/robostriker/scripts/validate_motion_assets.py`
- `envs/g1/baseline/data/robostriker/README.md`
- `envs/g1/baseline/data/robostriker/.gitignore`

**Conversion semantics:** channel reorder only：Isaac/PhysX articulation order -> MJCF/XML order；不镜像、不重采样、不滤波、不做坐标系/quaternion 转换。输出 npz 自描述，包含 `joint_names/body_names/schema_version/ordering_convention/quaternion_convention/velocity_semantics`。

**Data assets generated locally:**

- `envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226/*.npz` (86 files)
- `envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226_manifest.json`
- `envs/g1/baseline/data/robostriker/videos/boxing_20251226/*.mp4` (86 files)
- `envs/g1/baseline/data/robostriker/videos/boxing_20251226/render_manifest.json`
- `envs/g1/baseline/data/robostriker/validation/asset_validation.json`
- `envs/g1/baseline/data/robostriker/validation/sample_montage.png`

**Validation result:** `all_checks_passed=true`

- 86 clips = 43 original + 43 upstream mirror
- total frames `88312`
- total duration `1766.24s` (~29.44min)
- fps `50`
- converted npz SHA256 all match manifest
- 86/86 videos exist，无 zero-size
- video frame count与 source frame count一致
- sample montage 目视正常：机器人姿态清晰，mirror clip 也能渲染

**Git rule:** `.gitignore` 明确排除 `motions_mjcf/`, `videos/`, `validation/`, `cache/`；数据资产不进 git。技术资产脚本和 README 进 git。

## [2026-12-03 13:00] formal30k iter9500 中间 checkpoint rollout 视频

**Why:** 用户要求用最新 Stage1 checkpoint 跑视频，检查正式续训中间态效果。当前最新 checkpoint 为 `model_9500.pt`。

**Command:**

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage1_video.py \
  --checkpoint baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_10-52-18_formal30k_resume3000/model_9500.pt \
  --steps 300 --device cuda:0 \
  --out baseline/robostriker/artifacts/phase1/formal30k_iter9500_rollout
```

**Result:**

- video: `artifacts/phase1/formal30k_iter9500_rollout/stage1_rollout.mp4`
- montage: `artifacts/phase1/formal30k_iter9500_rollout/stage1_rollout_montage.png`
- 300 steps / 6s / fps50
- no termination/truncation
- reward sum `27.176`, mean reward/step `0.0906`
- anchor pos error mean `0.1843m`, max `0.3346m`
- montage 目视：机器人稳定站立，保持 boxing guard 并做出连续出拳动作。

## [2026-12-03 13:04] formal30k iter9500 Clip41 单轨迹 rollout 对照视频

**Why:** 用户指定 Clip41 较难，要求查看当前 Stage1 中间 checkpoint 在该 clip 上的效果。为支持单 clip 评估，`rollout_stage1_video.py` 新增 `--motion-file` 参数，可将 multi-motion env 临时缩成单个 npz 轨迹。

**Command:**

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage1_video.py \
  --checkpoint baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_10-52-18_formal30k_resume3000/model_9500.pt \
  --steps 500 --device cuda:0 \
  --motion-file /data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-041.npz \
  --out baseline/robostriker/artifacts/phase1/formal30k_iter9500_clip41_rollout
```

**Result:**

- policy video: `artifacts/phase1/formal30k_iter9500_clip41_rollout/stage1_rollout.mp4`
- reference-vs-policy video: `artifacts/phase1/formal30k_iter9500_clip41_rollout/clip41_reference_vs_policy.mp4`
- montage: `artifacts/phase1/formal30k_iter9500_clip41_rollout/clip41_reference_vs_policy_montage.png`
- 500 steps / 10s / fps50，覆盖 Stage1 episode 长度
- no termination/truncation
- reward sum `42.220`, mean reward/step `0.0844`
- anchor pos error mean `0.1163m`, max `0.2528m`

**Visual interpretation:** 与 reference 对照，policy 能完成 Clip41 前 10 秒的站立、出拳和部分转体/抬腿节奏，无摔倒；但下肢下蹲深度、跨步/转身幅度和动作速度仍比 reference 保守，说明该 hard clip 还未完全收敛。

## [2026-12-03 13:55] Combat endpoint bridge：Stage2 prior/decoder autopilot 首次接入双人对抗环境

**Why:** 用户确认终点策略必须运行在自定义双人对抗仿真环境、外部输入格式冻结为 `152 -> 29`。在写 Stage3 trainer 前，先验证最小终点链路：frozen combat actor obs 能否精确重建 Stage2 decoder/prior 输入，Stateful prior history 能否在 external policy 内维护，以及 decoder 输出能否直接驱动 combat env。

**Implementation:**

- 新增 `envs/g1/mjlab_robostriker/combat_policy.py`
  - `extract_decoder_observation(obs152)`：`[base_ang_vel(3), joint_pos_rel(29), joint_vel(29), last_action(29)] -> 90`
  - `extract_amp_observation(obs152)`：预留 AMP 61 维提取
  - `RoboStrikerCombatPolicy`：stateful 152->29 external policy，内部加载 Stage2 checkpoint、student/prior normalizer、10-step prior history，默认 `dz=0`，使用 `normalize(prior_mean)` 后送 frozen decoder
  - history ordering 按 MJLab CircularBuffer 语义：reset 首帧 backfill，oldest -> newest flatten
- 新增 `scripts/validate_combat_adapter.py`
- 新增 `scripts/rollout_combat_autopilot.py`
  - 支持 opponent：`zero/random/scripted_punch/robostriker`
  - 支持 controlled-test `--initial-separation`
  - 输出 round result、policy trace、mp4、montage

**Validation command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_combat_adapter.py \
  --checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --device cuda:0 --policy-device cpu --seed 3 \
  --out baseline/robostriker/artifacts/combat_bridge/adapter_validation_seed3
```

**Validation result:** `all_passed=true`

- actor shapes `(1,152)`，reset finite，HP/time 均为 1
- reset last action 为 0
- decoder extraction 90 维、AMP extraction 61 维
- decoder slice 与 frozen obs slice 精确一致
- A/B action echo max abs error 均为 0，确认 `[67:96]` 是实际 raw action 且顺序正确
- policy first action finite，shape `(29,)`
- student/prior normalizer finite
- first-frame backfill 与 chronological history ordering 通过

Artifact:

- `artifacts/combat_bridge/adapter_validation_seed3/combat_adapter_validation.json`

**Rollout 1：standard spawn，A=autopilot，B=zero，10s**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_combat_autopilot.py \
  --checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --out baseline/robostriker/artifacts/combat_bridge/verify1000_autopilot_zero_seed3 \
  --device cuda:0 --policy-device cpu --seed 3 --max-steps 500
```

Result:

- 500 steps / 10s，obs finite
- 无 HP damage；zero opponent 约 2s 后倒地，这是 zero policy 无平衡反馈导致，不是 autopilot 攻击结果
- autopilot 保持站立并持续 boxing-like guard/punch
- action raw range 较大：`action_min mean=-3.39`，`action_max mean=2.87`，z norm 恒为约 1

**Rollout 2：controlled close separation 0.65m，autopilot vs autopilot，6s**

Result:

- 300 steps / 6s，obs finite
- 双方都保持站立，早期有接近/出手交互，随后分开
- 无有效 HP damage；出手没有稳定命中 head/torso，体现 high-level targeting/engagement 的必要性
- 说明 short-horizon contact proximity 下 decoder 没有立即崩溃

**Rollout 3：controlled close separation 0.65m，autopilot vs scripted_punch，4s**

Result:

- 200 steps / 4s，obs finite
- scripted opponent 约 1.5s 后失衡倒地；autopilot 保持站立
- 无有效 HP damage
- 说明 autopilot 在近距离身体交互干扰下短期不崩，但 scripted punch primitive 自身稳定性太差，不能作为强攻击对手

**Rollout 4：standard spawn，autopilot vs autopilot，完整 30s round**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_combat_autopilot.py \
  --checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --out baseline/robostriker/artifacts/combat_bridge/verify1000_autopilot_vs_autopilot_standard_full_seed3 \
  --device cuda:0 --policy-device cpu --seed 3 --max-steps 1500 \
  --opponent robostriker
```

Result:

- 1500 steps / 30s，finish_reason=`timeout`，winner=`draw`
- HP 双方均 100，damage/hit_count 均为 0，obs finite
- z norm 恒为约 1
- action range 随时间变大：max abs 峰值约 `7.89`
- 视频目视：前约 10s 双方均能站立并做 boxing-like 动作；之后逐渐向场地边缘漂移，约 14s 后一方倒地，约 18–24s 后另一方也倒地；由于规则不判倒地，round 继续到 timeout

**Interpretation / blockers confirmed:**

1. **接口桥接成功**：frozen 152 obs 可以精确重建 decoder/prior 输入，Stateful external policy 可以驱动 combat env，action echo/reset/history/normalizer 链路全部通过。
2. **verify1000 autopilot 不具备 30s combat autonomy**：10s 后长时稳定性和场地边界保持失败。这不是接口错误，而是高层 combat policy 缺失、低层训练 episode 10s、无 arena/opponent 意识、verify1000 checkpoint 非正式质量共同导致。
3. **autopilot 没有有效进攻性**：即使 close separation，也没有稳定命中 head/torso，进一步确认 Stage3 high-level 必须学习接近、瞄准、距离管理和打击时机。
4. **短期接触 proximity 不是立即崩溃级问题**：close autopilot-vs-autopilot 6s 双方站立，说明 decoder 有一定鲁棒性，但还不能据此判断真实对抗质量。
5. 当前结果使用的是 Stage2 pipeline 验证 checkpoint（teacher=Stage1-3000），不是正式 Stage2；正式模型质量预计会改善，但 arena/targeting/high-level 缺失仍然是独立问题。

**Submission-contract caveat:** 同仓新增 `envs/g1/SUBMISSION_CONTRACT.md` 草案提出 ONNX-only、stateless、单模型输入输出。若该草案冻结且 combat obs 仍保持单帧无 stacking，则当前“policy 内维护 10-step prior history”的 torch stateful wrapper 只能作为训练/评测 bridge，不能成为合法 v1 提交。这是后续终点路线必须优先关闭的契约级风险。

## [2026-12-03 14:55] Stage3a vectorized trainer skeleton + warmup smoke

**Why:** 第一步已经证明 frozen 152 接口可驱动 Stage2 prior/decoder。第二步目标是建立可训练的 vectorized combat adapter：高层 actor 从 152 维 obs 输出 latent residual，低层 decoder/prior 冻结，先对抗 frozen/simple opponent，为后续 warmup/self-play 打底。

**Implemented files:**

- `envs/g1/mjlab_robostriker/stage3/hierarchy.py`
- `envs/g1/mjlab_robostriker/stage3/models.py`
- `envs/g1/mjlab_robostriker/stage3/storage.py`
- `envs/g1/mjlab_robostriker/stage3/rewards.py`
- `envs/g1/mjlab_robostriker/stage3/runner.py`
- `envs/g1/mjlab_robostriker/stage3/deploy.py`
- `scripts/validate_stage3a.py`
- `scripts/train_stage3a.py`
- `scripts/rollout_stage3a_video.py`

**Design decisions:**

1. high-level actor 严格使用 frozen actor obs `(num_envs,152)`，输出 `dz32`；
2. critic 使用当前 v0 privileged critic obs `(num_envs,339)`；
3. low-level pipeline 直接 batched 实现：
   `obs152 -> decoder obs90 -> 10-frame prior history -> z_prior -> z=normalize(z_prior+dz) -> frozen decoder -> action29`；
4. opponent 支持 `zero/random/autopilot`，warmup 默认 frozen Stage2 prior-mean autopilot；
5. train env 使用 `auto_reset=False`：先基于 terminal pre-reset state 计算 reward，再 manual partial reset，避免 auto-reset 返回 post-reset obs 导致 terminal reward/bootstrap 错位；
6. reset 后 priority history 用当前帧 backfill，不重复追加第一帧；
7. PPO 初步沿用 upstream：24 steps/env、5 epochs、4 minibatches、gamma .99、lam .95、clip .2、entropy .005、adaptive KL desired .01；
8. 本阶段不实现 AMP；reward shaping 只用于 warmup pipeline 验证，不代表最终 combat reward 设计。

**Bug fixed during validation:**

`stage2/models.py` 原本把 `Normal.set_default_validate_args` 赋值为 `False`，会把 torch 的 class method 全局 monkeypatch 成 bool，导致 Stage3 actor 初始化时崩溃。已改为正确调用：

```python
Normal.set_default_validate_args(False)
```

另一个 inference-mode 问题：batched history 原先在 `torch.inference_mode()` 内重新绑定为 inference tensor，之后 inference mode 外 manual reset 无法原地更新。已改为始终对同一个 normal tensor `copy_` 回写。

**Validation commands:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_stage3a.py \
  --stage2-checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --device cuda:0 --num-envs 4 --seed 7 --opponent autopilot \
  --out baseline/robostriker/artifacts/stage3a/validation_seed7
```

同样命令以 `--train-side robot_b --seed 8` 跑过 side-B validation。

**Validation result:** both `all_passed=true`

关键检查：

- `actor_a/actor_b` obs `(4,152)`，critic `(4,339)`；
- latent action `(4,32)`，joint action `(4,29)`，env action `(4,58)`；
- zero-init actor mean max abs exactly 0；
- `z_input` norm mean 1；
- A/B action echo max abs error 0；
- first history 全部等于 reset frame；
- 第二步后 newest slot 是最新 frame，oldest 仍保留 reset frame，证明没有错误双追加；
- reward components finite；
- 手工把 env0 opponent HP 置零后能触发 KO termination；
- manual partial reset 后 HP 恢复 100/100、episode length 为 0、history 正确 backfill、`_manual_reset_pending` 清除、post-reset action finite。

Artifacts:

- `artifacts/stage3a/validation_seed7/stage3a_validation.json`
- `artifacts/stage3a/validation_sideB_seed8/stage3a_validation.json`

**Smoke training command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/train_stage3a.py \
  --stage2-checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --device cuda:0 --seed 21 --num-envs 64 --max-iterations 50 \
  --num-steps-per-env 24 --save-interval 25 --opponent autopilot \
  --run-name smoke50_autopilot_seed21
```

**Smoke result:**

- run dir: `runs/stage3a/robostriker_stage3a/2026-12-03_14-52-07_smoke50_autopilot_seed21/`
- 50/50 iterations 完成，无 NaN/崩溃
- 76,800 env steps，约 25.9s，约 3k env steps/s（含 PPO update）
- adaptive LR 从 `1e-3` 降到约 `1.98e-4`
- mean latent std 保持在约 1.0
- damage 基本仍为 0

Artifact copies:

- `artifacts/stage3a/smoke50_autopilot_seed21/run_metadata.json`
- `artifacts/stage3a/smoke50_autopilot_seed21/train_summary.json`
- `artifacts/stage3a/smoke50_autopilot_seed21/tensorboard_summary.json`

**Important negative/interpretation signals:**

- 训练 rollout 的 `face_opponent` 从约 1 降到约 0.12，`balance` 从约 0.98 降到约 0.11；说明 initial latent exploration `std=1` 对 verify1000 low-level 很破坏稳定，且 50 iter 远不足以恢复。
- `glove_distance/punch_proximity` 仍能给接近奖励，但没有 AMP/style constraint 时可能奖励坏姿态，这是 upstream 也需要 AMP 的原因之一。
- 因此本次 smoke 只证明训练链路和吞吐，不证明 reward 设计已经正确，更不能作为 formal warmup 配置冻结。

**Deployment rollout command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage3a_video.py \
  --checkpoint baseline/robostriker/runs/stage3a/robostriker_stage3a/2026-12-03_14-52-07_smoke50_autopilot_seed21/model_49.pt \
  --out baseline/robostriker/artifacts/stage3a/smoke50_rollout_close_seed7 \
  --device cuda:0 --policy-device cpu --seed 7 --max-steps 300 \
  --self-side robot_a --opponent autopilot --initial-separation 0.65
```

**Deployment rollout result:**

- 300 steps / 6s，无 termination，obs finite
- HP 100/100，damage/hit 均为 0
- high-level deterministic `dz` L2 mean 约 1.34
- low-level normalized z norm 恒为约 1
- montage 目视：双方短时间保持站立，但逐渐分开，没有持续 engagement

Artifacts:

- `artifacts/stage3a/smoke50_rollout_close_seed7/stage3a_combat.mp4`
- `artifacts/stage3a/smoke50_rollout_close_seed7/stage3a_combat_montage.png`
- `artifacts/stage3a/smoke50_rollout_close_seed7/stage3a_combat_summary.json`
- `artifacts/stage3a/smoke50_rollout_close_seed7/stage3a_policy_trace.json`

**Conclusion:**

Stage3a trainer skeleton、latent residual pipeline、manual reset、PPO update、checkpoint deployment loop 已打通。下一步不应直接长训 self-play；应先补 AMP/style regularization，并用正式 Stage1/Stage2 低层模型替换 verify1000 checkpoint，再做 1000-iteration 级 warmup 学习能力和行为质量评估。

## [2026-12-03 16:05] Stage3a AMP integration + smoke validation

**Why:** 第二阶段 smoke 显示，缺少 style constraint 时 latent exploration 会破坏 facing/upright balance，且纯 task shaping 可能奖励坏姿态。第三步实现 AMP，用 reference boxing motion 给高层 latent residual policy 提供 motion-prior regularization。

**Implemented:**

- `envs/g1/mjlab_robostriker/stage3/amp.py`
  - `extract_amp_frame_batch`: 从 frozen obs152 提取 `base_ang_vel(3)+joint_pos_rel(29)+joint_vel(29)`，单帧 61 维
  - `AMPHistory`: per-env chronological `[previous,current]` 2-step history，输出 122 维
  - `CircularBuffer`: agent replay/demo buffer
  - `AMPDiscriminator`: `[1024,1024,512]` MLP
  - `AMPSystem`: normalizer、reward schedule、BCE+replay+gradient penalty discriminator training
- `scripts/validate_amp_distribution.py`
- `train_stage3a.py` 增加 AMP CLI 配置，默认启用 AMP，`--no-amp` 可关闭
- `validate_stage3a.py` 增加 AMP 接口验证

**Intentional corrections vs upstream:**

1. upstream demo 使用 raw `joint_pos`，env AMP 使用 `joint_pos_rel`；本实现统一为 `joint_pos_rel`。
2. upstream demo 直接使用 `body_ang_vel_w`，但 env/IMU gyro 实际是 pelvis/body-frame angular velocity；本实现用 pelvis quaternion 将 world angular velocity 转到 body frame。
3. upstream agent/demo 2-step history 顺序看起来不一致；本实现统一为 chronological `[previous,current]`。
4. normalizer 不在每个 discriminator inner update 中反复在线漂移，而是每个 outer iteration 用 current/replay/demo 汇总更新一次，然后固定用于该轮训练。

**Validation command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_stage3a.py \
  --stage2-checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --device cuda:0 --num-envs 4 --seed 9 --opponent autopilot \
  --enable-amp --amp-max-clips 4 \
  --out baseline/robostriker/artifacts/stage3a/validation_amp_seed9
```

**Validation result:** `all_passed=true`

关键结果：

- 4 clips 加载出 3,584 个 122 维 AMP demo samples
- motion joint names 与 env joint order 完全一致
- pelvis-body angular velocity 与 `imu_ang_vel` max abs error `2.98e-8`
- agent history first/second slot 分别正确等于 initial/post-step frame
- AMP normalize/reward/discriminator update finite
- forced-KO manual reset 后 AMP previous-frame buffer 也正确重置

Artifact:

- `artifacts/stage3a/validation_amp_seed9/stage3a_validation.json`

**50-iteration smoke:**

```bash
--max-iterations 50 --amp-reward-schedule-epoch 20
```

目的只是验证 schedule switch 和混合 reward。全部完成，无 NaN；artifact 在 `artifacts/stage3a/amp_smoke50_sched20_seed32/`。

**200-iteration smoke command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/train_stage3a.py \
  --stage2-checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --device cuda:0 --seed 33 --num-envs 64 --max-iterations 200 \
  --num-steps-per-env 24 --save-interval 100 --opponent autopilot \
  --amp-reward-schedule-epoch 50 \
  --run-name amp_smoke200_sched50_seed33
```

**200-iteration result:**

- run dir: `runs/stage3a/robostriker_stage3a/2026-12-03_15-45-54_amp_smoke200_sched50_seed33/`
- 200/200 iterations，307,200 env steps，112.9s，约 2.7k env steps/s
- full 86 clips / 88,226 demo samples
- 前 50 iter pure AMP，之后 `0.8 task + 0.2 disc`
- 无 NaN/crash，checkpoint `model_199.pt` 可被 deployment loader 使用

关键曲线：

- `face_opponent`: `0.9996 -> 0.1831@49 -> 0.5741@100 -> 0.9582@199`
- `balance`: `0.9818 -> 0.1694@49 -> 0.8345@100 -> 0.9624@199`
- `disc_loss`: `496.99 -> 13.89@49 -> 4.40@100 -> 2.13@199`
- `disc_demo_acc`: `0.533 -> ~1.0`
- `disc_agent_acc`: 最终约 `0.9955`

解释：前 50 iter 中探索仍破坏平衡，但继续混合训练后 facing/upright 恢复，说明 AMP/style signal 至少对稳定性有正面作用。不过这不是 controlled ablation，不能宣称 AMP 已经解决 combat quality。

**Deployment rollout command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage3a_video.py \
  --checkpoint baseline/robostriker/runs/stage3a/robostriker_stage3a/2026-12-03_15-45-54_amp_smoke200_sched50_seed33/model_199.pt \
  --out baseline/robostriker/artifacts/stage3a/amp_smoke200_rollout_close_seed7 \
  --device cuda:0 --policy-device cpu --seed 7 --max-steps 300 \
  --self-side robot_a --opponent autopilot --initial-separation 0.65
```

Result:

- 300 steps / 6s，无 termination，obs finite，HP 100/100
- high-level deterministic dz L2 mean 约 `3.10`
- montage 中双方保持站立，但仍逐渐分开，没有持续 engagement 或有效打击

**Distribution diagnostic command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/validate_amp_distribution.py \
  --stage2-checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_10-52-35_verify1000_teacher3000/model_999.pt \
  --stage3-checkpoint baseline/robostriker/runs/stage3a/robostriker_stage3a/2026-12-03_15-45-54_amp_smoke200_sched50_seed33/model_199.pt \
  --amp-motion-dir baseline/data/robostriker/motions_mjcf/boxing_20251226 \
  --device cuda:0 --seed 13 --num-envs 8 --steps 120 \
  --out baseline/robostriker/artifacts/stage3a/amp_distribution_seed13
```

Result:

- zero-residual autopilot 仍有约 `99.2%` samples 被判为 fake
- autopilot AMP reward mean `0.0124` vs demo `0.2137`
- joint velocity mean abs：agent `1.237` vs demo `0.785`
- joint_pos_rel std mean：agent `0.180` vs demo `0.272`

解释：即使 dz=0，verify1000 low-level/combat rollout 分布仍明显不像 reference。这可能是低层 checkpoint 太弱、combat perturbation、或残余 motion statistics mismatch 共同导致。正式解释 AMP 对 combat 的帮助前，应换成正式 Stage1/Stage2 低层模型。

**Conclusion:**

AMP 训练链路和接口已经闭环，并出现恢复 upright/facing 的正面信号；但战斗 engagement/offense 仍未出现。下一步优先级：等 Stage1 formal30k 完成 -> 训练正式 Stage2 -> 用正式低层做 1000-iteration 级 Stage3a AMP warmup，而不是继续在 verify1000 低层上过度调参。

## [2026-12-03 16:25] formal30k iter20000 Clip41 单轨迹 rollout 对照视频

**Why:** 用户要求用当前最新 Stage1 checkpoint 在 hard clip `kangning-041.npz` 上重新出视频，与 iter9500 对比判断长训收益。当前最新已保存 checkpoint 为 `model_20000.pt`。

**Command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage1_video.py \
  --checkpoint baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_10-52-18_formal30k_resume3000/model_20000.pt \
  --steps 500 --device cuda:0 \
  --motion-file /data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-041.npz \
  --out baseline/robostriker/artifacts/phase1/formal30k_iter20000_clip41_rollout
```

**Result:**

- policy video: `artifacts/phase1/formal30k_iter20000_clip41_rollout/stage1_rollout.mp4`
- reference-vs-policy video: `artifacts/phase1/formal30k_iter20000_clip41_rollout/clip41_reference_vs_policy.mp4`
- montage: `artifacts/phase1/formal30k_iter20000_clip41_rollout/clip41_reference_vs_policy_montage.png`
- 500 steps / 10s / fps50，覆盖 Stage1 episode 长度
- no termination/truncation
- reward sum `44.1295`，mean reward/step `0.08826`
- anchor pos error mean `0.0529m`，max `0.1631m`

**Comparison to iter9500 Clip41:**

- reward sum `42.220 -> 44.1295`
- anchor pos error mean `0.1163m -> 0.0529m`
- 目视上 policy 与 reference 的节奏更接近，转体、抬膝、重心转移和出拳时机更一致；下肢幅度仍略保守，但已经显著好于 iter9500。

## [2026-12-03 16:45] 启动 Stage2 teacher20000_formal40k 长训

**Why:** 用户要求在 Stage1 `model_20000.pt` 基础上找空闲 GPU 启动 Stage2，同时不中断 Stage1 formal30k。GPU7 空闲，因此用 GPU7 启动 upstream 规模的 40000-iteration Stage2 latent distillation。该 run 使用强 intermediate teacher，可作为正式低层候选；但最终 Stage1-30000 完成后，仍可决定是否再用最终 teacher 重训/续训对照。

**Launch command:**

```bash
CUDA_VISIBLE_DEVICES=7 PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
nohup /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  /data1/mono/things/combatbench/envs/g1/baseline/robostriker/scripts/train_stage2.py \
  --teacher-checkpoint /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage1/robostriker_stage1/2026-12-03_10-52-18_formal30k_resume3000/model_20000.pt \
  --num-envs 1024 --max-iterations 40000 --save-interval 500 \
  --run-name teacher20000_formal40k --device cuda:0 --seed 43 \
  > /data1/mono/things/combatbench/envs/g1/baseline/robostriker/runs/stage2_teacher20000_formal40k_launch.log 2>&1 < /dev/null &
```

**Process/run info:**

- GPU: 7
- Python PID: `3881144`
- pid file: `runs/stage2_teacher20000_formal40k.pid`
- run dir: `runs/stage2/robostriker_stage2_latent/2026-12-03_16-40-25_teacher20000_formal40k/`
- launch log: `runs/stage2_teacher20000_formal40k_launch.log`

**Early health at iter84:**

- behavior loss `0.42321@iter0 -> 0.08362@iter84`
- rollout reward `0.295@iter0 -> 25.367@iter84`
- rollout episode length `6.45@iter0 -> 415.04@iter84`
- throughput `~19k env steps/s`

说明 teacher20000 明显强于 teacher3000，Stage2 初始 distillation 学习速度更快；但 rollout reward/length 仍是 encoder-posterior-conditioned student 指标，不等价于 prior/decoder 部署质量。

**Stage1 status:** Stage1 formal30k 继续在 GPU6 跑，未受 Stage2 启动影响。

## [2026-12-03 22:30] Stage2 teacher20000 iter8500 Clip41 prior/encoder rollout

**Why:** 用户判断不需要用 Stage1 final30000 重训 Stage2，要求用当前最新 Stage2 checkpoint 在 Clip41 上出视频。启动评估时最新 checkpoint 为 `model_8500.pt`。为支持单 clip 评估，`rollout_stage2_video.py` 增加 `--motion-file` 参数。

**Deployable prior-mean command:**

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD .venv/bin/python \
  baseline/robostriker/scripts/rollout_stage2_video.py \
  --checkpoint baseline/robostriker/runs/stage2/robostriker_stage2_latent/2026-12-03_16-40-25_teacher20000_formal40k/model_8500.pt \
  --steps 500 --device cuda:0 \
  --motion-file /data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-041.npz \
  --latent-mode prior-mean \
  --out baseline/robostriker/artifacts/phase1/stage2_teacher20000_iter8500_clip41_rollout
```

**Prior-mean result:**

- video: `artifacts/phase1/stage2_teacher20000_iter8500_clip41_rollout/stage2_rollout.mp4`
- reference comparison: `artifacts/phase1/stage2_teacher20000_iter8500_clip41_rollout/clip41_reference_vs_stage2_prior.mp4`
- reward sum `31.517`，mean reward/step `0.0630`
- anchor pos error mean `0.1108m`，max `0.3961m`
- `terminated_count=15`：说明 deployable prior rollout 在 10s 内多次触发 termination/auto-reset
- latent norm 恒约 1，部署路径本身正常

**Encoder oracle diagnostic command:** 同上，但 `--latent-mode encoder`，输出到 `stage2_teacher20000_iter8500_clip41_rollout_encoder/`。

**Encoder oracle result:**

- reward sum `32.853`，mean reward/step `0.0657`
- anchor pos error mean `0.3042m`，max `0.6046m`
- `terminated_count=0`
- 视觉上 encoder oracle 的下肢/转体/重心变化明显比 prior-mean 更接近 reference，但 root tracking 仍不理想。

**Interpretation:** 当前 Stage2 只训练到 8500/40000 iterations。encoder oracle 能避免跌倒并呈现更丰富的 reference-like 动作，说明 decoder/student 有一定能力；deployable prior-mean 多次 reset 且动作明显保守，说明当前主要短板是 prior latent 对 hard clip 的预测/覆盖，而不是终点接口或视频链路。随着 Stage2 继续训练，需要重点观察 prior-mean 是否缩小与 encoder oracle 的差距。

## [2026-12-04 00:10] Stage2 prior-mean deployable rollout failure investigation

**Why:** 用户指出 Clip41 prior-mean 视频中机器人几乎不做动作并向前倾倒，而 encoder oracle 基本能跟上 Clip，怀疑 prior-mean 路径存在接口/实现 bug。进行针对性诊断，而不是把现象简单归因于训练不足。

**Checks performed:**

1. 检查 history/normalizer/flatten 路径：训练与 rollout 都用 `obs["prior"].reshape(N,-1)`，顺序一致；reset 后 prior history 确实是 backfill（reset 时 10 帧相同），不是全零或错位。
2. 在 encoder-oracle 驱动的 on-distribution 轨迹上，逐步比较 prior 与 encoder latent：
   - `cos(normalize(prior_mu), normalize(encoder_z))` mean 约 `0.9866`
   - `cos(normalize(prior_mu), normalize(encoder_mu))` mean 约 `0.9933`
   - prior/encoder raw mu direction 接近，但 student action 对小的 latent direction error 很敏感，`||a_prior-a_enc||2` mean 约 `0.519`
3. 测试 `prior-sample`：与 `prior-mean` 几乎一样差，500 内同样约 15 次 tracking termination，因此不是“mean vs sample”导致。
4. 发现 Stage2 rollout 原脚本没有禁用 Stage2 observation groups 的 corruption（base play config 只处理旧 `actor` group）。已修正为 evaluation 时禁用 corruption；但 clean-observation prior rollout 仍同样失败，所以噪声不是根因。
5. 给 `rollout_stage2_video.py` 增加 `--disable-tracking-terminations`，在不因 tracking error reset 的情况下检查物理稳定性。

**Physical stability result, model_12000, Clip41, tracking terminations disabled:**

- artifact: `artifacts/phase1/stage2_prior_investigation/clip41_prior_noterm.mp4`
- montage: `artifacts/phase1/stage2_prior_investigation/clip41_prior_noterm_montage.png`
- result json: `artifacts/phase1/stage2_prior_investigation/clip41_prior_noterm_result.json`
- 前 1–2 秒还能站立/倾斜，随后真实倒地并在地面翻滚；
- anchor pos error mean `1.0618m`、max `1.7488m`；
- 这不是 tracking reset 造成的视觉错觉，prior-only closed loop 确实物理不稳定。

**Clip001 control check:** 同样使用 model_12000/prior-mean/disable terminations，anchor error mean `1.1339m`、max `1.9394m`，也发散倒地；说明不是 Clip41 单 clip 偶然问题。

**Important conceptual finding:** upstream `StudentTeacherStage2Latent.act_inference_play()` 中有一行显式 `self.use_prior = False`，导致 upstream play inference 实际 fallback 到 encoder latent。也就是说 upstream 自身并没有真正用该 play path 验证 prior-only deployment；prior-only 并不是已经被 upstream 证明可靠的路径。

**Structural diagnosis:**

- 没看到简单接口 bug：history backfill、flatten、normalizer、latent normalize、prior forward 调用都与训练/本地实现一致。
- prior 在 encoder-oracle 状态分布上对 encoder direction 的预测其实相当准确，所以不是网络完全没学或输入错位。
- 但 closed-loop prior rollout 仍快速倒地，说明主要问题是 closed-loop distribution shift / latent multimodality / prior objective，而不是 single-step forward 接口。
- prior 训练只见过 encoder-conditioned student 产生的 action-history；一旦 prior action 略偏，last-action history 和 proprio distribution 就离开训练分布，误差会闭环放大。
- `prior-mean` 对 multimodal motion futures 可能平均出无效 latent；`prior-sample` 也没有解决。
- 另一个上游设计疑点：`normalize_z=True` 时 student 使用 normalized z，但 encoder/prior KL 却在 unnormalized raw mu/logvar 空间计算。诊断中 raw encoder/prior mu norm 约 88，logvar 输出也很大；虽然方向可以接近，但这个 objective 与实际 unit-sphere decoder 输入并不完全一致，值得 ablation。

**Conclusion:** 用户的观察是真实的：当前 prior-only deployable rollout 不能作为稳定 low-level primitive。它不是简单 obs/history wiring bug，而是 Stage2 prior 训练/闭合环路目标的结构性风险。当前 40k upstream-faithful run 可继续作为 baseline reference，但不应假设跑到 40k 自动解决；尤其在 iter6000 后 KL coef 已降到 0.001，prior 学习信号更弱。

## [2026-12-04 00:30] Launch inverse-KL and normalized-latent-KL Stage2 ablations

**Why:** 用户同意优先做 inverse-KL + normalized-latent KL 小规模对照。目标是测试 prior-only closed-loop 倒地问题是否来自 upstream KL objective/方向，而不是盲目等待 upstream-faithful 40k 训练结束。

**Code changes:**

- `train_stage2.py` 新增 `--kl-mode`：`forward` / `inverse` / `forward_normalized` / `inverse_normalized`。
- `Stage2LatentDistillationRunner` 新增相同配置。
- `forward` 保持 upstream 默认 `KL(Encoder || Prior)`。
- `inverse` 对应 upstream 可选的 `KL(Prior || Encoder)`。
- `_normalized` 使用一阶 projected-Gaussian surrogate：mean 归一化到 unit sphere，同时 logvar 按 `-2 log ||mu||` 缩放到切空间，避免把 unit-sphere direction 和 raw-space noise scale 混在同一个 Gaussian KL 里。
- 新增训练诊断 scalar：
  - `prior_encoder_mu_cos`
  - `encoder_mu_norm`
  - `prior_mu_norm`
  - `prior_encoder_action_mse`（同一状态下 prior-mean deployment action vs encoder-mean deployment action）

**Validation:**

- 数学单测式检查：`forward` / `inverse` / normalized variants 均与手写 diagonal Gaussian KL 一致且 finite。
- `--smoke` inverse 4 iterations 正常完成。
- `--smoke` projected normalized KL 4 iterations 正常完成，无 NaN/crash。

**GPU choice:** 当前没有真正空闲 GPU；选择相对低负载的 GPU0 和 GPU5。GPU7 继续跑 upstream-faithful 40k，不中断。

**Ablation A: inverse KL**

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
nohup .venv/bin/python baseline/robostriker/scripts/train_stage2.py \
  --teacher-checkpoint .../stage1/.../model_20000.pt \
  --num-envs 512 --max-iterations 3000 --save-interval 250 \
  --run-name teacher20000_abl_inversekl3k \
  --device cuda:0 --seed 53 --kl-mode inverse \
  > baseline/robostriker/runs/stage2_abl_inversekl3k_launch.log 2>&1 < /dev/null &
```

PID file: `runs/stage2_abl_inversekl3k.pid`
launch PID: `639841`

**Ablation B: projected normalized forward KL**

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH=/data1/mono/things/combatbench/envs/g1 \
nohup .venv/bin/python baseline/robostriker/scripts/train_stage2.py \
  --teacher-checkpoint .../stage1/.../model_20000.pt \
  --num-envs 512 --max-iterations 3000 --save-interval 250 \
  --run-name teacher20000_abl_normkl3k \
  --device cuda:0 --seed 54 --kl-mode forward_normalized \
  > baseline/robostriker/runs/stage2_abl_normkl3k_launch.log 2>&1 < /dev/null &
```

PID file: `runs/stage2_abl_normkl3k.pid`
launch PID: `639842`

**Acceptance plan:** 不只看 behavior loss。每 250-500 iterations 或至少 final checkpoint 需要比较：

1. encoder-oracle rollout；
2. prior-mean rollout；
3. tracking terminations disabled 的 10s 物理稳定性；
4. 多 clip/多 seed 平均；
5. `prior_encoder_action_mse`、`prior_encoder_mu_cos` 是否真正改善。

## [2026-12-04 00:38] Add Stage2 ablation acceptance evaluator

**Why:** KL ablation 不能只看训练 behavior loss；需要统一比较 deployable prior 与 encoder oracle 的闭环物理稳定性。新增可重复评估脚本，避免手工拼接多条 rollout 命令。

**Changes:**

- `rollout_stage2_video.py` 结果新增：
  - `base_height.min/mean`
  - `root_uprightness.min/mean`
- 新增 `scripts/evaluate_stage2_prior_ablation.py`：
  - 默认评估 `kangning-001`, `kangning-041`, `kangning-046`
  - 每条 clip 跑三种 case：
    1. `prior_noterm`: prior-mean + disable tracking terminations，检查物理稳定性
    2. `prior_normalterm`: prior-mean + normal terminations，检查 deployable tracking/reset
    3. `encoder_noterm`: encoder oracle + disable tracking terminations，作为 upper bound/decoder 对照
  - 聚合 reward、anchor error、base height、uprightness、termination count 到 `stage2_prior_ablation_summary.json`

**Validation:** 用现有 `model_12000.pt` 跑 20-step smoke，结果字段正常输出且 finite。

**Early training confirmation:** 两个 ablation 都已实际进入训练。iteration ~140-160 时：

| mode | behavior | prior/enc cosine | prior/enc action MSE | encoder mu norm | prior mu norm |
|---|---:|---:|---:|---:|---:|
| inverse | 0.0918 | 0.9718 | 0.00823 | 9.52 | 9.24 |
| forward_normalized | 0.0856 | 0.9894 | 0.00572 | 29.75 | 24.63 |

这些只是 encoder-conditioned training distribution 上的 early signal，不能替代闭环部署验收。

## [2026-12-04 01:05] Pivot KL ablation to fine-tuning from mature iter12000 low-level

**Why:** iter250 scratch ablation evaluation revealed an important confound：encoder oracle itself still falls in no-termination rollout. 因此 iter250 的 prior-vs-encoder 对比不能隔离 prior objective。upstream formal iter500 也显示同样问题；encoder 要到更晚（至少 iter12000）才稳定。继续从 scratch 跑 3000 iter 既慢又不能快速回答核心问题，所以改用 mature `model_12000.pt` 初始化做 1000-iteration fine-tune ablation。

**iter250 scratch ablation result:**

| run/case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| inverse prior_noterm | -14.80 | 3.881 | 0.492 | 0.502 | -0.997 |
| inverse encoder_noterm | -8.79 | 1.411 | 0.520 | 0.492 | -0.764 |
| normkl prior_noterm | -24.40 | 1.921 | 0.225 | 0.228 | -0.620 |
| normkl encoder_noterm | -5.13 | 0.935 | 0.557 | 0.726 | -0.425 |

encoder oracle 都不稳定，所以这些结果只能证明 iter250 low-level 尚未成熟，不能证明某个 KL variant 的 prior 更差/更好。

**upstream formal iter500 control:**

| case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| prior_noterm | -3.51 | 1.273 | 0.234 | 0.114 | -0.477 |
| encoder_noterm | 15.59 | 0.772 | 0.621 | 0.758 | -0.525 |

这进一步确认 early-stage encoder oracle 也不可靠。

**upstream formal iter12000 control:**

| case | reward | anchor err | base height | uprightness | min upright | terminations |
|---|---:|---:|---:|---:|---:|---:|
| prior_noterm | -105.98 | 1.890 | 0.355 | 0.317 | -0.932 | 0 |
| prior_normalterm | 29.72 | 0.286 | 0.773 | 0.972 | 0.641 | 3.67/clip |
| encoder_noterm | 41.86 | 0.144 | 0.744 | 0.996 | 0.973 | 0 |

这说明 iter12000 是更合适的 fine-tune 起点：encoder/decoder primitive 已稳定，但 prior-only 明显倒地。

**Action:** 停止 scratch inverse/norm ablation（保留 iter250/500 checkpoints 和评估结果），新增 `--init-from` 支持后启动：

- GPU0: `teacher20000_finetune12000_inversekl1k`, seed63, `kl-mode inverse`, init `model_12000.pt`
- GPU5: `teacher20000_finetune12000_normkl1k`, seed64, `kl-mode forward_normalized`, init `model_12000.pt`

两者均训练 1000 iterations（tensorboard iteration 12000→13000），num_envs512，其余超参不变。upstream formal40k 继续作为 forward/raw-KL control。

## [2026-12-04 01:20] KL-only fine-tune deployment result: objective change alone is insufficient

**Why:** 评估 iter12250 KL-only fine-tune checkpoint，判断 inverse/normalized KL 是否能修复 prior-only closed-loop 倒地。

**Result across Clip001/041/046:**

| run/case | reward | anchor err | base height | uprightness | min upright | terminations |
|---|---:|---:|---:|---:|---:|---:|
| inverse prior_noterm | -109.95 | 1.125 | 0.241 | 0.068 | -0.910 | 0 |
| inverse encoder_noterm | 41.34 | 0.123 | 0.741 | 0.993 | 0.963 | 0 |
| normkl prior_noterm | -132.50 | 2.164 | 0.331 | 0.095 | -0.968 | 0 |
| normkl encoder_noterm | 40.17 | 0.206 | 0.748 | 0.993 | 0.969 | 0 |

对比 iter12000 forward/raw-KL baseline：

| baseline case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| prior_noterm | -105.98 | 1.890 | 0.355 | 0.317 | -0.932 |
| encoder_noterm | 41.86 | 0.144 | 0.744 | 0.996 | 0.973 |

**Interpretation:**

- 两个 KL variant 的 encoder oracle 都仍然稳定，说明 fine-tune 没有破坏 student/decoder。
- 但 prior-only 仍然快速倒地；视觉上前半段能做出更大幅度动作，随后失去平衡并地面翻滚。
- inverse 的 anchor error mean 比 baseline 小（1.125 vs 1.890），但 uprightness 更差；这不是可用改善。
- normalized KL 在训练分布上的 `prior_encoder_action_mse` 明显改善（约 0.009→0.0027 量级），但 closed-loop 仍失败。
- 结论：仅修改 KL direction/normalization 不足以解决 deployment failure；核心瓶颈更像是 closed-loop distribution shift / prior rollout 状态分布缺失。

**Action:** 停止 KL-only fine-tune，保留 iter12250 checkpoint/评估结果。新增 `--prior-rollout-fraction` 实现 DAgger-style scheduled sampling：rollout 时一部分 env 用 deployable prior latent 驱动 student，update 仍在这些状态上学习 encoder posterior/teacher action，从而让训练分布覆盖 prior 自己造成的偏差。

启动两个 1000-iteration fine-tune（均 init upstream `model_12000.pt`、forward raw KL、其余超参不变）：

- GPU0: `teacher20000_ft12000_schedprior25_forward1k`, seed73, prior rollout fraction 0.25
- GPU5: `teacher20000_ft12000_schedprior50_forward1k`, seed74, prior rollout fraction 0.50

## [2026-12-04 01:28] Correct scheduled sampling mask to persistent env assignment

**Why:** 初版 `prior_rollout_fraction` 在每个 control step 重新采样 latent source。这样会在同一条 trajectory 内随机切换 encoder/prior latent，引入 deployment 中不存在的人造 switching distribution，不能干净模拟 prior-only closed loop。

**Action:** 改为每个 rollout batch 采样一次 persistent per-env mask：一部分 env 整个 rollout batch 用 prior latent，其余用 encoder latent。停止刚启动的 per-step switching runs 并重新启动：

- GPU0: `teacher20000_ft12000_schedprior25_forward1k_persistent`, PID `722960`
- GPU5: `teacher20000_ft12000_schedprior50_forward1k_persistent`, PID `722961`

## [2026-12-04 01:35] Scheduled sampling iter12250: 50% prior rollout stabilizes but collapses motion diversity

**Why:** 评估 persistent scheduled sampling 的第一个成熟 checkpoint，验证 closed-loop distribution shift 是否是 prior-only 倒地主因。

**Result across Clip001/041/046:**

| run/case | reward | anchor err | base height | uprightness | min upright | terminations |
|---|---:|---:|---:|---:|---:|---:|
| sched25 prior_noterm | -8.91 | 1.780 | 0.283 | 0.217 | -0.601 | 0 |
| sched25 encoder_noterm | 41.74 | 0.127 | 0.744 | 0.994 | 0.942 | 0 |
| sched50 prior_noterm | **21.65** | **0.620** | **0.784** | **0.994** | **0.962** | 0 |
| sched50 prior_normalterm | 29.90 | 0.318 | 0.784 | 0.994 | 0.971 | 1.33/clip |
| sched50 encoder_noterm | 41.73 | 0.144 | 0.741 | 0.997 | 0.984 | 0 |

对比 iter12000 baseline prior_noterm：reward `-105.98`、uprightness `0.317`、min upright `-0.932`。因此 **50% prior scheduled sampling 确实显著修复物理稳定性**，强证据支持 closed-loop distribution shift 是主要失败机制；25% 不够。

**Critical caveat:** 视觉上 sched50 prior 不再倒地，但基本变成保守站立/轻微摆动，并不跟踪 Clip41 的动态动作。Temporal diagnostic on Clip41:

| mode | z step L2 | z step cosine | action step L2 | anchor err |
|---|---:|---:|---:|---:|
| prior-mean | 0.00471 | 0.99995 | 0.151 | 0.458 |
| encoder oracle | 0.44328 | 0.89993 | 1.013 | 0.144 |

也就是说，稳定性部分来自 **prior temporal collapse / over-smoothing**：latent 几乎不变，action 变化远小于 encoder oracle。它不是完整的 motion-tracking prior，但可能是一个比“倒地 prior”更好的 Stage3 零残差初始化（安全站立 attractor）。后续必须同时优化 stability 和 motion diversity/responsiveness，不能只追求不倒。

**Current action:** sched25/sched50 1000-iteration fine-tune 继续跑到 13000，之后用同一验收脚本比较 final checkpoint，判断 longer training 能否在保持 upright 的同时恢复更多动态动作。

## [2026-12-04 09:50] Evaluate iter34000 control and final scheduled checkpoints

**Why:** 在做 handoff 诊断前补齐两个控制：标准 upstream-style Stage2 长时间训练是否会自然修复 prior；scheduled-sampling final13000 是否优于 iter12250。

**Result:**

- upstream formal40k `model_34000.pt`：encoder oracle 三 clip 平均 reward `42.59`、anchor err `0.141`、uprightness `0.994`；但 prior-only reward `-13.96`、anchor err `1.218`、uprightness `0.398`、min upright `-0.682`。长时间标准训练没有修复 deployment prior。
- sched25/sched50 `model_12999.pt`：final13000 相比 iter12250 没有稳定改善。sched25 在 Clip041 仍倒；sched50 在 Clip041 几乎冻结站立，但在 Clip046 末尾倒地。
- sched50 final Clip41 temporal: `z_step_l2≈0.001`, `z cosine≈0.99999`, `action_step_l2≈0.024`，说明“不倒”主要来自 temporal collapse，不是动态 tracking。

**Artifacts:**

- `artifacts/phase1/stage2_prior_ablation/upstream_formal40k_iter34000/stage2_prior_ablation_summary.json`
- `artifacts/phase1/stage2_prior_ablation/schedprior25_final12999/stage2_prior_ablation_summary.json`
- `artifacts/phase1/stage2_prior_ablation/schedprior50_final12999/stage2_prior_ablation_summary.json`

## [2026-12-04 10:30] Oracle-to-prior handoff diagnostic

**Why:** 用户提出 motion 开头都有相似静止段，可能形成 idle anchor，使 prior 困在静止/站立模式；需要测试如果先用 encoder oracle 走到轨迹中段，再由 prior 接管，是否能走出该锚点。

**Action:** 修改 `scripts/rollout_stage2_video.py`，新增 `--handoff-step N`：前 N 步用 encoder oracle，之后切换到 prior-mean；结果 JSON 记录 handoff jump、pre/post 分段 reward/anchor/uprightness/temporal 指标。禁用 tracking terminations，避免 reset 掩盖物理失败。

接口 smoke 通过后，对两个 checkpoint × 三条 clip 跑评估：

- upstream formal40k `model_34000.pt`
- sched50 fine-tune `model_12250.pt`

**Short-horizon result:** 500 total steps，h100/h250。upstream 无论从 step100 还是 step250 接管都倒；sched50 在 h250 的 250-step post horizon 看似稳定（三 clip mean upright `0.992`, min upright `0.971`）。

**Critical long-horizon control:** 将 h250 延长到 750 total steps（500 post-handoff steps）后，sched50 三条 clip 最终都失去稳定；upstream 更明显全部倒地/翻滚。

Long h250 post-handoff result:

| checkpoint | mean post reward | mean post anchor err | mean post upright | worst min upright |
|---|---:|---:|---:|---:|
| upstream iter34000 | -32.96 | 1.361 | 0.178 | -0.954 |
| sched50 iter12250 | -10.97 | 1.784 | 0.533 | -0.806 |

**Interpretation:**

- encoder pre-handoff anchor err 只有约 `0.068–0.142`，说明接管确实发生在正确的中段 motion state 上。
- upstream handoff latent jump 很小（`z jump≈0.11–0.12`）但仍倒，post-handoff z/action variation 很大，属于闭环失稳/乱动。
- sched50 handoff latent jump 较大（`z jump≈0.41–0.42`），短时能站立，但长时会漂移/倒地；短 horizon 的“稳定”是评估长度造成的假象。
- 因此 idle-start anchor 确实会污染 pure-prior 评估、让问题看起来更像“冻结站立”；但它不是根因。即使 oracle 把机器人带到中段动态轨迹，prior 接管后仍不能维持闭环。
- 当前最佳解释仍是 closed-loop distribution shift + proprio/action history 对 motion phase 的 partial observability。scheduled sampling 只是缓解，并未解决。

**Artifacts:**

- `artifacts/phase1/stage2_prior_handoff/upstream34k/stage2_handoff_summary.json`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250/stage2_handoff_summary.json`
- `artifacts/phase1/stage2_prior_handoff/upstream34k/stage2_handoff_long_summary.json`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250/stage2_handoff_long_summary.json`
- `artifacts/phase1/stage2_prior_handoff/*_h250long_post_montage.png`

## [2026-12-04 12:05] Residual reachability diagnostic for prior-as-base interpretation

**Why:** 论文阅读后重新界定 Stage2 prior 的验收目标：它不要求 zero-residual 独立跟踪 reference clip，而是作为 Stage3 residual control 的 behavioral base。因此需要回答两个问题：(1) oracle encoder latent 是否可由 prior + 合理 residual 达到；(2) decoder 是否能被 residual 有效调制。

**Action:** 新增 `scripts/diagnose_stage2_residual_reachability.py`。先在 encoder oracle rollout 状态上统计 prior/encoder 对齐、raw prior norm、最小 residual magnitude、decoder 对 corrective/random residual 的响应；再用 encoder handoff 到 zero-residual prior 的方式暴露 closed-loop off-distribution 状态，并只统计 handoff 后指标。

**Oracle-state result across Clip001/041/046:**

| checkpoint | prior/encoder cos | angle | raw prior norm | raw min residual | action L2 prior-vs-encmu |
|---|---:|---:|---:|---:|---:|
| upstream iter37000 | 0.999 | 2.20° | 156.45 | 6.02 | 0.289 |
| sched50 iter12250 | 0.994 | 5.95° | 37.41 | 3.87 | 0.685 |

Corrective residual 在 oracle 状态上明显有效：upstream magnitude5 将 action-to-encmu 从 `0.289` 降到 `0.083`；sched50 magnitude4 将 `0.685` 降到 `0.165`，random residual 不改善。说明 decoder locally steerable。

**Off-distribution result after handoff250:**

| checkpoint / horizon | angle | raw min residual | action L2 prior-vs-encmu |
|---|---:|---:|---:|
| upstream post100 | 17.56° | 43.68 | 2.178 |
| upstream post250 | 21.73° | 48.97 | 2.248 |
| sched50 post100 | 17.46° | 10.98 | 3.085 |
| sched50 post250 | 25.93° | 16.02 | 4.644 |

sched50 在 post250 中 magnitude10/20 corrective residual 将 action-to-encmu 从 `4.64` 降到 `2.67/2.24`；upstream 需要约 magnitude40 才从 `2.25` 降到 `1.04`。差异很大程度来自 raw prior norm：upstream `156`，sched50 `37`。这暴露了 Stage3 `normalize(raw_prior + residual)` 接口的 scale/controllability 问题。

**Interpretation:**

- oracle 状态上的 coverage 很好，说明 prior-only 闭环失败不是简单的一步 coverage 失败；
- off-distribution 后 correction cost 明显增加，closed-loop distribution shift 仍然关键；
- upstream iter37000 不适合作为初始 Stage3 base；
- sched50 iter12250 是目前最合理的 Stage3 base candidate：zero-residual 相对稳定，且 residual steerability 明显更好。

**Action:** 启动一个 Stage3a smoke warmup（不是 formal）：`amp_smoke200_sched50iter12250_seed81`，num_envs64，max_iterations200，低层 checkpoint 为 sched50 `model_12250.pt`。根据 smoke 中 upright/balance/AMP/residual scale 再决定是否起 formal Stage3a。

## [2026-12-04 12:12] Stage3a smoke completed and formal warmup launched

**Why:** residual reachability 结果表明 sched50 iter12250 是当前最合理的 prior base candidate。需要用真实 Stage3 PPO 验证 residual exploration 是否能扰动/调制该 base，而不是只停留在静态 decoder 诊断。

**Action:** 用正确的 sched50 `model_12250.pt` 启动 Stage3a smoke：64 envs、200 iterations、AMP enabled、zero-init residual mean、初始 residual std1。注意旧的 `amp_smoke200_sched50_seed33` 实际使用 verify1000 checkpoint，不是 sched50。

**Result:** smoke 完成 200 iter / 307200 env steps，用时 207s，无 NaN/crash。`mean_latent_std` 仅从 `1.000` 增至 `1.032`；latent residual squared L2 从 `32.1` 增至 `47.0`（对应 L2 约 `5.7→6.9`）；raw prior norm 稳定在约 `38`。但 balance 分量从 `0.994` 降到 `0.095`，face-opponent 从 `0.980` 降到 `0.289`，AMP discriminator 对 agent accuracy 达 `0.952`、demo accuracy 约 `1.0`。

**Interpretation:** residual 有足够控制权限，会显著扰动 base；但早期探索破坏平衡和风格，尚未看到恢复。200 iter 太短，不能判定失败。它证明管线可训、base 可被 residual 影响，也说明 stage3 学习的主要难点确实是“在不摔倒的前提下用 residual 控制”。

**Next action:** 已启动 1000-iteration formal warmup experiment `amp_warmup1k_sched50iter12250_seed82`（256 envs），PID 2160956。该 run 是 learnability experiment，不是已验证方案；需要观察 balance/style 是否随 residual mean 学习恢复，以及 `mean_latent_std` 是否异常膨胀。

## [2026-12-04 15:50] Stage3a warmup1k completed; initial evaluation recorded

**Why:** 用户询问 warmup 是否完成；需要不仅确认进程状态，还要判断 warmup 是否真的学到可用行为。

**Result:** `amp_warmup1k_sched50iter12250_seed82` 已完成 1000/1000 iterations，总计 6.144M env steps，用时 1087s，最终 checkpoint 为 `model_999.pt`。训练无 NaN/crash。`mean_latent_std` 从 `1.003` 增至 `1.469`，latent residual squared L2 从 `32.1` 增至 `145.3`（对应 L2 约 `12.1`），raw prior norm 稳定在约 `38.6`。balance 分量最终只有 `0.078`，face-opponent 回升到 `0.693`，punch proximity 到 `0.062`；AMP agent accuracy `0.956` 说明 discriminator 仍能很容易区分 agent。

**Action:** 用 `rollout_stage3a_video.py` 对 `model_999.pt` 做了 600-step deterministic combat evaluation，对手为 zero-residual autopilot。

**Evaluation result:** 12 秒无 termination，双方存活；Stage3 robot HP100，对手 HP99.913。Stage3 机器人无受伤，造成约 `0.087` HP 伤害；hit/contact count 很高（1481）但伤害很小。Deployment residual L2 mean `6.98`、max `12.24`。可视化见 `artifacts/phase1/stage3a_warmup1k_eval/model999_autopilot_seed0/stage3a_combat_montage.png`：机器人会主动接近并进入持续近身/缠抱式接触，没有立即倒地，但还不是清晰有效的击打行为。

**Interpretation:** warmup 已完成，且证明 sched50 base 可以被 Stage3 residual 真实调制，不再是 frozen/autopilot。但质量上还不能算成功 warmup：balance/style 指标差，打击效率很低，更像近身推搡/缠抱。下一步需要决定是延长 warmup、调整 AMP/task schedule、加 latent residual regularization，还是修正 raw-prior-scale 接口。

**Additional state:** Stage2 formal40k 主训练进程也已结束，最终 checkpoint 是 `model_39999.pt`（不是 `model_40000.pt`，因为迭代索引从 0 开始）。

## [2026-12-04 16:05] Stage3b frozen-mirror self-play implemented and smoke-tested

**Why:** 用户判断可以在 warmup 基础上启动正式训练。项目 README 中既定流程是 Stage3a warmup -> Stage3b self-play；现有代码只有 Stage3a，因此先补最小 self-play 训练链路。

**Action:** 实现以下内容：

1. `Stage3aCombatRunner` 支持 `init_checkpoint`：从 Stage3a checkpoint 恢复 actor/critic、optimizer、actor/critic normalizer、AMP discriminator/optimizer/normalizer，并从 `iter+1` 继续编号，避免 AMP reward schedule 重置；
2. `AMPSystem.load_state_dict()`；
3. `SelfPlayVectorOpponent`：opponent 使用独立 frozen Stage2 low-level + frozen Stage3 actor mean residual；
4. runner 支持 `selfplay_sync_interval`，周期性把当前 ego actor/normalizer 拷贝给 frozen opponent；
5. 新增 `scripts/train_stage3b.py`。语义是 frozen-mirror self-play：训练 ego，对手是周期性同步的冻结镜像；不是 LS-NFSP，也不是交替双侧 PPO。

**Upstream note:** upstream `OnPolicyRunnerSelfPlay` 注释/打印描述了 alternating train/switch，但实际 active code 中交替切换分支被注释，真正保留的是每 interval 执行 `_sync_ego_to_opponent()`。因此当前 MJLab 版本先复现这个实际行为，而不是注释中的完整 alternating trainer。

**Smoke:** 使用 Stage3a `model_999.pt` 跑通 `--smoke`：从 iter1000 继续，成功完成 4 个 additional iterations，opponent sync 在 iter1000/1002 触发，最终保存 `model_1003.pt`。smoke 输出目录：`runs/stage3b/robostriker_stage3b/2026-12-04_16-03-45_smoke_selfplay_sched50iter12250_seed91/`。

## [2026-12-04 16:08] Formal Stage3b mirror self-play launched

**Why:** 用户确认可以在 warmup 基础上启动正式训练。Stage3b smoke 已验证 warmup checkpoint 初始化、AMP 状态恢复、self-play opponent 同步和 checkpoint 保存链路。

**Action:** 启动正式 Stage3b frozen-mirror self-play：

- run: `runs/stage3b/robostriker_stage3b/2026-12-04_16-05-06_mirror5k_fromwarmup999_sched50iter12250_seed92/`
- PID: 2784551
- GPU0
- warmup init: Stage3a `amp_warmup1k_sched50iter12250_seed82/model_999.pt`
- start iteration: 1000
- additional iterations: 5000（目标到 global iter5999）
- num_envs: 256
- opponent sync interval: 500 iterations
- save interval: 100 iterations
- opponent: frozen Stage3 mirror actor + independent frozen Stage2 low-level，确定性 actor mean residual

**Early status:** 到 iter1051 时训练稳定运行，fps 约 5000-6000，`reward_step` 约 0.237，`disc_step` 约 0.035，KL 约 0.01。该 run 不是 LS-NFSP，也不是交替双侧 PPO；它复现的是 upstream active code 实际保留的周期性 ego->opponent 镜像同步语义。

## [2026-12-04 23:58] Stage3b mirror5k finished; videos reveal residual-dominated collapse

**Why:** 用户询问训练情况并要求视频。需要同时给数值趋势和视觉验收，不能只看 reward。

**Result:** formal Stage3b 已完成 5000 additional iterations / 30.72M env steps，最终 `model_5999.pt`。训练无 crash，但 `mean_latent_std` 从 `1.47` 增至 `3.48`，entropy 从 `57.6` 增至 `84.4`，latent residual squared L2 从 `120.6` 增至 `3467.4`（L2 约 `58.9`），明显超过 raw prior norm 约 `38`。disc reward 从 `0.054` 降至 `0.009`，AMP agent accuracy 仍约 `0.957`。

**Videos:** 生成两个 self-play evaluation 视频：

- `artifacts/phase1/stage3b_mirror5k_eval/model5999_selfplay_seed0/stage3a_combat.mp4`
- `artifacts/phase1/stage3b_mirror5k_eval/model3000_selfplay_seed0/stage3a_combat.mp4`

两者都在开头几秒内倒地并持续地面纠缠。final checkpoint 18 秒内 HP 为 `97.44/98.04`，看似有伤害，但这是地面接触伤害，不是 upright boxing。final deployment residual L2 mean `58.98`、max `72.43`。

**Interpretation:** Stage3b formally completed but behaviorally failed。它复现/确认了之前担心的失败模式：residual/noise 逐渐增大并覆盖 prior，AMP/style 约束不足，agent 通过地面纠缠获得 task/combat reward。下一步不应直接继续长训；需要先处理 latent residual magnitude/anchor，例如 latent L2 penalty、normalized prior-before-residual 接口、residual scale clamp/scale factor、或更强 AMP/style reward。

## [2026-12-05 00:55] Unit-prior residual interface implemented; fixed warmup launched

**Why:** Stage3b 视频确认不是普通训练失败，而是 residual 从第一步就覆盖 raw prior，导致机器人直接前扑倒地。根因之一是 `normalize(raw_prior + residual)` 的 scale mismatch，加上 residual/std 无约束。

**Action:** 实现可选的 unit-prior composition：`z=normalize(normalize(z_prior)+residual_scale*residual)`，并给 runner/train CLI 增加 `prior_base_mode`、`residual_scale`、`init_noise_std`。保持默认 raw 接口兼容旧实验。新实验采用 `unit` base、`residual_scale=1`、`init_noise_std=0.1`、`latent_l2_weight=0.01`。smoke 已跑通（熵为负是因为 std0.1 小于1，不是错误）。

**Launched:** 新 Stage3a warmup `amp_warmup1k_unitbase_std01_lat0001_seed102`，256 envs，1000 iterations，PID 105431。这个 run 是修正接口后的 fresh warmup，不能直接用旧 warmup checkpoint 续训，因为旧 residual scale 语义不同。

## [2026-12-05 08:25] Unit-base warmup finished; residual scale fixed but training behavior still poor

**Result:** `amp_warmup1k_unitbase_std01_lat0001_seed102` completed 1000 iterations. Residual explosion is fixed: mean std only `0.100→0.113`, residual squared L2 `0.32→1.06` (L2 about 1.03), versus unit prior base norm 1. Deployment residual L2 mean `0.606`, max `1.295`. This is a major improvement over old self-play residual L2 59.

**Video:** `artifacts/phase1/stage3a_unitbase_eval/model999_autopilot_seed0/stage3a_combat.mp4` / montage. Deterministic deployment no longer shows the old immediate forward dive. One robot remains upright through the 12s clip, while the other eventually falls without contact/damage. However there is no effective engagement: HP stays `100/100`, hit count 0.

**Caveat:** training-time balance scalar collapses to approximately 0 after iter200, and AMP agent accuracy stays high (`0.949`). Thus the mean policy is much more stable than the stochastic training behavior. Likely issues: sampled residuals with std about 0.11 still have L2 about 0.63 on a unit latent sphere and can destabilize the robot irreversibly; falling is not terminal and balance weight is only 0.01, so fallen rollout segments dominate training. Interface scale is fixed, but exploration/termination/style constraints still need redesign before self-play.
