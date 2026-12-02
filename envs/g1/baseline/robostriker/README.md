# RoboStriker → MJLab/G1 移植复现协作指南

> 写给接手 **MJLab/G1 移植复现** 的 Agent。  
> 原样复现侧当前在 `things/combatbench-research/learn/reproduce/robostriker/` 推进；你这边目标不是复刻 Isaac Lab 工程，而是把 RoboStriker 的 **数据、三阶段训练思想和关键训练配置** 移植到 CombatBench 的 MJLab G1 环境里。

---

## 0. 分工边界

### 原样复现侧（本 Agent 正在做）

- 使用 upstream `RoboStriker-Preview` + Isaac Sim 4.5 + Isaac Lab 2.1。
- 目标是先验证原论文/原代码链路：Stage1 motion tracking → Stage2 latent distillation → Stage3 combat/self-play。
- 这边产生的训练曲线、视频、超参、数据和踩坑记录可以给移植侧参考。

### 移植复现侧（你）

- 使用 `/data1/mono/things/combatbench/envs/g1` 下的 MJLab G1 环境。
- 不要迁移 Isaac Lab 的 env runner、USD、Omniverse、RSL-RL runner 等基础设施。
- 重点迁移：
  1. 原版拳击 motion 数据；
  2. motion tracking reward/termination/训练配置；
  3. Stage2 latent encoder/prior/decoder 思想；
  4. Stage3 latent combat + AMP + warmup/self-play 训练流程。

---

## 1. 可直接使用的资源

| 资源 | 路径 | 用法 | 注意事项 |
|---|---|---|---|
| 原版 boxing motion 数据 | `/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226` | 直接读取或 symlink；这是训练核心资源 | 只读使用，不要原地修改 |
| upstream 参考实现 | `/data1/mono/things/combatbench-research/learn/RoboStriker-Preview` | 查 reward、motion command、latent/AMP 算法细节 | 不要照抄 Isaac Lab env 代码 |
| 原样复现文档 | `/data1/mono/things/combatbench-research/learn/reproduce/robostriker/` | 看 `SUMMARY.md`、`LOG_DETAIL.md`、`RESULTS.md` | 里面有完整踩坑和训练状态 |
| Stage1/stock Stage3 视频 artifacts | `/data1/mono/things/combatbench-research/learn/reproduce/robostriker/artifacts/` | 定性参考目标动作质量 | stock Stage3 视频不能作为你训练效果证据 |
| 原版 assets | `/data1/dev/robostriker/data/assets_gdrive/assets` | 可用于核对 G1 body/joint 命名、mesh、MJCF/URDF | MJLab 侧已有自己的 G1 model，通常不需要直接使用 |
| Stage1 原样训练日志 | `/data1/dev/robostriker/logs/stage1_full_train_gpu3.log` | 参考 reward/error 曲线和训练规模 | Isaac-specific 数值不可直接当 MJLab 验收值 |
| Stage2 原样训练日志 | `/data1/dev/robostriker/logs/stage2_full_train_gpu5.log` | 参考 distillation loss 趋势 | 同上 |

当前原样复现训练仍在跑。**不要占用/杀掉这些任务**：

| 任务 | GPU | PID | 状态 |
|---|---:|---:|---|
| Stage1 motion tracking | GPU3 | `92210` | running |
| Stage2 latent distillation | GPU5 | `996781` | running |

启动新任务前先看：

```bash
nvidia-smi
```

---

## 2. Motion 数据格式

目录：

```text
/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226
```

共有：

```text
86 个 npz = 43 个原始 clip + 43 个 mirror clip
```

每个 npz keys：

```python
[
  "fps",
  "joint_pos",        # [T, 29]
  "joint_vel",        # [T, 29]
  "body_pos_w",       # [T, 30, 3]
  "body_quat_w",      # [T, 30, 4]
  "body_lin_vel_w",   # [T, 30, 3]
  "body_ang_vel_w",   # [T, 30, 3]
]
```

示例 `kangning-044.npz`：

```text
fps = 50
T = 1362
duration = 27.24 s
joint_pos shape = (1362, 29)
body_pos_w shape = (1362, 30, 3)
```

这正好和 MJLab G1 控制频率一致：

```text
physics dt = 0.005 s / 200 Hz
control dt = 0.02 s / 50 Hz
decimation = 4
```

所以 motion 可以按 control step 一帧一帧消费，不需要重采样。

---

## 3. 最关键的迁移风险：对齐，不是算法

移植失败大概率不是因为 PPO 不会写，而是因为下面某个对齐错了。**先做小验证，再训练。**

### 3.1 Joint order 对齐

MJLab G1 的 29 joint 顺序已经在 `envs/g1/G1_OBSERVATION_V1.md` 冻结：

```text
0  left_hip_pitch_joint
1  left_hip_roll_joint
2  left_hip_yaw_joint
3  left_knee_joint
4  left_ankle_pitch_joint
5  left_ankle_roll_joint
6  right_hip_pitch_joint
7  right_hip_roll_joint
8  right_hip_yaw_joint
9  right_knee_joint
10 right_ankle_pitch_joint
11 right_ankle_roll_joint
12 waist_yaw_joint
13 waist_roll_joint
14 waist_pitch_joint
15 left_shoulder_pitch_joint
16 left_shoulder_roll_joint
17 left_shoulder_yaw_joint
18 left_elbow_joint
19 left_wrist_roll_joint
20 left_wrist_pitch_joint
21 left_wrist_yaw_joint
22 right_shoulder_pitch_joint
23 right_shoulder_roll_joint
24 right_shoulder_yaw_joint
25 right_elbow_joint
26 right_wrist_roll_joint
27 right_wrist_pitch_joint
28 right_wrist_yaw_joint
```

RoboStriker npz 本身**不保存 joint names**，只保存 `[T,29]` 数组。upstream 代码默认它和 Isaac/USD 中的 G1 joint order 一致。MJLab 侧不能盲目假设一致。

必须做：

1. 从 upstream/Unitree asset 中确认原始 joint order；
2. 与 MJLab joint order 对比；
3. 如果不一致，建立固定 permutation；
4. 写单元测试：同一帧映射后 hip/knee/shoulder/elbow 符号和范围应合理。

### 3.2 Body order 对齐

`body_pos_w/body_quat_w/...` 是 `[T,30,...]`，同样**不保存 body names**。upstream reward 只使用 14 个关键 body：

```text
pelvis
left_hip_roll_link
left_knee_link
left_ankle_roll_link
right_hip_roll_link
right_knee_link
right_ankle_roll_link
torso_link
left_shoulder_roll_link
left_elbow_link
left_wrist_yaw_link
right_shoulder_roll_link
right_elbow_link
right_wrist_yaw_link
```

但 npz 里 30 个 body 的具体顺序需要从 upstream G1 asset/articulation 顺序推导，不能猜。

建议验证方法：

- pelvis/root body 的 z 高度应在合理范围；
- ankle body 的 z 应明显低于 torso；
- wrist 左右位置在镜像 clip 中应有对应关系；
- 用 `body_pos_w` 做简单 skeleton plot，确认没有左右/上下错位。

### 3.3 四元数顺序

upstream/Isaac 侧四元数通常按 `wxyz`；MuJoCo 也用 `wxyz`。理论上兼容，但仍然要用一帧数据验证：

- root/body quaternion norm 接近 1；
- 转换后 forward/up 方向符合人体姿态；
- 不要把 xyzw/wxyz 混用。

### 3.4 坐标系

npz 中 body pose/velocity 是 world frame：

```text
body_pos_w
body_quat_w
body_lin_vel_w
body_ang_vel_w
```

MJLab actor proprioception 中有不少量是 pelvis/body frame，例如：

```text
base_lin_vel
base_ang_vel
projected_gravity
```

训练 reward 如果比较 world-frame reference 和 robot state，要明确在哪一个坐标系做误差；不要因为名字相似直接相减。

### 3.5 mirror clip 不要二次镜像

数据已经包含成对的：

```text
kangning-xxx.npz
kangning-xxx_mirror.npz
```

训练时把它们当作普通 clip 使用即可。除非你清楚知道自己在做什么，不要再额外做镜像增强，否则会重复或破坏左右语义。

### 3.6 clip 长度和 episode 长度不一致

很多 clip 是 20–30 秒，而 upstream Stage1 episode 是 10 秒。upstream 的做法是从 motion 中采样初始帧/轨迹，不是每次从头播放完整 clip。

移植时建议也实现：

- 随机选择 clip；
- 随机选择初始 timestep；
- 跟踪当前帧 + 后续帧；
- clip 尾部不足 future frames 时按 upstream 的特殊逻辑处理：position/orientation 全部重复**当前帧**，velocity command 全部置零（不是只对越界帧做 padding）；
- episode 结束后重新采样。

---

## 4. Stage1：Motion Tracking 需要迁移什么

### 4.1 训练目标

训练一个 low-level tracker，输入包含机器人状态 + reference motion command，输出 29DoF joint position action。

MJLab 侧可基于 `mjlab_skill` 单机器人环境扩展，不建议一开始就在 combat 环境里做 tracker。

### 4.2 reference command 必须包含未来帧

upstream Stage1 配置值是：

```text
num_future_frames = 4
```

注意：upstream 代码里的语义是 **当前帧 + 未来 4 帧 = 共 5 帧**。源码注释中“current frame + 3 future frames, 4 frames total”与实现不一致；实际 `MotionCommand` 使用 `1 + num_future_frames`。这也被 upstream Stage1 checkpoint shape 证实：command 为 `5*29*2=290`，actor observation 为 `428`。

这是原样复现侧确认过的重要坑：upstream Stage2 配置原本误写成 0，导致 Stage1 teacher checkpoint 维度无法衔接；你移植时不要踩这个坑：**Stage1 和 Stage2 teacher observation 的 reference command 结构必须一致，并且应以 checkpoint/code shape 而不是注释文字为准。**

### 4.3 reward 配置

upstream tracking reward：

| term | weight | std/scale |
|---|---:|---:|
| global anchor position | 0.5 | 0.3 |
| global anchor orientation | 0.5 | 0.4 |
| relative body position | 1.0 | 0.3 |
| relative body orientation | 1.0 | 0.4 |
| global body linear velocity | 1.0 | 1.0 |
| global body angular velocity | 1.0 | 3.14 |
| action rate L2 | -0.1 | - |
| joint limit penalty | -10.0 | - |
| undesired contacts | -0.1 | threshold 1.0 |

anchor body 是：

```text
torso_link
```

### 4.4 termination 配置

upstream tracking termination：

| term | threshold |
|---|---:|
| anchor vertical deviation | 0.25 m |
| anchor orientation deviation | 0.8 rad |
| ankle/wrist key body z deviation | 0.25 m |

关键 end-effector bodies：

```text
left_ankle_roll_link
right_ankle_roll_link
left_wrist_yaw_link
right_wrist_yaw_link
```

### 4.5 PPO 参考超参

upstream Stage1 PPO：

```text
num_steps_per_env = 24
max_iterations = 30000
actor hidden dims = [512, 256, 128]
critic hidden dims = [512, 256, 128]
activation = elu
init_noise_std = 1.0
num_learning_epochs = 5
num_mini_batches = 4
learning_rate = 1e-3
schedule = adaptive
gamma = 0.99
lam = 0.95
clip_param = 0.2
entropy_coef = 0.005
desired_kl = 0.01
max_grad_norm = 1.0
empirical_normalization = True
```

原样复现侧使用：

```text
4096 envs
30000 iterations
save every 500 iterations
```

MJLab 环境吞吐不同，不必强求同样是 4096，但建议先按机器显存/吞吐调到一个大规模稳定值，再记录差异。

### 4.6 原样复现侧健康曲线参考

这不是硬性指标，只是帮助你判断有没有“完全没学到”：

| iter | reward | episode length | anchor pos err | joint pos err |
|---:|---:|---:|---:|---:|
| 500 | 10.51 | 361.7 | 0.795 | 1.392 |
| 2500 | 30.92 | 491.0 | 0.332 | 0.753 |
| 8000 | 38.94 | 500.0 | 0.136 | 0.576 |
| 17823 | 40.82 | 496.6 | 0.116 | 0.512 |

如果你的 reward 尺度不同，不要直接比绝对值；但以下趋势应该出现：

- episode length 快速接近 timeout；
- joint/body error 持续下降；
- early termination 明显减少；
- 视频中机器人不再几秒倒地。

---

## 5. Stage2：Latent Distillation 需要迁移什么

Stage2 的目标是把 Stage1 motion tracker 蒸馏成一个可被高层 combat policy 使用的 latent skill decoder。

关键结构：

```text
encoder history length = 2
prior history length = 10
latent_dim = 32
normalize_z = True
student/decoder hidden = [512, 256, 128]
encoder hidden = [512, 256, 128]
prior hidden = [512, 256, 128]
```

distillation 参考超参：

```text
num_steps_per_env = 24
max_iterations = 40000
num_learning_epochs = 4
learning_rate student = 5e-4
learning_rate encoder = 3e-4
learning_rate prior = 3e-4
gradient_length = 1
max_grad_norm = 1.0
loss_type = L2
start_kl = 0.01
end_kl = 0.001
warmup_iters = 3000
anneal_iters = 6000
latent_reg = True
latent_ref_coef = 0.005
empirical_normalization = True
```

重要设计：

1. **teacher 使用 Stage1 tracker observation**；
2. **student/decoder 只看 onboard/proprioceptive 风格观测 + latent z**；
3. **encoder** 用 richer/reference motion 信息估计 latent；
4. **prior** 用较短本体历史预测 latent；
5. 最终 Stage3 用的是 prior/decoder，不依赖 teacher reference command。

原样复现侧 Stage2 刚启动时健康信号：

```text
behavior loss: 0.18 -> 0.12
mean reward: 3.3 -> 8.1
```

你这边如果 behavior loss 不下降，优先检查：

- teacher observation 是否和 Stage1 完全一致；
- future frames 是否对齐；
- action offset/default pose 是否一致；
- joint permutation 是否错了；
- 是否把 absolute joint pos 和 relative joint pos 混用。

---

## 6. Stage3：Combat / AMP / Self-play 需要迁移什么

### 6.1 分层控制

高层 combat policy 不直接输出 29DoF 关节动作，而是输出：

```text
latent action z ∈ R^32
```

然后：

```text
z -> prior/decoder -> 29DoF joint position target
```

Stage3 中 decoder 通常冻结，只训练高层 task policy。

### 6.2 AMP observation

upstream AMP 单步观测为 61 维：

```text
base_ang_vel(3) + joint_pos(29) + joint_vel(29) = 61
```

使用 2-step history：

```text
AMP obs dim = 61 * 2 = 122
```

从 npz 构造 demo buffer 的方法：

```python
base_ang_vel = body_ang_vel_w[:, 0, :]  # root body angular velocity
amp_obs_single = concat(base_ang_vel, joint_pos, joint_vel)  # [T,61]
amp_obs[i] = concat(amp_obs_single[i], amp_obs_single[i+1])  # [T-1,122]
```

原样复现侧 86 个 clip 合计 demo samples：

```text
88226
```

upstream Stage3 AMP 配置参考：

```text
enable_amp = True
disc_learning_rate = 5e-5
disc_weight_decay = 0.0001
disc_max_grad_norm = 50.0
disc_coef = 5.0
disc_logit_reg = 0.01
disc_grad_penalty = 5.0
disc_reward_scale = 0.1
amp_batch_size = 512
amp_replay_buffer_size = 100000
discriminator_hidden_dims = [1024, 1024, 512]
discriminator_activation = relu
task_reward_w_initial = 0.0
disc_reward_w_initial = 1.0
task_reward_w_final = 0.8
disc_reward_w_final = 0.2
```

### 6.3 先 warmup，再 self-play

upstream 的正确顺序是：

1. Stage3a sandbag warmup；
2. 再用 warmup checkpoint 启动 alternating self-play。

一个重要 upstream 命名坑：`run_selfplay.py` 参数叫 `stage2_ckpt_path`，但它实际期望的是 **Stage3a warmup 后的完整 Stage3 checkpoint**，不是 Stage2 distillation checkpoint。

你移植时不必沿用这个坏命名，但流程要保留：

```text
Stage2 checkpoint
  -> Stage3a warmup / static or sandbag opponent
  -> Stage3b self-play
```

### 6.4 LS-NFSP 暂缓

原样复现侧已经确认 upstream preview 没有实现真正的 LS-NFSP/average policy/reservoir buffer。当前阶段用户明确要求先不做 LS-NFSP。

所以你这边也不要一开始实现 LS-NFSP。先完成：

```text
motion tracking + latent skill decoder + 基础对战/自博弈
```

---

## 7. 不要直接迁移的东西

1. **不要直接使用 Isaac checkpoint 权重**  
   即使动作都是 29DoF，upstream actor 输入维度、reference command、物理引擎、默认姿态、action scale、contact 行为都不同。直接 load 基本没有意义。

2. **不要迁移 Isaac Lab patch**  
   `apply_isaaclab21_compat.py` 只解决 Isaac Lab 2.1 API 兼容，对 MJLab 没有价值。

3. **不要照搬 Isaac env runner / RSL-RL runner**  
   CombatBench 有自己的训练框架和 MJLab env 接口，应按本仓结构实现。

4. **不要把 stock Stage3 视频当作训练复现结果**  
   它是作者预训练 checkpoint 的 inference，只能说明原模型效果和环境链路，不说明我们训练出来了。

---

## 8. 推荐实施顺序

### Phase 0：数据对齐验证

- 写 `motion_dataset.py` 或等价 loader；
- 验证 86 个 npz shapes/finite/fps；
- 建立 joint/body mapping；
- 输出几个 clip 的 skeleton/keypoint 可视化；
- 做 mirror consistency sanity check。

### Phase 1：MJLab motion tracker

- 在 `mjlab_skill` 上加 motion command observation；
- 实现 tracking reward/termination；
- 先小规模 smoke：少 env、几轮 update，确认 loss/reward 有输出；
- 再大规模训练；
- 用多个 clip 录视频，不只看一个 clip。

### Phase 2：latent distillation

- 加载 Stage1 tracker 作为 teacher；
- 训练 encoder/prior/decoder；
- 比较 teacher action 与 student decoder action；
- 录 play 视频确认 decoder 没有明显退化。

### Phase 3：combat warmup + self-play

- 先 static/sandbag opponent warmup；
- 加 AMP；
- 再双 G1 self-play；
- 最后做 cross-check：胜率、命中、击倒、视频。

---

## 9. 验收门禁建议

每个阶段都至少有这三类证据：

1. **数值证据**：loss/reward/error 曲线；
2. **视觉证据**：mp4 或关键帧；
3. **接口证据**：shape/mapping/unit test 通过。

不要只说“训练跑起来了”。跑起来不等于学对了。

---

## 10. 与原样复现侧同步时看什么文件

原样复现侧会持续更新：

```text
/data1/mono/things/combatbench-research/learn/reproduce/robostriker/LOG_DETAIL.md
/data1/mono/things/combatbench-research/learn/reproduce/robostriker/RESULTS.md
/data1/mono/things/combatbench-research/learn/reproduce/robostriker/SUMMARY.md
```

你这边建议也在当前目录维护自己的：

```text
LOG_DETAIL.md
RESULTS.md
SUMMARY.md
artifacts/
```

这样两边可以快速对照：哪些是数据问题，哪些是训练问题，哪些是仿真环境差异。

---

## 11. 当前最容易踩的三个坑

1. **joint/body order 错排**：npz 没有 names，必须显式验证 mapping。
2. **future frames 不一致**：Stage1/Stage2 teacher reference command 必须一致；upstream 里这里确实有坑。
3. **把 stock checkpoint 视频误当训练结果**：stock 视频只是作者模型推理，不是任何一侧的训练复现证据。

---

## 12. CombatBench/MJLab 侧工程提醒

如果在 CombatBench 训练框架里启动训练，遵守项目规则：从 `things/combatbench/` 运行并设置 `PYTHONPATH`；不要错误地用 `nohup` 包 `--background`。但如果只是在 `envs/g1` 下做环境验证，则优先使用该目录已有 `.venv` 和脚本。

关键参考文档：

```text
/data1/mono/things/combatbench/envs/g1/G1_MJLAB_SKILL_ENV.md
/data1/mono/things/combatbench/envs/g1/G1_MJLAB_COMBAT_ENV.md
/data1/mono/things/combatbench/envs/g1/G1_OBSERVATION_V1.md
/data1/mono/things/combatbench/envs/g1/DATASPEC.md
```
