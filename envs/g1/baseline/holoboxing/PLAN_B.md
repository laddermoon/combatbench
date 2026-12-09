# 方案 B 最终结论（2026-12-09 封档）

**状态：已终止，负结果归档。最终交付采用方案 A。**

## 一页总结

方案 B 的目标是在 mjlab 物理 + HP 规则下 PPO 微调上位策略，消除方案 A 的迁移偏差。
基础设施部分**完全成功**，方法学部分**被证伪**：

### 成功的部分（可复用资产）

- **向量化 obs152→obs1097 重建**（`planb/adapter.py`）：与部署链对拍 max diff 1.7e-6，
  含 IMU site 9.5cm 偏移误差的一致复刻（train=deploy 的核心）
- **训练侧 actor 重建**：直接复用原版训练类（SphericalActorCritic + ActorNormalizer），
  与部署 upper.onnx 对拍 2.4e-6。关键坑：观测归一化烘焙在导出 ONNX 内，
  裸加载权重会差 1.9
- **全链路吞吐**：128 envs × 24 steps 实测 2.2s/update（多线程下位 ONNX 推理，
  onnxruntime session 线程安全且释放 GIL，8 线程加速 2.24×）；
  PPO 训练管线本身完全打通，工程量归零风险
- **免 FK 恒等变换**：训练用 mjlab GPU 真值刚体变换进估计内部系，
  数值与部署期 mujoco FK 完全等价

### 被证伪的部分（核心负结果）

**纯 HP 零和奖励无法在 mjlab 环境支撑战斗策略 PPO 训练。** 三轮实验证据：

| 实验 | 配置 | 结果 |
|---|---|---|
| v1 (300u) | 冻结原始对手 | 短期剥削窗口 5.5:1，但单 seed 高方差，不可泛化 |
| v2 (5000u) | instant-mirror selfplay | u500 后奖励归零，退化到互不接触 |
| v3 (1500u) | 对手池(原始+滞后快照)+entropy退火，从v1续训 | nonzero-frac 0.71→0，**比起点退步**（1.61→0.22 伤害） |

机理三连：(1) mjlab 单次命中 ~0.001-0.01 HP，24 步窗口内绝大多数 rollout 零事件；
(2) 零和博弈中"回避一切接触"是强吸引子被动均衡，一旦滑入无法爬出；
(3) 无奖励锚点时探索噪声主动腐蚀已有行为。
**对照事实**：HoloBoxing 原训练有效性依赖稠密奖励（AMP 参考追踪 + strike 塑形），
HP/胜负只是顶层调味。纯零和 HP 不能替代稠密奖励结构。

### 若要重启，出路在

(a) 稠密奖励塑形（打击数/接触力/距离，mjlab hit count 可得）；
(b) AMP 风格 mocap 参考正则防退化 + HP 微调（复刻原论文奖励结构）；
两者都需要新一轮奖励工程，已超出"零训练迁移后轻量微调"的范畴。

以下为正史记录（设计 + 调研 + 逐里程碑实验日志）。

---

# 方案 B 设计：mjlab 内 PPO 微调

目标：从 640-update checkpoint（`boxing-rl-long/model_640.pt`）出发，
在 mjlab 物理 + HP 规则下 PPO 微调上位策略，消除方案 A 的三个偏差：
(1) clinch 偏多（对手关键点 11cm 近似 + 碰撞几何差异）；
(2) HP 伤害极低（打击没有对准 mjlab 计分几何）；
(3) 规则错位（HP 制 vs 击倒制）。

## 核心工程约束（调研结论）

| 事实 | 影响 |
|---|---|
| 下位 ONNX 固定 batch-1（实测动态 batch 拒绝） | 推理只能逐行串行 |
| 下位无本地 torch checkpoint（只有 ONNX） | 无法 torch 内 batch；重导不可能 |
| 下位单行人身推理 ~1-2ms GPU + launch 开销 | 128 行 × 24 步/iter ≈ 5-8s/iter 下限 |
| spike 实测整链 12-16ms/row-step | 瓶颈在 CPU 观测构造（mujoco FK + torch CPU 小张量），必须向量化 |
| mjlab warp 物理在 GPU，num_envs 并行 | 物理不是瓶颈 |
| 上位 checkpoint：1097→[256,128]→225 MLP，PPO 配置在 boxing-rl-long/config.json | 直接加载 torch 微调 |

## 架构决策

1. **只训上位，下位冻结**（与原 pipeline 一致）。
2. **观测链全向量化上 GPU**：mjlab 环境直接提供所有 body 位置/旋转/速度
   真值（不再需要 mujoco FK）；obs152 重建逻辑（含 yaw 积分、对手关键点
   碰撞偏移近似）用 batched torch 实现——**训练输入分布与部署输入分布
   严格一致**（用 obs152 近似而非真值，train what you deploy）。
3. **下位推理流水线化**：单 session 逐行推理，但 obs 构造/物理/上位全部
   batch 化后，下位串行推理成为唯一串行段。预算：128 envs × 24 steps ×
   ~2ms ≈ 6s/update rollout 下限，200 updates ≈ 20-40min 可接受。
   （可选优化：多 session 多 CUDA stream 并行，受 1.6GB/session 显存限制
   最多 ~8 路，理论上限 8 倍；先不做。）
4. **奖励**：mjlab 自带 `zero_sum_damage`（HP 伤害零和）+ 可选 AMP 风格项
   防动作退化。首版纯 HP reward，与原 selfplay 奖励结构差异记入偏差账。
5. **对手**：selfplay——frozen 历史快照池（容量 8，每 128 updates 刷新，
   沿用原 pipeline 传统）。初版可用 frozen 初始 checkpoint 做对手简化 pipeline。
6. **PPO 超参**：沿用 boxing-rl-long/config.json（lr 1e-5，γ 0.99，
   24 steps/env，5 epochs，4 minibatches，entropy 0.005）。

## 里程碑

- M1：向量化 obs152→obs1097 适配器（torch batch）+ 与逐行版本对拍一致
- M2：rollout 管线（mjlab num_envs=N + 链）跑通，测吞吐 rows/s
- M3：PPO 训练循环 + checkpoint 加载/保存/导出 ONNX
- M4：smoke 训练（10 updates）验证奖励非零、动作不退化
- M5：正式微调（200-500 updates）+ 对抗评测 vs 方案 A 版本
- M6：导出提交包装（复用 submission/ 结构）

## 风险

- 串行下位推理若实测 >3ms/row，训练时间预算爆炸 → 升级到多流并行或
  考虑 ONNX 图 batch 化改造（高风险）
- HP 奖励稀疏（30s 回合约 0.4-0.6 伤害）→ 可能需要 reward shaping
  （接触激励）或 curriculum
- 微调破坏抱架风格（catastrophic forgetting）→ 加 AMP/回归正则或低 lr

## M1 实现蓝图（调研补充，2026-12-08）

mjlab Entity 直接暴露 GPU 张量：`entity.data.body_link_pose_w (B,nbody,7)`、
`body_link_vel_w (B,nbody,6)`、`root_link_pos_w/quat_w/lin_vel_w`；
`mjlab_combat/observations.py` 有现成访问模式（`find_bodies`、quat_apply 等）。

**关键架构技巧——免 FK 的内部系重建**：部署时关键点内部系坐标由
"估计根状态 + 关节角 FK" 产生。由于运动链是刚体，等价恒等式：

```
p_link_internal = p_root_est + R_root_est · R_root_trueᵀ · (p_link_true − p_root_true)
q_link_internal = q_root_est ⊗ q_root_true⁻¹ ⊗ q_link_true
```

即训练时可直接用 mjlab 真值变换进估计内部系，数值与部署期 mujoco FK
完全一致（无需向量化 FK，无需 mujoco CPU）。速度同理变换。
唯一需要额外处理：部署速度公式里的 `subtree_com[root]`（整机质心）——
用 entity 质量分布计算或接受小近似。

**rollout 流水线**：
```
mjlab env.step (GPU, num_envs 并行)
  → actor_observation 已算好的 obs152 (B,152) torch GPU
  → 向量化重建（yaw 积分 per-env、内部系变换、10帧历史 ring buffer）→ obs1097 (B,1097)
  → 上位 torch actor forward（batch，grad  enabled）→ target_pose225
  → 向量化 reference 解码 + 下位 obs1378 构造（torch batch）
  → 下位 ONNX 串行逐行推理（唯一串行段，~2ms/row）
  → 动作逆变换（torch batch）→ env 动作
```

上位 actor checkpoint：`runs/paper/boxing-rl-long/model_640.pt`，
架构 1097→[256,128]→225（config.json 同目录）。PPO 实现可参考
holoboxing 训练代码（`holoboxing/training/`）。

## 调研补充 2（2026-12-08 晚，M1 完成后）

### M1 已验证通过 ✅
`scripts/validate_m1.py`：向量化重建 vs 部署逐行链，120 帧 live 数据
**max abs diff 1.7e-6**。两个关键修复：
1. entity-local vs scene-global 索引：`find_bodies` 返回 entity 局部索引
   （用于 body_link_pose_w），但 `raw.cvel/subtree_com` 是全局 scene 数组，
   需 `robot.indexing.body_ids[local]` 映射
2. IMU site 偏移：`imu_in_pelvis` site pos="0.04525 0 -0.08339"（距 pelvis
   原点 ~9.5cm），velocimeter 测的是 site 速度非根速度。部署链把它当根速度
   用，误差均匀传播到所有关键点线速度。向量化版必须用修正项精确复制：
   `v_root_err = lin_vel_w_est - rel_rot @ root_lin_vel_true`，
   `kp_vel += v_root_err`（adapter.py 已实现）

### 下位吞吐远超预期 ✅
实测 lower ONNX batch-1 串行推理 **0.39ms/row**（4090）。
128envs × 24steps × 0.39ms ≈ **1.2s/update**（下位成本）——无需多流并行，
PPO 完全可行。原担心的是 CPU 观测构造，向量化后已消除。

### 上位架构（model_640.pt 逆向）
- `SphericalActor`（holoboxing/training/spherical_actor.py）：
  `latent_policy = mlp(1095→32, hidden=[256,128])` + unit_vector 归一化
  + **frozen MotionDecoder**（带 reference_mean/reference_scale buffer）→ 225
- **关键：latent 只用 obs 前 1095 维**（history1080 + opponent15），
  剩余时间/分差输入被丢弃——hp_diff 标定系数实际无关紧要
- checkpoint 结构：`ckpt['policy']` 含 `taskpolicy_ego.*`/`taskpolicy_opponent.*`
  权重 + `std_ego/std_opponent` + critic_ego；`ckpt['policy_spec']` 有构造 spec；
  `ckpt['opponent_pool']` selfplay 快照池状态
- 构造路径：用 holoboxing 训练代码原样实例化（load_prior 拿 decoder +
  spec），再 load_state_dict——**不要自己重写网络**
- PPO 超参全在 `runs/paper/boxing-rl-long/config.json`

### M2/M3 待做清单（接手提示）
1. 向量化的链路剩余件：reference decode torch 移植（to_targets 逻辑，
   rotation_from_xz）、14 连杆 local 姿态内部系变换（同 M1 刚体恒等式，
   扩展到 14 连杆）、下位 obs1378 batch 构造（build_link_observation 本身
   batch-native）、KV cache per-env 管理、动作逆变换 batch 化
2. rollout loop：mjlab num_envs=64/128 + 上两条链（A/B 两侧复用同一 actor，
   或 frozen 对手池）→ transitions buffer
3. PPO：参考 holoboxing/training 的 rsl_rl 变体或写标准实现，
   注意 std_ego 是 exploration noise 参数（init_noise_std 0.2, exploration_rho 0.9）
4. smoke：10 updates 验证 HP reward 非零 + 不自残式退化
5. 评测对比 Plan A 版本 → 导出 ONNX（注意导出时拼回 1097 输入接口）
   → 替换 submission/assets/upper.onnx 即成新提交


## M2/M3 完成记录（2025 实现）

### 已实现
- `planb/actor.py` / 后弃用：初版手写重建与 ONNX 差 1.9，定位出缺失 **ActorNormalizer**（观测归一化烘焙在导出 ONNX 内）。
- **最终方案：直接复用原版训练类库**（mjlab venv 可 import holoboxing.training）：
  - `actor_from_state` + `SphericalActorCritic` 加载 model_640.pt，`load_state_dict(strict=True)` 全键匹配
  - `ActorNormalizer` 加载 `normalizers/actor_ego.*` 统计（count 2,067,252，已冻结）
  - 归一化语义：history10×108 用 self 统计逐维归一化 clamp±10 + task 后 15 维 + 2 zeros → 1097
  - **对拍验证：torch 链 vs upper.onnx 最大误差 2.4e-6**（5 组随机输入）
- `planb/train.py`：完整 PPO 循环。rollout：recon.step → normalize → actor_mean → Normal(mean, std_ego.exp()) 采样 → execute=decoder(raw) → target225 → 向量化下位链 → env.step。GAE + 5 epochs × 4 minibatches 标准 PPO 更新。critic 全新（mjlab critic obs 339 维）。
- **M2 行为验证通过**：确定性初始策略 200 步 rollout，双方 rootz 0.69-0.79m 全程站立动态拳击，step 80 出现有效命中 reward。

### 关键架构事实（训练语义）
- PPO 动作空间 = 32 维 latent；`execute(role, raw_action)` = decoder(raw) → 225 target pose
- `LatentMeanActor.forward` 只返回 latent（PPO 用）；导出时 reconstructed SphericalActor 带 decoder
- std = std_role.exp()，physical_scale 全 1 无影响
- **exploration_rho=0.9**：原训练用时序相关条件探索（mode 0/1/2 状态机，conditional_distribution）。
  **偏差账：Plan B v1 用独立高斯噪声，未复刻时序相关探索机**。若学习不稳定需回补。
- 归一化后的 obs 才是 PPO 存储/训练输入（runner 在存储前归一化）

### 训练运行参数（v1）
- 128 envs × 24 steps × 300 updates，lr 1e-5，γ0.99 λ0.95 clip0.2 ent0.005 vf1.0
- 对手：冻结初始策略（确定性 mean，无噪声）—— v1 简化，无对手池
- 实测 ~4s/update → 300 updates ≈ 20min
- 奖励：mjlab zero_sum_damage_a（HP 零和）


## M4 首训结果（v1, 300 updates）

### 训练曲线
- 128 envs × 24 steps × 300 updates，4s/update，总计 ~20min（符合吞吐预算）
- mean return: -0.024 (u0-29) → +0.035 → +0.049 (u90-119) → 结尾 ~0.097
- update ~223 出现 reward 尖峰 0.0078（10-20×基线）+ vf_loss 0.51 —— 学会打高伤害命中后奖励分布突变

### 部署等价评估（finetuned robot_a vs frozen original robot_b, 30s round）
| 指标 | 基线镜像局(u640 vs u640) | finetuned u300 vs frozen |
|---|---|---|
| winner | robot_b (镜像噪声) | **robot_a (finetuned)** |
| HP | 99.30 : 99.46 | **99.71 : 98.39** |
| damage dealt/taken | 0.54/0.70 | **1.61 / 0.29 (5.5:1)** |
| hits taken | 529/519 | 339/379 |
| reward_sum a-centric | -0.16 | **+1.32** |

解读：微调后策略伤害输出 3× 于基线（1.61 vs 0.54），受伤减半（0.29 vs 0.70）。
视频确认是正常近身拳击行为，非 exploit。PPO 在 mjlab HP 规则下的适配有效。

### 注意事项
- 对手是冻结初始策略——存在对固定对手过拟合的可能；真selfplay/对手池未实现（v1 简化）
- exploration_rho 0.9 时序探索未复刻（独立高斯替代）
- 单 seed 单局评估，未做统计显著性

### 多 seed 评估（u300 vs frozen, 30s/seed）
| seed | winner | HP a:b | dmg dealt | dmg taken |
|---|---|---|---|---|
| 0 | robot_a | 99.71:98.39 | 1.61 | 0.29 |
| 1 | robot_a | 99.65:93.14 | **6.86** | 0.35 |
| 2 | robot_b | 99.43:99.91 | 0.09 | 0.57 |
| 3 | robot_a | 99.84:99.74 | 0.26 | 0.16 |

4 局 3 胜，总伤害比 dealt:taken = 8.82:1.37 ≈ **6.4:1**。提升真实但非碾压——
seed2 落败说明对冻结对手未达统治级。方差大是低接触消耗流风格的固有特征。


## M5 v2 实验：5000 updates selfplay——负结果（2026-12-09）

### 配置
128 envs × 24 steps × 5000 updates（2.2s/update 多线程版，~3h），
对手 = ego 权重镜像，每 100 updates 刷新（instant-mirror selfplay）。

### 训练曲线异常
| 区间 | mean reward | mean ret | entropy |
|---|---|---|---|
| u0-499 | 0.00068 | +0.060 | -3.73 |
| u500-999 | 0.00003 | +0.005 | -3.53 |
| u1000-2499 | ~0.0000 | ~0 | -3.3→-2.9 |
| u2500-4999 | ~0.0000 | ~0 | -2.7→-1.73 |

- u500 后奖励彻底消失（连续数千 update 精确 0.0000）
- entropy 持续单调上升（std 从 ~0.21 膨胀）：无奖励信号时 entropy coef 0.005 主导梯度
- vf_loss → 0.0000：critic 完美预测"零回报"

### 对原始策略（方案A）实战评估（vs frozen original, seed0）
| checkpoint | winner | dmg dealt | dmg taken | 对比 |
|---|---|---|---|---|
| v1 model_300（冻结对手训练） | robot_a 胜 | **1.61** | 0.29 | 最佳 |
| v2 model_500 | 负 | 0.01 | 0.13 | 伤害输出崩塌 |
| v2 model_2000 | 负 | 0.00 | **5.23** | 灾难性 |
| v2 model_5000 | 胜 | 0.10 | 0.01 | 双方都不打 |

### 根因分析
1. **镜像 selfplay 的被动均衡**：HP 零和博弈里，当伤害稀疏且双方镜像对称时，
   "互不接触"是稳定均衡——双方保持距离零命中零伤害，PPO 无信号可学。
   行为验证：机器人仍站立（rootz 0.64-0.72 未倒地），就是不打。
2. **instant-mirror 太激进**：对手每 100 update 复制当前 ego → 永久对称镜像，
   而论文用历史快照池（lagged pool）制造非对称性。
3. **v1 为什么反而成功**：冻结的原始对手自己会出拳，持续提供"陪练接触"，
   ego 学的是反击/惩罚对手出拳后的空档——有稳定的剥削压力。
4. entropy 膨胀加剧退化：噪声 std 涨，行为越来越随机，接触更少。

### 结论与教训
- **v1 model_300 仍是当前最佳战斗策略**（对原始 5.5:1 伤害比）
- selfplay 不能简单 instant-mirror；需要：(a) 滞后的历史快照池含原始策略，
  (b) 更低/退火的 entropy coef，(c) 可能的接触奖励塑形防被动均衡
- 负结果已存档，v2 全部 checkpoint 保留可复查


## M6 v3 实验：对手池+entropy退火——同样失败，且比起点退步（2026-12-09）

### 配置
从 v1 model_300 续训 1500 updates。对手池 = 原始策略(永驻) + 滞后 ego 快照(≤4)，
每 update 均匀采样。entropy_coef=0。

### 曲线
reward nonzero-frac: u0-149 0.71 → u300 0.31 → u750-899 **0.00** → 末段 0.25
entropy 单调下降至 -4.02（std 收缩——entropy coef=0 生效，但无奖励锚点）
即使 opp0(原始出拳对手) 的 mean reward 也仅 0.00007——后期几乎无接触。

### 实战评估（vs 原始方案A, seed0）
| checkpoint | winner | dmg dealt | taken |
|---|---|---|---|
| v1 model_300（v3 起点） | **胜** | **1.61** | 0.29 |
| v3 model_200 | 负 | 0.05 | 0.62 |
| v3 model_1500 | 负 | 0.22 | 1.25 |

**v3 训练使策略比起点显著退步**——不是原地踏步而是主动退化。

### 根因总结（三轮实验的最终结论）
1. **纯 HP 零和奖励在 mjlab 环境是稀疏到死**——单次命中伤害 ~0.001-0.01 HP，
   24-step 窗口内大多数 rollout 完全无事件
2. **被动均衡是强吸引子**：任何接触风险都大于收益时，回避是零和最优；
   一旦滑入，PPO 无法自行爬出
3. **无奖励锚定时噪声漂移主动破坏已有行为**——v3 从好策略出发也会退化
4. **对照：HoloBoxing 原训练的有效性依赖稠密奖励**——AMP 风格参考追踪 +
   strike/接触塑形，HP/胜负只是顶层调味。纯零和 HP 无法替代
5. v1 的"成功"应重新定性：在冻结对手上的短暂剥削窗口 + 单 seed 高方差，
   不是可泛化的战斗能力提升

### Plan B 结论
纯 HP 奖励路线在当前形态是死路。可行出路：(a) 引入稠密奖励塑形（打击数/
接触力/距离惩罚），(b) AMP 风格 mocap 参考正则防退化 + HP 奖励微调，
(c) 接受方案 A 作为最终交付。**v1 model_300 保留为当前最佳 artifact**。
