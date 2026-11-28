# 从 SuperMimic 提取通用 WM-BPTT 框架设计

目标：把官方 SuperMimic 逐机制消化成**任务无关的骨架** + **任务相关的插槽**，
作为我们 dynabptt 下一代实现（机器人通用 RL 框架）的设计基础。
所有结论来自逐行阅读官方源码（/tmp/supermimic_mjlab）+ 本机 15000 轮完整训练观察。

## 一、骨架 vs 插槽：框架的真实边界

通读后发现官方的"任务特异"部分比想象的小得多。velocity 变体（无 mocap、
命令条件化）与 motion 变体共享全部机制——**骨架已经是通用的**：

```
骨架（任务无关，约占代码 80%）
├── ReplayBuffer    episode 边界感知的环形缓冲 + 窗口/历史采样
├── WorldModel      SE(2) 等变编码 + state-delta MLP + 归一化
├── Imagine         H 步可微展开 + alive 加权目标 + critic 尾部
├── Critic          想象数据上的 GAE(λ) 回归
├── Coverage        分箱评分采样器（ResetSampler）
└── checked_step    grad-norm 1.0 + 可选逐元素 clip 0.1 + NaN 硬失败

插槽（任务相关，每个任务写一份）
├── task_heads:  (s,a,ctx,goal) → reward, P_term特征   ← 奖励语义全部在这
├── goal/reference conditioner:  mocap帧 / 速度命令 / 任意goal
├── failure_terms:  (s,goal) → 失败特征向量           ← alive 机制的输入
└── env adapter:   policy_input()/step()/read_state()
```

我们的 balance/combat 任务只需要写插槽，骨架逐条照抄。

## 二、逐机制提取（机制 → 本质 → 我们的移植）

### M1. WM = 纯 MLP，无 GRU/RSSM —— 关键是坐标系不在容量

- 结构：input=encode_state(s)+a+ctx → 2048×3 ELU → state_delta，
  **输出层全零初始化**（初始=恒等转移，天然安全起点）
- **SE(2) 等变编码是精髓**：z 保留绝对值，xy/速度/角速度全部 `q⁻¹·v`
  转到体坐标系；delta 也在体坐标系预测。物理上这是 yaw/xy 平移不变性
  —— 用归纳偏置换数据效率，这比加深网络重要得多
- delta 缩放：`correction_scale` = 目标 std（warmup 数据拟合一次，per-dim，
  位置类地板 1e-3、速度类 1e-2），乘在 MLP 输出上——不是 RunningNorm，
  固定标量更稳
- **移植**：我们的 WM 直接抄这个。当前 dynabptt 的 WM 拟合墙（~3% 误差）
  很可能就是缺这层等变编码——我们先加 SE(2) 编码再谈容量

### M2. WM 训练 = 8 步自回归开窗，多步误差，episode 边界 mask

- `rollout_states`：模型自己喂自己滚 8 步，`torch.where(mask, pred, state)`
  在 episode 边界冻结——**开窗训练直接对齐想象时的用法**（自回归误差累积
  在训练里暴露，而不是 teacher forcing）
- loss = 分组归一化 MSE（6 组各有物理尺度 scale）· mask 求和 / batch
- 终止头 BCE 同窗口训
- **移植**：我们现在大概率也是开窗训练？待查；关键是**窗口内多步
  监督**和**边界 mask** 两个细节，以及分组尺度归一化

### M3. alive 机制 —— 最大的营养，解决"想象链里的死亡语义"

```
P_term = MLP([height_err/0.25, tilt_err/0.8])   # 2维失败特征 → 64→64→1
continuation = 1 - P_term
alive(t) = cumprod(continuation)
J = Σ_t γ^t·alive_before(t)·r_t + γ^H·alive(H)·V(s_H)
```

- 失败特征只需 2 维（threshold-归一化的 failure_terms），小头 2→64→64→1
- BCE 标签是真实 `terminated`，在 WM 同一批 8 步窗口上训练
- **想象链永不硬终止**——死亡以概率质量的形式进入目标函数：
  快死的状态奖励被 alive 权重衰减，bootstrap 也被 survival 乘掉
- 实测：wm_term 从 0.2 雪崩到 0.001 是全训练的"相变解锁点"，
  eval 0→15/40 就发生在这里。**这个部件是官方训练动力学的心脏**
- **移植**：我们的任务里 failure_terms = (height 偏差, tilt, 支撑多边形
  margin 违反?)——直接对应。这是当前 dynabptt 最缺的东西：我们的想象
  奖励没有死亡语义，策略可以"在想象里死了还拿分"

### M4. 想象目标 = 存活加权折扣回报 + 可微 bootstrap

- `reward_objective = Σ γ^t·alive_before·r_t`，`bootstrap = γ^H·alive(H)·V(s_H)`
- V(s_H) 通过 critic **可微地**回传——state 携带 WM 链的梯度；
  中间的 values（GAE target 用）全部 detached
- V 上限 cap = r_max/(1-γ)（`MAX_MOTION_STEP_REWARD` 常数算出）
- H=32（0.64s）, γ=0.99—— horizon 短到 WM 误差可控，critic 补长尾
- **actor 更新无熵、无 KL、无 trust region**——纯确定性策略 + 采集期
  action_noise=0.1 探索。BPTT 梯度本身就有方向，不需要 PPO 那套
- **移植**：照搬。注意我们现在的 imagined loss 缺 alive 加权和 bootstrap

### M5. Critic 在想象数据上训（不是真实 replay！）

- actor 更新后，同一想象轨迹的 (rewards, continuation, values_detached)
  → GAE(λ=0.95) targets：`target = r + γ·cont·[(1-λ)V' + λ·target]`
- 5 epochs × 4 minibatches，按轨迹 shuffle 保时间序求和
- critic_features 输入 = state + 未来10帧goal + context（特权信息）
- **反直觉但自洽**：critic 只在想象尾部被调用，所以它只需要在
  "WM 想象会到达的状态"上准——训练分布和调用分布一致
- **移植**：照搬。critic 是我们缺的第二个部件（当前无 bootstrap 通道）

### M6. 覆盖 = 分箱评分采样（StartSet 的正确版本）

- 每条 clip 每 50 帧（1s）一个 bin，bin 存 EMA(0.1) 归一化回报
- 采样 = 0.5·均匀 + 0.4·softmax(-25·回报/max) + 0.1·历史均值
  —— **一半保均匀覆盖、四成专攻差 bin、一成防历史遗忘**
- softmax cap 防单 bin 垄断
- **本质**：这不是 StartSet 的"收集过的状态"，是"参考轨迹流形的
  网格化 + 表现驱动的重加权"。我们的 StartSet 困境（准入/前沿冻结）
  官方用"网格先验 + 回报反馈"解决——覆盖的锚是任务自带的
- **移植难点**：mocap 提供天然网格；balance 任务没有参考轨迹，
  网格要自己造（选项见下节）

### M7. 奖励语义：六路高斯基元 + 执行动作正则

- tracking = 4 项 body 追踪（pos/ori/lin/ang，heading-aligned）+ 2 项
  半权 root 追踪 + action_smoothness(-0.1‖Δa‖²) + joint_limit(-2·越界)
- 全部在**执行归一化动作**上正则（PD 缩放前）
- MAX step reward 是常数 → V cap 可解析算出
- **移植**：balance 的插槽奖励 = φ/margin + 同款动作平滑 + 关节限位。
  高斯核 `exp(-err²/σ²)` 的形式值得抄（饱和但有界、处处可微）

### M8. 工程细节（全是血泪经验）

- `checked_step`：非有限 loss 硬失败（不静默跳过）；grad norm clip 1.0；
  **actor 额外逐元素 clip 0.1**——BPTT 长链梯度的防爆阀
- 奖励**不逐步算**：想象完后 (B×H) 整体进一次 task_heads 图——省 32 次图
- 想象的 observation 加 sensor_noise——策略对感知噪声鲁棒，且 history
  输入分布和真实采集一致
- critic 三个 compile 入口（targets/bootstrap/value）分开——防 dynamo
  特化缓存打爆
- replay 存 `policy_version`——数据可溯源

## 三、通用化的核心问题：mocap 的角色由什么替代

mocap 在官方干了四件事：奖励锚点、覆盖网格、actor 未来目标、终止参照系。
balance/combat 任务没有 mocap，逐项给替代方案：

| mocap 角色 | balance 替代 | combat 替代 |
|---|---|---|
| 奖励锚点 | φ/margin 内在奖励（已有） | 得分/生存 |
| 覆盖网格 | **状态空间网格**（见下） | 对手×位置网格 |
| actor 未来目标 | 无（或给"目标姿态"常量） | 对手轨迹预测 |
| 终止参照 | 绝对阈值（height<0.25 等，无需参考） | 同左 |

**覆盖网格的选项排序**（通用框架的 StartSet 部件）：
1. **姿态库网格**：从自然站立/蹲/迈步等手工关键姿态采样——最小可用，
   等价于我们现在的 StartSet 但系统化
2. **状态空间分箱**：把 (height, tilt, com_margin, root_vel) 等低维特征
   分箱，同款 0.5U+0.4hard+0.1hist 混合——这是 ResetSampler 的直接泛化，
   推荐这个
3. **自然 reset + 大 RESET_NOISE**：官方也加（±0.5m/s 线速度扰动），
   成本最低但覆盖不可控

## 四、落地优先级（改动从小到大）

1. **P0 alive 机制**：给 WM 加 termination head（2-4 维失败特征）+
   想象奖励 alive 加权——单点改动，预期收益最大（官方相变就在这）
2. **P0 SE(2) 编码**：WM 输入输出改体坐标系——可能直接拆掉我们的
   WM 拟合墙
3. **P1 critic bootstrap**：想象尾部 γ^H·alive·V(s_H)，critic 在想象
   数据上训——补全梯度通道的第二半
4. **P1 覆盖网格化**：StartSet → 状态特征分箱 + 回报 EMA + 0.5/0.4/0.1 混合
5. **P2 工程件**：element clip 0.1、批量 task_heads、policy_version 溯源
