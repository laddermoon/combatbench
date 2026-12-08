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
