# 上游 MimicKit PPO 逐行审计对照（2026-12-02）

目的：停止盲动超参，系统性列出上游 `deepmimic_humanoid_ppo` 与我们实现的**每一个**差异，
按嫌疑度排序。审计基于上游源码逐行阅读（mimickit/learning/ppo_agent.py、base_agent.py、
ppo_model.py、distribution_gaussian_diag.py、rl_util.py、mp_optimizer.py + yaml 配置）。

## 已确认一致项（排除）

| 组件 | 上游 | 我们 | 判决 |
|---|---|---|---|
| 行为策略 | exp_prob 恒 1.0 → 纯高斯采样（rand_action_mask 机制退化） | 纯高斯 | ✅ 一致 |
| 动作空间归一化 | a_norm：mean=中点 std=半宽，策略在归一化空间 | 同构 | ✅ 一致 |
| 优势处理 | per-buffer z-norm + clamp ±4（norm_adv_clip） | winsorize 4 已对齐 | ✅ 一致 |
| TD-lambda | 回合边界 λ=0 正确截断，fail 终止值 0 | 语义相同 | ✅ 一致 |
| tar_obs 前瞻 | control_dt × [1,2,3] = 33/66/100ms | 相同 | ✅ 一致 |
| RSI | 精确拷贝参考状态，无扰动噪声 | 相同 | ✅ 一致 |
| 终止语义 | track_deviation 1m 世界系 key body + fall | 相同 | ✅ 一致 |
| 奖励权重 | pose .5/vel .1/root .15/.15/key .1 | 相同 | ✅ 一致 |
| minibatch 算术 | actor 4×4096=16384、critic 2×4096=8192 每步随机有放回采样 | 算术已核对 | ⚠️ 采样方式略异 |
| lr | actor/critic 均 1e-4 | 相同 | ✅ 一致 |
| grad_clip | 默认 0 禁用 | 相同 | ✅ 一致 |

## 确认的差异（按嫌疑度排序）

### D1. 策略网络结构 ★ 弱嫌疑（审计更正）
- **更正**：初版审计误读了 truncated_normal 家族（combatbench 其他实验用）。
  deepmimic28 实际用 `GaussianMLPPolicy`——已是 MimicKit 保真：linear mean 无压缩、
  plain Gaussian 无截断、init ±0.01 零 bias、freeze_std 后 std 冻结、归一化动作空间。
- 剩余唯一结构差异：隐藏层 **Tanh vs 上游 ReLU**——Tanh 是主流 PPO 标准做法，弱嫌疑。

### D4. obs 归一化：在线 running normalizer vs 固定预算 ★★ 中等
- 上游：Normalizer(clip=10)，训练中持续更新（normalizer_samples=1e8），
  随策略探索到新状态区域自适应
- 我们：固定 obs_norm.npz（小规模采样回放统计）——分布漂移后归一化失配。
  验证过尺度无爆炸（max 4.04），但统计代表性存疑。

### D5. 样本规模：131k/iter vs 20k/iter ★★ 中等（结构性）
- 上游：4096 envs × 32 steps = 131072 样本/迭代，actor 40 梯度步/迭代
- 我们：2048 episodes × ~10 步 = ~20k 样本/update，~12 梯度步
- 每样本暴露率相同（~5x），但单步梯度噪声差 6.5x。
  大 buffer 实验（v3）未显出优势——但若 D1 是主因，此结论不可靠。

### D6. momentum 0.9 ★ 已修复未验证
- 上游 SGD momentum=0.9；我们之前无动量（有效步幅差 ~10x）
- 12-02 已修复提交，v4 测试被叫停等待系统审计结论。

### D7. minibatch 采样：有放回随机 vs epoch 遍历 ★ 轻微
- 上游每步从全 buffer 随机抽 16384；我们做 shuffle epoch 遍历。统计近似。

## 未审计残留项
1. 动作数据 provenance：spinkick.pkl 的骨骼比例是否与 humanoid28 运动学一致
   （若参考键位轨迹在我们的骨架上物理不可达，一切学习都无望——但 pose 通道学会了 0.57
   说明至少姿态层面大体可达）
2. 隐藏层初始化细节（上游用 pytorch 默认 Linear init，mean_net uniform ±0.01）
3. critic 目标构造细节对照（上游 tar_val = TD-lambda return，需逐行核对我们的）

## 结论性判断（更正版）

策略类本身已是上游保真实现，算法侧差异比初判小得多。真正的解释空间收窄为：

1. **复合效应**：momentum（已修未验证）× 样本规模（20k vs 131k，噪声 6.5×）×
   固定 obs_norm——每一项单独都不致罪，但叠加后未检验过
2. **物理引擎差异**：Isaac Gym vs MuJoCo 的接触/求解器差异导致可跟踪性上限不同
3. 数值分析补充：σ=0.05 下 score 函数 (a-μ)/σ² 量级 ~20，28 维联合 log-ratio 对
   均值偏移极端敏感——每维 0.002 的偏移即触出信任域。上游 clip 恒 0.02 意味着他们
   每次 update 的均值移动 <0.002/维且方向持续一致，这是大 buffer+动量协同的效果。

## 建议路线：忠实移植，不再调参

在我们的框架内实现上游算法的**逐项忠实版本**：
ReLU 2×1024、linear mean 无压缩、plain Gaussian、FIXED std 0.05、
running obs normalizer、SGD momentum 0.9、actor minibatch 16384 随机采样。
一次到位实现全部 D1-D4+D6，然后与上游 golden 曲线对照。
若仍失败——剩下唯一解释就是物理引擎差异（Isaac vs MuJoCo 接触模型），
那将是完全不同的结论，且也是重要发现。
