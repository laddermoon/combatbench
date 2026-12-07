# CPose 可跟踪性快速验证结果

> 日期：2026-12-08 · 状态：**已完成首轮验证**
>
> 结论先行：**CPoseClip（10 × 21 = 210 维稀疏意图）能够驱动已有 dense motion tracker 的 decoder 完成 boxing 86 clips 跟踪。** 在冻结 dense encoder/decoder 的 c1 中，最终确定性评估为 **86/86 clips 成功、completion 100%、normalized return 0.9173**；dense warm-start oracle 为 0.9351。zero CPose 负对照立即崩溃（completion 1.8%、return 0.0080），shuffle 负对照 return 降至约 0.49，说明策略确实在使用 CPose 意图通道，而不是只靠 proprio history 自稳定。

## 1. 实验设置

### 输入与模型

- CPoseClip：10 帧 × 21 维 = 210 维。
  - 每帧：pelvis 相对位置 3、pelvis pry 3、torso pry 3、左右手 limb vectors 6、左右踝 limb vectors 6。
  - pelvis 位置相对窗口首帧 pelvis，并旋转到首帧 yaw 系。
  - limb vectors 使用完整 torso/pelvis body orientation，不用 yaw-only；yaw 在窗口内 unwrap。
  - LMax 在全部 86 clips 上统计并固定：`arm=0.3687786 m`、`leg=0.6244750 m`。
- `CPoseEncoder`：`210 → 512 → 512 → 256 → 32`，输出与 dense motion encoder 相同的 32 维 tanh latent。
- CPoseEncoder **不接收 proprio history**；proprio history 只进入共享 decoder。
- CPose 输入使用全 86 clips 的固定 z-score 统计，存入 checkpoint，不用 RunningNorm。
- reward / termination / critic 仍使用 dense privileged reference；actor 只使用 CPose intent。

### 对照

| 名称 | actor intent | decoder | world/critic | 目的 |
|---|---|---|---|---|
| dense-last | dense 730 | 原始 dense | 原始 warm-start | exact warm-start oracle |
| dense-best | dense 730 | 原始 dense | 原始 warm-start | 历史 best actor 参考 |
| c1 | CPose 210 | **冻结 dense encoder/decoder** | 可继续训练 | 验证 CPose 能否驱动已有 motor prior |
| c2 | CPose 210 | decoder 解冻 co-adapt | 可继续训练 | 验证接口/decoder 共适应是否必要 |
| shuffle | batch 内错配 CPose | 同对应 checkpoint | - | 负对照：错误但形似合法的意图 |
| zero | 全零 CPose | 同对应 checkpoint | - | 负对照：无意图输入 |

训练统一从 `runs/full86_warmstart/last.pt` warm-start actor/world/critic；CPose encoder 先做 500 次 latent-BC warmup，再进入 world-model BPTT。c1/c2 均训练 2000 iterations，eval interval 250。

## 2. 离线信息充分性探针

探针输出：`outputs/cpose_probe/CPOSE_PROBE.md`、`cpose_probe_summary.json`。

- 有效样本：87,538 个未 padding 的 10 帧窗口。
- 210 维 CPoseClip 最近邻歧义 ratio（NN error / random error）：
  - joint L2：**0.213**
  - root linear velocity：**0.491**
  - root angular velocity：**0.291**
  - ankle：**0.250**
  - hip yaw：**0.278**
  - wrist：**0.259**
- 单帧 21 维 CPose 的 joint ratio 也为 0.212，但 root linear velocity 恶化到 0.614，说明 temporal clip 主要补充动态信息。
- 重建探针（预测窗口 index 5 的 29 维 joint_pos，按 base clip 分组切分）：
  - test joint RMSE：**0.0924 rad**
  - mean baseline：0.3064 rad
  - ratio：**0.302**
  - ankle RMSE 0.0608、hip yaw 0.1186、wrist 0.1394。

解释：CPose 对全身关节不是严重欠定；主要残余不确定性集中在 root velocity、wrist/hip-yaw 细节。这支持进入闭环训练验证。

## 3. 训练曲线

latent-BC warmup：两个 run 相同，loss `0.219133 → 0.064075`（500 updates）。仅 warmup 后、BPTT 前的 iteration-0 CPose 评估已经完成大部分/全部 clips，说明 dense decoder 的 latent 接口本身很容易由 CPose 接上；BPTT 主要提高跟踪精度。

| eval iter | c1 success | c1 completion | c1 return | c2 success | c2 completion | c2 return |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 86/86 | 1.0000 | 0.7943 | 85/86 | 0.9971 | 0.7924 |
| 250 | 86/86 | 1.0000 | 0.8797 | 86/86 | 1.0000 | 0.8440 |
| 500 | 85/86 | 0.9976 | 0.8915 | 86/86 | 1.0000 | 0.8868 |
| 750 | 86/86 | 1.0000 | 0.8972 | 86/86 | 1.0000 | 0.8819 |
| 1000 | 86/86 | 1.0000 | 0.9035 | 86/86 | 1.0000 | 0.9074 |
| 1250 | 86/86 | 1.0000 | 0.9115 | 86/86 | 1.0000 | 0.9084 |
| 1500 | 86/86 | 1.0000 | 0.9109 | 86/86 | 1.0000 | **0.9182** |
| 1750 | 86/86 | 1.0000 | 0.9122 | 85/86 | 0.9927 | 0.9021 |
| 2000 | 86/86 | 1.0000 | **0.9170** | 86/86 | 1.0000 | 0.9108 |

最终对照统一使用各 run 的 `policy_best.pt` 重新做 deterministic full-clip evaluation；因此下表 c1/c2 数字是独立评估脚本结果。

## 4. 最终 deterministic evaluation

| condition | success | completion | normalized return | body pos err | body ori err | root pos err | root ori err |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense exact warm-start (`last.pt`) | 86/86 | 1.0000 | **0.9351** | 0.0296 | 0.1242 | 0.1000 | 0.0451 |
| dense historical best actor | 86/86 | 1.0000 | 0.9338 | 0.0302 | 0.1233 | 0.1034 | 0.0450 |
| **c1 CPose, decoder frozen** | **86/86** | **1.0000** | **0.9173** | 0.0318 | 0.1551 | 0.1037 | 0.0531 |
| **c2 CPose, decoder co-adapt** | **86/86** | **1.0000** | **0.9177** | 0.0348 | 0.1673 | 0.0980 | 0.0529 |
| c1 shuffle CPose | 77/86 | 0.9431 | 0.4876 | - | - | - | - |
| c2 shuffle CPose | 71/86 | 0.9432 | 0.4816 | - | - | - | - |
| c1 zero CPose | 0/86 | 0.0178 | 0.0080 | - | - | - | - |
| c2 zero CPose | 0/86 | 0.0172 | 0.0071 | - | - | - | - |

关键观察：

1. **稀疏意图可跟踪性成立。** CPose 只比 dense warm-start oracle 低约 0.017–0.018 normalized return，而 completion/success 相同。
2. **decoder co-adaptation 不是必需的。** c1 与 c2 最终几乎相同（0.9173 vs 0.9177），说明大部分可跟踪性来自已有 dense decoder/motor prior 与 CPoseEncoder 的接口对齐，而不是 decoder 大改。
3. **策略确实依赖 CPose。** zero CPose 全部失败且平均 completion 仅约 1.7–1.8%；shuffle 虽然 completion 仍高，但 return 从约 0.92 减半到约 0.48，失败 clips 增至 9–15 个。
4. **shuffle completion 高不否证实验。** boxing clips 都保持直立、统计上相似，因此“错配但合法”的意图仍可让机器人不倒；它主要体现为 tracking reward 大幅下降。zero 是更硬的无意图对照。
5. 剩余质量差距主要在 body orientation error：dense 约 0.124 rad，CPose 约 0.155–0.167 rad；root position error 已基本持平。

最差 clips 集中在 `kangning-012`、`kangning-043/044/046` 系列，和 dense oracle 的最差 clips 高度重合，说明它们主要是动作本身难，而不是 CPose 特有的新失败模式。

## 5. 视频与产物

代表视频：

- 成功 CPose：`outputs/cpose_videos/cpose_c1_success_kangning001.mp4`
  - playback return 0.948，1134/1134 steps，success
- zero CPose 失败：`outputs/cpose_videos/cpose_zero_failure_kangning001.mp4`
  - playback return -0.062，failure thresholds crossed（playback 模式不提前 reset）

训练/评估产物：

- `runs/cpose_c1/`：冻结 decoder 训练 run
- `runs/cpose_c2/`：decoder co-adapt 训练 run
- `outputs/dense_exact_eval/`：dense exact warm-start baseline
- `outputs/dense_best_eval/`：dense historical best actor 参考
- `outputs/cpose_c1_final_controls/`：c1 CPose/shuffle/zero 对照
- `outputs/cpose_c2_final_controls/`：c2 CPose/shuffle/zero 对照
- `outputs/cpose_probe/`：离线充分性探针

核心实现：

- `sm_port/cpose.py`：torch batched CPose 提取
- `sm_port/cpose_policy.py`：CPoseEncoder / CPoseMotionActor
- `sm_port/cpose_imagination.py`：actor-CPose、critic-dense 的双输入 imagination
- `sm_port/cpose_training.py`：latent-BC warmup + BPTT trainer
- `scripts/train_cpose.py`：训练入口
- `scripts/eval_cpose.py`：dense/CPose/shuffle/zero 统一评估
- `scripts/play_cpose.py`：视频导出

## 6. 归因与限制

### 归因

实验支持如下结论：

- CPose 对 boxing motion tracking 是** sufficiently informative 的控制意图接口**。
- 冻结 decoder 的 c1 已接近 dense oracle，说明 dense pretraining 学得的 latent→action motor prior 可以被一个稀疏、低维、语义化 intent encoder 复用。
- temporal 10-frame clip 很重要：离线 probe 中单帧 CPose 对关节角度约束尚可，但对 root velocity 的约束明显较差。
- 训练收益主要来自两步：
  1. latent-BC warmup 把 CPoseEncoder 接到 dense latent manifold（iteration 0 已能完成 clips）；
  2. BPTT 将接口从“能跟”优化到“跟得准”（return 约 0.79 → 0.92）。

### 限制

- 单 seed、单数据集（boxing 86 clips）；还不能外推到 AMASS、 combat disturbance 或 unseen motion style。
- critic/reward/termination 仍使用 dense privileged reference；这是有意的 oracle 训练协议，但部署 actor 本身只需要 CPose + proprio history。
- 所有对照都在当前 `sm_port` 物理配置下评估。dense warm-start checkpoint 的 contact-memory metadata 与当前 `sm_port` override 不完全相同，因此评估脚本不严格 reject checkpoint physics metadata；但 dense/CPose/shuffle/zero 都使用同一个 evaluator/env，比较是公平的。
- shuffle 的输入仍是合法 boxing-like intent，不是随机噪声；因此它更像“语义错配”对照，而不是完全破坏输入。
- CPose 不直接编码 velocity/contact；root linear velocity 的离线 NN ratio 0.491 仍是最大残余不确定源。

## 7. 后续建议

短期可继续做：

1. 多 seed（至少 2–3 个）验证 c1/c2 差异是否稳定。
2. 在部分 clips holdout 上评估 CPose 泛化，而不仅是训练集 86 clips 跟踪。
3. 对 wrist/hip-yaw/root-velocity 误差做 feature ablation，判断是否需要 CPose-T 扩展。
4. 做外生 disturbance / combat contact 下的 robustness eval，检验稀疏意图接口在扰动下是否仍能驱动 motor prior。

本轮快速验证的核心问题已经有明确答案：**CPose 可以作为稀疏意图输入驱动 pretrained dense motion decoder 完成 boxing tracking；不需要 CPose→Pose/IK 反解，也不需要重新训练 dense decoder。**
