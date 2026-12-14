# Humanoid-GPT / HGPT

## 结论

**高潜力但需谨慎的第二梯队候选。** Humanoid-GPT 在 HumanTracker highly-dynamic 子集上分数最高（约 87.7% success），但 MotionChallenge 对 MLP264 版本报告了数值稳定性/非确定性问题，Transformer216 虽完整通过 SEED 大规模评测但 LAFAN 一般。它值得接入实测，尤其看高踢，但不能直接信外部榜单。

## 权重与许可

- 上游：<https://github.com/GalaxyGeneralRobotics/Humanoid-GPT>；license：Apache-2.0。
- 本地权重：
  - `/data1/dev/tracker_scout/weights/humantracker_verified/hgpt/pns_wo_priv216.onnx`
  - `/data1/dev/tracker_scout/weights/humantracker_verified/hgpt/pns_wo_priv264.onnx`
  - `/data1/dev/tracker_scout/weights/humanoid_gpt/pns_wo_priv216_trans.onnx`
- 另有一个小 `G1-Walk` checkpoint，不是 general dense tracker，不能混用。

## 平台与公开 benchmark 证据

- HumanTracker native backend `hgpt`：MuJoCo/G1/50Hz，证据 `/data1/dev/tracker_scout/repos/HumanTracker/src/humantracker/eval/native/hgpt/runtime.py`。
- MotionChallenge Transformer216 adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-humanoid-gpt-transformer-216/adapter.py`。
- HumanTracker highly-dynamic：MLP264/Transformer216 success 约 87.7%/83.3%，是外部最强档；但 MotionChallenge SEED Transformer216 约 125,228/129,561，LAFAN 约 23/40。
- 两个 benchmark 的结论不一致，说明训练/评测 motion 分布与 termination 很敏感；本任务必须本地实测。

## 训练数据与论文指标

- 公开材料声称使用约 2B frames 的 human motion corpus 训练 generalist policy；具体数据组成和清洗细节需要论文进一步核查，本报告不把它当作完全透明数据集。

## 精确接口

证据：ONNX shape 实测与 adapter。

- MLP264/MLP216：`obs [B,136]`，输出 `continuous_actions [B,29]`。
- Transformer216：`obs [B,16,136]`，输出 `[B,29]`；16 是 history/context length。
- 单帧 136 维构成（author deployment）：
  - proprio：pelvis gyro 3、gravity 3、`q-q_default` 29、qd 29、last action 29；
  - command：reference joint residual 29、reference root height 1、reference gravity/down 3、reference root Cartesian velocity 6、yaw command cos/sin 2、xy position command 2。
- 参考接口通常是 `ref_curr/ref_next` 或 next-frame keypoint/pose，而非固定 10 帧未来窗。
- action scale 0.25，输出 29 维 motor target residual；action/joint ordering 在 `constants.py` 与 `policy.json`。
- 观测不使用实际 global xy position；author 使用固定 synthetic root `(0,0,0.78)` 与 heading error 构造 xy/yaw command，必须复刻。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- 成本中等：向量不大，但 reference-to-command 的导航坐标变换、yaw/xy synthetic root 逻辑容易错。
- 预期优势：高动态潜力非常强；Apache-2.0。
- 主要风险：公开 checkpoint 的数值稳定性和 benchmark 不一致；需要先用作者 parity case 验证。
