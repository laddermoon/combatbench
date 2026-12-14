# GRIT 99k

## 结论

**第二梯队上游候选。** GRIT 在 MotionChallenge 上表现强，尤其是 LAFAN/SEED 均衡；接口是两输入 Transformer/encoder 类，维度清晰，值得在 PinTracker/SONIC 后接入。

## 权重与许可

- 上游：<https://github.com/mrzuang/GRIT_teleop_deploy>；license 未明确。
- 本地权重：`/data1/dev/tracker_scout/weights/grit/policy_99k.onnx`，SHA-256 `39d573e970b7088275ed68ec8a9597fa9c402d98d5ad211991db7d8d0f5a82b9`。
- MotionChallenge provenance 标记为 author-released checkpoint。

## 平台与公开 benchmark 证据

- MJWarp/G1 adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-grit/adapter.py`。
- MotionChallenge SEED 约 **128,942/129,561**，LAFAN 约 **32/40**，在外部榜单中非常均衡。
- HumanTracker high-dynamic success 约 65.7%，低于 SONIC/HGPT/ScaleBFM，但仍属可用档。

## 训练数据与论文指标

- 上游主要是 teleop deployment，训练数据/论文细节公开度不足；本次未找到可审计完整训练集清单。

## 精确接口

证据：ONNX shape 实测和 adapter。

- 输入 1：`reference_context [B,9,70]`。
- 输入 2：`proprio_history [B,990]`。
- 输出：`actions [B,29]`。
- 参考窗为 9 个非均匀时间：`0, .04, .06, .10, .14, .16, .20, .24, .26s`。
- 每个 reference frame 70 维：`q(29)+qd(29)+root orientation 6D(6)+local linear velocity(3)+local angular velocity(3)`。
- proprio history 为 10 帧 × 99 维：每帧 `[omega(3), gravity(3), relative-current-reference root orientation 6D(6), q-q_default(29), qd(29), last raw action(29)]`。
- reset 时作者做 `max_step+1` warmup，用当前 frame tile 填满 history；不能简单 zero-fill。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- 成本中等：维度清楚，但非均匀 reference offsets 与 warmup reset 必须实现。
- 预期优势：外部 benchmark 均衡，尤其适合作为 SONIC 的对照。
- 主要风险：训练数据/license 不透明，高动态能力可能不如 HGPT/SONIC。
