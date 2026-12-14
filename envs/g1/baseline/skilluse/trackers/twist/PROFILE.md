# TWIST / TWIST2

## 结论

**第三梯队。** 权重开放、MIT、部署成熟，但 MotionChallenge LAFAN 仅约 6/40，且参考表示偏压缩/teleop 导向；不适合优先做高动态 dense tracking 主 tracker。

## 权重与许可

- TWIST：<https://github.com/YanjieZe/TWIST>，MIT；TWIST2：<https://github.com/amazon-far/TWIST2>，MIT。
- 本地：`/data1/dev/tracker_scout/weights/humantracker_verified/twist2/twist2_1017_25k.onnx` 和 `/data1/dev/tracker_scout/weights/twist2/twist2_1017_20k.onnx`，均约3MB；SHA 见 manifest。

## 平台与公开证据

- TWIST2 ONNX input `[B,1432]`、output `[B,29]`。
- HumanTracker native backend 可运行；MotionChallenge TWIST2 LAFAN 约 6/40，SEED 约 123,494/129,561。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- 1432 维输入包含本体/history与压缩后的 reference/command 特征；精确字段必须按 `MotionChallenge-twist2/adapter.py` 与作者 deployment 复刻。
- 它并非“未来 10 帧完整参考窗”语义，不能按 SuperMimic 接口直接喂。

## CombatBench 衔接成本与验收建议

成本低但预期收益低；仅当需要 teleop/低延迟对照时接入。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
