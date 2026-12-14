# UFO FB-CPR-Aux

## 结论

**第三梯队。** 权重公开且 ONNX 小，但外部成绩中等；更多是 BFM/RL 架构对照。

## 权重与许可

- 上游：<https://github.com/Roboparty/UFO>；license 检测 NOASSERTION。
- 本地权重：`/data1/dev/tracker_scout/weights/ufo/FBcprAuxModel.onnx`，SHA-256 `fe58bf17427679a0f0a22ad5f05d7579373a365936154770f31e815e8f0e4ad7`。

## 平台与公开证据

- ONNX input `actor_obs [B,721]`，output action；MotionChallenge adapter 在 `MotionChallenge-ufo`。
- reference offsets `.02,.04,.06,.08s`；SEED/LAFAN 均非第一梯队。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- 721 维 actor obs 的具体分段需按 adapter 复刻；含 reference/body features 与 action/history。
- 输出 29 维 PD residual target。

## CombatBench 衔接成本与验收建议

不建议第一轮；可在主力候选接入后补充。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
