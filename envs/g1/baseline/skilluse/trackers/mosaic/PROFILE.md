# MOSAIC GMT

## 结论

**第三梯队。** 权重公开且 Apache-2.0，但外部 LAFAN 很弱；可作为多模态/general-motion 对照，不建议优先。

## 权重与许可

- 上游：<https://github.com/BAAI-Humanoid/MOSAIC>；license Apache-2.0。
- 本地权重：`/data1/dev/tracker_scout/weights/mosaic/gmt.onnx`，SHA-256 `d6e124126a1b3e4fd3cc75e820fc0a4e170aa66ab297290fa1a3f1495fa07f3d`。

## 平台与公开证据

- MotionChallenge adapter：`MotionChallenge-mosaic`；ONNX input `obs [1,770]`、output `actions [1,29]`。
- SEED 约 127,386/129,561，但 LAFAN 约 10/40。

## 训练数据与论文指标

论文/项目称结合 AMASS、OMOMO、optical/inertial/GENMO 等多源 motion；本报告未逐项审计训练权重用了哪些子集。

## 精确接口 / 适配规格

- 770 维 obs 的具体分段需按 `MotionChallenge-mosaic/adapter.py` 复刻；核心是当前/历史本体加 reference context。
- 输出 29 维 PD residual target。

## CombatBench 衔接成本与验收建议

成本中等，优先级低；先验证高动态候选，不建议为 CombatBench 首轮投入。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
