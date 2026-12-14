# HoloMotion v1.x / v2

## 结论

**已有本地资产的中等优先候选。** v2 已在项目中部分集成，继续深挖成本低；但既有观察显示高动态踢腿退化，外部榜单也不支持它作为最强候选。

## 权重与许可

- 上游：<https://github.com/HorizonRobotics/HoloMotion>；license Apache-2.0。
- 本地既有：`/data1/mono/things/combatbench/envs/g1/baseline/holoboxing/submission/assets/lower.onnx`（约1.65GB）和 `upper.onnx`；本地评测脚本 `envs/g1/baseline/skilluse/scripts/holotrack_eval.py`。
- MotionChallenge 还公开 v1.3/v1.4/v1.5/v2 的 pinned checkpoint URL；本阶段未重复下载大文件。

## 平台与公开证据

- MotionChallenge v2 adapter 为 MJWarp/G1， recurrent transformer + KV cache；`MotionChallenge-holomotion-v2-0-0/tensor_adapter.py`。
- 外部成绩：v1.5 SEED 约 128,559/129,561、LAFAN 29/40；v2 SEED 约 126,402、LAFAN 24/40。注意 v1.5 provenance 明示训练数据 overlap 包含 LAFAN/BONES，LAFAN 成绩有泄漏风险。
- HumanTracker high-dynamic 约 63.4%，不如 HGPT/SONIC/ScaleBFM。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- 本地 `holotrack_eval.py` 已实现 recurrent cache、1378 维 obs、clip 锚定变换、mjlab 动作缩放，可直接作为适配参考。
- MotionChallenge v2：输入维度可为 604 或 1378，reference offsets `0..0.10s` 共 6 帧；v1.4 系列为 `0..0.20s` 共 11 帧。
- 输出 29 维 joint target，细节依版本而异，不能混用 obs/cache。

## CombatBench 衔接成本与验收建议

成本最低（已有本地集成），但收益预期中等。建议作为“已有基线对照”而不是第一名候选；若测 v1.5/v2，应先解决本地高踢退化问题。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
