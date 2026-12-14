# SuperMimic / 本地复现 SuperMimic

## 结论

**现有基线，不作为新候选。** 官方代码 Apache-2.0，但截至调研未核实到作者发布通用 G1 checkpoint；本地已有两类权重：harness 当前 AMASS344 `policy_best.pt` 与完整复现 checkpoint。

## 权重与许可

- 当前 harness：`envs/g1/baseline/supermimic/runs/amass344/policy_best.pt`。
- 完整复现：`/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/`，129,487 clips、mean normalized return 0.953211、20 failures。

## 平台与公开证据

- mjlab/MuJoCo Warp/G1 原生，本地 XML 差异（无踝耦合腱）已用 9 技能 XML swap 验证差异 <±0.06。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- 当前 graph_harness 常量：future 10、history 10、obs 103（97 proprio + 6 anchor orientation），输出 29 维 joint position target。

## CombatBench 衔接成本与验收建议

作为 incumbent baseline 保留；后续所有候选都与它做同一批技能、尤其高动态踢腿对照。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
