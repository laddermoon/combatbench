# BFM-Zero

## 结论

**第三梯队/研究价值高但工程优先级低。** 公开 checkpoint、能 dense tracking，但本质是可提示 behavior foundation model；MotionChallenge 成绩中等，接入语义比纯 tracker 复杂。

## 权重与许可

- 上游：<https://github.com/LeCAR-Lab/BFM-Zero>；license 检测 NOASSERTION。
- MotionChallenge pin checkpoint SHA-256 `cdc9d6454d72b00fabfd1c2ab26ad463a5638cde4e3ac82946975d1e459d9939`；本次未下载成功/未纳入本地权重清单。

## 平台与公开证据

- MotionChallenge adapter：`MotionChallenge-bfm-zero`；SEED 约 126,274/129,561，LAFAN 约 18/40。
- reference offsets `-0.02..+0.14s`，混合过去/未来。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- 需要按 adapter 构造 reward/reference prompt、reference body features 与 action history；不是简单 proprio+future-window 网络。
- 输出 29 维 PD target/residual。

## CombatBench 衔接成本与验收建议

不建议第一轮接入；除非需要 foundation-model promptable control 研究对照。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
