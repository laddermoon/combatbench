# PMT RGMT

## 结论

**第三梯队。** 公开权重且接口文档较细，但 MotionChallenge 成绩不突出，参考窗长、接口复杂。

## 权重与许可

- 上游：<https://github.com/Mondo-Robotics/PMT>；license 检测 NOASSERTION。
- 本地权重：`/data1/dev/tracker_scout/weights/pmt/rgmt_flat.pt`，SHA-256 `38e8070882d9e397a4850a7b76337fb9260155f6dcc1887759db070f2c014f12`。

## 平台与公开证据

- MotionChallenge adapter：`MotionChallenge-pmt-rgmt`；SEED/LAFAN 非第一梯队。
- 参考窗 21 帧，`-0.2..+0.2s`。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- adapter 校验：`actor_obs_dim=93`、`history_len=10`、`cmd_len=21`；核心是 93 维 proprio + 10 帧 history + 21 个参考 command frames。
- 输出 29 维 PD target/residual。

## CombatBench 衔接成本与验收建议

不建议第一轮；长参考窗对高速踢腿可能有价值，但实现成本高且外部证据不足。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
