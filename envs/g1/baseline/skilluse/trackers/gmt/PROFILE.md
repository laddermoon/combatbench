# GMT

## 结论

**基本不建议。** 虽然官方轻量、MuJoCo sim2sim、权重开放，但它是 23-DoF 控制（无手腕），只能嵌入 29-DoF 仿真并冻结手腕，不满足“完整 29-DoF tracker”理想门槛。

## 权重与许可

- 上游：<https://github.com/zixuan417/humanoid-general-motion-tracking>；license 检测为 NOASSERTION。
- 本地权重：`/data1/dev/tracker_scout/weights/humantracker_verified/gmt/pretrained.pt`，SHA-256 `bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755`。

## 平台与公开证据

- HumanTracker native backend：`HumanTracker/src/humantracker/eval/native/gmt/`，MuJoCo G1。
- 外部 HumanTracker 成绩整体弱于新一代 foundation trackers。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- policy 是 23 维动作；通过 `GMT_TO_SIM_IDX=[0..18,22..25]` 嵌回 29 维，手腕保持默认。
- 控制 50Hz、物理 1000Hz；obs 约 2154 = mimic obs 600（20×30）+ proprio 74 + history 1480（20×74）；action scale 0.5。

## CombatBench 衔接成本与验收建议

若要完整 29DoF 击打/抓握，不应选；若只做下肢/躯干 tracking ablation，可作为低成本参考，但不进第一轮。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
