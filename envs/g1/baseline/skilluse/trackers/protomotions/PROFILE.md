# ProtoMotions G1 BONES tracker

## 结论

**第二梯队/工程基线候选。** NVIDIA 官方、Apache-2.0、接口最干净；但外部 MotionChallenge LAFAN 成绩偏弱。

## 权重与许可

- 上游：<https://github.com/NVlabs/ProtoMotions>；license Apache-2.0。
- 本地权重：`/data1/dev/tracker_scout/weights/protomotions/g1_bones_unified_pipeline.onnx`，SHA-256 `a59baa3e04a951e5cf0b4cc68f24ebaafa9272714226618b99a5017dfc805b4c`。

## 平台与公开证据

- 作者仓库自带 MuJoCo deployment/export 资产；MotionChallenge adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-protomotions/adapter.py`。
- MotionChallenge SEED 约 126,884/129,561，LAFAN 约 12/40。

## 训练数据与论文指标

官方教程明确使用 BONES-SEED/G1 pretrained checkpoint；论文/教程称训练约 142k motion clips。

## 精确接口 / 适配规格

- ONNX 输入：`current_anchor_rot [B,4]`、`current_dof_pos [B,29]`、`current_dof_vel [B,29]`、`current_root_local_ang_vel [B,3]`、`historical_processed_actions [B,1,29]`、`mimic_future_anchor_rot [B,4,4]`、`mimic_future_dof_pos [B,4,29]`、`mimic_future_dof_vel [B,4,29]`。
- 输出包括 `joint_pos_targets`、`stiffness_targets`、`damping_targets`；网络直接输出 per-joint PD target/gains。
- 参考未来 4 帧（`.02,.04,.08,.16s`），anchor 是 torso_link，由 root + waist yaw/roll/pitch FK 得到。

## CombatBench 衔接成本与验收建议

成本低：输入语义明确、官方 unified pipeline 已包含 PD 参数。适合早期作为 correctness baseline；但高动态能力存疑，不应作为唯一主力。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
