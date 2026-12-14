# MimicLite

## 结论

**第二梯队/强对照候选。** LAFAN 外部成绩很强，适合作为简洁 small-policy 对照；但 HumanTracker 高动态表现一般。

## 权重与许可

- 上游：<https://github.com/EGalahad/mimic-lite>；license 未明确检测到。
- 本地权重：`/data1/dev/tracker_scout/weights/mimiclite/ppo_policy.onnx`，SHA-256 `031b8d67557795d86e4ed3f30e7a707414534feba65f330c64f1b07a1f5c7a0b`；作者 README 指向 Google Drive，MotionChallenge provenance 验证为 author-released PPO checkpoint。

## 平台与公开证据

- MJWarp/G1 adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-mimic-lite/adapter.py`。
- MotionChallenge LAFAN 约 **33/40**，是已见外部 LAFAN 最强档；SEED 约 127,677/129,561。
- HumanTracker high-dynamic 约 58.6%，提示 LAFAN 强弱不等于 CombatBench 高踢强。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- ONNX inputs：`policy [535]`、`command [304]`；output `action [29]`。
- `policy`：四组本体 history（omega/gravity/q/qd），17 帧 buffer 中取 lags `[0,1,2,3,4,8,16]`，再加 3 帧 action history；共 535。
- `command`：8 个参考帧（`-0.16,-0.08,-0.04,0,.02,.04,.06,.08s`）的 root XY-local position、orientation 6D/矩阵截取与 29 joint positions，共 304。
- action：`default + scale*action` 的 29 维 PD target。

## CombatBench 衔接成本与验收建议

成本中等。比 SONIC/HEFT 简单，但必须复刻作者 projected heading（x 轴水平、竖直姿态 z fallback）和 reset 时的 `heading_offset`；适合在第一批强候选后接入。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
