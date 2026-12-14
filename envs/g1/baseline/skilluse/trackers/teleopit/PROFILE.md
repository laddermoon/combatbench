# TeleopIT G1

## 结论

**第二梯队。** SEED completion 很高但 LAFAN/高动态一般；接口是单帧+10帧 history，工程上容易接入。

## 权重与许可

- 上游：<https://github.com/BotRunner64/Teleopit>；license Apache-2.0。
- 本地权重：`/data1/dev/tracker_scout/weights/teleopit/track_g1.onnx`，SHA-256 `1ebd341d9193e1c49a986450f6043ba1a9473ad46636ce0bcb1c7755c856e0de`。

## 平台与公开证据

- MJWarp/G1 adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-teleopit/adapter.py`。
- MotionChallenge SEED 约 **129,286/129,561**（接近最高），LAFAN 约 22/40；HumanTracker high-dynamic 约 54.9%。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

- ONNX inputs：`obs [1,167]`、`obs_history [1,10,167]`；output `actions [1,29]`。
- 单帧 167 维 = target joint pos/vel、actual-vs-target torso rotation6、omega、`q-q_default`、qd、last action、gravity、target torso linear/angular velocity、reference gravity、torso height。
- 只使用当前 reference frame；target velocities由 adapter 对参考序列有限差分得到。

## CombatBench 衔接成本与验收建议

成本中等偏低。风险是“当前帧+有限差分”参考表示可能对高速踢腿不够 predictive；SEED completion 高不能直接推断高踢好。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
