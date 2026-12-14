# HEFT PMG

## 结论

**第一/第二梯队边界上的高价值候选。** HEFT 在 MotionChallenge LAFAN 与 HumanTracker high-dynamic 上都强，权重小且为作者发布；但观测为非平凡多段历史 + 非均匀参考采样，接入成本高于 PinTracker/SONIC。

## 权重与许可

- 上游：<https://github.com/Axellwppr/motion_tracking>；license：GitHub 检测为 MIT。
- 本地权重：`/data1/dev/tracker_scout/weights/heft/policy.onnx` + `policy.onnx.data`；原始两文件 SHA-256 分别为 `932993adb...`、`5944d618...`。
- MotionChallenge 将两文件拼成单个 ONNX 后 pin hash `192aaacc49ce066b85bdc9822bc35eca9ae21b8efc8371c089f7bc0077a86791`。我们保留作者原始两文件，接入时可自行加载 external data 或复刻其 packaging。

## 平台与公开 benchmark 证据

- MotionChallenge adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-heft/adapter.py` / `tensor_adapter.py`，MJWarp/G1 parity 完整。
- MotionChallenge SEED 约 128,476/129,561，LAFAN 约 30/40；HumanTracker high-dynamic HumanScore 约 35.5、success 约 75.7%（外部参考）。
- HumanTracker sim2real 总榜中 HEFT 与 ScaleBFM-M 同处最上层。

## 训练数据与论文指标

- HEFT 面向 humanoid teleoperation/loco-manipulation，PMG checkpoint 是 general tracking policy。训练数据的完整公开清单未在本次调研中核实，不能编造。
- 论文/项目指标口径与 CombatBench 不同；以公开 MJWarp rollout 作为更可迁移证据。

## 精确接口

证据：`/data1/dev/tracker_scout/repos/MotionChallenge-heft/prepare_checkpoint.py` 与 adapter。

ONNX 原始单输入为 `[1,1729]`，MotionChallenge 将其拆成四段后再 concat，语义为：

- `context`: 1 维，boot countdown /25。
- `motion_command`: 114 维。
- `target_motion`: 806 维。
- `proprioception`: 808 维。

参考窗：13 个采样，索引 `[0,1,2,3,4,5,6,-1,-2,-4,-8,-12,-16]`，对应从未来近期到过去约 -0.32s 的非均匀窗；不是简单未来 10 帧。

观测构造：

- proprio history buffers 21 帧，取 lags `[0,1,2,3,4,8,12,16,20]`，字段为 omega、gravity、q、qd；另有 8 帧 action history。
- `motion_command` 包含相邻 reference root displacement 与 relative root rotation 6D，使用特殊 column-major flatten。
- `target_motion` 包含 reference joints、reference-current residual、root height 与 reference down vector。
- action 为 29 维，`default + scale*action`，PD 参数来自 `policy.json`。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- 成本高：非均匀过去/未来混合参考窗和 column-major orientation flatten 极易接错。
- 预期优势：高动态动作潜力强；外部 benchmark 一致性好。
- 主要风险：需要完全复刻 reset bootstrapping；训练数据不透明。
