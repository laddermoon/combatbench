# PinTracker-S / PinTracker-L

## 结论

**第一优先接入候选。** PinTracker 是当前调研中与本 harness 最同构的候选：作者明确面向 Unitree G1 29-DoF、MuJoCo/mjlab/MuJoCo Warp、50Hz、dense motion tracking；PinTracker-S 权重直接随仓库发布，接口也和当前 SuperMimic 的“本体历史 + 未来参考窗 -> 关节位置目标”最接近。

## 权重与许可

- 上游：<https://github.com/quantumiracle/PinTracker>，调研 pin commit `551a8b925490ca54dd8d59c4024817a7954a369b`。
- 本地权重：`/data1/dev/tracker_scout/weights/pintracker/pintracker_g1_small_full.pt`，35,497,721 bytes，SHA-256 `034f723de19dc5108f7d5b40090d6ce3bad6b138e686a0222567d21940c88189`。
- PinTracker-L 也在 v0.1.0 release 公开，约 360MB；作者指出小模型效果相当且更轻，因此未优先下载。
- **许可风险：上游 GitHub 未检测到 OSI license 字段，仓库也未明确模型 license。** 内部 benchmark 调研可用；若需再分发或产品化必须先向作者确认。

## 平台与官方证据

- README 明确：“whole-body motion tracker for Unitree G1 (29 DoF)”；simulation results in MuJoCo (mjlab G1)，安装依赖 mjlab/MuJoCo Warp。
- 本地证据：`/data1/dev/tracker_scout/repos/upstream-PinTracker/README.md`、`/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/task.py`。
- 这不是第三方复现；checkpoint 直接在上游仓库，属于作者发布权重。

## 训练数据与论文/作者报告指标

- 约 **1,600 小时** Internet video 提取并 retarget 到 G1 的 human motion；训练 recipe 跟随 SuperMimic 的 model-based RL。
- AMASS 1,202 clips（作者评测）：PinTracker-S tracked-to-end **96.2%**，SONIC 92.2%；normalized return **0.860** vs SONIC 0.810；root-relative MPJPE 36mm vs SONIC 29mm。也就是说它更少摔倒，但完成片段内的姿态误差略大。
- 局限作者明示：simulation-only；不跟踪跌倒/起身/地面躺卧。

## 精确接口

证据：`/data1/dev/tracker_scout/repos/upstream-PinTracker/README.md` 的 Policy interface 与 `pintracker/task.py`。

- 控制频率：50Hz；输出 29 维 joint position target。
- `hist`: `(B,10,93)`，最近 10 帧，帧内为 `[q-q_default(29), qd(29), pelvis angular velocity in pelvis frame(3), gravity in pelvis frame(3), previous action(29)]`。
- `goal`: `(B,670)` = 未来 10 帧 `(t+1..t+10)`，每帧 67 维：`[q_ref(29), qd_ref/5(29), reference torso position in robot torso frame(3), reference torso orientation relative to robot torso as 6D rotation(6)]`。
- action：`q_target = q_default + action_scale * action`；`q_default` 和 `action_scale` 存在 checkpoint 中，PD gains 使用 mjlab G1 actuator 参数。
- 关节顺序：mjlab G1 顺序；23-DoF motion 手腕补零。
- 注意：goal 显式使用机器人 torso frame 下的参考 torso pose，因此比纯 heading-frame 观测更依赖全局 torso pose 估计；仿真 harness 可直接提供。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- **成本最低**：接口维度与当前 harness 的 future/history 概念几乎一致；主要工作是参考窗要包含 torso pose 相对量、qvel 缩放与 checkpoint 内嵌参数读取。
- **预期优势**：训练数据量最大且平台完全匹配；作者已证明 mjlab G1 下优于 SONIC 的 episode completion。
- **主要风险**：高动态踢腿分布未必覆盖得好；license 未明；作者说明不覆盖跌倒/起身。
