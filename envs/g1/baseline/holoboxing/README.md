# HoloBoxing → MJLab G1 Combat 迁移（方案 A：零训练包装）

将 HoloBoxing 复现产出的 640-update selfplay 策略（`boxing-long.onnx` +
冻结 HoloMotion V2 下位控制器）零训练包装迁移到 mjlab G1 combat 环境。

迁移评估与设计：`/data1/mono/things/combatbench-research/learn/reproduce/holoboxing/TRANSFER_G1_MJLAB_EVAL.md`

## 结构

- `holomig/fk.py` — 基于 mjlab G1 XML 的 MuJoCo FK（5 关键点 + 14 命令连杆）
- `holomig/chain.py` — 核心链路：obs152 → obs1097 重建 → 上位 ONNX →
  target_pose225 → reference 解码 → 下位 obs1378 → 下位 ONNX（KV cache）→
  关节目标 → mjlab raw action 逆变换
- `holomig/policy.py` — submission 契约包装（`act(obs(152,)) -> action(29,)`）
- `scripts/spike_step.py` — 单步烟雾测试
- `scripts/spike_round.py` — vs ZeroPolicy 一局 + 视频
- `scripts/spike_selfmatch.py` — 自博弈一局 + 视频
- `runs/` — 赛局结果与视频

## 关键机制

1. **yaw 积分**：obs152 不含绝对航向。重力投影给出精确俯仰/滚转，
   yaw 用 `yaw_rate = dot(-grav_b, ang_vel_b)`（世界 z 分量，对 yaw 误差不变）
   积分。内部世界系的常数旋转误差在所有相对量中自动消去。
2. **自身关键点**：关节角 + 估计根状态经 MuJoCo FK 精确重建（两 XML 运动学
   误差 ≤0.5cm）。
3. **对手关键点**：直接用 obs152 的 body-frame 相对位置，映射
   torso→pelvis、hand→wrist、foot→ankle（手部有 ≤11cm 碰撞偏移近似）。
4. **关节顺序**：下位 ONNX 内部用交错 L/R 顺序（模型元数据），与 scene
   顺序之间用名称映射重排。
5. **动作逆变换**：`raw = (target - default_mjlab) / scale_mjlab`，
   target 由下位 ONNX 元数据 default/scale 计算，代数精确。
6. **状态**：上位 10 帧历史 + 下位 32 步 KV cache 由策略自维护
   （submission 契约允许）。

## 依赖

mjlab venv（`/data1/mono/things/combatbench/envs/g1/.venv`）+
`onnxruntime-gpu==1.22.0`（1.32 需要 CUDA 13，本机驱动 12.x 不可用）。

运行（在 `baseline/holoboxing/` 下）：

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/holoboxing
CUDA_VISIBLE_DEVICES=<n> /data1/mono/things/combatbench/envs/g1/.venv/bin/python scripts/spike_selfmatch.py
```
