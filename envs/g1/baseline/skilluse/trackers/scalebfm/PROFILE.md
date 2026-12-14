# ScaleBFM-M / ScaleBFM-XL

## 结论

**第一梯队候选，尤其适合作为“非 SuperMimic 系”的强对照。** ScaleBFM-M 在 HumanTracker 与 MotionChallenge 两个独立 G1/MuJoCo 评测中都处于最上层，但接口明显复杂，适配成本高。

## 权重与许可

- 上游：<https://github.com/zengweishuai/ScaleBFM>；checkpoint HF：<https://huggingface.co/WeishuaiZeng/ScaleBFM>。
- 本地权重：`/data1/dev/tracker_scout/weights/scalebfm/humanoid_transformer_m_model_22200.pt`，SHA-256 `88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3`。
- GitHub license 未检测到明确字段；模型再分发条款需另行确认。
- XL 变体也公开，但 M 在外部评测已接近/优于 XL 且更小，本阶段先下载 M。

## 平台与公开 benchmark 证据

- HumanTracker sim2real backend 表：ScaleBFM-M HumanScore 约 47.5、success 约 86.5%，位列最上；ScaleBFM-XL 略低/相近。
- MotionChallenge adapter：`/data1/dev/tracker_scout/repos/MotionChallenge-scalebfm-m/adapter.py` 明确 MJWarp/G1，且 observation/history parity 有验证记录。
- MotionChallenge SEED 通过数约 **129,298/129,561**，是已见候选中最高档；LAFAN 不是最强但仍有完整评测证据。

## 训练数据与论文指标

- 论文题目为 Scalable Behavior Foundation Model；公开材料强调大规模 motion data + behavior foundation model。具体训练集清单在调研中未找到完全可审计的公开列表，报告中应写“未完全公开/未核实”，不能编造。
- 论文指标口径与 CombatBench 不一致；优先使用 HumanTracker/MotionChallenge 的 G1 MuJoCo 证据作为外部参考。

## 精确接口

证据：`/data1/dev/tracker_scout/repos/MotionChallenge-scalebfm-m/adapter.py`、`tensor_adapter.py`。

- 非单一 flat vector。输入包括 history buffers 与 reference body features：
  - `root_quat_wxyz_buffer`
  - `base_ang_vel_buffer`
  - `dof_pos_buffer`
  - `dof_vel_buffer`
  - `action_buffer`
  - `target_position`
  - `target_rotation`
  - `control_mode`（whole-body mode，pin 值 7）
  - `future_idx offsets`
- history 是作者 checkpoint metadata 指定长度的 rolling buffer；每步把 root orientation、base angular velocity、29 dof pos/vel、last action append/roll。
- reference 不只是 joint 角：adapter 用作者 FK/skeleton assets，从参考 root+joint 计算 selected body positions/rotations，再变换到当前 root frame。
- `reference_forcing=true` 的 MotionChallenge 版本用 reference root position 替代实际全局位置，符合无全局观测协议；在 CombatBench 中可按作者原义或该协议实现，但必须固定一种并记录。
- 输出直接是 29 维 joint target + raw action；PD gains 在 checkpoint metadata `stiffness/damping` 中。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- 成本最高档：需要搬作者 FK、metadata、mode table、history buffer、quaternion 顺序及浮点细节。
- 预期优势：外部 benchmark 最强；若 CombatBench 目标是选“最能跟住大动作”的 tracker，值得投入。
- 主要风险：适配层复杂导致 bug 概率高；训练数据/许可透明度不足。
