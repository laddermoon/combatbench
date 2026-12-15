# SuperMimic-GenCoord → CombatBench GraphHarness 集成报告

> 日期：2026-12-15  
> checkpoint：`/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt`  
> 状态：集成与验证门已完成；全流水线已执行——专员 gate FAIL（负结果），meta 未启动，根因已定位

## 1. 集成结论

复现版 SuperMimic-GenCoord 已作为 `graph_harness.py` 默认 tracker 接入，替换了 vendor amass344。实现方式是纯 torch 推理端口，不在 harness 进程内实例化 mjlab_research env，避免两代 mjlab 共存问题。

核心文件：
- `scripts/gencoord_tracker.py`：checkpoint 兼容 actor、rep-state/goal 构造、验证奖励重建
- `scripts/graph_harness.py`：`tracker='gencoord'|'vendor'` 双路径；GenCoord 默认
- `trackers/supermimic/validate_gencoord_harness.py`：单机器人三条标准 clip 验证门
- `trackers/supermimic/gencoord_tracking_gate.json`：单机器人 gate 结果
- `trackers/supermimic/gencoord_dual_smoke.json`：双机器人 30 macro 冒烟结果

## 2. 推理链张量规格

### 2.1 控制与时序

| 项 | 值 |
|---|---:|
| 物理步长 | 0.005 s |
| decimation | 4 |
| 控制频率 | 50 Hz / dt=0.02 s |
| macro 长度 | 5 控制步 = 0.1 s |
| goal 帧数 | 10 |
| goal stride | 5 motion frames |
| 当前推理帧 | 当前 pointer `t`；窗口为 `t + 5k, k=0..9` |
| 验证奖励帧 | 与复现 env 一致，post-step 状态对 pre-increment motion frame `t` 计奖 |

### 2.2 actor 输入

| 张量 | shape | 含义 |
|---|---:|---|
| rep state | `[B,68]` | `[root_z(1), projected_gravity_b(3), root_lin_vel_b(3), root_ang_vel_b(3), joint_pos(29), joint_vel(29)]` |
| motion goal | `[B,640]` | 10 帧 × 每帧 `[joint_pos(29), joint_vel(29), rel_anchor_rot6(6)]` |
| actor latent+state | `[B,100]` | `tanh(motion_encoder(goal))(32) + normalized rep_state(68)` |
| action | `[B,29]` | G1 29-DoF 关节位置目标 raw action |

归一化：
- `obs_normalizer`：68d，checkpoint 内嵌
- `goal_normalizers.motion`：640d，checkpoint 内嵌
- 不需要外部统计文件

网络结构：
- motion encoder：`640 → 2048 → 1024 → 512 → 256 → 32`，Linear+LayerNorm+GELU，最后 `tanh`
- decoder：`(32+68)=100 → 2048 → 1024 → 512 → 256 → 29`

### 2.3 参考窗与锚定

-  tracked bodies：14 个，pelvis 为第 0 个；GenCoord 使用 pelvis 语义
- `MotionGraphLibrary.anchor_at_jump` 用 pelvis xy/yaw 建立平面锚定
- `get_future_strided` 取 `frame+t+5k`，尾端 clamp 到 clip 最后一帧
- actor goal 的相对旋转：当前 pelvis quaternion 的逆乘未来 pelvis quaternion，再按上游 rot6 布局（matrix 前两行 flatten；保留上游非标准约定）
- actor 不使用 world-model-only 的 relative position 分量

### 2.4 fixture 对齐结果

在前期 fixture 验证中，harness 侧构造与复现 env 对齐到数值噪声级：

| 项 | max/mean diff 量级 |
|---|---:|
| rep state | `3.7e-09` |
| actor goal | `1.19e-07` |
| action | `1.43e-06` |
| action norm | 两侧均为 `11.80565` |

因此剩余 rollout 差异不是输入装配或 checkpoint 加载错误。

## 3. 单机器人验证门

命令：

```bash
CUDA_VISIBLE_DEVICES=0 envs/g1/.venv/bin/python -u \
  envs/g1/baseline/skilluse/trackers/supermimic/validate_gencoord_harness.py \
  --device cuda:0 --solver compat \
  --out envs/g1/baseline/skilluse/trackers/supermimic/gencoord_tracking_gate.json
```

结果（`solver=compat`）：

| clip | harness | xmlswap baseline | degradation | gate |
|---|---:|---:|---:|---|
| front_kick | 0.8147 | 0.864 | +0.0493 | pass |
| roundhouse_body_right | 0.7002 | 0.686 | -0.0142 | pass |
| block_right_middle | 0.9244 | 0.943 | +0.0186 | pass |

**overall pass = true**（阈值：退化 `<0.05`）。

### Solver 口径说明

combat benchmark 生产环境使用 `impratio=10, iterations=100, ls_iterations=50` 的强摩擦接触设置；xmlswap baseline 产生于复现 tracking env 的 mjlab 默认 `impratio=1, iterations=10, ls_iterations=20`。因此 gate 脚本默认 `--solver compat`，把积分/接触迭代口径对齐到 baseline，用于检验“集成保真度”；它不修改生产 combat env。`--solver combat` 可测量生产 solver 下的零样本跟踪表现。

在 production combat solver 下，front_kick 曾测得约 `0.8105`（baseline 0.864，退化约 0.0535），说明 solver/physics backend 差异对最动态踢腿有少量但不可忽略的影响。这不是训练流水线配置修改；训练与战斗评估仍使用 benchmark 原 solver。

## 4. 双机器人冒烟

命令：4 envs × 30 macro（双方 continuation/idle），生产 combat solver。

结果：
- pass=true
- 30/30 macro 无 episode termination
- 状态 finite
- min root z ≈ 0.718（阈值 0.45）
- 最大 pair distance ≈ 2.42m

## 5. Harness/评估配套修正

1. `GraphHarness(..., tracker='gencoord')` 成为默认；保留 `tracker='vendor'` 以便复评 vendor 基线。
2. `train_meta_spec.py --spec-root` 参数化，避免硬编码 vendor `spec_v2`。
3. `main_eval.py/meta_spec_eval.py` 参数化 `--main-path/--meta-path/--spec-root`。
4. `act_sample` 修正为经 actor distribution forward 采样；不再绕过 `MaskedCategorical` 的合法动作掩码。
5. `specialist_eval.py/meta_spec_eval.py/viz_specialist.py` 增加 `--tracker`，新旧系统分别用各自 tracker 复评。

## 6. 全流水线执行结果：专员 gate FAIL（负结果）

### 6.1 验收门结果

21 专员（2000 updates/agent，GPU2-7）全部训练完成，6 路并行评估后 gate **未通过**。
按 RUNBOOK「不过门不进入阶段2」，**meta 训练未启动**，`runs/meta_smfull_v1` 不存在。

| 指标 | GenCoord spec_smfull_v1 | vendor spec_v2（对照） | 门阈 |
|---|---:|---:|---:|
| avg dealt/ep | **0.0184** | 0.509（masked 复评 0.516） | ≥ 0.4 ❌ |
| 零伤害专员 | **14/20** | 5-8/20 | ≤ 8 ❌ |
| 唯一有效 seat | seat0 roundhouse 0.248/ep | 多 seat 0.3-2.3/ep | — |

vendor meta 对照（21 seats × 24 eps = 504 episodes，masked stochastic 复评）：
winrate **56.15%**，dealt/ep 0.721，taken/ep 0.484，net/ep **+0.237**，avg_dist 0.89m。
GenCoord 侧无 meta 数据（按协议未训练）。

产物归档（仓库内，因 `/tmp` 与 `runs/` 易失）：
- `trackers/supermimic/baseline_comparison/gencoord_specialist_gate.json`
- `trackers/supermimic/baseline_comparison/gencoord_spec_eval/eval_seats*.json`（20 攻击专员逐席数据）
- `trackers/supermimic/baseline_comparison/vendor_spec_eval/eval_seats*.json`（vendor 同口径）
- `trackers/supermimic/baseline_comparison/vendor_meta_eval_summary.json`
- `trackers/supermimic/baseline_comparison/library_tracking_gencoord_production_solver.json`
- 视频：`runs/spec_smfull_v1/videos/seat{0,12}_*_vs_defender.mp4`（注意 `runs/` 不入库）

### 6.2 根因分析（六个诊断实验，详见 SMFULL_PIPELINE_DETAIL.md）

**现象层：** 两侧高层策略行为几乎同构——攻击动作使用频率分布一致（seat0 roundhouse 0.142 vs vendor 0.138 等），但伤害输出差 28 倍。差异在低层执行，不在高层决策。

证据链：

1. **被动靶子测试**（攻击专员 vs 强制 idle 对手）：vendor seat12 dealt 1.542/ep、接近到 mean 0.68m/min 0.52m；GenCoord seat12 dealt **0.000**、距离卡在 mean 1.42m/min 1.20m —— 连静止靶都无法接近到打击范围。
2. **全库跟踪复测（生产 solver）**：movement 类 norm-return 表面合格（均值 0.878），但 quick_advance 参考位移 3.01m 时根位移误差 0.90m、quick_retreat 3.34m 时误差 2.04m —— **位移跟随严重不足，norm-return 被关节角权重掩盖**。defense 类 0.906 正常。**实施失误：RUNBOOK §1.1 要求训练前验收移动类技能覆盖，实际只验证了 kick/block 三条，移动缺陷未暴露。**
3. **脚本化 advance 链**：两侧强制 advance 都远离对手（2.0→2.8-3.1m）——右前架扇区朝向下 advance 方向与接近方向错位，该测试无区分度，但说明"接近"本身是高层必须学习的非平凡行为。
4. **近距脚本打击**：两系统均为 0 伤害——伤害对站位/朝向/时机极敏感；反证训练出的 vendor 专员能命中说明其 tracker 精度足够，GenCoord 不足。
5. **倒地统计**：两侧 150 macro 内 0 次摔倒、终态骨盆 z≈0.73 —— 排除 tracker 失稳跌倒假设。
6. **镜像混乱对局**（attacker vs attacker，模拟训练生态）：GenCoord dealt 0.903/**taken 4.541** per 150 macros，约为 vendor（0.410/0.694）的 5 倍 —— **训练期高奖励（mean_reward ~1300 vs vendor ~43）来自混乱接触的幻影伤害，而非精准打击能力**。

**根因链结论：** GenCoord tracker 单 clip 指标表面合格，但打击精度与位移跟随误差在接触语义下被放大。训练期混乱对手互殴产生大量非精准接触伤害，奖励信号与"主动接近+精准命中"解耦，攻击专员学会的是等待混乱接触而非接近站桩对手。评估期训练有素的防守者不制造混乱接触，伤害归零。vendor tracker 精度高，同一训练协议下伤害来自真实命中，策略学到有效接近与打击。

### 6.3 修复方向（未实施，供决策）

1. **提高 tracker 保真度**：在生产 combat solver 物理下微调/重训复现 tracker（domain mismatch 是位移误差放大的疑似主因）；或检查复现训练数据是否覆盖快速位移类动作。
2. **训练前移动技能验收补课**：把 quick_advance/quick_retreat 的**根位移跟随比**（非 norm-return）纳入 gate 硬指标，例如 proj-ratio ≥ 0.7。
3. **训练奖励塑形**：降低混乱接触收益（如只对命中目标的精准接触计奖、或对非攻击动作窗口内的伤害打折），迫使策略学习主动接近；或加大距离惩罚/添加接近 shaping。
4. **T3 技能整段执行**（RUNBOOK 已知改进项）可能提高踢腿利用率，但对本根因（接近失败+精度不足）不是充分条件。

## 7. 风险与边界

- front_kick 是最敏感项目；即使在 compat solver 下也只以 0.0493 的退化窄边通过。
- mjlab_research 与 harness mjlab 1.6 的 physics backend 不完全相同；fixture 级推理一致不等于 rollout 完全逐点一致。
- production combat solver 与 xmlswap solver 的接触迭代口径不同，已在报告中显式区分，未修改 benchmark 生产配置。
- self-collision reward 在 combat env 无对应 sensor；验证奖励重建主要用于相对比较，正常动作中该项通常不占主导。
- **单 clip 跟踪 gate（含 compat solver）不足以预测实战打击效能**：位移跟随与打击末端精度需要专门的实战化验收指标，这是本次集成最重要的流程教训。
