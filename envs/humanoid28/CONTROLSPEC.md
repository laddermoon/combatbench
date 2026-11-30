# Humanoid28 控制契约 (CONTROLSPEC)

## 1. 频率

| 量 | 值 |
|---|---|
| 物理频率 | 500 Hz（`dt = 0.002 s`） |
| 决策频率 | 20 Hz |
| 每 action step 物理子步 | 25 |

决策 #6：与 humanoid21 一致（**不是** MimicKit 上游的 120/30 或 240/30）。

## 2. Action 格式（决策 #4：与 MimicKit 一致）

`action` 为 28 维 float32，**弧度制 PD 位置目标**，顺序同
`Humanoid28Meta.CONTROLLED_JOINTS`（上游 XML 深度优先顺序：

```
abdomen_x/y/z, neck_x/y/z,
right_shoulder_x/y/z, right_elbow,
left_shoulder_x/y/z, left_elbow,
right_hip_x/y/z, right_knee, right_ankle_x/y/z,
left_hip_x/y/z, left_knee, left_ankle_x/y/z
```

**没有归一化层**：`action[i] = 0.5` 就是目标角度 0.5 rad。
因此 `np.zeros(28)` 不是"中立动作"，而是"T-pose 手臂侧平举"目标；
保持 reset 姿态应使用 `get_action()` 的当前值。

## 3. Action Bounds（MimicKit 语义，决策 #4）

输入逐关节裁剪到 bounds。bounds 不是机械限位，而是 MimicKit 的扩展限位
（`char_env.py` 同款公式）：

- **单曲柄组**（elbow、knee）：以机械中点为中心，半幅 × **1.4**
- **多自由度组**（abdomen xyz、neck xyz、shoulder xyz、hip xyz、ankle xyz）：
  取组内最大绝对机械限位 `maxabs`，对称扩展为 ±**1.2** × maxabs

精确数值见 `robot_actuation.json` 与 `meta.compute_action_bounds()`，
测试中有手算对照（`test_action_bounds_mimickit_exact`）。

后果：PD 目标**可以超出机械限位**——这是 MimicKit 刻意设计，使关节贴近
限位时仍能输出满力矩。

## 4. PD 控制律（决策 #5：与 MimicKit 一致；2026-11-30 阻尼拆分修复）

每个物理子步、每个关节，总扭矩与上游一致，但**经两条积分通道施加**：

```
ctrl 通道（显式）：  tau_pos = kp * (target_pos − q)
                     tau_pos = clamp(tau_pos, −gear, +gear)
                     ctrl    = tau_pos / gear  (写入 actuator ctrl，ctrlrange = ±1)

XML damping 通道（隐式）：qfrc = −kd * qd
                     由 MuJoCo 对 dof_damping 隐式积分，无条件稳定
```

- `kp` = 上游 XML `stiffness` 属性值（XML 中已清零，由 ctrl 施加）
- `kd` = 上游 XML `damping` 属性值（**保留在 XML joint damping 中**）
- 扭矩上限 = 上游 motor `gear`（abdomen/hip 200, knee 150, ankle 90,
  shoulder 100, elbow 70, neck 50 Nm）

**为什么拆分**（见 `review.md`）：上游 Isaac Gym 在引擎内部隐式求解 PD，
不存在显式失稳。MuJoCo 中若把 `−kd·qd` 经 ctrl 显式施加，对积分器是
纯显式欧拉，稳定条件 `kd·dt/I < 2` 在小惯量关节上不成立（踝/肘
kd=30-40、armature 0.01-0.02 → kd·dt/I 高达 8），伺服从浮点噪声自激
（零重力平衡点 0.5s 内 qvel 达 13 rad/s；回归测试
`test_zero_gravity_servo_stability`）。`−kd·qd` 与被动关节阻尼数学上
无法区分，留在 XML 即为正确语义且隐式积分无条件稳定。欠饱和区总扭矩
与上游 `pd_explicit` 完全一致；差异仅在饱和时 kd 分量不过钳制
（占比小，且物理上 back-EMF 阻尼本不受饱和限制）。

KP/KD/gear 是机器人固化的内在物理属性，不作为策略层可调参数暴露。

## 4.1 归一化动作模式（可选，`normalize_actions=True`）

构造参数 `normalize_actions: bool = False`（默认关=弧度制，行为与上述完全一致）。
开启后动作输入语义变为 [-1,1] 归一化，由仿真器在输入边界映射为弧度目标：

```
输入:      a ∈ [-1, 1]（超出者裁剪到 ±1）
target = a × scale_eff + reference
reference = (lower + upper) / 2   # 机械限位中点（纯几何，无业务语义）
scale     = (upper − lower) / 2   # 机械限位半长
scale_eff = scale × alpha
alpha     = 1 + β × gear / (kp × scale)，β 固定 1.0（target_beta 内嵌）
```

**target_beta 的作用**：若 action=±1 映射目标恰好等于限位，关节贴上限位后
PD 误差为零、力矩消失，压不住边界。alpha 按"满力矩所需的额外角度"
（gear/(kp×scale)）精确扩展目标范围，使 action=±1 时关节在限位边界仍可
输出满力矩。公式移植自 humanoid21（其 meta.py 中有完整推导）。

**设计约束**：reference 刻意取限位中点而非站姿——仿真器层不引入业务语义
（用户决策 2026-11-30）。由此肩部零动作对应 +0.262 rad（接近平举而非垂下），
"零输出=什么姿态"是策略层的问题，不在此层解决。

**与弧度模式的关系**：内部 `_target_pos` 始终以弧度存储，PD/阻尼/频率
语义两模式完全一致；归一化只是输入适配层。`action_low/high`（MimicKit
扩展限位裁剪）仅弧度模式生效，归一化模式裁剪在 ±1。

## 5. 接触（决策 #7 的落地解释）

- 机器人 geom `condim=3`（带摩擦；上游 XML 字面 `condim=1` 在 Isaac Gym
  语义下并不表示无摩擦——Isaac Gym 接触始终带摩擦，MuJoCo 字面复制会得到
  错误的无摩擦机器人间接触）
- friction/solimp/solref 照抄上游 XML 原值（`1.0 0.05 0.05`,
  solimp `.9 .99 .003`, solref `.015 1`）
- 地面为 MuJoCo 平面，接触参数同上
