# G1 Combat Actor Observation V1

> 状态：**Frozen v1 草案**  
> 标识：`g1-combat-actor-obs-v1`  
> 适用范围：`obs["actor_a"]` / `obs["actor_b"]`  
> 不适用范围：训练用 critic privileged observation

本文档冻结 G1 Combat 线上对战标准 actor 观测。任何维度、顺序、坐标系、缩放、关键点定义的变化都必须升级 observation 版本号，不能在 v1 内静默修改。

---

## 1. 设计原则

1. **单帧观测**：环境不做 history stacking，不维护 observation queue。
2. **确定性**：同一物理状态和比赛状态必须产生同一观测。
3. **标准观测无噪声**：noise、bias、delay、domain randomization 只属于训练 wrapper / training corruption，不属于本标准。
4. **双方 schema 相同**：`actor_a` 和 `actor_b` 维度、索引、语义完全一致，分别在各自 ego frame 中计算。
5. **不做镜像变换**：不进行左右镜像、yaw 镜像或动作镜像；robot_b 的观测直接在 robot_b 自身坐标系中计算。
6. **低决策负担**：本体感知优先沿用 MJLab G1 velocity actor 的定义；combat 需要的 opponent / arena / match state 在此基础上扩展。
7. **不包含足底接触力**：foot contact / foot force 可以进入 critic privileged observation，但不进入 actor standard observation。

---

## 2. 基本常量和单位

| 名称 | 值 |
|---|---:|
| observation dim | 150 |
| action dim per robot | 29 |
| initial HP | 100 |
| round duration | 30 s |
| control dt | 0.02 s |
| control frequency | 50 Hz |
| physics dt | 0.005 s |
| physics frequency | 200 Hz |
| ego-frame fall threshold | 0.30 m |

单位约定：

| 类型 | 单位 / 缩放 |
|---|---|
| 位置 | 米，raw value |
| 线速度 | m/s，raw value |
| 角速度 | rad/s，raw value |
| 关节位置 | rad，相对于 default joint pose |
| 关节速度 | rad/s，raw value |
| action | dimensionless normalized action |
| HP | 除以 initial HP 后的 `[0, 1]` |
| time | 除以 round duration 后的 `[0, 1]` |

除上述说明外，V1 不做额外的归一化、sqrt compression、log compression 或 running normalization。

---

## 3. 坐标系定义

### 3.1 世界坐标系 `W`

使用 MuJoCo world frame：

- z 轴竖直向上；
- 右手坐标系；
- 圆形场地中心位于世界 XY 平面原点 `(0, 0)`。

### 3.2 本体坐标系 `B`

`B` 是 self robot 的 `pelvis` body frame。

G1 的身体坐标约定为：

- `+x`：机器人前方；
- `+y`：机器人左方；
- `+z`：机器人上方。

该约定满足右手坐标系：`x × y = z`。

### 3.3 水平 ego 坐标系 `H`

所有 arena 和 opponent 观测都表达在 self robot 的水平 ego frame `H` 中。

`H` 的轴定义如下：

1. `z_H` 永远等于世界系竖直向上方向。
2. `x_H` 按如下规则确定：
   - 计算 self `pelvis` COM 的水平 XY 坐标 `pelvis_xy`；
   - 计算 self head center 的水平 XY 坐标 `head_xy`；
   - 令：
     ```text
     d_xy = head_xy - pelvis_xy
     ```
   - 如果：
     ```text
     ||d_xy||_2 > 0.30 m
     ```
     则认为上半身已经明显倒地/水平伸展，使用 pelvis 指向 head 的水平连线作为正方向：
     ```text
     x_H = normalize(d_xy)
     ```
   - 否则使用 pelvis body `+x` forward direction 的水平投影：
     ```text
     f_xy = horizontal_projection(R_pelvis @ [1, 0, 0])
     x_H = normalize(f_xy)
     ```
3. `y_H` 由右手坐标系约束确定：
   ```text
   y_H = z_H × x_H
   ```
   因此在正常站立时，`+y_H` 指向机器人左侧。

设 `R_WH` 的列向量为 `[x_H, y_H, z_H]` 在世界系中的表达，则任意世界系向量 `v_W` 在 `H` 中为：

```text
v_H = R_WH^T v_W
```

相对位置向量的参考原点是 self pelvis body frame origin。也就是说，所有 opponent/arena relative position 都是“目标点减 self pelvis origin”后再旋转到 `H`。

#### 数值退化情况

使用 `eps = 1e-6`：

- 如果主方向向量的水平投影长度小于 `eps`，则使用另一方向向量；
- 如果 pelvis forward 和 pelvis-to-head 方向都退化，则使用 world `+x` 作为 fallback。

该 fallback 只用于数值退化情况，不改变上述 0.30 m 规则。

#### 关于 head COM 的实现解释

G1 XML 中没有独立的 head body；head 是 `torso_link` 上的 `head_collision` 球体。因此本文档中的 “head COM / head center” 操作性地定义为 `head_collision` 的几何中心，即本文第 6.3 节定义的 head keypoint。

#### 关于 0.30 m 硬切换

`x_H` 在 pelvis-head 水平距离跨过 0.30 m 时会发生不连续切换。这是 V1 的有意设计，用于在站立和倒地状态下都给出可解释的 ego 水平方向；该行为属于 frozen contract。

---

## 4. 模块一：本体感知，97 维

前 96 维保持 MJLab G1 velocity actor 的 proprioception 顺序；`base_height` 作为第 97 维追加在最后。

| 索引 | 名称 | 维度 | 定义 |
|---|---:|---:|---|
| `[0:3]` | `base_lin_vel` | 3 | `imu_in_pelvis` site 的 velocimeter 线速度，site/body frame，m/s |
| `[3:6]` | `base_ang_vel` | 3 | `imu_in_pelvis` site 的 gyro 角速度，site/body frame，rad/s |
| `[6:9]` | `projected_gravity` | 3 | 世界重力方向投影到 pelvis body frame，无量纲 |
| `[9:38]` | `joint_pos_rel` | 29 | `joint_pos - default_joint_pos`，rad |
| `[38:67]` | `joint_vel` | 29 | 关节速度，rad/s |
| `[67:96]` | `last_applied_action` | 29 | 当前实际 latch/执行中的 normalized action |
| `[96:97]` | `base_height` | 1 | self pelvis body frame origin 的世界 z 坐标，m |

### 4.1 `base_lin_vel` 的语义

G1 XML 使用 `imu_in_pelvis` site 上的 velocimeter 作为 `imu_lin_vel`。因此该量不是纯 accelerometer 输出，而是仿真提供的 IMU-like/state-estimation-like 线速度。

V1 标准观测使用无噪声、无偏差版本。训练时可以额外注入噪声或 bias，但那不属于本 contract。

### 4.2 joint 顺序

以下顺序同时适用于 `joint_pos_rel`、`joint_vel` 和 `last_applied_action`：

| joint index | joint name |
|---:|---|
| 0 | `left_hip_pitch_joint` |
| 1 | `left_hip_roll_joint` |
| 2 | `left_hip_yaw_joint` |
| 3 | `left_knee_joint` |
| 4 | `left_ankle_pitch_joint` |
| 5 | `left_ankle_roll_joint` |
| 6 | `right_hip_pitch_joint` |
| 7 | `right_hip_roll_joint` |
| 8 | `right_hip_yaw_joint` |
| 9 | `right_knee_joint` |
| 10 | `right_ankle_pitch_joint` |
| 11 | `right_ankle_roll_joint` |
| 12 | `waist_yaw_joint` |
| 13 | `waist_roll_joint` |
| 14 | `waist_pitch_joint` |
| 15 | `left_shoulder_pitch_joint` |
| 16 | `left_shoulder_roll_joint` |
| 17 | `left_shoulder_yaw_joint` |
| 18 | `left_elbow_joint` |
| 19 | `left_wrist_roll_joint` |
| 20 | `left_wrist_pitch_joint` |
| 21 | `left_wrist_yaw_joint` |
| 22 | `right_shoulder_pitch_joint` |
| 23 | `right_shoulder_roll_joint` |
| 24 | `right_shoulder_yaw_joint` |
| 25 | `right_elbow_joint` |
| 26 | `right_wrist_roll_joint` |
| 27 | `right_wrist_pitch_joint` |
| 28 | `right_wrist_yaw_joint` |

### 4.3 `last_applied_action`

`last_applied_action` 是当前被 action pipeline latch 并实际用于 position-PD actuator target 计算的 dimensionless raw action，顺序与关节顺序一致。

它与策略动作接口处于同一 action 空间，也就是 MJLab `JointPositionAction` 在 per-joint scale 和 default-pose offset 之前的 raw action；它不是关节目标弧度，也不是 scale/offset 后的物理量。V1 不把该量定义为严格有界的 `[-1, 1]` 向量；是否存在额外 clipping 由 action spec 决定。若未来 action pipeline 引入 clipping，则该观测必须反映 clipping 后实际生效的 raw-equivalent action。

reset 时该向量初始化为零。若上层 runner 因 agent inactive、timeout 或 hold 策略复用动作，则观测必须反映实际送入环境/执行器的值，而不是策略上一次主动输出的原始值。

---

## 5. 模块二：场地位置感知，2 维

| 索引 | 名称 | 维度 | 定义 |
|---|---:|---:|---|
| `[97:99]` | `arena_center_rel_xy` | 2 | 从 self 指向场地中心的 XY 向量，在 `H` 中表达，m |

设：

- `c_W` 为场地中心世界坐标，V1 circular arena 中 XY 为 `(0, 0)`；
- `r_self_W` 为 self pelvis body frame origin 的世界位置；
- `R_WH` 为 `H` 相对世界的旋转矩阵。

则：

```text
arena_center_rel_H = R_WH^T (c_W - r_self_W)
arena_center_rel_xy = [arena_center_rel_H.x, arena_center_rel_H.y]
```

该向量表示“场地中心相对自己的方向和距离”。不包含 z 分量。

---

## 6. 模块三：对手观测，48 维

所有 opponent position/velocity/vector 都表达在 self horizontal ego frame `H` 中。

### 6.1 opponent root 和 orientation

| 索引 | 名称 | 维度 | 定义 |
|---|---:|---:|---|
| `[99:102]` | `opponent_root_rel_pos` | 3 | opponent pelvis origin 相对 self pelvis origin 的位置，在 `H` 中，m |
| `[102:105]` | `opponent_root_rel_vel` | 3 | opponent pelvis origin 相对 self pelvis origin 的线速度，在 `H` 中，m/s |
| `[105:108]` | `opponent_forward_vec` | 3 | opponent `torso_link` body `+x` 轴单位向量，在 `H` 中 |
| `[108:111]` | `opponent_up_vec` | 3 | opponent `torso_link` body `+z` 轴单位向量，在 `H` 中 |

位置定义为：

```text
opponent_root_rel_pos = R_WH^T (p_opp_pelvis_W - p_self_pelvis_W)
```

速度定义为：

```text
opponent_root_rel_vel = R_WH^T (v_opp_pelvis_W - v_self_pelvis_W)
```

其中 `v_*_W` 是相应 pelvis body frame origin 的世界系线速度。

重要：速度是**先在世界系做速度差，再旋转到 `H`**。它不是相对位置在旋转坐标系 `H` 中的时间导数，因此不会因为 self yaw 转动额外引入旋转视速度。

### 6.2 opponent keypoint 顺序

keypoint position 和 velocity 都使用以下固定顺序。这里的 left/right 是 opponent 自身 anatomical left/right，不是从 self 视角看到的左/右：

1. `head`
2. `torso`
3. `left_hand`
4. `right_hand`
5. `left_foot`
6. `right_foot`

每个 keypoint 占连续 3 维 `[x, y, z]`。

### 6.3 keypoint 物理点定义

| keypoint | parent body | body-local offset / 几何定义 |
|---|---|---|
| `head` | `torso_link` | `(0.00, 0.00, 0.43)`，`head_collision` 球体中心 |
| `torso` | `torso_link` | `(0.01, 0.00, 0.14)`，`torso_collision` capsule centerline 中点 |
| `left_hand` | `left_wrist_yaw_link` | `(0.11, -0.01, 0.00)`，`left_hand_collision` capsule centerline 中点 |
| `right_hand` | `right_wrist_yaw_link` | `(0.11, 0.01, 0.00)`，`right_hand_collision` capsule centerline 中点 |
| `left_foot` | `left_ankle_roll_link` | `(0.04, 0.00, -0.037)`，XML 已有 `left_foot` site |
| `right_foot` | `right_ankle_roll_link` | `(0.04, 0.00, -0.037)`，XML 已有 `right_foot` site |

这些点都是固定 attached 在相应 body 上的 material/reference points，不是 body COM 的泛称。

### 6.4 keypoint position

对每个 opponent keypoint `k`：

```text
p_k_rel_H = R_WH^T (p_k_W - p_self_pelvis_W)
```

其中：

- `p_k_W` 是 opponent keypoint 在世界系中的位置；
- `p_self_pelvis_W` 是 self pelvis body frame origin 的世界位置。

布局：

| 索引 | 内容 |
|---|---|
| `[111:114]` | opponent head position |
| `[114:117]` | opponent torso position |
| `[117:120]` | opponent left hand position |
| `[120:123]` | opponent right hand position |
| `[123:126]` | opponent left foot position |
| `[126:129]` | opponent right foot position |

### 6.5 keypoint velocity

对每个 opponent keypoint `k`：

```text
v_k_rel_H = R_WH^T (v_k_W - v_self_pelvis_W)
```

其中：

- `v_k_W` 是该 keypoint material point 的世界系线速度，包含所属 body 旋转带来的速度；
- `v_self_pelvis_W` 是 self pelvis body frame origin 的世界系线速度。

与 root velocity 一样，该量是先在世界系做差再旋转，不是 `H` 中相对位置的时间导数。

布局：

| 索引 | 内容 |
|---|---|
| `[129:132]` | opponent head velocity |
| `[132:135]` | opponent torso velocity |
| `[135:138]` | opponent left hand velocity |
| `[138:141]` | opponent right hand velocity |
| `[141:144]` | opponent left foot velocity |
| `[144:147]` | opponent right foot velocity |

---

## 7. 模块四：比赛状态，3 维

| 索引 | 名称 | 维度 | 定义 |
|---|---:|---:|---|
| `[147:148]` | `self_hp_norm` | 1 | `clip(self_hp / 100, 0, 1)` |
| `[148:149]` | `opponent_hp_norm` | 1 | `clip(opponent_hp / 100, 0, 1)` |
| `[149:150]` | `remaining_time_norm` | 1 | `clip(remaining_time / 30, 0, 1)` |

`remaining_time` 按控制步时间计算：

```text
elapsed_time = episode_control_step * 0.02
remaining_time = max(0, 30 - elapsed_time)
```

reset 后初始观测中：

```text
self_hp_norm = 1
opponent_hp_norm = 1
remaining_time_norm = 1
```

---

## 8. 完整 flatten layout

| slice | 维度 | 内容 |
|---|---:|---|
| `[0:3]` | 3 | `base_lin_vel` |
| `[3:6]` | 3 | `base_ang_vel` |
| `[6:9]` | 3 | `projected_gravity` |
| `[9:38]` | 29 | `joint_pos_rel` |
| `[38:67]` | 29 | `joint_vel` |
| `[67:96]` | 29 | `last_applied_action` |
| `[96:97]` | 1 | `base_height` |
| `[97:99]` | 2 | `arena_center_rel_xy` |
| `[99:102]` | 3 | `opponent_root_rel_pos` |
| `[102:105]` | 3 | `opponent_root_rel_vel` |
| `[105:108]` | 3 | `opponent_forward_vec` |
| `[108:111]` | 3 | `opponent_up_vec` |
| `[111:129]` | 18 | opponent keypoint positions |
| `[129:147]` | 18 | opponent keypoint velocities |
| `[147:148]` | 1 | `self_hp_norm` |
| `[148:149]` | 1 | `opponent_hp_norm` |
| `[149:150]` | 1 | `remaining_time_norm` |

总维度：

```text
97 + 2 + 48 + 3 = 150
```

---

## 9. reset 和时序语义

1. observation 在 reset 后立即可用；
2. observation 在每个 control step 边界更新；
3. physics substeps 不单独产生 actor observation；
4. reset 时 `last_applied_action` 为零向量；
5. 不存在 history backfill，因为 V1 不维护历史帧；
6. 策略如果需要 frame stacking、recurrence、temporal convolution 或其他时间表示，必须在 policy/adapters 内自行实现。

---

## 10. 训练噪声和 domain randomization 的边界

V1 标准观测不包含噪声、bias、delay 或随机 smoothing。

训练层可以参考 MJLab G1 velocity task 的 actor corruption 配置，例如：

| term | MJLab velocity reference noise |
|---|---|
| `base_lin_vel` | uniform `[-0.5, 0.5]` |
| `base_ang_vel` | uniform `[-0.2, 0.2]` |
| `projected_gravity` | uniform `[-0.05, 0.05]` |
| `joint_pos_rel` | uniform `[-0.01, 0.01]`，可另加 encoder bias |
| `joint_vel` | uniform `[-1.5, 1.5]` |

这些只是训练建议，不属于 `g1-combat-actor-obs-v1` 的线上标准定义。线上评估和提交策略必须能够从 noise-free V1 observation 出发自行复现其输入处理逻辑。

---

## 11. 明确不包含的内容

V1 actor observation 不包含：

- foot contact force；
- foot binary contact；
- body impact tactile；
- opponent action；
- opponent HP 以外的隐藏伤害细节；
- critic privileged state；
- observation history；
- future motion/reference information；
- 世界系绝对 yaw；
- 世界系绝对 XY 坐标。

其中“世界系绝对 XY 坐标”不直接给出，但 `arena_center_rel_xy` 在固定圆形场地中可以等价推断相对场地中心的位置。

---

## 12. critic observation 范围说明

本文档只冻结线上标准 actor observation。

`obs["critic"]` 是训练侧 privileged/global observation，不受本文维度与语义约束。critic 的具体设计、是否包含双方 contact force、伤害事件、全局 body state、对方 action 等内容后续单独定义。

---

## 13. 实现验收检查

实现后至少应满足以下检查：

1. `obs["actor_a"].shape[-1] == 150`；
2. `obs["actor_b"].shape[-1] == 150`；
3. reset 时 HP/time normalization 均为 1；
4. reset 时 `last_applied_action` 全零；
5. 所有有限状态输入产生 finite observation，无 NaN/Inf；
6. `R_WH` 是右手正交旋转矩阵，行列式为 `+1`；
7. opponent keypoint position/velocity 顺序与本文一致；
8. actor observation 不包含 foot contact force；
9. 同一 state 重复计算得到完全相同 observation；
10. `actor_a` 与 `actor_b` 使用相同 schema，但分别在各自 ego frame 中计算。
