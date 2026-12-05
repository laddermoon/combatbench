# SMP × CombatBench G1 设计约定

> 状态：已确认方向，实现中。本文冻结用户已接受的默认决策；实施细节和验证记录见
> `SMP_IMPLEMENTATION_DETAIL.md`，完成后写 `SMP_IMPLEMENTATION_SUMMARY.md`。

## 目标

使用 RoboStriker boxing motion 数据，在 MJLab G1 单机器人 skill env 中复现 SMP：

1. 离线训练 multi-clip TinyMDM motion diffusion prior；
2. 冻结该 prior，用 ensemble SDS loss 作为 reward 训练 PPO policy；
3. RSI 作为 smoke/调试路径，GSI 作为最终完整 SMP 初始化路径。

SMP 是 distribution/style matching，不是逐帧 tracking。验收不能只看 clip completion。

## 已确认决策

- 验收边界：prior + pure-SMP policy；downstream combat/task 不在本阶段。
- actor observation：严格使用 skill env frozen 97 维本体观测。
- critic：初版与 actor 使用相同 97 维；privileged critic 只作为后续实验开关。
- 初始化：先 RSI smoke 验证链路，最终必须实现并验证 GSI。
- motion feature：按 MimicKit SMP 完整格式，不用 RoboStriker AMP 的 61 维简化格式。
- history：`num_disc_obs_steps=10`，控制频率 50 Hz。
- 坐标口径：`global_obs=False`、`root_height_obs=True`、`disc_dof_vel_obs=False`。
- key bodies：`torso_link`、左右 `wrist_yaw_link`、左右 `ankle_roll_link` 共 5 个。
- episode：初版 10s；非足端地面接触作为 early termination。足端定义为左右 `ankle_roll_link`。
- 数据：86 clips 全量等权（43 original + 43 mirror）。
- prior：unconditional multi-clip TinyMDM，50 Hz。
- 动作/物理：沿用 skill env 29 维 joint-position action，不改物理参数。

## 主要模块规划

```text
baseline/smp/
├── smp/
│   ├── motion_format.py       # npz -> MimicKit frame/pkl + dataset yaml
│   ├── kinematics.py          # G1 kinematic model / quaternion / FK utilities
│   ├── features.py            # SMP motion-feature computation + history
│   ├── motion_lib.py          # sampling kinematic motion windows
│   ├── tinymdm/               # minimal adapted TinyMDM implementation
│   ├── train_prior.py         # offline diffusion prior training
│   ├── prior.py               # frozen prior loading, normalization, ESM-SDS reward
│   ├── env_wrapper.py         # MJLab skill env SMP wrapper / reset / termination
│   └── train_policy.py        # PPO RSI/GSI training入口
├── scripts/                   # validation/render/smoke CLIs
├── configs/                   # yaml configs
├── artifacts/                 # local outputs, gitignored
└── runs/                      # training outputs, gitignored
```

## 关键 contract

### MimicKit motion frame

每帧格式：

```text
[root_pos(3), root_expmap(3), joint_dof(29)] = 35
```

其中 root 是 pelvis；G1 所有关节都是 hinge，`joint_dof` 使用 MJCF 顺序的绝对关节角，
不是 default-relative action offset。

### SMP per-frame feature

初版采用 MimicKit 语义：

```text
root_pos(3) + root_rot6d(6) + joint_rot6d(29*6)
+ key_pos(5*3) + root_lin_vel(3) + root_ang_vel(3)
= 204 dims / frame
```

10 帧 history flatten 后 diffusion input 为 2040 维。

### 四元数

- MuJoCo/MJLab 外部状态：`wxyz`。
- SMP 内部运动学统一使用 `xyzw`；转换集中在 `kinematics.py`。
- 禁止在多个模块里散落手写 quaternion reorder。

## 验收层级

1. **数据/运动学**：转换后 FK body positions 与 npz reference 对齐；渲染动作合理。
2. **prior**：diffusion loss 收敛；生成 sample 可视化不崩坏。
3. **RSI smoke**：policy rollout、SDS reward、PPO update、checkpoint/video 全链路跑通。
4. **GSI smoke/final**：diffusion sample 能转初始物理状态，policy 训练不依赖原数据。
5. **行为质量**：SMP reward/SDS loss、survival/fall rate、视频、DTW-style body position error
   和 mode diversity 综合判断，不用逐帧 completion 作为唯一标准。
