# DAgger 蒸馏设计书（第一阶段）

> 状态：**设计定稿，待实施**（2026-12-09）
> 上游文档：`bootstrip.md`（目标）、`CPOSE_SPEC.md`（指令格式）、
> `../supermimic/usm_teacher/README.md`（teacher 资产与复现）
> 本文档把"学生训练 + teacher 标注"的回路钉到可实施精度。

## 0. 回路总览

```text
每个训练 iteration:
  1. 采样参考动作 clip + 起始帧（数据：combat-core 344 + boxing 86）
  2. 学生 rollout（在训练环境里执行学生动作，wall-clock 推进参考时钟）
  3. 逐步同步标注：
     teacher_obs  = teacher proprio(93) + dense goal window(730)
     teacher_act  = teacher_policy(teacher_obs)         # 纯 MLP，批量 trivial
     cpose_clip   = cpose_encode_window(参考窗口)         # 110 维，cpose_v2.py
     loss        += BC( student(proprio97 + cpose110), teacher_act_mapped )
  4. 混合执行：10% episode 直接执行 teacher 动作（Metatron 式冷启动，防早期
     状态分布垃圾化），比例随训练衰减
```

## 1. 已钉死的契约事实（实施前必读）

### Teacher（UniSuperMimic，runs/combat_full_001/last.pt）

| 项 | 值 | 出处 |
|---|---|---|
| 结构 | 纯 MLP [2048,1024,512,256]，无状态，z_dim=32 | ckpt config |
| proprio | **93 维**：`gravity_b(3) + base_ang_vel(3) + joint_pos_rel(29) + joint_vel(29) + last_action(29)` | mdp.py OBS_DIM |
| goal | dense stride-1，10 帧 × 73 维/帧 = 730：heading-frame 根位移+rot6d+局部速度+关节目标 | mdp.py GOAL_FRAME_DIM |
| goal 计算 | `MotionLib.goal(f, goal_frames)`，可直接 import 复用 | mdp.py:234 |
| 控制频率 | CONTROL_DT=0.02（50Hz），与 skill env 一致 | motion.py |
| 训练噪音 | proprio 加噪（gravity .05/ang_vel .2/jpos .01/jvel .5）——**标注时必须关噪**（evaluator 同款约定）| mdp.py OBS_NOISE |

**注意 teacher proprio 不含 base lin vel 和 base height**——与 skill env 的
97 维不同构，映射不是切片关系，是逐字段重建。

### 学生（要训的 CPose follower）

| 项 | 值 |
|---|---|
| 输入 | proprio 97（skill-env combat-parity）+ CPoseClip 110 = **207 维** |
| 输出 | 29 维动作，skill-env 语义：`joint_target = default + action*SCALE − encoder_bias` |
| 架构 | v1：MLP（参数量待调，目标"小"——bootstrip 动机 1）；历史堆叠留作 ablation |

## 2. 关键决策：训练环境在哪——分两步走，不一次到位

**v1（本次实施）：蒸馏回路跑在 UniSuperMimic 原生 mjwarp 环境里。**
理由：
- teacher 在该环境已验证（0.808 norm return），标注质量有保证——**先把
  "CPose 可蒸馏性"这个科学问题和"跨动力学迁移"这个工程问题解耦**；
- mjwarp 4096 env 并行已验证 8.4 it/s，迭代速度快一个数量级；
- 学生的 proprio97 可以在该环境里用同一套 `mjlab_common/proprioception.py`
  语义重算（都是 MuJoCo G1，物理量都在）——**obs 语义按 skill-env 定义，
  物理引擎先用 teacher 原生**。换言之 v1 迁移的只有物理参数，没有 obs/action 语义。

**v2（后续验证）：迁移到 mjlab skill env 精动力学重训或微调。**
mjwarp(USM) 与 mjlab(skill) 同为 MuJoCo 物理但参数有差（摩擦 0.3、
actuator/encoder-bias 冻结值）。v1 学生在 skill env 的掉幅本身就是
"动力学 gap 大小"的测量——这个数据反过来决定 v2 要不要做。

## 3. 实施清单（按依赖序）

1. **`teacher_adapter.py`**（combatbench 侧）
   - 加载 `last.pt`，重建 MLP（layout 从 ckpt config 读）；
   - 输入构造：mjwarp env 状态 → teacher proprio93 + MotionLib goal730；
   - **最快验证路径**：直接在 USM 仓库 evaluator 基础上改——它已经实现了
     "加载 ckpt + 构造输入 + 跑全 clip"，在它能跑出 0.808 的代码路径上
     注入"同时算 CPose + 记录 (obs, act) 对"即是离线蒸馏数据生成器。
2. **离线 BC 先行（决策：先离线后在线）**——用 teacher evaluator 的确定性
   rollout 产出 (proprio97, cpose110, action29) 三元组数据集，先纯监督训
   学生。**这能在写一行 RL 代码之前回答"CPose 条件映射学不学得会"**——
   如果离线 BC 都学不动，DAgger 也救不了，先查表征；学得动再进在线 DAgger
   解决协变量偏移。成本几乎为零（复用现成 evaluator），科学收益最大。
3. **在线 DAgger 回路**——mjwarp env 里学生 rollout + teacher 在线标注 +
   10% teacher 动作混合（衰减到 0）；wall-clock 参考时钟；倒地即终止。
4. **评测**——按 codec 内置的闭环/开环/构型通道划分分别报告误差；
   泛化集：从 430 clips 留出 10% 不参与训练。

## 4. 实施时要现场验证的未知点（无法纯文档确定）

- teacher action 的输出归一化语义（tanh？缩放？与 PD target 的关系）——
  读 USM env.step 动作处理链确认，映射到 skill-env 动作语义；
- mjwarp env 里重算 proprio97 需要的 base lin vel/height 是否随手可得；
- MotionLib.goal 的 `f` aux 结构在自定义 rollout 循环里怎么喂（照抄
  train_supermimic.py 的用法）。

## 5. 明确不做（v1）

- 指令噪声增广（用户决策，bootstrip 评审风险 3 遗留）；
- MaskedCPose / 稀疏化（第二阶段）；
- 跨动力学训练（v2 再说，见 §2）；
- AMass 扩库（teacher 升级路径，与蒸馏回路解耦）。
