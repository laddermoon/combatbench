# CPose 可跟踪性快速验证 — 任务书

> 日期：2026-12-10 · 状态：**已完成首轮验证（2026-12-08）** — 结果见 `CPOSE_RESULTS.md`
>
> 上游上下文：`/data1/mono/things/combatbench-research/learn/agentlearn/cpose/bootstrip.md`
> CPose 协议定义：`/data1/mono/things/combatbench/point5/CPose.md`、`point5/cpose.py`
> CPose 稀疏表示评估：`/data1/mono/things/combatbench/point5/CPose_SPARSE_REVIEW.md`
> 本目录复现报告：`REPRO_SUMMARY.md`（正确路径 + 踩坑，**必读**）

## 一、任务目标

验证 **CPose 作为稀疏目标输入能否驱动 motion tracking**：

```text
输入：当前本体感知（proprio history）+ 未来意图 CPoseClip
输出：29 维关节 action
评判：与 dense reference 输入的 tracker 对比 success / completion
```

**这不是**要做 CPose→Pose 反解，也不是要验证 CPose 能否完整重建 dense motion。
验证的问题只有一个：**CPoseClip 携带的信息量，是否足以让（已具备运动能力的）
shared decoder 产生正确的跟踪动作。**

## 二、关键架构事实（先读，能省大量时间）

本端口的 SuperMimic 复现**已经具备**所需的全部结构，不需要新发明训练机制：

### 1. dense tracker 已收敛

- boxing 86 clips：eval **86/86 success、completion 100%**（`runs/full86_warmstart/`）
- AMASS 344 clips：331-334/344 success（`runs/amass_full344/`）
- 有现成 warm-start checkpoint：`runs/full86_warmstart/last.pt` / `policy_best.pt`

### 2. actor 本身就是 encoder-decoder 结构

`vendor/supermimic_mjlab/src/tasks/supermimic/models/policy.py` 的 `MotionActor`：

```text
encoder: dense reference features (730 = 10帧 × 73) → MLP → 32 维 tanh latent
decoder: (32 latent + 10×97 proprio history) → MLP → 29 维 action
```

`encode_motion(goal)` / `decode(history, latent)` 是公开分离的接口。

### 3. 已有"替代接口蒸馏"的完整先例：velocity 任务

`models/velocity_policy.py` + `rl/velocity_training.py` 就是本任务的模板：

- `VelocityEncoder`：(command) → 32 维 latent，**复用 motion actor 的 decoder**；
- 训练信号有两路（`velocity_training.py` ~316/~372 行附近）：
  - **latent BC**：`target = actor.encode_motion(dense_goal)`（冻结 actor），
    `loss = (latent_velocity - target)²` —— 接口向 dense anchor 对齐；
  - **end-task BPTT**：经冻结 world model 想象 rollout 直接优化任务 reward。
- 分阶段：`warmup`（latent BC 为主）→ `joint`（BPTT + BC 联合）。

**CPose 任务 = 把 VelocityEncoder 换成 CPoseEncoder，其余照抄。** 不需要实现 DAgger，
不需要写 rollout collection / teacher query 管线——latent BC + BPTT 已经更强且更短。

### 4. 数据已是理想形态

`data/motions/boxing_20251226/kangning-*.npz`（86 clips，50fps）：

```text
joint_pos (T,29), joint_vel (T,29)
body_pos_w (T,30,3), body_quat_w (T,30,4)   ← 30 个 body 的世界系位姿
body_lin_vel_w / body_ang_vel_w (T,30,3)
body_names: pelvis, hip_pitch/roll/yaw, knee, ankle_pitch/roll,
            waist_*, torso_link, shoulder_pitch/roll/yaw, elbow, wrist_*
            （左右对称，全部齐全——CPose 提取不需要额外 FK）
```

### 5. reference window 机制

`env.py` 通过 `library.get_future(motion_id, frame_id, future_length=10)` 取
未来 10 帧 reference。dense features 以**首帧 root yaw 系** canonicalize
（`reference_features()` in policy.py）。CPoseClip 必须复用同一个 window/锚定机制，
保证 dense 与 CPose 输入逐帧对齐、可公平对比。

### 6. 运维要点（来自 REPRO_SUMMARY，违反会浪费时间）

- 训练在本目录专用 venv：`/tmp/supermimic_mjlab/.venv`（不存在则按 REPRO 重建）
- canonical 配置需 ~20.5GB 显存，起 run 前查 `nvidia-smi` 选空卡
- 训练 stdout 进 `<run>/simulator.log`，不在终端
- **冷启动发散是随机事件**（非接线 bug）——必须走 warm-start 路径，不要冷启动
- 跨 checkpoint 续训用 `SM_INIT_FROM=<ckpt>` 环境变量（绕过 resume 一致性检查）
- 改 vendored submodule 是禁区，一切注入走 `sm_port/` 模块级 patch

## 三、总体方案

```text
阶段0  CPose 前向提取器（dense reference → CPoseClip）+ sanity 检验
阶段1  信息充分性离线探针（便宜，先量化欠定程度）
阶段2  CPoseEncoder 接口训练（latent BC + BPTT，warm-start）
阶段3  对照评估 + 失败归因
```

每个阶段有明确的通过/终止标准。**任何阶段不达标就先停下来分析，不要硬推下一阶段。**

## 四、阶段 0：CPose 前向提取器

### 要做的

新建 `sm_port/cpose.py`，实现纯 torch 可批量函数：

```python
def cpose_features(reference: dict[str, Tensor]) -> Tensor:
    """reference: library.get_future() 的返回（10 帧窗口的 body_pos_w/quat_w 等）
    返回: (..., 10, CPOSE_DIM) 的 CPoseClip 特征"""
```

每帧字段（严格按 `point5/CPose.md` 协议语义）：

| 字段 | 计算 | 维度 |
|---|---|---|
| pelvis_pos_rel | pelvis 位置，相对窗口**首帧** pelvis yaw 系（与 dense reference 同一锚定） | 3 |
| pelvis_pry | pelvis 姿态，相对首帧 yaw 系的 pitch-roll-yaw | 3 |
| torso_pry | torso 相对 pelvis 的姿态（`R_rel = R_pelvis⁻¹ R_torso`） | 3 |
| hand_vec ×2 | （手端点 − 肩旋转中心）在 **torso 系**下，÷ LMax_arm | 6 |
| ankle_vec ×2 | （踝端点 − 髋旋转中心）在 **pelvis 系**下，÷ LMax_leg | 6 |

合计 **21 维/帧，10 帧 = 210 维**（对比 dense goal 730 维）。

实现要点：

- 端点/中心的第一版近似（固定 offset 没关系，全网一致即可）：
  - 手端点 = `wrist_yaw_link` 位置；肩中心 = `shoulder_roll_link` 位置
  - 踝端点 = `ankle_roll_link` 位置；髋中心 = `hip_roll_link` 位置
- LMax_arm / LMax_leg：取**全集数据上的最大 limb vector 模长**作为归一化常数
  （常数本身不影响信息量，只要固定）；写进 manifest 或单独 json
- body 索引从 npz 的 `body_names` 解析，**不要硬编码序号**
- pry 转换用 `point5/cpose.py` 的同一约定（`R = Rz·Ry·Rx`，pry=(pitch,roll,yaw)），
  把该文件的相关纯函数拷进 `sm_port/cpose.py`（不要跨 repo import）
- yaw wrap：pry 解算后相对首帧 yaw，保证窗口内连续即可，允许 ±π 边界存在
  （普通 boxing/locomotion 不会撞 gimbal lock，这不是本轮要验证的变量）

### 验收

写一个 `scripts/check_cpose.py` 或 pytest：

1. 对 kangning-001 全帧提取：无 NaN/Inf；limb 伸展度 |v| ∈ (0, 1.05]（允许少量超 1 的标定误差）
2. 时间连续性：相邻帧每个字段的差分有界（无因 yaw wrap 产生的跳变，除合理 ±2π 边界）
3. 镜像一致性：`kangning-001.npz` 与 `kangning-001_mirror.npz` 提取结果的左右对称关系符合预期
4. 可视化抽查（matplotlib 3D 或投影曲线即可，不用渲染视频）：
   - 一条 clip 的 pelvis xy 轨迹、双手/双踝在 torso/pelvis 系的轨迹曲线
   - 人眼确认与动作语义一致（出拳时手 vec 前伸、踢腿时踝 vec 前伸）

**终止标准**：提取器本身有系统性错误（坐标系错、左右混、尺度错）时必须先修，
否则后面所有实验无效。

## 五、阶段 1：信息充分性离线探针

### 要做的

新建 `scripts/probe_cpose.py`，只做数据分析，不训练 policy：

**1. 最近邻歧义测试**（核心指标）

```text
对全 86 clips 提取逐帧 CPose（21 维，z-score 归一化）
随机抽 1000 个 query 帧，在排除同 clip ±2s 的范围内找 CPose 空间最近邻
测量最近邻对在 dense 空间的发散度：
  - joint_pos L2（全部 29 维）
  - 分解：ankle 两关节、hip_yaw、wrist 各关节的单独贡献
  - root 线速度/角速度差
对比基线：随机帧对的同样统计
```

**2. 重建探针**（辅助）

小 MLP（210 → 512 → 512 → 290）：CPoseClip → 窗口中间帧的 joint_pos(29)。
报 per-joint 误差，重点看 ankle_pitch/roll、hip_yaw 是否显著差于其他关节。

### 验收（判断标准，不是硬性数字门槛）

- 输出一张表：哪些 dense 维度在 CPose 近邻下仍然高度发散
- **预期**（来自 CPose_SPARSE_REVIEW 的先验）：ankle/hip_yaw/wrist 欠定最严重
- 这一步的意义是**建立解释基线**：阶段 3 如果 CPose 跟踪在转身/踢腿上失败，
  可以回到这张表对照归因
- 如果近邻歧义测试显示**全身关节都高度欠定**（不止踝/腕），说明 CPose 提取器
  很可能有 bug，回阶段 0 检查

## 六、阶段 2：CPoseEncoder 接口训练

### 要做的

**1. 模型**（`sm_port/cpose_policy.py`，以 `velocity_policy.py` 为模板）

```python
class CPoseEncoder(nn.Module):
    # 输入: 210 维 CPoseClip（flatten 后的 10×21）
    # 输出: 32 维 tanh latent —— 与 motion encoder 同一 latent 空间
    # 结构: mlp(210, (512, 512, 256), 32)，对标 velocity encoder 量级
    # ⚠️ 不混入 proprio history —— 保持与 motion encoder 同构
    #   （velocity encoder 混 history 是因为 3 维命令本身不含运动相信息；
    #     CPoseClip 与 dense goal 同为纯意图通道，对比必须同构）

class CPoseActor(nn.Module):
    # 复用 motion actor 的 decoder/obs_norm/observation_scale/default_q
    # forward(history, cpose_clip) —— 与 VelocityActor 同模式
```

**2. 训练**（`scripts/train_cpose.py`，以 `rl/velocity_training.py` 为模板，
通过 `sm_port` patch 注入，不改 vendored 代码）

训练信号照抄 velocity 的两路：

```text
latent BC : target = actor.encode_motion(dense_goal_730)   [冻结 actor]
            loss_bc = ‖cpose_encoder(cpose_clip) − target‖²
BPTT      : 冻结 world/critic，imagination rollout 直接优化 tracking reward
```

- **warm-start**：`SM_INIT_FROM=runs/full86_warmstart/last.pt` 加载
  world/actor/critic——dense motor prior 直接就位，避免冷启动发散
- 数据：boxing 86 clips 全集（`data/motions/boxing_20251226/manifest.json`）
- 超参以 velocity 训练配置为基线；encoder lr 可与 velocity 相同
- 分两个阶段（mirror velocity 的 warmup→joint）：
  - warmup：纯 latent BC，冻结 actor/world，~200 iter 或 loss 平台
  - joint：latent BC + BPTT 联合；**decoder 是否冻结作为一个显式实验变量**
    （见下面实验矩阵）

**3. CPoseClip 的训练时供给**

关键工程点：训练循环里 reference dict 已经在 GPU 上逐 batch 取出
（`get_future` 路径），CPose 提取必须在同一管线内完成：

- 方案 A（推荐）：clip 加载时**离线预算**每帧 CPose，存成
  `(T, 21)` tensor 注册进 motion library 旁边的并行结构，batch 索引与
  `get_future` 用同一 frame_id 逻辑取窗口
- 方案 B：batch 内在线提取（`cpose_features` 本身可微可批量，10 帧直接算）
- 先用 B 冒烟（简单正确），有性能问题再切 A

### 实验矩阵（最小集）

| run | decoder | 目的 |
|---|---|---|
| c1 | 冻结 | **主实验**：严格验证"CPose→已有 motor prior"的信息充分性 |
| c2 | 解冻 | 上限参照：CPose 接口在允许 co-adapt 时能到哪 |

对照组（已有，无需重训）：

- dense oracle：`runs/full86_warmstart` 的 86/86 eval 数字
- 若需同 run 内对照，可在 eval 时直接用 motion encoder 路径测 dense

### 验收（训练过程）

1. warmup 阶段 latent BC loss 显著下降并进入平台（loss 曲面本身不作为成功标准，
  但不降说明管线接线错误）
2. joint 阶段想象 rollout 不爆炸（imagined qd 有界、survival 不崩）——
   冷启动发散的那些教训全部适用：一旦发散，查 REPRO_SUMMARY 第三节
3. 训练 reward（real_reward/step）持续爬升

## 七、阶段 3：对照评估与失败归因

### 要做的

复用现有 eval 管线（`rl/evaluation.py` / `scripts/play_tracking.py` 的
playback 模式），对 **每一个 clip** 分别用两种接口评估：

```text
dense 输入: actor.encode_motion(dense_goal) → decode
cpose 输入: cpose_encoder(cpose_clip)      → decode
```

指标（与 REPRO 相同定义）：success（是/否）、completion（百分比）、
逐 clip 明细表。

**负对照（必做）**：把 CPoseClip 在 batch 内随机 shuffle（错配意图）或置零，
eval completion 应显著崩坏。若 shuffle 后 completion 仍然很高，说明 policy
根本没在用意图输入（靠 proprio 周期先验混），实验无效，需排查。

### 最终验收矩阵

| 结果 | 判定 | 结论 |
|---|---|---|
| c1(冻结) success ≥ 90% clips 且 completion 与 dense 差距 < 10pt | **强通过** | CPose 信息量足以驱动已有 motor prior，sparse 表示路线成立 |
| c1 不达但 c2(解冻) 接近 dense | 弱通过 | CPose 可做接口但需要 co-adapt；蒸馏已有 tracker 的严格路径受限 |
| walk/punch 类好、转身/踢腿/快速移动差，且与阶段 1 歧义表对应 | **预期内的部分通过** | CPose 缺 ankle/hip_yaw 信息被证实 → 为 CPose-T 扩展（加 foot orientation 等）提供定量依据 |
| 简单动作也明显差，且 shuffle 对照正常 | 不通过 | 当前 CPose 不适合作为 tracking 稀疏表示 |
| dense oracle 复测达不到 86/86 | 实验无效 | 环境/checkpoint 出问题，先修复基线 |

### 交付物

1. `CPOSE_RESULTS.md`：对照表（dense/c1/c2/shuffle × 86 clips）、
   逐 clip 明细、与阶段 1 歧义分析的归因对照、结论（上述矩阵哪一档）
2. `runs/cpose_*/`：训练 run（ckpt + eval metrics）
3. 代表视频：CPose 跟踪成功/失败各 3-5 条（playback 模式，
   `MUJOCO_GL=egl ... --viewer none --video`，参照 REPRO_SUMMARY 第 4 节）
4. 更新本任务书的状态标记

## 八、明确不要做的事

1. **不要做 CPose→Pose/IK 反解**——跟踪 reward 由 dense reference 直接给，
   不需要重建全身位姿
2. **不要冷启动训练**——一律 warm-start，发散教训见 REPRO_SUMMARY
3. **不要改 vendored `supermimic_mjlab/`**——一切走 `sm_port/` patch
4. **不要第一版就加 foot orientation / contact 等扩展通道**——本轮验证的是
   **当前定义的 CPose**；扩展属于下一轮（CPose-T）且需要本轮结果做依据
5. **不要混入 proprio history 进 encoder**——破坏与 dense encoder 的同构对比
6. **不要换数据/换机器人**——就用 boxing 86 clips + asset-zoo G1，
   dense 基线数字已就位，变量最少

## 九、风险预案

| 风险 | 预案 |
|---|---|
| warm-start 后 BPTT 仍发散 | 按 REPRO：先 wm/actor 全冻结只训 encoder（纯 BC+冻结 decoder 的想象微调），再逐步解冻 |
| latent BC loss 降但 eval 不动 | 检查 CPoseClip 窗口对齐是否错位（off-by-one frame 是最高发 bug）——用 dense/cpose 同帧可视化对齐验证 |
| shuffle 负对照不崩 | policy 忽视意图通道 → 检查 decoder 输入拼接、latent 是否真进 forward |
| completion 全面中等偏差但无规律 | 先怀疑 pry 的 yaw wrap  discontinuity 污染输入，可换 6D rotation 做对照变体（记录为偏差项） |
| 显存不足 | num-envs 1024→512，wm/policy batch 等比缩，但**不要**动 amp/lr 等 canonical 面（REPRO 教训：debug 配置结论无效） |

## 十、参考文件清单

| 文件 | 作用 |
|---|---|
| `REPRO_SUMMARY.md` | 训练/运维正确路径与全部踩坑（必读） |
| `vendor/.../models/policy.py` | MotionActor encoder/decoder 结构 |
| `vendor/.../models/velocity_policy.py` | 替代接口 actor 的模板 |
| `vendor/.../rl/velocity_training.py` | latent BC + BPTT 分阶段训练模板 |
| `vendor/.../models/policy.py::reference_features` | dense 参考特征的锚定/canonicalize 约定 |
| `sm_port/patches.py` | 模块级注入的模式 |
| `/data1/mono/things/combatbench/point5/cpose.py` | CPose 协议纯函数（pry 约定） |
| `/data1/mono/things/combatbench/point5/CPose_SPARSE_REVIEW.md` | 欠定先验与外部竞品对照 |
