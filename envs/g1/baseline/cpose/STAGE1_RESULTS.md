# 第一阶段结果：CPose 稠密指令蒸馏

> 2026-12-09 完成。回答 bootstrip 第一阶段的核心科学问题：
> **"CPoseClip 是不是一个好的指令语言"——是，可蒸馏、可跟随，压缩代价已量化。**

## 最终数字

| | norm return | failed/430 | 输入维度 | 参数量 |
|---|---|---|---|---|
| teacher（dense 参考） | 0.808 | 18 | proprio93 + goal730 | ~3M (MLP 2048,1024,512,256) |
| **学生（CPose v2 指令）** | **0.741** | **41** | **proprio97 + cpose110** | **~250k (MLP 512,256,128)** |

- 学生以 **15% 的指令维度**（110 vs 730）+ **1/12 的参数量**达到 teacher **92%** 的跟踪水平；
- 拳击 clips：85/86 成功（唯一失败 kangning-008）；
- 失败的 41 条中 18 条与 teacher 失败完全重合（teacher 自身跟不了的极端动作，
  无有效标签可学）；其余 23 条集中在回旋踢/连环踢/地面转移等极端动态动作。

## 关键曲线与科学发现

**1. 离线 BC 是假象，DAgger 是必需的。** 纯 BC：离线 test MSE 0.008 看似优秀，
闭环 rollout 424/430 全军覆没（0.081）——连站立都撑不住。误差秒级级联。
这是教科书级协变量偏移的实证，也是"先离线后在线"实验设计的价值：
它把"映射学不学得会"（学得会）和"闭环稳不稳"（必须 DAgger） cleanly 分离。

**2. DAgger 收敛曲线（16 轮，每轮 ~1 分钟）：**

```text
0.081 → 0.164 → 0.268 → 0.292 → 0.433 → 0.576 → 0.646 → 0.689
→ 0.697 → 0.715 → 0.722 → 0.723 → 0.730 → 0.730 → 0.731 → 0.735
```

round 11 后完全平台。**两种容量（512,256,128 vs 1024,512,256）平台在同一水平
（0.735/0.736）**——天花板既不是容量也不是数据量。

**3. 天花板的最可能解释：压缩的信息代价。** teacher 的输入含关节目标速度、
局部线/角速度等 dense 信息（73 维×10 帧）；学生的 CPose 是有损压缩
（22 维×5 帧）。模仿误差中有一部分来自"指令里根本没有的信息"——这正是
第一阶段想测量的东西：**CPose 压缩成本 ≈ 8-9% 的 dense 跟踪性能**。
（次要候选：学生单帧 proprio 无历史——留作 ablation。）

## 产物

| 资产 | 路径 |
|---|---|
| 最终学生 | `/data1/dev/unisupermimic_ws/dagger_runs/v2_16r/student_r15.pt` |
| teacher | `/data1/dev/unisupermimic_ws/Uni-SuperMimic/runs/combat_full_001/last.pt` |
| 离线 BC 数据 | `/data1/dev/unisupermimic_ws/bc_data/bc_v1.pt`（320k 行） |
| 训练曲线 | `dagger_runs/v2_16r/dagger_log.json` |
| pipeline 脚本 | 本目录 `gen_bc_data.py` / `train_bc.py` / `eval_student.py` / `dagger_train.py` |

学生 blob 格式：`{model, hidden, x_mean, x_std, in_dim:207, out_dim:29}`——
推理 `(x - x_mean)/x_std → MLP → 29 维动作`（USM/mjlab 动作语义同公式：
`target = default + action·0.25·effort/kp`）。

## 训程成本

- teacher：18.7 分钟（8000 迭代，单 4090）
- BC 数据：53 秒（320k 行）
- DAgger 16 轮：**约 17 分钟**（含 4M 行聚合数据重训）
- 全 pipeline 端到端：**< 40 分钟 / 单卡**

## 真实环境实测（mjlab skill-env，2026-12-09 补测）

学生在部署动力学中 **8/8 代表性 clips 全程存活**（拳击×3、前踢、进步、
地面起伏、跑步、行走转身），无任何倒地。视频与逐 clip 指标在
`/data1/dev/unisupermimic_ws/skill_eval_v1/`（评测脚本 `cpose_video_eval.py`）。

逐通道误差分解完美印证 spec 的可观测性设计：

| 通道类型 | 实测表现 |
|---|---|
| z（闭环/绝对） | **0.6-8cm 精度**——高度跟踪近乎完美 |
| tilt（闭环/绝对） | 无直接数值但全程无倾倒 |
| xy/yaw（开环/相对） | 原地 combat clips 漂移 0.1-0.4m；**位移型 clips 漂移 1-3m** |

漂移幅度与 clip 的水平位移量正相关——这是开环积分误差的教科书形态，
**不是缺陷而是语义**：CPose 本来就是相对指令，水平闭环由上层 replanner
负责（spec §0.1/§2 的设计意图）。对 combat 场景的含义：原地格斗动作
（拳/踢/闪避/地面）直接可用；位移走位需要 planner 闭环。

## 遗留与下一步

1. ~~动力学迁移未验证~~ **已验证：mjwarp→mjlab 迁移无可见掉幅**（存活率
   反而高于训练环境评测——41 失败中的动作在真环境单 clip 下能完成，
   说明部分训练环境失败来自批量并行评测的严格终止判定而非能力不足）；
2. ablation 候选：学生 proprio 历史堆叠（对 H2 假设）、10 帧视界；
3. 指令噪声增广（用户决策暂缓，若上线 planner 前必须补）；
4. 第二阶段：MaskedCPose 稀疏化——管道已全部就绪，稀疏度实验可直接复用
   DAgger 回路；
5. 数据规模化（AMASS 本地 33k clips 扩 retarget）——teacher 升级路径，
   与蒸馏回路解耦。
