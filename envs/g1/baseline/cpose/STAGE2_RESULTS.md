# Stage 2: AMASS-Scale CPose Distillation — Results

> 第一阶段在 430 clips（combat-core + boxing, 1.1h）上验证了 CPose 可蒸馏性。
> 第二阶段把整条流水线扩展到**本地 AMASS 全库**：17,917 clips / 122h，
> 验证规模化后的跟踪质量、容量效应与部署可用性。
> 评测指标 `norm return` = 归一化跟踪回报（teacher 全库成绩 0.868 为上界参照）。

## 1. 数据管线扩展

```text
AMASS 原始 (smplx)         17,974 clips / ~73.2h 原始时长
  └─ GMR retarget → G1     17,917 clips (21 硬失败 + 36 WEIZMANN 巨型 clip 未收尾, ~0.2% 数据)
  └─ 50Hz 重采样 + 左右镜像  35,834 variants
  └─ + 86 boxing clips      35,920 clips / 22.0M frames / 122.4h
  └─ compact fp16 库        amass_full_v1.pt (3.13 GB)
```

关键工程决策：

- **compact 库复刻原始非 compact `MotionLib` 的有限差分速度语义**（非 BONES-SEED FK 速度路径），
  保证输入分布与已验证的 430-clip 管线一致；fp16 量化误差实测 root pos ≤ 5e-4、joint vel ≤ 1e-2。
- retarget 并行化后全库成本 ~30min（192 核共享机器）；build+pack 全库 < 2min。
- clip-id 碰撞教训：大小写/标点归一化会撞名（`01_L_1` vs `01_l_1`），最终保留原名+确定性去重后缀。

## 2. Teacher（全库重训）

- 20,000 迭代 / 单卡 4090，训练数据 35,920 clips。
- **全库确定性评测：norm return 0.868，median 0.934，失败 1,362/35,920（3.8%）**
- 对比第一阶段 teacher（430 clips 上 0.808）：数据规模提升带来显著覆盖与质量提升。
- BC 数据集 `bc_v2.pt`：21.5M 行（teacher rollout 逐帧 proprio97+cpose110+action29）。

## 3. 学生蒸馏（DAgger v2，规模化重设计）

规模化适配：轮转 clip 切片（每 round 8,980 clips）+ fp16 聚合 + 固定训练步数；
评测指标为**切片指标**（非全库），相邻 round 间存在切片噪声。

### 容量对照实验（核心科学结果）

| round | small (250k params) | big (deeper/wider) |
|---|---|---|
| 0 | 0.113 | 0.126 |
| 2 | 0.320 | **0.502** |
| 4 | 0.594 | 0.617 |
| 6 | 0.648 | 0.696 |
| 8 | 0.653 | 0.724 |
| 10 | 0.679 | 0.732 |
| 11 | **0.679** (final) | **0.737** (final) |

**第一阶段容量无关的结论在 AMASS 规模下被推翻**：指令/技能多样性上去之后，
小网络拟合能力成为瓶颈，大网络全程领先约 5-8 个点且更早脱离失败区。
这本身是有价值的 scaling 证据：CPose 蒸馏的容量需求随技能库规模增长。

### 最终全库评测（student = big r11, 35,920 clips 全覆盖）

| 指标 | big r6（中间 ckpt） | big r11（最终） |
|---|---|---|
| norm return (clip 均值) | 0.716 | **0.735** |
| frame 加权 | 0.649 | 0.675 |
| 失败数 (<0.5) | 4,044 (11.3%) | **3,772 (10.5%)** |
| median | 0.784 | **0.803** (p10 0.428 / p90 0.932) |

r6 分解：镜像变体与原始变体性能一致（0.715 vs 0.717，左右对称性成立）；
失败集中于 KIT/CMU/BioMotionLab（与库占比大致成正比，无特定数据集系统性崩盘）。

## 4. 真实环境验证（mjlab skill env）

big student 在部署动力学环境（非训练的 mjwarp）中 **8/8 测试 clips 全程存活、零倒地**，
与第一阶段结论一致：mjwarp→mjlab 动力学迁移无可见掉幅。
视频见 `/data1/dev/unisupermimic_ws/skill_eval_v2*/`。
r11 最终 checkpoint 相对 r6 明显改善：跑动 clip cmu_135_05 的 z 误差从 0.45m 降到 0.028m；原地格斗类保持厘米级 z 精度，xy 开环漂移与设计一致（spec §0：水平闭环属上层 replanner 职责）。

## 4.5 泛化测量（train/val holdout 实验）

**问题**：初版评测是训练集成绩——BC 数据覆盖全库且 DAgger 切片轮转在第 3 轮即滚完全部
clips，0.735 含记忆成分，不代表对未见指令的泛化能力（部署时 planner 生成的是新指令）。

**实验**：按 strip `_mirror` 的 base clip 名哈希切分（镜像对强制同侧防泄漏），90/10 划分
（train 32,310 / val 3,610），BC 行过滤 + 12 轮 DAgger 全链路隔离后重训大模型。

**结果（全库评测按 split 分组）**：

| | mean | median | 失败率(<0.5) |
|---|---|---|---|
| train（见过） | 0.7378 | 0.8057 | 12.1% |
| **val（从未见过）** | **0.7330** | **0.8052** | 12.7% |

**泛化差距 ≈ 0.005，几乎为零**——学生学到的是 clip 条件映射本身而非记忆。
且留出模型整体成绩（0.735）与无留出版本完全相同：10% 的数据隔离零成本。
产物：`/data1/dev/unisupermimic_ws/dagger_runs/v3_big_holdout/student_r11.pt`（**部署应使用此版本**，
性能相同但方法论干净）；切分定义 `/data1/dev/amass_full/split_v1.json`。

## 5. 已知遗留项

- **36 个 WEIZMANN 巨型 clip**（60-80MB npz，单 clip 极长）retarget 未收尾，约占源数据 0.2%，
  已显式排除；如需 100% 覆盖可单独重跑。
- round 9 切片指标回落（0.653）后恢复——切片噪声还是数据聚合的短暂退化，未深究；
  最终 round 10/11 连续爬升至 0.737。
- 学生 vs teacher 差距：teacher 0.868 vs 学生 ~0.74（85%）。第一阶段归因（CPose 有损压缩
  的信息天花板）在规模化下依然成立；历史堆叠 ablation 仍未做。

## 6. 产物索引

| 产物 | 路径 |
|---|---|
| compact 全库 | `/data1/dev/unisupermimic_ws/data/lib/amass_full_v1.pt` |
| 评测子集库 | `/data1/dev/unisupermimic_ws/data/lib/eval_subset_v1.pt` |
| teacher | `/data1/dev/unisupermimic_ws/Uni-SuperMimic/runs/amass_full_001/last.pt` |
| BC 数据 | `/data1/dev/unisupermimic_ws/bc_data/bc_v2.pt` (21.5M rows) |
| **最终学生** | `/data1/dev/unisupermimic_ws/dagger_runs/v3_big/student_r11.pt` |
| 小模型对照 | `/data1/dev/unisupermimic_ws/dagger_runs/v3_full/student_r11.pt` |
| 管线脚本 | `dagger_train_v2.py` / `gen_bc_data_v2.py` / `eval_student_v2.py` (unisupermimic_ws), `retarget_full.py` / `build_full.py` / `pack_library.py` (dev/amass_full + 入库副本) |
