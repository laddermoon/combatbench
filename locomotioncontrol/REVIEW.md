# Controller-under-Combat PoC 全程 Review

> 本文是对整个任务的复盘：任务理解、中间决策、做过的事情、遇到的问题与最终结果。
> 结果数据见 `RESULTS.md`，踩坑速查见 `SUMMARY.md`，逐条行动流水见 `LOG_DETAIL.md`。

## 1. 对任务的理解

任务书（`任务书.md`）要回答的核心问题是：

> **"同一套脚本战术 + 不同控制器"的对抗评测，能否稳定、可复现地区分控制器的优劣？**

这是平台设想的"第二把尺子"：第一把尺子（MotionChallenge 式的 MPJPE 跟踪误差）量不出受击稳定性、中途切换响应、闭环对抗可靠性。平台希望的形态是——全身控制器团队提交控制器，平台用标准脚本驱动它在双 G1 擂台上对打，给出排名和抗冲击指标，提交方不需要懂拳击。

我对任务的几点关键解读：

1. **这不是一个"赢"的任务，是一个"尺子有效性"的任务。** 战术不追求聪明，控制器不追求最强，追求的是一个被故意劣化的控制器（C-weak）能被稳定排到原版之后（A3）。A3 是整个 PoC 的核心：尺子连"故意变差的控制器"都排不出来，其余结果毫无意义。
2. **硬约束划定了合法操作空间**：不能改 env contract（200Hz/50Hz/30s/HP 语义）、不能训练任何东西、双方必须同脚本同 seed 集、fail loud 禁止静默回退。这意味着很多"让结果变好看"的诱惑性操作（改伤害规则、调脚本帮站立方、挑有利的统计方法）都是明确禁止或必须拒绝的。
3. **迁移链路上的每一步都要可归因**：外部控制器必须先在其原生评测复现、再进我们的环境，每次只改一个变量，把"控制器差"和"迁移差"区分开。
4. **诚实的阴性结果也是合法交付。** 任务书把"发现规则明显被钻空子时记录现象即可"列为非目标事项中的责任，说明出题者预见到了规则可能被钻空子——事实上这正是最终结论的核心。

最终交付对照：A1 准入 ✅、A2 联赛 ✅、A3 **严格门槛 FAIL（排序一致性 PASS）**、A4 robustness card ✅、A5 一键复现 ✅、A6 视频 ✅。

## 2. 系统构成与做的事情

```
locomotioncontrol/
├── harness/            # 控制器 adapter、参考动作流、脚本战术、联赛/测试 runner、统计
│   ├── controllers/    # supermimic(C0) / holomotion(C1) / degraded(C-weak)
│   ├── motion.py       # 参考动作流：clip 加载、重新锚定到当前 root、朝向对手
│   ├── scripted.py     # 脚本状态机：guard/advance/retreat/jab/cross
│   ├── combat_runner.py# 单回合执行 + 轨迹/视频/replay 记录
│   ├── league.py       # round-robin 联赛，SeedSequence 派生 seed，append/offset/cross-only
│   ├── admission.py    # 准入门：10 段拳击 clip 跟踪 completion≥0.8
│   ├── robustness.py   # T1 推力 / T2 受击 / T3 切换 / T4 打靶
│   └── stats.py        # Bradley-Terry + stratified bootstrap
├── configs/            # primitives.yaml / robustness.yaml / experiment.yaml（全部参数在案）
├── scripts/            # 各 runner CLI + generate_results.py + recompute_league_stats.py
├── reproduce.sh        # 一键复现（A5）
└── runs/               # gitignored：480+ 回合轨迹、视频、统计
```

三个参评控制器：

- **C0**：本仓库 SuperMimic（拳击 86/86 native），零接入成本锚点；
- **C1**：HoloMotion v2.0.0 外部开源控制器，走 MotionChallenge adapter（sha256 pin 权重，本地转换 ONNX）；
- **C-weak**：C0 + 40ms 状态延迟 + 动作噪声 σ=0.01，仅用于 A3 有效性检验。

做的主要事情（按时间线）：

1. 搭建 harness：控制器无关接口定为**参考动作流**（G1 关节角+根位姿逐帧参考），harness 负责转换成各控制器自己的观测格式——这是所有 tracker 的最大公约数。
2. 从 RoboStriker 拳击数据切出脚本 clip 库，实现状态机战术与"每 clip 重新锚定"。
3. 接入 C0、修通脚本交战、跑准入；接入 C1（HoloMotion），核对原生证据；构造 C-weak。
4. 跑两个独立 seed 的 round-robin 联赛（先 20 rounds/pair，后扩展 cross-pair 到 60）。
5. 设计并迭代 T1-T4 robustness card，三控制器全部完成。
6. sigma 标定实验、replay audit、grounded-press 战术 pilot（否定）、样本量 power 分析。
7. 生成对比视频面板、RESULTS.md 动态报告、reproduce.sh，最终提交。

## 3. 关键中间决策与其理由

### 3.1 脚本战术：攻击距离 0.85m + 平面位移筛选 clip

**问题**：最初版本所有回合都是 100/100 HP 平局——双方距离越拉越大，根本打不到。
**原因**：任意切的 clip 带有很大的预旋转 root yaw/横向位移，重新锚定后参考反而把机器人带离对手。
**决策**：按初始 root yaw 坐标系下的平面位移筛选 clip 切片，攻击阈值定为 `attack_range_m=0.85`，出拳后接 retreat。验证标准是 smoke 回合必须出现非零 hit（最终 500 步 14 次有效命中）。这是"先让尺子能测量，再谈测量谁"的顺序。

### 3.2 准入 clip 集用 kangning-013 替换 kangning-008

`kangning-008` 有 1544 帧，超过固定 30s round 的 1500 控制步——它造成的 timeout 不是控制器失败而是 clip 不适配。换成不超过 round 长度的 clip，保证准入失败可归因于控制器。

### 3.3 Self-play 不进 BT/bootstrap

自我对战是对称的，不携带任何相对强度信息，却会稀释 bootstrap 的有效样本。决策：self-play 只作为"对称性诊断参照"跑前 20 轮满足任务书"含自己对自己作参照"的要求，BT 与 bootstrap 只用 cross-pair，且 bootstrap 按 pair 分层重采样。附带发现：c1-vs-c1 的 self-play 胜负并不恒定，说明回合差异主要来自 GPU 数值非确定性而非 seed（env reset 本身无随机化）——这成为报告 caveat。

### 3.4 C-weak 的 σ 标定：0.05 → 0.01（本任务最重要的单点决策之一）

初始 C-weak 用 σ=0.05。T4 打靶时它打出 64.4 次命中、damage≈1.0——比 C0/C1 还"能打"。replay 显示这是**噪声主导的随机挥舞**（noise-dominated flailing），不是"稳定性变差的控制器"，而是"随机动作恰好也能得分"的怪物。用它做 A3 对照，即使排名降低也无法归因于"质量劣化"。
做了 sigma probe：σ=0.0 vs σ=0.01 的准入几乎相同（mean completion ≈0.387），说明**准入失败主要由 40ms 延迟本身驱动**，噪声可以调小而不损失对照有效性。最终定 σ=0.01：T4 降到 22.8 hits / damage 0.290，仍然是"明显变差但可辨识为同一个控制器"的劣化形态。旧 σ=0.05 结果全部归档、联赛重跑。这个决策的代价是大量重算，但对照 validity 是 A3 的前提。

### 3.5 拒绝 grounded-press 战术修正（阴性实验，已归档）

Replay audit 发现 C-weak 在部分回合 81-94% 时间 root height <0.45m（半倒地），却仍靠地面接触得分赢球——因为规则不惩罚倒地、KO 只看 HP≤0。曾 pilot"对手相对变低则 advance/press"的脚本修正，结果把双方拖入更多地面缠斗、hit count 飙到数百、胜负更不稳定。**决策：拒绝采用**，理由有二：(1) 效果本身更差；(2) 更重要的是——脚本必须对所有控制器完全一致且固定，针对"倒地对手"加逻辑本质上是 exploit 规则漏洞而非测量控制器质量，会让尺子本身变成被钻空子的共谋。这个现象按任务书要求作为规则漏洞记录在案（RESULTS 三大障碍 #3）。

### 3.6 样本量决策：cross-pair 扩到 60 rounds（pre-registered power 决策）

首轮 20 rounds/pair 时 C0/C-weak 的 bootstrap CI 重叠。分析 log-strength-ratio 的 SE（≈0.34-0.39）与 mean（≈0.40-0.44）后判断 40 轮功效不足，**在看到任何 extension 结果之前**预先决定扩到 60 rounds/pair，并写进 LOG。这是为了避开 optional stopping 的统计陷阱：先定样本量、再看结果、不再改变脚本/对照/统计方法。最终 60 轮仍未分离——但这是 pre-registered 的诚实阴性，不是钓鱼。

### 3.7 统计方法冻结：分层 bootstrap + marginal CI 非重叠

任务书 A3 原文要求"置信区间不重叠"。用最严格的字面解释：marginal bootstrap CI。知道这比 ratio-level 检验保守得多（效率上等价于把 SE 放大 √2 倍），但**没有为了通过门槛而换更宽松的检验**——那属于 post-hoc 挑统计方法。报告的结论段按数据自动生成（generate_results.py 里三分支逻辑），排除了手写结论的 temptation。

### 3.8 T2/T4 重设计：测试必须测到东西

初版 T2/T4 全部零命中——排查发现 rollout 内部二次 reset 把预放置的近距离对手冲掉了；修好后又发现 T2 中完美护架会把所有攻击挡在非计分 geom 上（guard blocking）。决策：T2 改为受测控制器执行 advance 参考、攻击方固定 C0 标准 attacker；T4 用 passive zero-action 假人。教训：**一个全零或全满的测试没有信息量，指标设计必须先验证动态范围**。

### 3.9 并行 batch 的目录隔离

60 轮扩展拆成 offset-20 / offset-40 两个并行 batch 时，offset-40 写到独立目录（`*_b40`）再按 round_index 合并——因为两个进程同时 append 同一个 rounds.json 会互相覆盖（读后写竞态）。reproduce.sh 里则用串行单目录设计，复现路径更简单且无竞态。

## 4. 遇到的主要问题

| 问题 | 性质 | 处理 |
|---|---|---|
| 脚本 clip 漂移导致全场 0 伤害平局 | 测量无效 | 位移筛选+重新锚定+0.85m 阈值 |
| kangning-008 超长导致假准入失败 | 归因错误 | 换 clip |
| self-play 稀释 bootstrap | 统计效率 | 排除出 BT/bootstrap |
| σ=0.05 噪声变随机攻击放大器 | 对照 validity | 标定到 σ=0.01，全部重跑 |
| 倒地无惩罚+地面计分被钻空子 | **规则漏洞（核心发现）** | 不修补（非目标），记录在案 |
| T2/T4 二次 reset / 护架遮挡 | 测试设计 bug | 重设计测试 |
| MotionChallenge 原生 rerun 失败 | 基础设施 | torch 2.14.1+cu130 需要 CUDA13，本机驱动 CUDA12.4；adapter 又有 engine-version gate 拒绝 torch 2.8。改用 hash-pinned 原生证据 + 如实记录限制 |
| HoloMotion 权重许可证疑点 | 合规 | repo Apache-2.0 但 HF 权重元数据 cc-by-nc-sa-4.0，列为待裁决 |
| GPU 被其他用户占满 | 运维 | 多机卡分配+并行 batch+后台 watcher |

## 5. 最终结果

### 5.1 数字结论

**准入（A1）**：C0/C1 均 10/10、mean completion 0.999；C-weak 2/10、0.388——门的行为符合设计。

**联赛（A2/A3）**：每 seed 240 回合（cross 60×3 + self 20×3），两个独立 seed：

| | C0 | C1 | C-weak |
|---|---|---|---|
| main | 0.506 [0.382, 0.637] | **3.96** [2.878, 6.094] | 0.499 [0.368, 0.657] |
| seed2 | 0.638 [0.502, 0.784] | **3.51** [2.571, 5.232] | 0.447 [0.334, 0.574] |

- 排序一致性 **PASS**：两 seed modal ordering 均为 C1 > C0 > C-weak；
- 严格 CI 非重叠 **FAIL**：两 seed 中 C0 与 C-weak 的 bootstrap CI 都重叠（main 几乎完全重叠，direct 24-20-16 五五开；seed2 接近分离但仍重叠）；
- 联赛对**档次差距大**的控制器区分极强：C1 对 C0 是 55-5 / 54-5 碾压；
- 480 个 cross-pair 回合 **0 次 KO**，绝大多数回合以微小 HP 差或 100/100 平局结束。

**Robustness card（A4）**：区分度明确——T1 最大可靠冲量 C0/C1=30 N·s vs C-weak=10 N·s（存活率 1.0 vs 0.46）；T2 承受伤害 0.045/0.094 vs 0.576 且 C-weak 倒地 8 次；T4 命中手速差异符合预期。

### 5.2 对核心问题的回答

> **这把尺子有没有信号？—— 有，但不在联赛胜负上，至少当前规则下不在。**

1. **单机 robustness 指标（T1/T2）是真正的信号源**：它们直接测量抗冲击与受击稳定性，不被对抗规则漏洞污染，对同样的劣化给出了悬殊差异。
2. **联赛胜负能分辨"代差"（C1 vs C0/C-weak 的碾压），但分辨不出"跟踪质量劣化"（C0 vs C-weak）**。机制已查明：倒地无惩罚 + 地面接触计分 + timeout 不罚倒地，使得延迟/噪声劣化的控制器以半倒地姿态反而获得不受惩罚的接触得分机会；同时 HP 伤害太小、30s 内谁也打不倒谁，回合结果大多是噪声级微小 HP 差。规则漏洞系统性地压缩了联赛胜负对 controller quality 的分辨率。
3. **这不是"再加点样本量"能解决的**：主 seed direct pair 点估计本身就是五五开，更多轮次只会更精确地确认 null。要救联赛这条腿，必须改规则（倒地惩罚、有效打击判定、地面接触不计分）——而改 env contract 在本 PoC 是明确禁止的硬约束，因此结论是"当前形态下联赛胜负作为尺子不成立"，这本身就是 PoC 想要知道 answer。

### 5.3 变成正式平台入口的三大障碍（写入 RESULTS）

1. 原生环境与执行器语义迁移（PD 增益/action scale 是否允许控制器自声明，需平台规则裁决）；
2. 可复现性与独立样本（env reset 无随机化，需要合约内初始状态扰动）；
3. 打击/倒地/伤害规则标定（本次阴性结果的核心原因）。

## 6. 自我批评与如果有下一次

**做得对的**：σ 标定没有偷懒；grounded-press 该否就否；样本量预先登记；统计方法冻结；结论动态生成不留手写空间；阴性结果如实上报。

**可以更好的**：

1. **应该在第一天就做规则漏洞 audit**。倒地得分漏洞是最终结论的核心，但它是在联赛跑完、数据异常之后才通过 replay audit 发现的。如果对伤害规则先做一轮对抗性 review（"一个全程躺地的控制器能得多少分"），可以更早预判联赛这条腿的风险，把更多预算投向 robustness card 的深化。
2. **T2/T4 的全零结果本可更早发现**。测试写完后应该用"已知好/已知坏"两个端点先验证动态范围，而不是跑完三控制器才发现全零。
3. **seed 使用形式主义**。round seed 被派生并记录，但 env reset 无随机化、种子实际不驱动任何差异——及早确认这一点能少写一些"seed 独立性"的幻想措辞。形式上满足合约、实质上样本间独立性依赖 GPU 非确定性，这个 gap 值得在平台设计时正面解决。
4. **扩展 batch 的 watcher/合并链条太手工**。目录隔离+手动合并+recompute 三步是运维妥协，正式平台应把增量联赛做成单入口幂等操作。

## 7. 一句话总结

**这个 PoC 成功回答了它要回答的问题——答案是"当前规则下联赛胜负这把尺子不合格，robustness 指标合格"，并且用预先登记的实验设计把失败机制归因到了具体的规则漏洞上；一个诚实的阴性结论加上明确的修复方向，正是 PoC 阶段最有价值的产出。**
