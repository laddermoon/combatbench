# CombatBench Assay V3.1 方案文档(Review 稿 v3.0)

> 定位:V3.0 联赛(协同进化)退役为研发工具;V3.1 是**测量仪器**。
> **核心架构:一个自包含脚本。对 (tracker, skill) 执行一次,产出若干代 attacker/defender
> checkpoint 谱系 + 最终指标 JSON。数据下游怎么用,不在本方案范围。**

## 1. 指标语义

`I(tracker, skill)` = 终代 attacker 对**本 run 全部历史代 defender** 的 income/min 取 **min**。

含义:在固定总预算的攻防交替对抗中,该 tracker 执行该 skill 的攻击者被充分封堵压力
迭代挖掘后,对其所有历史对手的最坏穿透力。

可比性契约(不变):
1. 同 skill 跨 tracker 可比 → tracker 在该技能上的强弱;
2. 同 tracker 跨 skill 可比 → tracker 的技能擅长谱。

可比性的保证机制:不是共享标尺,而是**协议逐比特一致**——每个细胞走完全相同的
轮次结构、预算分配、初始化、eval 口径。标尺"制造公差"问题转化为"run 间噪声",
由复制品检验定量(§5)。

## 2. 单脚本运行协议(核心)

`v31_assay.py --tracker <T> --skill <S>` 执行以下固定流程:

```
阶段0  D0 诞生:defender vs 随机 attacker,预算 B_boot
       (学站立/平衡/逼近;冻结,永不更新)
轮次 r = 1..K:
  A_r  诞生/进化:attacker vs {D0..D_{r-1}} 全部历史 defender 采样,
       预算 B_atk;冻结
  D_r  诞生:defender(从 D_{r-1} 续训)vs 仅当前 A_r,预算 B_def;冻结
终代   A_final:在 A_K 基础上加训 B_extra 轮,对手仍={D0..D_K},充分挖掘
评估   eval(A_final vs D_i) ∀i∈{0..K} → income 向量
输出   I = min_i income_i;JSON + 全部 A_r/D_r 代际 checkpoint
```

### 2.1 关键机制的依据与补丁

**为什么 defender 只需针对当前 attacker(用户原逻辑)**:
若 attacker 针对全部历史 defender 训练,则任何"回退到历史策略"的 defender
天然被当代 attacker 剥削——defender 训练压力自动排斥历史回退,无需自己携带历史。
逻辑成立的两个前提与补丁:
- mixture 稀释漏洞:均匀打历史,attacker 对每个 defender 的反制是"温"的。
  **补丁:按当前 income 反比加权采样对手(优先打自己最打不过的 defender)**——
  同时对齐 min 指标的优化方向(max-min 梯度);
- 遗忘漏洞:随代数增长旧反制退化。**补丁:终代 eval 本身就是全代际检验,
  若 attacker 对老 defender 的 income 异常高,JSON 里直接可见,不做隐藏**。

**为什么固定预算即标尺(用户原逻辑)**:defender 天然强势(EXP001: probeD 压至 9.4),
充分训练的 defender 趋近完全封堵单技能 attacker(地基假设,§5 验证)——
不锁预算,指标全员趋零无区分度。预算档位即标尺刻度,标定实验选定(§5)。

### 2.2 非对称超参(用户拍板方向,数值待标定)

| | attacker | defender |
|---|---|---|
| 决策粒度 | atom 段(一段一决策) | 控制步(逐步决策) |
| 批量设计 | 基准 16env×1024 | **macro 步数更小、env 数更大** |
| 每轮预算 | B_atk(数据量≈2×defender) | B_def ≈ B_atk/2 |

依据:defender 反应式决策、信用分配视野短(封堵效果 0.5-2s 内显现),
配得上短窗口+高并行(env 多样性对 defender 泛化的收益在 EXP002 已实测单调);
attacker atom 级探索噪声整段相关,单位时间有效探索维度低,且每决策占用多步环境时间,
需要更多 env-time 才能拿到同量级决策样本。"2 倍"是初值不是真理,
**标定实验里用梯度方差/学习曲线形状实测后定稿**。

## 3. 输出契约

每细胞一个 run 目录 + 一个 JSON:

```
{
 "schema": "combatbench.v31-assay/v1",
 "tracker": ..., "skill": ..., "seed": ...,
 "protocol_hash": ...,          # 全部固定件的哈希(轮次/预算/拓扑/计分/代码版本)
 "rounds": K,
 "metric": {
   "income_min": ...,           // 主指标:终代 attacker 对全部 D_i 的 min
   "income_vector": [...],      // 对 D0..D_K 逐个 income/min
   "argmin_defender": "D2",
   "aux": {hit_rate, core_share, tier_hits, d_mean, exec_per_min}  // argmin 局
 },
 "generations": {
   "attackers": [{"gen":1,"ckpt": "...","train_updates":...},...],
   "defenders": [{"gen":0,"ckpt": "...","train_updates":...},...]
 },
 "learning_curves": {...},      // 每阶段收入 vs update(残余可剥削形状诊断)
 "wall_time_s": ..., "run_dir": ...
}
```
- 主指标只认 income_min;vector 全量保留(老 defender 异常高分=遗忘漏洞证据);
- 代际 checkpoint 是长期资产(交叉分析、风格研究、未来复训起点),目录结构标准化;
- 下游聚合(tracker 总评/技能谱)**不在本方案**——数据齐了另说。

## 4. 固定件清单(protocol_hash 覆盖)

轮次 K、各阶段预算(B_boot/B_atk/B_def/B_extra)、对手采样权重规则、双方批量拓扑、
奖励/计分表、eval 协议(16env×300macro)、随机 attacker 的具体构造、初始化先验
(attacker=被测 tracker,defender=supermimic)、物理/时钟修复后代码 commit。
任一变更 → protocol 版本号升,旧数据不重测,报告注明版本。

## 5. 验证与标定(先于生产)

1. **地基实验**:单技能 attacker vs 预算持续加大的 defender,income/hit 渐近曲线——
   "趋近完全封堵"是否成立。全方案最大单点依赖,第一个做;
2. **预算标定**:roundhouse×supermimic 上试 2-3 档预算组合,
   选基线 income_min 落中位区且 heft/pintracker 对照方差展开最大的档位;
3. **复制品检验(协议噪声)**:同协议同 tracker 同 skill 跑 2 个种子,
   income_min 差异即 run 间噪声。噪声 << 跨 tracker 信号方差 → 可比性实证成立;
   噪声大 → 决定生产种子数或修预算;
4. **时钟修复实证**:EXP005-fix 截取 pintracker/heft 对照,确认修复后行为反转,
   否则全部 tracker 细胞建在沙子上(R4)。

## 6. 成本估算(诚实账)

单细胞 ≈ B_boot + K×(B_atk+B_def) + B_extra + (K+1) 个 eval。
以 K=3、各阶段 200upd(每 upd ~2.5s 共享卡)粗算:7 段训练 ≈ 6-9 GPU·h + eval ~1h。
- 26 tracker × 4 skill = 104 细胞 ≈ **700-900 GPU·h ≈ 8 卡 4-5 天**——贵。
- 降本杠杆(标定后定):K=2 是否够用;B_boot 能否复用(D0 与 skill 弱相关,
  若复制品检验证明 D0 可共享,每 skill 省一段);压缩各阶段预算(利用 probe 曲线早平台特性)。
- **K 与预算的最终档位由标定数据决定,不在本文档锁死。**

## 7. 工程实现

```
harnessv3/v31/
  v31_assay.py      # 唯一入口:单细胞全流程驱动(交替调度+冻结装配+eval+json)
  protocol.yaml     # 定稿固定件 + protocol_hash 计算
  calibrate.py      # §5 标定实验驱动(复用 v31_assay 的阶段原语)
  results/          # 每细胞 json + run 目录索引
```
实现要点:
- 单边训练原语直接复用 EXP001 probe 设施(冻结对手装配已验证);
- 多段训练串行但有依赖关系清晰,脚本内串行;跨细胞并行交给外层 sweep 调度器
  (复用 atkscan 模式);
- 每阶段落盘即 checkpoint,中断可从最近阶段续跑(run 目录状态机)。

## 8. 风险登记簿

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| R1 | "defender 趋近完全封堵"证伪 | 高 | §5-1 第一个测,证伪回设计桌 |
| R2 | 协议噪声(run 间方差)吃掉跨 tracker 信号 | 高 | §5-3 复制品检验定量,必要时多 seed |
| R3 | 拳踢跨族计分表结构不对称 | 中 | 族内解读纪律;计分重设计是独立议题 |
| R4 | tracker 时钟修复不实 | 中 | EXP005-fix 对照实证后再全量生产 |
| R5 | 代际循环(RPS):defender 在流派间打转,预算浪费 | 中 | 学习曲线可诊断;真出现则限 K,反正指标取 min 不怕循环 |
| R6 | attacker 遗忘漏洞致 income_vector 失真 | 低-中 | 反比加权采样 + vector 全量公开 |
| R7 | clip 数据异常污染(roundhouse_left exec 2.6 型) | 低 | 生产前用 tracker_eval 逐 clip 排除 |
| R8 | 成本超支(§6 诚实账) | 中 | 标定后砍 K/预算;技能组求精不求全 |

## 9. 里程碑

```
M1 脚本实现 v31_assay.py + 单细胞 smoke(K=1 小预算全链路通)
M2 标定三件套(地基/预算/噪声)+ protocol.yaml 定稿
M3 三细胞试生产(supermimic/heft/pintracker × roundhouse)交叉印证 EXP003
M4 生产(技能组名单与 K 值 Review 后定)+ 全量 JSON 资产库
```

## 10. 修订记录
- v3.0(用户拍板架构):推翻三段式流水线——**单脚本自包含,代际谱系+终态 JSON 即全部产出**;
  标尺概念溶解为协议一致性;指标 = 终代 attacker 对全部历史 defender 的 min;
  非对称超参写入协议;下游聚合移出范围。
- v1.1:per-skill defender + 协议标准化 + 复制品公差检验(概念已并入 v3.0 的协议噪声检验)。
