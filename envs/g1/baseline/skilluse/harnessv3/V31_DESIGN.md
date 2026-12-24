# CombatBench Assay V3.1 方案文档(Review 稿 v2.0)

> 定位:V3.0 联赛(协同进化)退役为**研发/资产生产工具**;V3.1 是**测量仪器**。
> 本文档是完整实施方案,Review 通过后按 §9 里程碑执行。
> 术语:`细胞` = 一个 (tracker, skill) 组合的 assay;`标尺` = 参考 defender。

## 1. 目标与指标语义

对 (tracker, skill) 产出主指标 `I(tracker, skill)`:

> 该 tracker 执行该 skill 的攻击者,在固定训练预算内,对该 skill 的**标准防守标尺**,
> 所能榨取的得分效率(income/min,canonical eval 口径)。

**可比性契约**:
1. 同 skill 跨 tracker 可比 → tracker 在该技能上的强弱;对代表性技能组综合 → tracker 总评;
2. 同 tracker 跨 skill 可比 → 该 tracker 的技能擅长谱。

**指标不承诺的语义**(防误读声明):
- 不是"对任意防守的最坏情况穿透力"(风格相克被固定标尺消除,这是设计意图);
- 不是纯跟踪质量——是"跟踪先验 + 固定预算 RL 挖掘"后的实战产出,恰好是 combat 场景
  验收 tracker 的正确口径;
- 拳踢跨族数字严格可比性依赖计分表重设计(见 §8 风险 R3),族内完全有效。

## 2. 总体架构(三段式)

```
[阶段一] 标尺制造(每 skill 一次,可并行)
   DEF-v1-<skill> = 自含 IBR 课程训出的冻结 defender
   附:合格证书(残余可剥削性上界) + roundhouse 复制品公差检验

[阶段二] 探测 assay(每细胞一次)
   attacker(tracker 先验初始化) vs 冻结 DEF-v1-<skill>,固定预算 U_probe
   产出: income/min + 辅助诊断向量 + 学习曲线

[阶段三] 聚合
   tracker 总评(跨 skill 综合) / tracker 技能谱(跨 tracker 归一化对照)
```

全部环节共享不可变固定件:批量拓扑 16env×1024、计分表、奖励结构、eval 协议
(16env×300macro)、物理/时钟修复后代码版本。任何固定件变更 → 版本号升级,旧数据不重测。

## 3. 标尺制造协议(核心资产)

### 3.1 设计依据
- defender 天然强势(EXP001: probeD 800upd → income 9.4, hit 0.446),不锁预算则指标无意义;
- per-skill 标尺 + 协议标准化(用户拍板):跨 skill 可比性由**制造工艺不变**保证,
  且技能固有难易保留在信号中(它本来就是"擅长谱"要测的对象);
- 自含 IBR:封堵压力自产,不依赖外借 attacker 模式,任意 skill 可复制,无鸡生蛋问题。

### 3.2 建造流程(DEF-v1-<skill>,总预算逐比特固定)

| 轮次 | 动作 | 对手 | 产出 |
|---|---|---|---|
| R0 | 取 EXP006 该 skill 协同进化 attacker 冻结 | — | A0(现成资产) |
| R1 | 训 defender vs A0 | A0 | D1(预算 B1) |
| R2 | 训 probe attacker vs D1 | D1 冻结 | A1(自产剥削者,预算 = U_probe) |
| R3 | 续训 defender vs mixture(A0,A1) 各 50% | 双冻结 | D2(预算 B3) |
| 证书 | 训全新 probe attacker vs D2 | D2 冻结 | 残余可剥削性曲线 |

- **通过判据**:证书 probe 的收入曲线在 U_probe 内进入平台(末端斜率阈值标定时定),
  D2 即发布为 `DEF-v1-<skill>`;不通过则报告残余上界,标尺仍发布但注明不确定度。
- 逐比特固定的量:B1、B3、U_probe、混合比、种子数、初始化(全部 supermimic 先验)、
  超参。这些数值由 §5 标定实验确定后**写入 registry,永不再改**。

### 3.3 标尺质检:复制品公差检验(一次性,roundhouse)
同一协议、仅换种子,独立造第二只 roundhouse 标尺;同一 probe attacker 对两只分测 income。
- 公差 << 跨 tracker 信号方差 → 可比性契约实证成立;
- 公差显著 → 处置选项:加预算 / 标尺种子数升到 2-3 取均值 / 修订契约声明。
结论外推到全部 skill(假设:制造公差是协议性质,非 skill 性质——此假设本身可被抽查)。

## 4. Attacker 探测协议(每细胞)

固定件:对手 = DEF-v1-<skill> 冻结;16env×1024;预算 U_probe;奖励/计分逐比特继承基线;
初始化 = 被测 tracker 先验;评估 = canonical eval(16env×300macro)。

产出物(每细胞一个 JSON + 归档目录):
```
{
 "schema": "combatbench.assay-v31-result/v1",
 "tracker": ..., "skill": ..., "yardstick": "DEF-v1-<skill>@<hash>",
 "budget_updates": U_probe, "seed": 0,
 "income_per_min": ..., "hit_rate": ..., "core_share": ...,
 "tier_hits": {...}, "d_mean": ..., "exec_per_min": ...,
 "learning_curve": [...],          // 收入 vs update,诊断残余可剥削形状
 "wall_time_s": ..., "git": ..., "run_dir": ...
}
```
主指标只认 income/min;辅助向量仅供诊断与案例研究,不进排名。

## 5. 标定实验(先于一切生产,一份算力三份数据)

在 roundhouse × supermimic 单细胞上做,三个目的合并:

1. **defender 强势渐近曲线(地基实验)**:R1 续训拉长到 2-3 倍预期预算,
   记录 income/hit 随预算的渐近形状——验证"趋近完全封堵"假设。若证伪(残差收入高且平),
   标尺逻辑需修订,这是全文档最大的单点依赖;
2. **标尺预算标定**:在渐近曲线上取 2-3 个候选档位,各配 heft/pintracker 对照 probe,
   选**基线 income 落中位区(10-15)且 tracker 对照方差展开最大**的档位为 (B1,B3);
3. **probe 预算标定**:probe attacker 收入 vs update 曲线的平台位置,
   取"进入平台所需 × 1.3 安全边际"为 U_probe(候选 200-400upd)。

产出:标定报告 + registry 定稿数值。**此后一切生产不再调参。**

## 6. 生产计划

### 6.1 范围
- tracker:tracker_focus.json 全量 28 条(gencoord 类无 adapter 者剔除后约 26);
- 技能组(首批代表性):建议 **roundhouse_right + sidekick + backfist + jab**(踢族高中低
  income 覆盖 + 拳族两型),待 Review 拍板;
- 细胞数:26 × 4 = 104;每细胞 30-50min(共享单卡)≈ 60-90 GPU·h ≈ 8 卡一昼夜;
- 标尺先行:4 skill × 2-3.5 GPU·h ≈ 10-14 GPU·h(可并行)。

### 6.2 聚合口径
- tracker 总评:4 技能 income 的均值 + min 双报(均值=综合,min=短板);
- 技能谱:同 tracker 跨 skill 原始 income 向量 + 跨 tracker 按 skill 列 z-score 归一化
  (z-score 是为了剥离技能固有难易,纯看 tracker 相对擅长——两种口径并列,含义注明)。

## 7. 工程实现(目录与组件)

```
harnessv3/
  v31/
    build_yardstick.py    # 标尺建造驱动(IBR 三轮+证书,调 probe 单边训练设施)
    probe_assay.py        # 单细胞探测驱动(装配 run-root + 训练 + eval 一条龙)
    calibrate.py          # §5 标定实验驱动
    aggregate.py          # 结果收集 → 总评表/技能谱表(markdown + json)
    registry.yaml         # 定稿固定件:预算/拓扑/标尺 hash/代码版本/技能组名单
    results/              # 每细胞一个 json(schema 见 §4)
    yardsticks/           # DEF-v1-<skill> run-root + 证书 + 复制品检验报告
```
- 复用资产:probe 单边训练(EXP001 已验证)、符号链接 eval 装配法、sweep_scheduler
  并行调度模式、tracker_focus.json 的 checkpoint 静态解析;
- registry.yaml 是可复现性核心:每个结果 json 引用标尺 hash,任何组件版本漂移
  直接体现为 hash 不符 → fail loud,不出脏数据。

## 8. 风险登记簿

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| R1 | "defender 趋近完全封堵"证伪 → 标尺逻辑动摇 | 高 | §5 标定第一个就测它,证伪则回到设计桌 |
| R2 | 标尺制造公差大 → 跨 skill 可比性破产 | 高 | §3.3 复制品检验;后备:多种子均值标尺 |
| R3 | 拳踢跨族计分表结构不对称(PUNCH 仅 torso/head 计分) | 中 | 族内解读纪律 + 计分重设计(独立议题,待拍板有效目标语义) |
| R4 | tracker 时钟修复若不实,全部细胞建在沙子上 | 中 | EXP005-fix 截取 pintracker/heft 对照做修复实证后再全量生产 |
| R5 | 种子方差:单种子细胞可能是噪声不是信号 | 中 | 标定阶段顺手测 2-3 种子方差,决定生产种子数 |
| R6 | 风格相克在固定标尺下的残余:标尺本身有流派,tracker 得分部分反映"克不克这把尺" | 低-中 | 接受为指标语义的一部分(§1 已声明);长期可造第二流派标尺做稳健性抽查 |
| R7 | roundhouse_left 型 clip 数据异常污染细胞(exec 2.6 崩盘疑似 clip 问题) | 低 | 生产前用 tracker_eval 逐 clip 数据排除数据侧异常 |

## 9. 里程碑

```
M1 标定完成:渐近曲线 + (B1,B3,U_probe) 定稿 + 种子方差结论     ~8-10 GPU·h
M2 DEF-v1-roundhouse + 复制品检验通过                          ~6 GPU·h
M3 三细胞试生产(supermimic/heft/pintracker × roundhouse)
   验证:重测重现性 + 区分度 + EXP003 结论交叉印证              ~3 GPU·h
M4 其余 3 skill 标尺建造                                       ~10 GPU·h(并行)
M5 全量生产 104 细胞 + 聚合报告                                ~60-90 GPU·h
M6(可选)全 13 skill 扩展:每 skill +15-20 GPU·h
```

## 10. 修订记录
- v2.0:完整方案 Review 稿。继承 v1.1 拍板(per-skill 标尺+协议标准化+自含 IBR+公差检验),
  补齐标定/生产/工程/风险/里程碑全链。
