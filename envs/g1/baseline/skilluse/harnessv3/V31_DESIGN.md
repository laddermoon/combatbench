# CombatBench Assay V3.1 设计协议

> 状态：草案待拍板。V3.0(联赛协同进化)方法论退役为研发工具,V3.1 转为**测量仪器**定位。

## 1. 目标与可解释性契约

对 (tracker, skill) 对产出单一指标 `I(tracker, skill)`，语义为：

> 该 tracker 执行该 skill 的攻击者，在固定预算内，对**标准防守标尺**能榨取的得分效率(income/min)。

可比性契约：
1. **同 skill 跨 tracker 可比** → tracker 在该技能上的强弱；对代表性技能组取综合 → tracker 总评；
2. **同 tracker 跨 skill 可比** → 该 tracker 的技能擅长谱。

## 2. 标尺：参考防守者 DEF-v1(核心资产)

### 2.1 为什么是固定预算 defender
实证基础(EXP001/002/003):defender 天然强势——probeD 800 轮把 income 压到 9.4,hit 0.446。
外推趋势：充分训练的 defender 对单技能 attacker 趋近完全封堵(待严格实验证明,见 §6)。
**推论**:defender 强度是自由度,不锁死则指标无意义。锁预算 = 造标尺。

### 2.2 为什么必须是 universal defender(跨 skill 共用同一只)
跨 skill 比较要求标尺不变。若每 skill 各造 defender,skill 间差异混入标尺差异,契约 2 破坏。
**决策:DEF-v1 是唯一防守者,服务所有 skill、所有 tracker。**

### 2.3 DEF-v1 建造协议(IBR 封堵课程,复用 probe 单边训练设施)

| 轮次 | 对手(冻结) | 预算 | 目的 |
|---|---|---|---|
| R0 | random/noise attacker | 100-200 upd | bootstrap:站立/平衡/逼近(保险项,跟踪先验已部分覆盖) |
| R1 | base clinch attacker(roundhouse_formal_v3_2gpu 攻击侧) + heft 中距 attacker(roundhouse_heftatk_v1 攻击侧)混合 | 200-400 upd | 封堵两大主流模式:贴靠流 & 中距流 |
| R2 | probeA_ext800(已知最强剥削型 attacker) | 200-400 upd | 抗压测试级封堵:防住天花板攻击 |
| R3 | backfist 拳系 attacker(可选) | 200 upd | 拳法封堵覆盖(拳踢通用) |

**标尺合格证书**:对 DEF-v1 训一个全新 probe attacker(预算同正式 assay),其收入曲线必须
在预算内进入平台期——残余可剥削性定量上界即标尺不确定度。这是标尺的自检,循环但原则自洽。

### 2.4 预算标定(关键校准实验)
defender 不能太强(全员趋零无区分度)也不能太弱(指标饱和)。
标定:试 2-3 档预算,选使 supermimic+roundhouse(基线细胞)income 落在中位区(10-15)、
且 heft/pintracker 对照展开足够方差的档位。**标尺版本与预算哈希绑定,一旦发布永不更改**;
改动即发行 DEF-v2,历史数据不重测(报告中注明标尺版本)。

## 3. Attacker 探测协议(每个 assay 细胞)

固定件(全部逐比特锁死):
- 对手 = DEF-v1 冻结 policy,不学习;
- 批量拓扑 16env×1024(EXP002 结论的有效配置区);
- 预算 = U_probe updates(标定:probeA 数据显示固定收益在前 1/3,待测;候选 200-400);
- seed 数量 = 1(初版;若种子方差大再升 2-3 取均值);
- 超参/奖励/计分 = 现基线逐比特相同;
- attacker 初始化 = 该 tracker 的运动先验(与联赛一致)。

产出:
- 主指标 `I` = canonical eval(16env×300macro)income/min;
- 辅助向量 = hit_rate / core_share / tier 分布 / d_mean / exec(诊断用,不进主指标);
- 学习曲线(残余可剥削性形状本身是诊断信息)。

## 4. 可比性的边界与已知污染

1. **拳踢跨族比较受分值表结构污染**(PUNCH_TIER_VALUES 仅 torso/head 计分)。
   在计分重设计(待拍板)落地前:跨族比较只做定性,族内比较(kick×6 / punch×5)完全有效。
   backfist 案例(27.9, torso×55/head×14)证明拳族内区分度良好。
2. **同族跨 skill 有效**:计分表相同,标尺相同,差异即 (tracker,skill) 攻击能力强弱。
3. **非传递性警告**:单策略 attacker 对固定 defender 的 income 是点值;
   风格相克(heft 案例 3.8~39.5 十倍摆动)在 V3.1 被固定 defender 消除——这正是设计意图:
   测的是"对标准防守的穿透力",不是"对任意防守的最坏情况"。

## 5. 与 V3.0 的关系

- V3.0 联赛(协同进化+PFSP)保留为**资产生产线**:attacker 模式多样性、defender 种子、
  退化负样本。EXP005/006 数据仍有效,但解读口径是 V3.0 的(自配对/交叉矩阵)。
- V3.1 是**测量仪器**:所有横向结论以 V3.1 为准。EXP005 的 tracker 排名将在 V3.1 下重测。

## 6. 待办验证实验(按依赖序)

1. ** defender 强势严格证明**:单技能 attacker vs 充分训练 defender(预算 2-3 倍标尺)的
   hit/income 渐近曲线——验证"趋近完全封堵"假设。若证伪,标尺逻辑需修订。
2. 标尺预算标定(§2.4);probe 预算标定(§3)。
3. DEF-v1 建造 + 合格证书。
4. 试生产:supermimic/heft/pintracker × roundhouse 三细胞验证重现性与区分度。
5. 全量生产:26 tracker × 代表性技能组(待定 3-5 个)。

## 7. 成本估算

- DEF-v1 建造:~6-10 GPU·h(R0-R3 串行+证书 probe)。
- 标定实验:~6-8 GPU·h。
- 生产:单细胞 ~30-50min(200-400upd 共享单卡);26 tracker × 4 skills = 104 细胞
  ≈ 60-90 GPU·h ≈ 8 卡一昼夜。技能组每加 1 个 +25%。
