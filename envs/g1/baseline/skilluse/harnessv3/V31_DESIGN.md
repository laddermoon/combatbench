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

### 2.2 标尺结构:每 skill 一只 defender,按协议标准化(用户拍板)

**不是**一只 universal defender,而是每 skill 各造一只 `DEF-v1-<skill>`。跨 skill 可比性
不由"同一只标尺"保证,而由**制造协议不变**保证:
- defender 底层 tracker 固定 = supermimic;
- 建造预算逐比特固定(更新数/批量拓扑/课程轮数);
- 建造课程结构固定(见 §2.3,内容随 skill 换,结构不换)。

类比:标尺不是靠"全世界只有一把原器",而是靠"同一套制造工艺"——
**制造公差可以定量测量**(见 §2.5 复制品检验),这反而比 universal 方案多一层可证性。

深层依据:defender 天然强势意味着足够预算下各 skill 的 defender 都接近各自封堵上限,
income 残差主要由 attacker 穿透力贡献,defender 个体差异是二阶项。
且技能固有的难易差异(某 skill 天然难防)本来就是"skill 擅长谱"想要测量的对象,
不是污染——per-skill 标尺恰好把它保留在信号里。

额外红利:defender 只需防单一 skill,职责更窄、训练更快、建造可跨 skill 完全并行。

### 2.5 标尺质检:复制品公差检验(新增,关键可证性资产)
对 roundhouse 用**同一协议独立造两只** defender(仅种子不同),同一 probe attacker
对两只分别测 income——差异即标尺制造公差。若公差 << 跨 tracker 信号方差,
跨 skill 可比性契约实证成立;若公差大,需加预算或加种子平均。**这个检验只做一次
(roundhouse),结论外推到所有 skill。**
### 2.3 DEF-v1-<skill> 建造协议(自含 IBR 封堵课程,逐 skill 相同结构)

依赖资产:该 skill 的 EXP006 协同进化 attacker(作 A0,现成或生产中)。

| 轮次 | 动作 | 产出 |
|---|---|---|
| R1 | 冻结 A0,训 defender(预算 B1) | D1 |
| R2 | 冻结 D1,训 probe attacker(预算 = 正式 assay 预算 U_probe) | A1(自产剥削者) |
| R3 | 冻结 mixture(A0,A1),续训 defender(预算 B3) | D2 = DEF-v1-<skill> 候选 |

**自产的 probe attacker 就是最强封堵压力**——比外借任意模式更狠更对症,
且课程对任何 skill 自含可复制,无需为该 skill 预先存在多流派 attacker。

**标尺合格证书**:对候选 D2 再训一个全新 probe attacker(预算 U_probe),
其收入曲线须在预算内入平台——残余可剥削性上界 = 标尺不确定度,随资产归档。

总预算 B1+B3(+证书 probe)逐比特固定,跨 skill 不变;数值经标定实验确定(§2.4)。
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

## 7. 成本估算(修订:per-skill 标尺)

- 单 skill 标尺建造:R1+R2+R3+证书 ≈ 4 段单边训练 × ~30-50min ≈ 2-3.5 GPU·h(可并行跨 skill)。
- 复制品公差检验:roundhouse 额外 +1 建造 + 2 eval ≈ 3 GPU·h(一次性)。
- 代表性技能组(4 个)标尺:并行铺开 ≈ 一夜间墙钟,~10-14 GPU·h 总算力。
- 生产:26 tracker × 4 skills = 104 细胞 × 30-50min ≈ 60-90 GPU·h ≈ 8 卡一昼夜。
- 全 13 skill 扩展:每加 1 skill = 1 标尺建造 + 26 细胞 ≈ +15-20 GPU·h。

## 8. 修订记录

- v1.1(用户拍板):universal defender → per-skill defender + 协议标准化;新增 §2.5 复制品
  公差检验;§2.3 课程改为自含 IBR(自产剥削者替代外借模式)。原 universal 方案否决原因:
  该方案下 universal defender 需同时防全部技能,训练难度高且单点失效即全表作废;
  per-skill 方案的公差可测量、失效域局部化。
