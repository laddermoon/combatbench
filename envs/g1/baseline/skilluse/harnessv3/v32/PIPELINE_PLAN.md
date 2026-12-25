# V32 流水线设计:输入、产物与阶段接口规格

> 状态:**设计稿,待审阅**。本文是 clean-slate 设计——**先有设计,后有实现**。
> V32 在概念上是独立体系,与 V3.0/V3.1 的实现无继承关系(战斗经济学的
> 语义继承,代码结构不继承)。本文不提"现有代码能做什么",只定义
> **要做什么**:每个阶段的训练脚本(名称/参数/参数含义)、产物结构、
> 产物的下游消费方式。实现选型在本文审阅定稿之后才考虑。
>
> 粒度约定:定义到"可以照着写代码"的接口层,不到实现细节。

## 1. 固定输入(设计前提,不再变动)

### 1.1 Tracker 集:18 个

家族代表各一(27 注册条目按 18 个方法/项目家族分组,每家族实测 benchmark
最优者为代表——权威来源 `trackers/TRACKER_FAMILY_BEST_BY_IMPORTANCE.json`,
2026-12-25 评定,R3 就此了结):

```
sonic-original  protomotions  supermimic  holomotion-v1-5-0  humanoid-gpt  bfm-zero
any2track-v2  twist2  scalebfm-m  mosaic  heft  omnixtreme
pmt-rgmt  teleopit  pintracker-l  ufo  mimic-lite  grit
```

(按 importance 排序;cordev 不在 18 家族终定清单内。)
> 每个 tracker 的注册条目 = {name, checkpoint 路径+sha256, adapter 版本, 家族排名/分数}。

### 1.2 Skill 种子语料:13 个右架原稿(+第二期左架镜像)

**性质先行声明**:SkillAdapter 的方法本身对输入片段开放(任意符合契约的
clip 皆可适配,见 §3.1)——这里的 13 个 ELITE 攻击 clip 是**预先收集的
种子语料**,身份有二:(a) 方法验证的标准题;(b) 下游管线(Defender 池/
Meta 组件)的攻击库存。腿 7 + 拳 6。**注意:13 个原稿全部为右前架单面语义**
(源数据如此,非设计选择)——技能名中的 left/right 指**打击肢体**而非站架,
例如 cross_left 是右架站姿下的后手(左)直拳。

| 拳(6) | 腿(7) |
|---|---|
| cross_left, jab_right, hook_left, hook_right, backfist_right, body_jab_right | roundhouse_leading_right, roundhouse_left, front_kick, sidekick_leading_right, back_kick, push_kick_right, double_kick |

**套件必须镜像扩增(已裁决,第二期执行)**:对全部 13 个 clip 做严格运动学镜像,
产出左架版本,技能总数 13 → **26**。镜像的机械规则:

- 帧数据:左右肢体互换 + 世界数组按真矢量/赝矢量反射(沿用防御 clip
  已验证的镜像管线,FK 重建误差 ≤1e-5m 的验收标准不变);
- atom 窗口:时间区间,不受镜像影响,原样继承;
- 打击部位:左右互换(cross_left 的镜像 = 左架站姿的 cross_right,
  即 `allowed_strike_groups` 中 L↔R 机械翻转);
- 命名规范:技能 id 显式携带站架——原稿 `rs_<name>`,镜像 `ls_<mirroredname>`
  (例:`rs_cross_left` ↔ `ls_cross_right`),注册表构建时定稿;
- 语义 cat 不变(cross 镜像仍是 cross)。

每个 skill 的语义契约(SkillSpec:atom 窗口/打击部位/类别/**站架**)在数据构建期定死,
入内容哈希。**26 个技能对拳/踢、左/右架、打击肢体形成完整覆盖。**

### 1.3 其他固定件

- **基础动作数据**:8 movement + 6 defense clip(ELITE 非攻击底座;getup 剔除),
  **双架齐建**——右架原稿 + 左架镜像(阶段 0 完成),合计 28 clips;
- **低层固定件**:supermimic——靶子的低层 tracker、托管期的统一 embodiment;
- **战斗经济学语义**(继承 V2.2.2/V3.1 定稿,重新实现而非继承代码):
  时间层级 200Hz/50Hz/10Hz、原子段硬锁、命中分层计分(踢 shin0.5/mid1/torso3/head5,
  拳 torso3/head5;部位权重 手脚1.0 小腿0.5;10N 阈值;单次执行单一峰值;
  原子段末步交割,中断丢弃)、倒地 ±20 非对称+攻击方自摔 −0.5、
  连续回合+原地站立重置+1m 分离、截断 U{150,300} 顺延至原子段边界、
  朝向豁免 ±90°、免罚距离 0.85m。

## 2. 分期裁决(2026-12-26 拍板)

**第一期 = 攻击技能右架限定,底座与靶子双架齐备,全流程走通**。范围:
13 个右架(rs)攻击技能;底座库(movement+defense)在阶段 0 即完成镜像、
双架物理齐建;靶子池左右架齐备但**分架独立成单元**——8 个 rs 靶 +
8 个 ls 靶,每个靶子是单架策略(已裁决:双架都要,但分开)。
"单架"约束落在**个体掩码**上而非世界上:rs attacker 只能用 rs 底座,
但它的对手可以是任意架的靶子——rs/ls 靶子对攻击测量是同等合法的考题。
跨 tracker 可比性不受损(所有细胞面对同一混合靶池);
第一期未覆盖的只是左架**攻击**技能——如实接受,不宣称。

**第二期 = 攻击技能镜像扩展**(本期不做,但扩展决策已录,见下)。两期关系:
扩展后 adapter 池成分变化 = 新指纹 = **新一代测量**,第一期数据
不与第二期并表;第一期作为"流程走通 + 攻击右架宇宙 tracker 榜单"独立成立。

### 2.1 已录的扩展期决策

| 项 | 裁决 |
|---|---|
| Defender 掩码(R12) | **双架通用**——对手左右架都可能出手,单架 defender 对异架攻击半盲 |
| 换架桥(R13) | **不需要**——元策略组件可混编左右架 adapter,站姿转换不要求专门桥接 clip;若实证转换期倒地率异常再回议 |

### 2.2 维度稳定性的来源(设计期纪律)

底座库在阶段 0 即**双架物理齐建**(ls 靶子是第一期成员,ls 底座因此
是第一期数据),canonical 锚点编号一次覆盖双架全量——不存在"先右后左"
的编号扩展问题,底座区编号自第一天起永不变。攻击槽本是 per-cell
局部锚表,新增攻击片段(第二期镜像,或任何开放输入)只是又一个
输入片段,不占全局编号。效果:一切 policy 的输入/输出维度跨期
逐位一致——维度适配问题在架构上被**消除**而非被管理。

## 3. 基石设计决策(先于一切脚本)

### 3.1 动作数据架构:固定底座 + 开放攻击槽

**核心区分(2026-12-26 裁决)**:动作数据分两层,开放性完全不同——

| 层 | 性质 | 内容 |
|---|---|---|
| **底座库(base library)** | **固定**,系统级基础设施 | **移动底座** 8 movement + **防守底座** 6 defense,× 双架 = 28 clips,阶段 0 一次建全 |
| **攻击片段(attack clip)** | **开放**,任意片段皆可输入 | 预先收集的 13 个 ELITE clip 只是种子语料 |

**SkillAdapter 不绑定任何固定攻击库**:任何满足 SkillSpec 输入契约
(atom 窗口/打击部位/站架声明/fps/关节布局,装载即硬校验 fail loud)的动作片段
都可以作为输入训练 adapter。13 个种子技能的双重身份:
(a) 方法验证的标准题;(b) 下游管线的攻击库存——**Defender 与 Meta
才绑定种子库**(defender 池由种子技能的 adapter 构成,meta 组件同理),
SkillAdapter 本身永远可向任意新动作扩展。

**断言:站架(stance)是 SkillSpec 的一等字段**。每个 skill 注册时必须
声明 `stance ∈ {rs, ls}`——"这个动作在哪种站架语境下执行",装载时
硬校验、随 spec 入哈希。由此派生 adapter 的配备规则:**每个 SkillAdapter
绑定且仅绑定一个架**——只配备本架移动底座(movement_{stance}),
**永不配备双架移动能力**。推论:同一动作的左右镜像是**两个独立的
skill**(如 `rs_cross_left` 与 `ls_cross_right`),各自注册、各自校验、
各自成细胞、各自训练。

> **线索(非决策,记录备查)**:镜像对契约对称,故存在一种可能——
> 镜像 adapter 不必独立训练,应用期对观测/动作做镜像翻转即得对偶
> 行为。能否成立未知:翻转要求整条链路严格协变(观测构造、锚点
> 映射、打击部位判定),而 tracker 低层本身的站架对称性无保证
> (其训练数据的站架分布可能偏科),对称性破缺点待查。若成立,
> 镜像技能细胞的训练成本可减半。**实现期验证前不作为任何规划依据,
> 默认路径仍是镜像各自独立训练。**

**动作空间布局(维度统一的真正实现方式)**:

```
动作索引 = [底座锚点区:宽度 B,全局固定编号]
         + [攻击槽:宽度 C(容量上限),细胞局部]
```

- **底座锚点区**:宽度 B 设计期定死(canonical 编号双架一次编排到位,见 §2.2)。
  靶子/Defender/adapter 的底座部分全部共享这段编号,永不变化;
- **攻击槽**:每细胞一个技能,槽容量 C 固定(设计期定上限,如 64;
  clip 锚点数超上限 fail loud)。槽内位置 → 该细胞攻击 clip 锚点的映射
  是**细胞局部锚表**,未用位置掩码恒非法;
- **效果**:一切高层 policy(无论哪个 skill、哪一期)输入/输出维度
  逐位相同,任何 policy 可不加适配载入任何世界;池内混装不同 skill 的
  对手时,各对手按**自带锚表**解析输出——异构技能共存零成本;
- 代价仅是槽位冗余——对学习和计算的影响可忽略。

**底座两部分的配备规则(显式声明)**:移动底座与防守底座是两种能力,
按角色分发,不是人人都有——

- **移动底座:全角色配备**(它是身体机动性的唯一来源);
- **防守底座:只给靶子与 Defender,不给 SkillAdapter**。adapter 是
  攻击原子,职责是接近-出手;它遭遇攻击时的合法应对只有步法闪避
  或对攻(trading)——格挡类防守动作是 Defender 单元的专职能力。
  这也是语义分工:攻击原子若带防守底座,原子间的职责边界就模糊了,
  元策略层的"防守是一个选择"便无从谈起。

一切角色差异由**掩码**表达,不由库差异表达。**掩码携带站架维度**——
攻击侧个体单架:右架技能的 attacker 只能用右架底座(左架底座对它是
非法锚点),反之亦然;但**世界是混合架的**——靶池与(第二期的)
攻击池都含两种架的对手,异架对抗是第一期就存在的常态考题:

| 角色 | 合法锚点(掩码) |
|---|---|
| 靶子(每架独立成单元) | movement_{stance} + defense_{stance}(攻击槽全非法) |
| SkillAdapter(技能 s) | movement_{stance(s)} + 攻击槽中本技能锚点 |
| Defender | movement + defense 双架通用(攻击槽全非法;R12 已裁决) |
| adapter 池对手(作为对手时) | 各自训练时的掩码与锚表原样保留 |

**已知边界(如实记账)**:源数据没有站姿转换动作——左右架两个宇宙之间
无专门桥接 clip。已裁决不需要(§2.1),但若实证转换期倒地率异常,
补录换架动作是独立的数据工程议题。

### 3.2 产物契约:自描述单元(Self-describing Unit)

一切训练产物(靶子/adapter/defender/meta)都是同一个格式的目录:

```
<unit_dir>/
  policy.pt        # 网络权重 + 结构超参(层宽/深度,载入即可重建)
  unit_meta.json   # 自描述元数据(见下)
  train.log        # 训练日志
  checkpoints/     # 逐段 checkpoint(可选保留)
```

`unit_meta.json` 必填字段:

```json
{
  "schema": "v32.unit/v1",
  "unit_type": "target | skill_adapter | defender | meta",
  "tracker":  {"name": "...", "checkpoint_sha256": "...", "adapter_version": "..."},
  "library_sha256": "...",
  "mask": {"cats": [...], "anchor_ranges": [...]},
  "skill": {"id": "...", "sha256": "..."},        // 仅 skill_adapter
  "protocol_sha256": "...",                        // 训练协议指纹
  "parents": {"pool_sha256": "..."},               // defender/meta 依赖的冻结池
  "training": {"script": "...", "git_commit": "...", "seed": 0, "updates": 300},
  "created": "ISO8601"
}
```

**加载契约**:任何消费方拿到 unit_dir 即可独立加载执行——观测/动作维度、
掩码语义、tracker 配对全部自足,禁止任何"到别处查元数据"的考古行为。

## 4. 生产目录总布局

```
v32_production/
  library/            # 底座库构建产物 + canonical 锚点地图 + 哈希
  registry/           # trackers.json / skills.json(注册表,含哈希)
  targets/            # 阶段1:tgt_r00..07 + tgt_l00..07
  target_pool.json    # 靶池清单(冻结仪器一号)
  cells/              # 阶段2:<tracker>__<skill>/ 每细胞 adapter 单元
  adapter_pool.json   # ★冻结 adapter 池清单(仪器二号,阶段3/4 的对手)
  defenders/          # 阶段3:<tracker>/
  metas/              # 阶段4:<tracker>/
  evals/              # 全部 eval json(按阶段分目录)
  leaderboards/       # 三份榜单报告(json+md)
```

## 5. 阶段 0:数据构建(前置,一次性)

训练之前的一次性数据工程,产出后续一切阶段的输入资产:

| 任务 | 内容 | 验收 |
|---|---|---|
| **canonical 锚点地图设计**(纯设计,零数据成本) | 定死两件事:底座锚点区编号(双架 28 clips 一次编排到位)+ 攻击槽容量 C(单 clip 锚点上限,含余量) | 地图评审 |
| 底座库构建(双架齐建) | 14 右架原稿 + 14 严格镜像 = **28 clips 一次建全**;锚点编号按 canonical 地图执行 | 不变量测试:锚点-帧对齐、掩码全集性;镜像 FK 误差 ≤1e-5m |
| 种子技能装载 | 13 个右架攻击 clip 各自过 SkillSpec 硬校验(atom 窗口/打击部位/站架声明 rs/fps/布局),逐 clip 独立——**攻击片段不入底座库,运行时经攻击槽进细胞** | spec 校验 + atom 段角色标注复查 |
| 注册表构建 | trackers.json(18 条:checkpoint+sha256+adapter 版本)+ skills.json(**第一期 13 条 rs**,spec+哈希) | 逐条可加载冒烟 |
| ~~攻击 clip 镜像~~(**第二期任务**,本期不做) | 13 个右架攻击 clip 严格运动学镜像;atom 窗口继承;打击部位 L↔R 翻转;镜像产物只是又一批输入片段,运行时占用各自细胞的攻击槽 | 同底座镜像验收标准 |

产物写入 `library/` 与 `registry/`,全部内容哈希化——此后任何数据变更
产生新哈希,下游产物按哈希追溯有效性。

## 6. 阶段 1:靶子池(Target Pool)

### 6.1 训练脚本 `train_target.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--lib` | 底座库路径(含 canonical 锚点地图) | 必填 |
| `--stance` | 站架 rs/ls——决定掩码取底座的哪半边(每靶单架,分架独立训练) | 必填 |
| `--seed` | 该靶子的种子(决定网络初始化与训练噪声) | 必填,逐靶不同 |
| `--num-updates` | PPO 更新预算 | 300 |
| `--num-envs / --num-steps` | rollout 拓扑 | 2048 / 8 |
| `--trunc-min/max` | 回合随机截断(macro 步) | 30 / 50(3-5s 短回合) |
| `--num-opponents` | 对手席位的随机 actor 数(行为多样性来源) | 8 |
| `--out-dir` | 产物目录 | 必填 |

奖励**固定不可调**(协议本体,故不设参数):`rew = −w_face·θ − r_down·fell_self`,
w_face=0.5, r_down=20。对手 = 进程内构造的随机 actor,均匀采样。
双方低层 = supermimic。掩码 = 本架 movement+defense。

### 6.2 产物与下游用法

- 产物:**16 个靶子单元**——8 rs(`tgt_r00..07`)+ 8 ls(`tgt_l00..07`),
  分架独立训练、各自单架(已裁决);ls 靶子与 rs 靶子同为第一期成员,
  攻击测量从第一天起就含异架对抗考题;
- 质检产物:每靶行为视频 + 量化验收(面向保持率/自摔率),写入单元 meta;
- **下游消费**:
  1. 阶段 2 训练/ eval 的对手池(16 个均匀采样;eval 按靶逐个分账,架间差异免费可得);
  2. 阶段 3 的托管控制器(指定其一,固定入协议指纹);
  3. 永不更新——它是仪器,不是选手。

### 6.3 冻结清单 `target_pool.json`

池成员路径+哈希+训练指纹。冻结即仪器标定,此后任何重训产生新指纹、
旧数据作废重测。

## 7. 阶段 2:SkillAdapter 生产

### 7.1 训练脚本 `train_skill_adapter.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--tracker` | 被测 tracker 注册名(决定 attacker 低层) | 必填 |
| `--skill` | 技能注册名(决定攻击槽内容/掩码/计分部位);**亦可为注册表外的任意合法 SkillSpec 路径——开放输入** | 必填 |
| `--target-pool` | 靶池清单路径 | `target_pool.json` |
| `--num-updates` | 预算 | 300 |
| `--num-envs / --num-steps` | 拓扑 | 2048 / 16(atom 决策信用视野) |
| `--seed` | 种子 | 0 |
| `--init` | 初始化方式,固定 cold(协议本体) | cold |
| `--out-dir` | 细胞目录 | 必填 |

运行时语义:attacker 对手 = 靶池均匀采样;attacker 掩码 = movement_{stance(skill)}+本技能(单架,永不双架——§3.1 断言);
shaping 沿用攻击侧既定口径(朝向/距离/idle/自摔);截断 U{150,300} 顺延至
原子段边界;挥空无罚。

调度器 `sweep.py --stage adapter`:第一期 18 tracker × 13 rs skill = **234 细胞**
(扩展期翻倍为 468;按实测 ~33min/细胞,第一期 ≈129 GPU·h,8 卡约 16h),
8 卡排队,断点续跑(细胞目录状态机)。

### 7.2 产物与下游用法

- 单细胞产物:`cells/<tracker>__<skill>/` 内含 adapter 单元(自描述);
- **下游消费**:
  1. 攻击维度榜单的原料;
  2. **冻结 adapter 池的成员**——阶段 3/4 的对手仪器;
  3. 阶段 4 元策略的原子组件(该 tracker 的 13 个);
  4. adapter 作为对手时**携带自己的 tracker**——注册表保证可解析。

### 7.3 评测脚本 `eval_skill_adapter.py`

| 参数 | 含义 |
|---|---|
| `--cell` | 细胞目录(定位 adapter 单元) |
| `--target-pool` | 对手池(须与训练同池) |
| `--nenv / --macros` | 16 / 300(标准开局,seeds 100..115 固定) |

产出 `evals/adapter/<cell>.json`:income/hit_rate/exec_per_min/falls/tier 分布,
**按靶逐个分账 + 汇总**。

### 7.4 统计产品:`report_attack_leaderboard.py`

输入 evals/adapter/ 全部 json,输出:

```
leaderboards/attack.json + attack.md
  - tracker × skill 矩阵(主指标 income/min,辅助 guardrails)
  - 同 skill 跨 tracker 排名(主用途)
  - 同 tracker 跨 skill 擅长谱(次用途)
  - 学习曲线形态附录(300upd 处斜率,判断预算充分性)
```

### 7.5 仪器冻结 `freeze_adapter_pool.py`

输入:细胞矩阵完成情况 + **池构成裁决**(第一期全部 234 个 or 按规则筛选)。
输出 `adapter_pool.json`:成员清单(单元路径+哈希+tracker 绑定+skill)+
冻结指纹。**此后阶段 3/4 面对的对手世界封闭,永不变更**。

## 8. 阶段 3:Defender 生产

### 8.1 训练脚本 `train_defender.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--tracker` | 被测 tracker(窗口期低层) | 必填 |
| `--adapter-pool` | 冻结对手池清单 | `adapter_pool.json` |
| `--custody-target` | 托管靶子单元(协议固定件之一) | 指定其一,入指纹 |
| `--accounting` | 窗口后归责方案(A/B/C,**待裁决**) | 待定 |
| `--num-updates / --num-envs / --num-steps` | 预算与拓扑 | 待定档(smoke 后定) |
| `--seed` | 种子 | 0 |
| `--out-dir` | 产物目录 | 必填 |

运行时语义(协议本体,不设参数):
- 控制权机:托管期 = 靶子策略+supermimic;attacker 原子段锁定 → 当 macro
  双层同步切换为 defender 策略+被测 tracker;窗口结束同步切回;
- 奖励 = 纯零和取反,零 shaping(已裁决);接触干扰合法(已裁决);
- 对手池均匀采样,池成员各携其 tracker 异构装载。

### 8.2 产物与下游用法

- 产物:`defenders/<tracker>/` defender 单元(每 tracker 一个,跨 skill 通用——第一期 13 rs);
- **下游消费**:阶段 4 元策略的防守组件;防守维度榜单原料。

### 8.3 评测与统计产品

`eval_defender.py`(--unit/--adapter-pool/--nenv/--macros):
产出 damage_allowed_per_min、按 attacker 逐个分账、风格分解
(闪避/格挡/干扰占比,判定口径=接触对象×时序)。

`eval_null_defense.py`:无防守基线——同一池 attacker 对纯托管靶子的伤害,
**全系统只测一次,所有 tracker 共用**。

`report_defense_leaderboard.py` → `leaderboards/defense.json/.md`:
防守率(1 − 有防守/无防守)、排名、风格画像、攻防二维联合作图。

## 9. 阶段 4:MetaPolicy 生产

### 9.1 训练脚本 `train_meta.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--tracker` | 被测 tracker | 必填 |
| `--components` | 该 tracker 的组件清单(13 adapter + 1 defender,自动按注册表解析) | 自动 |
| `--opponent-pool` | 对手池(与阶段 3 同) | `adapter_pool.json` |
| `--shaping` | 奖励 shaping 开关/量级(**待裁决**) | 待定 |
| `--num-updates` 等 | 预算(预期低于原子层,smoke 后定) | 待定 |
| `--seed` / `--out-dir` | — | — |

运行时语义:半马尔可夫决策——自由态 macro 元策略选择(换/留 adapter、
启用 defender),原子段锁定期挂起;组件全程冻结(协议本体);
无独立移动单元(已裁决);整机单 tracker,无低层切换。

### 9.2 产物与下游用法

- 产物:`metas/<tracker>/` meta 单元 = **最终可部署整机策略**;
- meta 单元的 unit_meta 需扩展组件清单字段(13+1 个组件的单元哈希)——
  加载时递归解析,整机自包含;
- **下游消费**:综合榜单;交叉终审(阶段 5);真实部署的候选。

### 9.3 评测与统计产品

`eval_meta.py` → per tracker 池上全口径零和指标 + 组件使用分布。
`report_meta_leaderboard.py` → `leaderboards/meta.json/.md` + **分层诊断报告**
(三层成绩单联合归因:原子弱 vs 组合弱;每 tracker 最终体检)。

## 10. 阶段 5(可选):交叉终审

`run_tournament.py`:meta 单元两两对战,O(n²) 或锦标赛制。
非测量仪器,是应用层验证;只对榜单前列付费。

## 11. 数据流与依赖全景

```
阶段0: 底座库(双架)+锚点地图+注册表(一次性,哈希入档;攻击镜像为第二期)
        │
        ▼
registry(18T/13S·rs) + library ──▶ train_target ×16(8rs+8ls) ──▶ target_pool.json(冻结)
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
train_skill_adapter ×234(第一期) ──▶ eval ──▶ 榜单1(attack)
        │
        ▼
freeze_adapter_pool ──▶ adapter_pool.json(冻结)◄── 池构成裁决
        │
        ├─▶ train_defender ×18 ──▶ eval+null基线 ──▶ 榜单2(defense)
        │
        └─▶ train_meta ×18 ──▶ eval ──▶ 榜单3(meta)+分层诊断 ──▶ (tournament)
```

**仪器纪律**:两个池清单(target_pool/adapter_pool)是全部可比性的根基,
任何成员变动 = 新指纹 = 下游全部数据作废。冻结操作必须显式、留痕、不可逆。

## 12. 待裁决清单(审阅时请逐项拍板)

| # | 项 | 候选 | 阻塞 |
|---|---|---|---|
| R1 | 固定底座+开放攻击槽架构(§3.1) | 采纳/否决 | 一切 |
| R2 | 产物契约(§3.2) | 采纳/修订字段 | 一切 |
| R3 | holomotion/sonic/pintracker 代表版本 | **已裁决:按 TRACKER_FAMILY_BEST_BY_IMPORTANCE.json 实测评定**(sonic-original/holomotion-v1-5-0/pintracker-l,2026-12-26) | — |
| R4 | 每架靶子数量 8 vs 4(双架齐备+分架独立已裁决) | 倾向每架 8(已验证的形态),合计 16 | 阶段1 |
| R5 | 首批技能全量 13 vs 先 4 后扩 | 13 是输入既定;问题在于池冻结时点——若分批,首批池小、后续池要重冻(下游作废)还是多池并存?**倾向第一期一次全量 234 细胞**(≈129 GPU·h,8 卡约 16h)——分批的池重冻代价见左;第二期扩至 468 属新一代测量,不影响本期决策 | 阶段2调度 |
| R6 | adapter 池构成:全部 234 vs 筛选规则 | 倾向全量均匀;若成本压不住,可按 skill 均匀抽 tracker 代表而非全矩阵 | 阶段2收尾 |
| R7 | 托管靶子指定哪一个 | 固定其一即可,倾向 tgt_r00 | 阶段3 |
| R8 | 窗口后归责 A/B/C | 倾向 A | 阶段3 |
| R9 | defender/meta 预算档位 | smoke 后按学习曲线定 | 阶段3/4 |
| R10 | 元策略 shaping | 初稿沿用轻 shaping,可裁决 | 阶段4 |
| R11 | 细胞 seed 数 | 单 seed 生产 + 抽 2-3 tracker 双 seed 做噪声定量 | 榜单解读 |
| R12 | Defender 掩码单架 vs 双架 | **已裁决:双架通用**(2026-12-26,见 §2.1)——底座双架第一期即齐建,本裁决**第一期直接生效** | — |
| R13 | 元策略组件是否限单架 | **已裁决:不限,不需要换架桥**(2026-12-26,见 §2.1;第二期事项)——若实证转换期倒地率异常再回议 | — |
