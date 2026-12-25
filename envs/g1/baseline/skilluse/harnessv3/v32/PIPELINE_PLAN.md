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

### 2.2 跨期兼容性的来源:单元自描述(2026-12-26 范式裁决后重述)

(本节原为"维度稳定性纪律"——锚点调度范式裁决后,该问题已不存在:
单元动作空间由其自身剪辑表决定并写入元数据,不存在跨单元维度对齐
义务,也就无需预留/占位任何编号。保留本节只为记录库构建的一个事实。)

底座库在阶段 0 即**双架物理齐建**——原因不是维度纪律,而是 ls 靶子
本身是第一期成员,ls 底座数据因此必须在第一天就位。第二期新增内容
(攻击镜像或任意开放输入)只是新剪辑表的新成员,与任何既有单元的
剪辑表无关;既有单元自包含,永不受库演进影响。

## 3. 基石设计决策(先于一切脚本)

### 3.1 锚点调度范式(Anchor Scheduling):单元、库与耦合边界

**范式定义(2026-12-26 提炼命名)**:本体系全部策略都属于同一个范式——

```
锚点调度单元 = 有序剪辑表(clip list) + 低层 tracker + 调度策略

- 有序剪辑表:一组 motion clip,顺序固定,上面布设锚点(stride=5,0.1s/格);
  调度策略的动作 = 选择一个锚点(= 接下来跟踪哪条 clip 的哪一段)
- 低层 tracker:把锚点参考帧执行为关节控制的固定件
- 调度策略:在锚点上做离散选择的高层网络——它是唯一被训练的部分
```

**训练前契约**:训练一个调度策略之前,剪辑表与 tracker 必须先定死,
写入该策略的元数据(见 §3.2);**推理时统一加载器**:读元数据 → 装剪辑表
→ 装 tracker → 装 checkpoint,即可执行,无需任何额外考古。

**关键性质:单元之间零耦合**。不同单元可以用完全不同的剪辑表训练——
靶子用一套库,defender 用另一套,每个 adapter 用"本架移动 + 自己一个攻击
clip"——它们互相不需要知道对方的动作空间。控制权切换(托管/窗口、meta
换将)是**硬切换**:切换介质只有两样——物理身体状态(仿真自动连续)与
**环境观测**;切进来的策略拿观测出动作即可,环境内部的播放簿记(谁在执行
哪条 clip 哪一帧)由环境自己维护,不构成策略间的契约。原子单元互相
oblivious——meta 组合层切换的是"谁接管身体",单元彼此无接口。

**观测的中性纪律(已裁决)**:观测编码**禁止包含动作空间相对量**
(锚点 id one-hot 等)——一旦混入,单元间耦合就从这个后门回来。
执行状态只许编码为中性量:相位进度标量、锁定时长、tracker 当前参考帧的
物理位姿。这条纪律同时是好的设计压力:逼着观测成为纯感知。

**环境的职责(记账,不是契约)**:命中计分(atom 窗口判定)、eval 分账
归因、镜像对应,全部在 harness 内部完成,依赖环境自己的播放簿记。
**世界内容规则**:一个世界装载的剪辑 = 全部参与者剪辑表的并集
(如 defender 世界里靶子库与 defender 库、池里全部攻击 clip 都要在)。

**掩码的消解**:动作空间 = 合法集本身,不再有运行时静态掩码——
非法动作结构性不可表示。剩下的唯一动作约束是 atom 锁定期语义
(interior 不可跳入、锁定中强制 continuation),那是运行时状态机而非掩码。

**底座库的角色重述**:v32/data/base_library 是**框架提供的一份公共剪辑
资源**(移动+防守,双架 28 clips,顺序固定)——它是靶子/defender/adapter
剪辑表的取材来源,不是任何单元必须全集使用的统一动作空间。
各单元从中取子集(adapters 另加自己的攻击 clip),剪辑表内容写入单元元数据。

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
  "clip_list": [{"clip": "rs_advance", "sha256": "...", "n_anchor": 11}, ...],
  // ^ 有序剪辑表(顺序固定=动作索引语义),每条含内容哈希;单元动作空间的完整定义
  "skill": {"id": "...", "sha256": "..."},        // 仅 skill_adapter
  "protocol_sha256": "...",                        // 训练协议指纹
  "parents": {"pool_sha256": "..."},               // defender/meta 依赖的冻结池
  "training": {"script": "...", "git_commit": "...", "seed": 0, "updates": 300},
  "created": "ISO8601"
}
```

**加载契约(统一推理)**:任何消费方拿到 unit_dir 即可独立加载执行——
读元数据 → 按 clip_list 装剪辑表 → 装 tracker → 装 checkpoint,即得可执行
单元。观测构造、tracker 配对全部自足,禁止任何"到别处查元数据"的考古行为。
剪辑表内容可以按引用(指向 base_library/技能包的哈希条目)也可以内嵌拷贝,
解析器对两者透明。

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
| **底座库剪辑表设计**(纯设计,零数据成本) | 定死底座库的有序剪辑表(双架 28 clips 顺序固定)——它是靶子/defender/adapter 剪辑表的取材来源 | 表格评审 |
| 底座库构建(双架齐建) | 14 右架原稿 + 14 严格镜像 = **28 clips 一次建全**,锚点按剪辑表顺序编号 | 不变量测试:锚点-帧对齐、continuation 结构;镜像 FK 误差 ≤1e-5m |
| 种子技能装载 | 13 个右架攻击 clip 各自过 SkillSpec 硬校验(atom 窗口/打击部位/站架声明 rs/fps/布局),逐 clip 独立——**攻击片段不入底座库;adapter 的剪辑表 = 本架移动子集 + 自己的攻击 clip** | spec 校验 + atom 段角色标注复查 |
| 注册表构建 | trackers.json(18 条:checkpoint+sha256+adapter 版本)+ skills.json(**第一期 13 条 rs**,spec+哈希) | 逐条可加载冒烟 |
| ~~攻击 clip 镜像~~(**第二期任务**,本期不做) | 13 个右架攻击 clip 严格运动学镜像;atom 窗口继承;打击部位 L↔R 翻转;镜像产物只是又一批输入片段,各自构成独立技能包 | 同底座镜像验收标准 |

产物写入 `library/` 与 `registry/`,全部内容哈希化——此后任何数据变更
产生新哈希,下游产物按哈希追溯有效性。

## 6. 阶段 1:靶子池(Target Pool)

### 6.1 训练脚本 `train_target.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--lib` | 底座库路径(含 canonical 锚点地图) | 必填 |
| `--stance` | 站架 rs/ls——决定剪辑表取底座的哪半边(每靶单架,分架独立训练) | 必填 |
| `--seed` | 该靶子的种子(决定网络初始化与训练噪声) | 必填,逐靶不同 |
| `--num-updates` | PPO 更新预算 | 100(靶子学习任务极简,2026-12-26 裁决) |
| `--num-envs / --num-steps` | rollout 拓扑 | 2048 / 8 |
| `--trunc-min/max` | 回合随机截断(macro 步) | 30 / 50(3-5s 短回合) |
| `--num-opponents` | 对手席位的随机 actor 数(行为多样性来源) | 8 |
| `--out-dir` | 产物目录 | 必填 |

奖励**固定不可调**(协议本体,故不设参数):`rew = −w_face·θ − r_down·fell_self`,
w_face=0.5, r_down=20。对手 = 进程内构造的随机 actor,均匀采样。
双方低层 = supermimic。剪辑表 = 本架 movement+defense(全部锚点合法,无攻击 clip)。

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
| `--skill` | 技能注册名(决定攻击 clip/计分部位);**亦可为注册表外的任意合法 SkillSpec 路径——开放输入** | 必填 |
| `--target-pool` | 靶池清单路径 | `target_pool.json` |
| `--num-updates` | 预算 | 300 |
| `--num-envs / --num-steps` | 拓扑 | 2048 / 16(atom 决策信用视野) |
| `--seed` | 种子 | 0 |
| `--init` | 初始化方式,固定 cold(协议本体) | cold |
| `--out-dir` | 细胞目录 | 必填 |

运行时语义:attacker 对手 = 靶池均匀采样;attacker 剪辑表 = movement_{stance(skill)}+本技能攻击 clip(单架,永不双架,无防守 clip——§3.1);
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
| R1 | 锚点调度范式(§3.1):单元自含剪辑表、零耦合、观测中性纪律 | 采纳/否决——阶段0数据已按兼容此范式的方式建成 | 一切 |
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
| R12 | Defender 剪辑表单架 vs 双架 | **已裁决:双架通用**(2026-12-26,见 §2.1)——底座双架第一期即齐建,本裁决**第一期直接生效** | — |
| R13 | 元策略组件是否限单架 | **已裁决:不限,不需要换架桥**(2026-12-26,见 §2.1;第二期事项)——若实证转换期倒地率异常再回议 | — |
