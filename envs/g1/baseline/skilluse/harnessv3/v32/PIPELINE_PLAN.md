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

家族代表各一(按家族去重后的终定清单):

```
any2track-v2  bfm-zero  cordev  grit  heft  holomotion(v单一代表)  humanoid-gpt
mimic-lite  mosaic  omnixtreme  pintracker(l)  pmt-rgmt  protomotions
scalebfm-m  sonic(单一代表)  supermimic  teleopit  twist2  ufo
```

> 注:holomotion/sonic/pintracker 多版本取代表各一,具体版本号入注册表时锁定。
> 每个 tracker 的注册条目 = {name, checkpoint 路径+sha256, adapter 版本}。

### 1.2 Skill 集:13 个右架原稿 + 13 个左架镜像 = 26 个

ELITE 攻击 clip 全量:腿 7 + 拳 6。**注意:13 个原稿全部为右前架单面语义**
(源数据如此,非设计选择)——技能名中的 left/right 指**打击肢体**而非站架,
例如 cross_left 是右架站姿下的后手(左)直拳。

| 拳(6) | 腿(7) |
|---|---|
| cross_left, jab_right, hook_left, hook_right, backfist_right, body_jab_right | roundhouse_leading_right, roundhouse_left, front_kick, sidekick_leading_right, back_kick, push_kick_right, double_kick |

**套件必须镜像扩增(已裁决)**:对全部 13 个 clip 做严格运动学镜像,
产出左架版本,技能总数 13 → **26**。镜像的机械规则:

- 帧数据:左右肢体互换 + 世界数组按真矢量/赝矢量反射(沿用防御 clip
  已验证的镜像管线,FK 重建误差 ≤1e-5m 的验收标准不变);
- atom 窗口:时间区间,不受镜像影响,原样继承;
- 打击部位:左右互换(cross_left 的镜像 = 左架站姿的 cross_right,
  即 `allowed_strike_groups` 中 L↔R 机械翻转);
- 命名规范:技能 id 显式携带站架——原稿 `rs_<name>`,镜像 `ls_<mirroredname>`
  (例:`rs_cross_left` ↔ `ls_cross_right`),注册表构建时定稿;
- 语义 cat 不变(cross 镜像仍是 cross)。

每个 skill 的语义契约(SkillSpec:atom 窗口/打击部位/类别)在数据构建期定死,
入内容哈希。**26 个技能对拳/踢、左/右架、打击肢体形成完整覆盖。**

### 1.3 其他固定件

- **基础动作数据**:8 movement + 6 defense clip(ELITE 非攻击底座;getup 剔除);
- **低层固定件**:supermimic——靶子的低层 tracker、托管期的统一 embodiment;
- **战斗经济学语义**(继承 V2.2.2/V3.1 定稿,重新实现而非继承代码):
  时间层级 200Hz/50Hz/10Hz、原子段硬锁、命中分层计分(踢 shin0.5/mid1/torso3/head5,
  拳 torso3/head5;部位权重 手脚1.0 小腿0.5;10N 阈值;单次执行单一峰值;
  原子段末步交割,中断丢弃)、倒地 ±20 非对称+攻击方自摔 −0.5、
  连续回合+原地站立重置+1m 分离、截断 U{150,300} 顺延至原子段边界、
  朝向豁免 ±90°、免罚距离 0.85m。

## 2. 基石设计决策(先于一切脚本)

### 2.1 全量统一动作库(Universal Library)

**决策:全系统只有一个动作库**——一次构建,锚点编号全系统唯一且固定,
类别词表(canonical cat vocab)固定。库的构成:

```
底座: (8 movement + 6 defense) × (右架原稿 + 左架镜像) = 28 clips
攻击: 13 attack × (右架原稿 + 左架镜像)                = 26 clips
合计: 54 clips(锚点编号全局唯一,构建时定死入哈希)
```

一切角色差异由**掩码**表达,不由库差异表达。**掩码携带站架维度**——
每个细胞是单架宇宙:右架技能的细胞里,底座也用右架(左架底座对它
是非法锚点),反之亦然:

| 角色 | 合法锚点(掩码) |
|---|---|
| 靶子(右架版) | movement_rs + defense_rs |
| 靶子(左架版) | movement_ls + defense_ls |
| SkillAdapter(技能 s) | movement_{stance(s)} + attack_clip(s) |
| Defender | movement + defense(**单架还是双架,决策点 R12**) |
| adapter 池对手(作为对手时) | 各自训练时的掩码原样保留 |

**已知边界(如实记账)**:源数据没有站姿转换动作——左右架两个宇宙之间
**无换架桥**。后果:单细胞永远是单架宇宙(无影响);但阶段 4 元策略若同时
持有左右两架的 adapter,架间切换无干净的身体过渡——这是组合层的固有
数据缺口,补录换架动作是独立的数据工程议题,不在本管线范围。

**理由**:历史上一切维度适配痛苦(163/195 vs 250+、cat 重映射、bias 截断)
都源于"不同世界不同库"。统一库之后:所有高层策略共享同一观测维度与
动作维度,任何 policy 可以不加适配地载入任何世界;池内混装不同 skill/
不同站架的对手零成本。代价仅是掩码维度变大——对学习和计算的影响可忽略。

### 2.2 产物契约:自描述单元(Self-describing Unit)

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

## 3. 生产目录总布局

```
v32_production/
  library/            # 全量统一库构建产物 + 哈希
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

## 4. 阶段 0:数据构建(前置,一次性)

训练之前的一次性数据工程,产出后续一切阶段的输入资产:

| 任务 | 内容 | 验收 |
|---|---|---|
| 攻击 clip 镜像 | 13 个右架攻击 clip 严格运动学镜像 → 13 个左架版本;沿用防御 clip 已验证的镜像管线(关节左右互换+符号表、真/赝矢量反射、四元数共轭) | MuJoCo FK 重建位姿误差 ≤1e-5m,逐 clip |
| 镜像 SkillSpec 生成 | atom 窗口原样继承(时间区间);allowed_strike_groups 左右机械翻转;cat 不变;skill id 按 `rs_/ls_` 规范 | schema 校验 + 哈希入档 |
| 全量统一库构建 | 28 底座(含双架)+ 26 攻击 = 54 clips;锚点全局编号;canonical cat 词表;atom manifest 合并 | 不变量测试:锚点-帧对齐、entry/interior/post 角色、掩码全集性 |
| 注册表构建 | trackers.json(18 条:checkpoint+sha256+adapter 版本)+ skills.json(26 条:spec+哈希) | 逐条可加载冒烟 |

产物写入 `library/` 与 `registry/`,全部内容哈希化——此后任何数据变更
产生新哈希,下游产物按哈希追溯有效性。

## 5. 阶段 1:靶子池(Target Pool)

### 4.1 训练脚本 `train_target.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--lib` | 全量统一库路径 | 必填 |
| `--seed` | 该靶子的种子(决定网络初始化与训练噪声) | 必填,逐靶不同 |
| `--num-updates` | PPO 更新预算 | 300 |
| `--num-envs / --num-steps` | rollout 拓扑 | 2048 / 8 |
| `--trunc-min/max` | 回合随机截断(macro 步) | 30 / 50(3-5s 短回合) |
| `--num-opponents` | 对手席位的随机 actor 数(行为多样性来源) | 8 |
| `--out-dir` | 产物目录 | 必填 |

奖励**固定不可调**(协议本体,故不设参数):`rew = −w_face·θ − r_down·fell_self`,
w_face=0.5, r_down=20。对手 = 进程内构造的随机 actor,均匀采样。
双方低层 = supermimic。掩码 = movement+defense。

### 4.2 产物与下游用法

- 产物:16 个靶子单元(右架 `tgt_r00..07` + 左架 `tgt_l00..07`);右架训练用
  原底座,左架用镜像底座 clip——**定向偏置的消解靠双架混合池,不靠单靶全能**;
- 质检产物:每靶行为视频 + 量化验收(面向保持率/自摔率),写入单元 meta;
- **下游消费**:
  1. 阶段 2 训练/ eval 的对手池(全部 16 个均匀采样);
  2. 阶段 3 的托管控制器(指定其一,固定入协议指纹);
  3. 永不更新——它是仪器,不是选手。

### 4.3 冻结清单 `target_pool.json`

池成员路径+哈希+训练指纹。冻结即仪器标定,此后任何重训产生新指纹、
旧数据作废重测。

## 6. 阶段 2:SkillAdapter 生产

### 5.1 训练脚本 `train_skill_adapter.py`

| 参数 | 含义 | 默认 |
|---|---|---|
| `--tracker` | 被测 tracker 注册名(决定 attacker 低层) | 必填 |
| `--skill` | 技能注册名(决定掩码与计分部位) | 必填 |
| `--target-pool` | 靶池清单路径 | `target_pool.json` |
| `--num-updates` | 预算 | 300 |
| `--num-envs / --num-steps` | 拓扑 | 2048 / 16(atom 决策信用视野) |
| `--seed` | 种子 | 0 |
| `--init` | 初始化方式,固定 cold(协议本体) | cold |
| `--out-dir` | 细胞目录 | 必填 |

运行时语义:attacker 对手 = 靶池均匀采样;attacker 掩码 = movement+本技能;
shaping 沿用攻击侧既定口径(朝向/距离/idle/自摔);截断 U{150,300} 顺延至
原子段边界;挥空无罚。

调度器 `sweep.py --stage adapter`:18 tracker × 26 skill = **468 细胞**,
8 卡排队,断点续跑(细胞目录状态机)。

### 5.2 产物与下游用法

- 单细胞产物:`cells/<tracker>__<skill>/` 内含 adapter 单元(自描述);
- **下游消费**:
  1. 攻击维度榜单的原料;
  2. **冻结 adapter 池的成员**——阶段 3/4 的对手仪器;
  3. 阶段 4 元策略的原子组件(该 tracker 的 13 个);
  4. adapter 作为对手时**携带自己的 tracker**——注册表保证可解析。

### 5.3 评测脚本 `eval_skill_adapter.py`

| 参数 | 含义 |
|---|---|
| `--cell` | 细胞目录(定位 adapter 单元) |
| `--target-pool` | 对手池(须与训练同池) |
| `--nenv / --macros` | 16 / 300(标准开局,seeds 100..115 固定) |

产出 `evals/adapter/<cell>.json`:income/hit_rate/exec_per_min/falls/tier 分布,
**按靶逐个分账 + 汇总**。

### 5.4 统计产品:`report_attack_leaderboard.py`

输入 evals/adapter/ 全部 json,输出:

```
leaderboards/attack.json + attack.md
  - tracker × skill 矩阵(主指标 income/min,辅助 guardrails)
  - 同 skill 跨 tracker 排名(主用途)
  - 同 tracker 跨 skill 擅长谱(次用途)
  - 学习曲线形态附录(300upd 处斜率,判断预算充分性)
```

### 5.5 仪器冻结 `freeze_adapter_pool.py`

输入:细胞矩阵完成情况 + **池构成裁决**(全部 468 个 or 按规则筛选)。
输出 `adapter_pool.json`:成员清单(单元路径+哈希+tracker 绑定+skill)+
冻结指纹。**此后阶段 3/4 面对的对手世界封闭,永不变更**。

## 7. 阶段 3:Defender 生产

### 6.1 训练脚本 `train_defender.py`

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

### 6.2 产物与下游用法

- 产物:`defenders/<tracker>/` defender 单元(每 tracker 一个,跨 26 skill 通用);
- **下游消费**:阶段 4 元策略的防守组件;防守维度榜单原料。

### 6.3 评测与统计产品

`eval_defender.py`(--unit/--adapter-pool/--nenv/--macros):
产出 damage_allowed_per_min、按 attacker 逐个分账、风格分解
(闪避/格挡/干扰占比,判定口径=接触对象×时序)。

`eval_null_defense.py`:无防守基线——同一池 attacker 对纯托管靶子的伤害,
**全系统只测一次,所有 tracker 共用**。

`report_defense_leaderboard.py` → `leaderboards/defense.json/.md`:
防守率(1 − 有防守/无防守)、排名、风格画像、攻防二维联合作图。

## 8. 阶段 4:MetaPolicy 生产

### 7.1 训练脚本 `train_meta.py`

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

### 7.2 产物与下游用法

- 产物:`metas/<tracker>/` meta 单元 = **最终可部署整机策略**;
- meta 单元的 unit_meta 需扩展组件清单字段(13+1 个组件的单元哈希)——
  加载时递归解析,整机自包含;
- **下游消费**:综合榜单;交叉终审(阶段 5);真实部署的候选。

### 7.3 评测与统计产品

`eval_meta.py` → per tracker 池上全口径零和指标 + 组件使用分布。
`report_meta_leaderboard.py` → `leaderboards/meta.json/.md` + **分层诊断报告**
(三层成绩单联合归因:原子弱 vs 组合弱;每 tracker 最终体检)。

## 9. 阶段 5(可选):交叉终审

`run_tournament.py`:meta 单元两两对战,O(n²) 或锦标赛制。
非测量仪器,是应用层验证;只对榜单前列付费。

## 10. 数据流与依赖全景

```
阶段0: 镜像+统一库+注册表(一次性,哈希入档)
        │
        ▼
registry(18T/26S) + library ──▶ train_target ×16 ──▶ target_pool.json(冻结)
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
train_skill_adapter ×468 ──▶ eval ──▶ 榜单1(attack)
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

## 11. 待裁决清单(审阅时请逐项拍板)

| # | 项 | 候选 | 阻塞 |
|---|---|---|---|
| R1 | 全量统一库(§2.1) | 采纳/否决 | 一切 |
| R2 | 产物契约(§2.2) | 采纳/修订字段 | 一切 |
| R3 | holomotion/sonic/pintracker 代表版本 | 注册表锁定时定 | 阶段2 |
| R4 | 靶子数量 8+8 vs 4+4 | 倾向 8+8(已验证的形态) | 阶段1 |
| R5 | 首批技能全量 13 vs 先 4 后扩 | 13 是输入既定;问题在于池冻结时点——若分批,首批池小、后续池要重冻(下游作废)还是多池并存?**倾向一次全量 468 细胞**——注意镜像使成本翻倍(468 × ~33min ≈ 257 GPU·h,8 卡约 32h),预算分配须先认这笔账 | 阶段2调度 |
| R6 | adapter 池构成:全部 468 vs 筛选规则 | 倾向全量均匀;若成本压不住,可按 skill 均匀抽 tracker 代表而非全矩阵 | 阶段2收尾 |
| R7 | 托管靶子指定哪一个 | 固定其一即可,倾向 tgt_r00 | 阶段3 |
| R8 | 窗口后归责 A/B/C | 倾向 A | 阶段3 |
| R9 | defender/meta 预算档位 | smoke 后按学习曲线定 | 阶段3/4 |
| R10 | 元策略 shaping | 初稿沿用轻 shaping,可裁决 | 阶段4 |
| R11 | 细胞 seed 数 | 单 seed 生产 + 抽 2-3 tracker 双 seed 做噪声定量 | 榜单解读 |
| R12 | Defender 掩码单架 vs 双架:防守要学习跨两架通用,还是按对手架分宇宙 | 倾向**双架通用**——防守是被动反应,对手左右架都可能出手,单架 defender 对异架攻击等于半盲;但双架学习成本上升,smoke 实证后定 | 阶段3 |
| R13 | 元策略组件是否限单架:无换架桥,左右架 adapter 混编有物理过渡缺口 | 倾向**首版限单架**(每 tracker 出 rs/ls 两个 meta 或择一架),混编待换架数据 | 阶段4 |
