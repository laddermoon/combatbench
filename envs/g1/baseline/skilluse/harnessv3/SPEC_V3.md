# SPEC_V3 —— 单技能 Tracker 应用能力测量 Harness(v3.0 草案)

> 状态:**草案 v0.1,待评审**。本文把 `bootstrip.md` 的意图展开成可实施规格。
> 机制底座:`../harnessv2/SPEC_V2_2_1.md` + `../harnessv2/SPEC_V2_2_2.md`。
> 本文只定义 V3 相对 V2.2.2 的**实验单位、输入契约、混合 tracker 编排、训练/评估协议与指标**。
> 未提及的战斗机制、原子段、奖励、计分、倒地处理、随机截断、PPO 超参,一律继承 V2.2.2;若冲突,以本文为准。

---

## 0. 一句话定义

V3 是一个**单技能闭环测量 assay**,不是固定技能库 league:

$$\mathrm{Assay}(c,T_A;T_0,B)=\mathrm{Eval}\big(\pi_A,\pi_D\big)$$

其中:

- `c`:输入的一个 Combat 技能片段;
- `T_A`:被测 tracker,只用于 attacker 侧;
- `T_0`:公共防守 tracker,V3.0 固定为自复现 `supermimic`;
- `B`:固定 RL 方法、预算、种子与评估协议;
- `(π_A,π_D)=CoTrain_B(c,T_A,T_0)`:在同一规则下共同训练出的一个 attacker 与一个 defender;
- 输出 `Metrics(c,T_A)`:一个结构化指标向量,表示 tracker `T_A` 对技能片段 `c` 的闭环应用能力。

核心语义:**给定同一个技能、同一个公共防守 embodiment、同一份训练预算,不同 tracker 谁更能把这个技能用出来。**

---

## 1. 设计目标与非目标

### 1.1 目标

1. **测量单元缩小到 `(skill_clip, tracker)`**,使每个测量任务独立、便宜、可并行;
2. **defender embodiment 标准化**,去掉 attacker-tracker × defender-tracker 交叉矩阵;
3. **保留对抗性**:defender 不是静止靶子,而是按同一预算训练出的技能特异防守者;
4. **继承 V2.2.2 的战斗经济学**,避免另起一套奖励/计分口径;
5. **支持未来任意 combat clip 输入**,而不是把 benchmark 永远绑定到 ELITE 的 13 个攻击 clip。

### 1.2 非目标(V3.0 明确不测)

- 不测 tracker 的防守能力、闪避能力或被击打后的恢复能力;
- 不测多技能组合、连招、meta 调度或自由格斗上限;
- 不测纯 tracking error;tracking error 只是底层诊断,不是本 benchmark 输出;
- 不测有反击威胁下的完整交锋价值(defender 无攻击动作);
- 不自动做动捕 retarget、技能切分、原子段标注或打击部位标注;
- 不直接产出“tracker 综合排行榜”;排行榜只能由外部在选定 skill suite 后对 pair-level 结果聚合得到。

---

## 2. 概念分层

| 层 | 对象 | 说明 |
|---|---|---|
| motion library | 基础移动库 `M`、防守库 `D`、输入攻击 clip `c` | 高层策略可选择的锚点动作来源 |
| tracker | `T_A` / `T_0` | 低层运动跟踪控制器,把参考帧变成机器人 PD 动作 |
| high-level policy | `π_A` / `π_D` | PPO 训练出的锚点选择策略 |
| embodiment assignment | role → tracker | attacker 用 `T_A`,defender 用 `T_0` |
| measurement | `Metrics(c,T_A)` | 冻结最终 policy 后的对战表现 |

必须区分:**tracker 是执行载体,attacker/defender 是上层策略。**V3 测的是“tracker + 固定预算下可学到的适配策略”的组合表现,而不是裸 tracker 的开环跟踪精度。训练全过程中 tracker 权重冻结,不允许针对某个 skill 再 fine-tune tracker;否则测量的就不再是同一个输入 tracker。

---

## 3. 角色定义

### 3.1 Attacker

- embodiment/tracker:被测 tracker `T_A`;
- 动作空间:基础移动库 `M` + 输入技能 clip `c`;自由态跳转目标只能是 `c` 的 entry/post 锚点,锁定期只能 continuation;
- 不允许使用防守库 `D`,也不允许使用任何其他攻击 clip;
- 技能 `c` 的原子段沿用 V2 硬锁语义:进入后必须执行到原子段结束;
- 奖励:沿用 V2.2.2 攻击者奖励(命中得分 + 击倒奖励 + 挥空罚 + 攻击者 shaping)。

### 3.2 Defender

- embodiment/tracker:公共 tracker `T_0`,V3.0 = 自复现 `supermimic`;
- 动作空间:基础移动库 `M` + 防守技能库 `D`(block/dodge/duck);
- 无攻击动作,不能主动打击 attacker;
- `getup` 沿用 V2.2.2 规则剔除,`quick_retreat` 保留;
- 奖励:沿用 V2.2.2 防守者奖励(攻击者零和收益取反 + 防守者 shaping)。

### 3.3 非对称性的解释

Defender 是**测量仪器**,不是公平比赛中的对等选手:

- 它使用固定的高质量公共 tracker,目的是提供稳定、强硬的防守压力;
- attacker 没有反击威胁,因此结果不能被解释为完整格斗实力;
- 本 assay 更准确的命名是:**offensive skill usability under adaptive defense**。

---

## 4. 继承 V2.2.2 的机制(不在本文重复推导)

以下机制完整继承,不得在 V3 中静默修改:

| 机制 | 继承内容 |
|---|---|
| 时间层级 | 200Hz physics / 50Hz control / 10Hz macro,1 macro = 5 控制步 |
| 原子段 | 输入攻击 clip 的 entry/interior/post 分类、硬锁、锁定期唯一续播动作 |
| 连续回合 | 唯一终止方式是随机截断 `U{150,300}` macro,全部 bootstrap |
| 倒地处理 | 倒地者同 macro 结算后原地站立重置,朝向对手,必要时满足 1m 最小间距 |
| 倒地定价 | defender 被击倒 ±20 零和;attacker 自摔 -0.5 单边 |
| 打击计分 | 10N 阈值、五层目标、踢/拳分表、攻击部位权重、单次执行取最大增量发放 |
| 挥空罚 | gen 课表 0 / 0.05 / 0.1;只罚 attacker,不进零和核心 |
| shaping | V2.2.2 的攻击者/防守者朝向、距离、闲置、自摔塑形 |
| 动作掩码 | 双方剔 getup;defender retreat 保留;free/locked 动态掩码 |
| PPO/网络 | 观测结构、512×512 actor/critic、动态掩码分布、γ/λ/num_steps 等沿用 V2.2.2 |
| 版本池 | gen 快照、barrier、段胜负账本、PFSP 思想沿用,但按 V3 的两角色结构简化 |

---

## 5. Skill 输入契约

V3 的 attack library 不再固定。每次 assay 输入一个 **Skill Package**。ELITE 的 13 个攻击 clip 只是第一批兼容 seed corpus,不再是 benchmark 定义本身。

### 5.1 必填字段

```yaml
schema: combatbench.skill/v1
skill_id: elite_roundhouse_leading_right   # 全局唯一,建议 `<source>_<name>`
display_name: Roundhouse leading right
source:
  kind: elite_clip                         # v3.0: elite_clip | external_elite_format
  clip_name: accad_m2ma_kicks_g11_roundhouse_leading_right
  path: null                                # external_elite_format 时必填
motion:
  fps: 50
  joint_layout: g1_elite_v1                 # 必须与 harness 运行时库一致
semantics:
  cat: roundhouse                           # 非空语义标签,见 §5.3
  attack_type: kick                         # kick | punch
  atom_window_rel_v2lock: [10, 75]           # 与 V2 atom_table 相同的输出 clip 相对帧语义
  allowed_strike_groups: [R_FOOT, R_SHIN]    # GROUP_NAMES 子集
provenance:
  source_dataset: ACCAD
  annotation: atom_annotations.json
  notes: optional free text
```

### 5.2 校验规则(fail loud)

装载 Skill Package 时必须硬校验:

1. `atom_window_rel_v2lock = [s,e]` 满足 `0 <= s < e`,且按 V2 规则不超出最后一个锚点;
2. 至少存在一个 entry 锚点;interior 锚点不可作为跳转目标;
3. `allowed_strike_groups` 非空,且全部属于 `L_HAND/R_HAND/L_FOOT/R_FOOT/L_SHIN/R_SHIN`;
4. `attack_type=punch` 时只允许 `*_HAND`;`attack_type=kick` 时只允许 `*_FOOT/*_SHIN`;
5. 外部 clip 必须已经转换为 ELITE runtime library 兼容格式(含帧数据、anchor_info 片段、clips_meta 片段;anchor stride 与 V2 相同为 5 帧);V3.0 **不做**自动 retarget/补帧/切分;
6. clip 帧率必须为 50fps,关节顺序/量纲必须符合 `joint_layout`;
7. 任何缺失字段、越界窗口、非法打击组、空类别/非法类别字符都直接报错,禁止静默降级。

### 5.3 类别标签与观测维度

`semantics.cat` 是攻击 clip 的语义标签,要求为非空 snake_case token(字母/数字/下划线),**不要求**属于 ELITE 既有类别词表。这样 V3 才能接收真正的新技能片段,而不是只换 motion 不换标签。

V3.0 不要求不同 skill run 之间共享攻击类别 one-hot 语义:

- 每个 assay 的 policy 都从零训练,不存在跨 run 加载同一 actor 的需求;
- 严格比较只发生在相同 `skill_hash` 的 run 之间,此时类别标签与观测维度必然一致;
- run-level category vocabulary = 固定 movement/defense 类别 + 输入 attack cat,按稳定顺序编码并写入 `category_vocab_hash`;
- action space 大小也允许随 clip 锚点数变化;跨 skill 的网络权重兼容不是目标。

一个输入 clip 在 V3.0 中必须有单一主类别;若一个片段包含多个语义技能,应先拆成多个 Skill Package,而不是给一个 clip 标多个 cat。肘/膝/头等当前六打击组无法归因的攻击类型仍不支持——这不是类别标签问题,而是 strike sensor/scoring 尚未建模对应攻击部位。

### 5.4 内容哈希

每个 Skill Package 计算 `skill_hash`:

- 覆盖运动帧内容、锚点表、原子段、打击组、类别、fps/joint layout;
- 不覆盖自由文本 notes;
- `skill_hash` 写入训练与评估产物。只有 `skill_hash` 相同的输出才认为是同一道题。

---

## 6. 训练协议

### 6.1 基本结构:1+1 两进程 league

每个 `(c,T_A)` 独立训练一对 policy。两个 learner 默认均**从零初始化**,不允许跨 skill/tracker warm-start;warm-start 会改变固定预算语义,只能作为单独对照实验。

- attacker learner 一个进程;
- defender learner 一个进程;
- 两进程按 gen barrier 交换快照,结构继承 V2 league;
- 因为只有两个角色,原 13+1 席位选择消失,PFSP 只剩**对同一对手历史版本的版本选择**。

版本键逻辑上为:

```text
(skill_hash, attacker_tracker_hash, defender_tracker_hash, role, gen, seed)
```

实现上可简化为 run-local `(role, gen)`,但必须能从 run metadata 还原完整键。

### 6.2 混合 tracker embodiment(本版最关键新增语义)

tracker 绑定**逻辑角色**,不是固定 robot index。

| 训练进程 | learner | robot_a | robot_b |
|---|---|---|---|
| attacker process | attacker | attacker policy + tracker `T_A` | defender opponent snapshot + tracker `T_0` |
| defender process | defender | defender policy + tracker `T_0` | attacker opponent snapshot + tracker `T_A` |

canonical evaluation 一律采用:

```text
robot_a = attacker policy + T_A
robot_b = defender policy + T_0
```

也就是说,V3 必须把 V2 eval 中的 per-rb dual-tracker 机制提升为训练期一等能力。attacker/defender 的训练 embodiment 必须与最终评估 embodiment 一致,不允许训练时同 tracker、评估时换 tracker。

### 6.3 共同训练语义

V3 默认 attacker 与 defender 是**共同训练**的一对:

- attacker 学会针对该技能选择接近、入口与时机;
- defender 学会针对该技能和该 attacker tracker 的出手分布进行防守;
- 两者通过 gen 快照形成非 stationary 但受控的 1v1 版本池。

不在 V3.0 做“先训 defender 再冻结训 attacker”或反向两阶段流程;这会改变测量语义,若需要应作为对照实验。

### 6.4 默认预算

第一版预算参照 V2.2.2,按**每个 learner**计:

| 项 | formal | smoke |
|---|---:|---:|
| num_envs | 1024 | 64 |
| gen_count | 16 | 3 |
| updates_per_gen | 50 | 2 |
| num_steps_per_env | 16 | 16 |
| 截断 | `U{150,300}` macro | 同左 |

seed 规则:

```text
attacker learner seed = base_seed
defender learner seed = base_seed + 101
```

`base_seed` 默认 0。所有 RNG 初始化、探索噪声、sync 快照与 eval seed 必须写入 config。

### 6.5 对手池与 PFSP 简化

- attacker 的对手池只包含 defender 的历史版本;
- defender 的对手池只包含 attacker 的历史版本;
- seat-level sampling 在 1+1 下必然坍缩为唯一对手角色,不需要实现;
- version-level PFSP 不变:gen1 只打 gen0;gen `g>=2` 在版本 `1..g-1` 上按 V2 PFSP 公式采样,并保留 `0.5 × PFSP + 0.5 × latest` 的混合规则;
- 段胜负账本仍按 V2.2.2 的零和核心记账,用于版本选择。

### 6.6 训练产物与可复现性

每个 assay 的 run root 必须包含以下逻辑产物(具体目录名可由实现调整,但信息不得缺失):

```text
run_root/
  skill_spec.yaml          # 输入 Skill Package 的完整拷贝
  league_config.json       # budget/seed/tracker/hash/code version/base library hash
  sync/                    # attacker/defender 逐代快照与 barrier 状态
  attacker/                # attacker learner 日志、checkpoint、final policy
  defender/                # defender learner 日志、checkpoint、final policy
  eval/stats.json          # §8.4 schema 的主结果
  eval/videos/             # §7.3 验收视频
```

`league_config.json` 至少记录:git commit、工作区 dirty 标记、attacker/defender tracker 名与 checkpoint hash、movement/defense base library hash、category vocabulary hash、skill hash、base seed、num_envs、gen/update 预算、PFSP 参数、随机截断区间。

---

## 7. 评估协议

### 7.1 被评对象

评估使用训练结束后的最终冻结 policy:

```text
attacker final policy + candidate tracker T_A
vs
defender final policy + public tracker T_0
```

不需要、也不允许把其他 tracker 的 attacker/defender 混入该 run 的主指标。跨 tracker 对比发生在**不同完整 assay 的结果之间**,不是同一战场内的交叉 pairing。

### 7.2 标准开局与回合

沿用 V2.2.2 eval:

- 16 parallel envs;
- 每 env 300 macro = 30s;
- seeds 100..115;
- 双方标准 idle 站姿,2m 面对面,零速度;
- 同一套开局在所有 `(clip, tracker)` assay 间复用;
- 倒地不终结,按训练同一协议原地重置,回合打满;
- 高层 policy 采用与 V2.2.2 eval 相同的 stochastic rollout 口径。

### 7.3 视频

每个 assay 至少输出:

- 1 段单 env、seed 100、30s 视频;
- overlay 标明 attacker tracker、defender tracker、skill_id、命中窗口、倒地事件;
- 视频是人工验收材料,不作为自动指标。

---

## 8. 输出指标

V3.0 输出**指标向量**,不定义唯一的 tracker 综合分。每个 `(c,T_A)` 的结果都必须可独立解释。

### 8.1 主指标(headline)

| 指标 | 定义 | 解释 |
|---|---|---|
| `zero_sum_income_per_min` | `(hit_points + 20 × knockdowns) / minutes` | attacker 零和核心收入率,默认首要报告指标 |
| `hit_points_per_min` | `hit_points / minutes` | 纯打击得分率,不含击倒奖 |
| `knockdowns_per_min` | `knockdowns / minutes` | 击倒频率 |

`zero_sum_income_per_min` 是默认 headline,因为它是战斗规则下直接归属于 attacker 的零和收益;但它不是单独排名依据,必须与 `exec_per_min`、`hit_rate`、`attacker_falls_per_min` 等 guardrails 一起解读。它不能被解释成完整格斗价值,也不能跨不同 harness/rules 版本直接比较。

除特别说明外,`minutes` 指全部 eval env 的累计仿真分钟;所有回合在 V3 eval 中打满 30s。若分母为 0(例如没有任何完结执行),对应 rate 必须写 `null`,禁止写 NaN。

### 8.2 使用与可靠性 guardrails

| 指标 | 定义 | 解释 |
|---|---|---|
| `exec_per_min` | `exec_starts / minutes` | 技能起手频率;过低说明策略不愿或不会用 |
| `hit_rate` | `1 - misses / exec_ends` | V2 口径的非挥空率,包含命中与 graze;不是纯 force-hit rate |
| `miss_rate` | `misses / exec_ends` | 挥空比例 |
| `graze_rate` | `graze_ends / exec_ends` | 碰到但未达命中力阈值比例 |
| `attacker_falls_per_min` | attacker 自摔次数 / minutes | tracker 控制可靠性成本 |
| `knockdown_income_share` | `20×knockdowns / (hit_points + 20×knockdowns)` | 是否过度依赖击倒刷分,健康线沿用 <40% 作为警示而非硬门槛 |

### 8.3 解释性指标

| 指标 | 解释 |
|---|---|
| `tier_hits` | shin/mid/torso/head 命中步数分布 |
| `head_hit_share` | 头部命中占比,观察 headhunting |
| `hit_steps_by_part` / `touch_steps_by_part` | 手/脚/小腿接触与命中分解 |
| `pass_rate_by_part` | 各打击部位 touch → hit 通过率 |
| `d_mean` | 平均双方距离 |
| `defender_action_share` | defender 的 block/dodge/duck/移动分布 |
| `entry_hist` | attacker 选择各 entry 锚点的分布(训练期统计) |
| `post_entry_count` | 直接跳入 post 段次数,观察是否把技能当廉价移动 |

### 8.4 结果 JSON schema

```json
{
  "schema": "combatbench.v3_eval/v1",
  "harness_version": "v3.0",
  "rules_version": "v2.2.2",
  "skill": {"id": "...", "hash": "...", "cat": "..."},
  "base_library": {"movement_defense_hash": "...", "category_vocab_hash": "..."},
  "attacker_tracker": {"name": "...", "checkpoint": "...", "checkpoint_hash": "..."},
  "defender_tracker": {"name": "supermimic", "checkpoint": "...", "checkpoint_hash": "..."},
  "training": {"seed": 0, "gen_count": 16, "updates_per_gen": 50, "num_envs": 1024},
  "evaluation": {"nenv": 16, "macros": 300, "seeds": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115], "policy_mode": "stochastic"},
  "metrics": {
    "zero_sum_income_per_min": 0.0,
    "hit_points_per_min": 0.0,
    "knockdowns_per_min": 0.0,
    "exec_per_min": 0.0,
    "hit_rate": 0.0,
    "miss_rate": 0.0,
    "graze_rate": 0.0,
    "attacker_falls_per_min": 0.0,
    "knockdown_income_share": 0.0
  },
  "raw": {
    "hit_points": 0.0,
    "knockdowns": 0.0,
    "exec_starts": 0.0,
    "exec_ends": 0.0,
    "misses": 0.0,
    "graze_ends": 0.0,
    "attacker_falls": 0.0,
    "alive_macros": 4800,
    "sim_minutes": 8.0
  },
  "diagnostics": {}
}
```

---

## 9. 可比性与版本纪律

1. **只有以下字段全部相同,两个 assay 才可严格比较**:
   - `skill_hash`
   - movement/defense base library hash 与 category vocabulary hash
   - `rules_version`
   - defender tracker checkpoint hash
   - RL budget/seed protocol
   - eval protocol
2. attacker tracker 必须记录注册名、checkpoint 路径与内容 hash、adapter/config 版本;“supermimic”不是版本号,不能只写名字。
3. public defender tracker 升级后,所有历史分数默认不可直接比较;必须重跑 reference baseline。
4. 每个 skill 推荐先跑 `(same skill, supermimic attacker)` 作为 reference assay,供报告做相对归一;但归一化指标不是 V3.0 的主输出。
5. V3.0 formal pilot 默认单 seed。若用于公开榜单或论文表格,建议至少 2-3 个 independent seeds 并报告 mean/std;是否纳入正式协议见 §13-R5。
6. defender policy 是按同一预算训练出来的 adaptive opponent,不是固定 artifact。报告时必须避免表述为“面对同一 defender policy”;准确说法是“面对同一 defender embodiment 与同一训练流程产生的 defender”。
7. 指标不是原子段裸执行质量;它同时包含接近、接入、执行、命中/被防、收势恢复等闭环因素。这是设计意图而非误差——V3 测的是 skill usability,不是 isolated motion tracking。

---

## 10. 实现影响面(建议,不是目录强制)

| 资产 | V3 处置 |
|---|---|
| `graph_harness.py` | 复用核心;混合 tracker 通过统一 facade 注入,不改物理/锚点主循环 |
| `cross_eval_v22.DualTracker` | 抽出为可复用模块,支持训练期 per-role/per-rb reset 与 act 路由 |
| `atom_table.py` | 复用;原子段来源从固定 ELITE manifest 扩展为 Skill Package 元数据 |
| `strike_sensor.py` | 复用五层 contact/hit 矩阵 |
| `strike_scoring.py` | 复用计分逻辑;seat→打击组硬编码表改为 Skill Package provider |
| `specialist_common.py` | 不再假设固定 13+1;改为动态构造 attacker/defender 两角色掩码 |
| `league_pool.py` / `league_sync.py` | 复用版本池/barrier;opponent key 简化为单对手角色的版本序列 |
| `train_league.sh` | 新增 V3 编排入口,而不是继续加参数补丁 |
| `cross_eval_v22.py` | 不作为 V3 主评估;新增 direct mixed-tracker `eval_v3` |
| `aggregate_cross_eval.py` | 替换为 pair-level aggregation:rows = `(skill_id, attacker_tracker, seed)` |

建议新增模块边界:

```text
harnessv3/
  skill_spec.py          # Skill Package 装载、校验、hash
  dynamic_library.py     # 基础移动库 + 防守库 + 单技能 clip 组装
  dual_tracker.py        # 训练/评估共用混合 tracker facade
  v3_envs.py             # role-based embodiment、奖励与对手池适配
  train_v3.sh            # 1+1 编排入口
  eval_v3.py             # 主指标评估
  aggregate_v3.py        # pair-level 汇总
```

---

## 11. 不变量与测试要求

1. **tracker 路由不变量**:构造两个记录型 fake tracker,验证 attacker/defender 两个训练进程中 act/reset 的 role→tracker 映射正确;
2. **掩码不变量**:attacker 永远选不到防守 clip 和其他攻击 clip;defender 永远选不到输入攻击 clip;
3. **原子段不变量**:锁定期动作恒等于 continuation;interior 锚点从未作为跳转目标;
4. **倒地重置不变量**:只重置倒地者的物理状态、参考锚点与对应 tracker history;未倒地一方完全不动;
5. **计分不变量**:同一构造接触序列在 V2.2.2 与 V3 skill-provider 路径下得分一致;
6. **schema 测试**:缺 atom、非法打击组、空/非法 cat、越界窗口、错误 fps 全部 fail loud;
7. **smoke**:`supermimic × 一个 ELITE clip` 以 3gen×2update×64envs 跑通训练、sync、final export、eval、视频;
8. **结果 schema 测试**:eval JSON 必填字段齐全,所有率为有限数或显式 null,不允许 NaN 静默进入 aggregation。

---

## 12. 验收标准

### 12.1 工程验收(硬门槛)

- 单个 `(skill, tracker)` assay 的 1+1 编排可以干净启动、barrier 同步、产出双方 final policy;
- mixed-tracker 训练与评估使用同一 role→tracker 映射;
- 全部不变量测试通过;
- eval stats/video 产物完整,aggregation 能按 `(skill, tracker, seed)` 汇总;
- 不需要 cross-eval matrix 即可完成一次测量。

### 12.2 行为验收(参考判读)

- attacker 学到使用输入技能,而不是完全只用移动或卡 score exploit;
- defender 学到移动/防守而非风筝或站桩;
- 视频中攻击段能完整播放,锁定行为符合预期;
- `knockdown_income_share` 异常高、`exec_per_min` 接近 0、`attacker_falls_per_min` 异常高时,必须触发人工 review,而不是直接接受分数。

---

## 13. 评审点与默认裁决

| # | 问题 | 本文默认 | 备注 |
|---|---|---|---|
| R1 | attacker/defender 是否共同训练? | **是** | 这是 bootstrip 最自然解释;分开训练会改变语义 |
| R2 | defender 是否每个 `(skill, tracker)` assay 单独训练? | **是** | 公共的是 tracker/流程,不是固定 defender policy;若改成每技能训一次后冻结,则是另一种 fixed-yardstick benchmark |
| R3 | 是否输出单一综合分? | **否** | 输出指标向量;`zero_sum_income_per_min` 只是默认 headline |
| R4 | 攻击类别是否开放扩展? | **开放显式新标签** | 不要求既有词表;观测/action 维度是 run-local,严格比较限同 `skill_hash` |
| R5 | formal 协议几个 seed? | **pilot 1 seed** | 公开榜单建议 2-3 seeds,待成本实测后定 |
| R6 | 预算是否完全沿用 16gen×50u? | **是,先沿用** | 1+1 已经很便宜;后续可按收敛曲线降预算 |
| R7 | 是否需要 fixed reference defender? | **V3.0 不做** | adaptive defender 是设计选择;moving-yardstick 风险记录 |
| R8 | defender 是否允许反击? | **否** | 反击会改变测量对象,留到 future version |

---

## 14. 明确不做(防止范围蔓延)

- 不做跨 tracker 交叉对战矩阵;
- 不做 meta policy、多技能组合或全库动作选择;
- 不做 defender 攻击能力;
- 不做自动原子段标注、自动打击部位标注、retarget 或动作清洗;
- 不改 V2.2.2 的奖励、力阈值、计分、倒地经济学、PFSP 思想与 PPO 超参;
- 不把 V3 单技能分数直接解释成 tracker 综合格斗排名;
- 不在 v3.0 解决 adaptive defender 的 moving-yardstick 问题,只要求报告中如实声明。

---

## 15. 第一批建议 pilot

为了验证 harness 本身而不是一次铺太大,第一批只做:

1. `roundhouse_leading_right × supermimic`;
2. `jab_right × supermimic`;
3. 若前两项链路健康,再加一个非 supermimic candidate tracker 对同一 clip 的对照。

判读顺序:

1. 工程不变量是否全绿;
2. 训练后 `exec_per_min` 是否非零;
3. 视频中是否确实使用指定技能;
4. 指标向量是否符合直觉;
5. 再讨论预算、seed 数与正式 skill suite。
