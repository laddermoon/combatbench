# AUDIT_V3 —— Harness V3 实现对 SPEC_V3 的符合性审计报告

> 审计日期:2026-12-23
> 审计对象:`harnessv3/` @ commit `afd1a1a5`(feat: 打通 Harness V3 smoke 训练评估闭环)
> 对照基准:`SPEC_V3.md`(v3.0 草案)、`IMPL_PLAN_V3.md`(v0.1)
> 审计方式:全量通读实现源码;与 harnessv2 逐文件 diff 核验继承纯度;检查 `/data1/dev/combatbench_v3/` 真实 smoke 产物;运行 `test_v3_foundation`(5/5 通过)。

---
---

# 第二轮再审报告(修复后复核)

> 再审日期:2026-12-23
> 再审对象:修复 commit `ecaec602`(600 行新增,12 文件)
> 再审方式:逐行读全部变更;对照 SPEC 验证"改对了"而非仅"改了";运行全部测试文件;检查修复后新 smoke 产物(`roundhouse_finalcheck_smoke`/`roundhouse_pintracker_smoke`/`roundhouse_auditfix_smoke_v2`)的 eval JSON、league_config、版本快照、视频帧。

## R0. 再审总判定

**第一轮 6 项严重问题全部修复且有产物级实证,8 项中等问题全部修复或实质解决;确认无偏差的 10 个正面项无回归。实现现已基本具备产出 spec 意义下有效 assay 结果的能力。**

但发现 **1 项既存未修的中等问题**(`test_league_env` 全套 18 个测试因数据文件缺失而崩溃——V2.2.2 继承机制的回归测试层在 harnessv3 完全不工作)与 5 项轻微残余。建议修复 N1 后即可进入 pilot。

### 严重问题复核(S1–S6):全部 FIXED

| # | 判定 | 关键证据 |
|---|---|---|
| S1 | **FIXED** | 输出重构为 `combatbench.v3_eval/v1` 全结构(schema/版本/skill/base_library/双 tracker/training/evaluation/metrics/raw/diagnostics);`zero_sum_income_per_min = (hit_points+20×ko)/sim_minutes` 公式正确;新增 `eval_schema.py` 运行时校验且写出前强制执行(fail loud);真实产物 `roundhouse_finalcheck_smoke/eval/eval_stats_smoke.json` 逐字段核验通过 |
| S2 | **FIXED** | `train_v3.sh` 写 `league_config.json`:git commit+dirty、双 tracker 的 name+checkpoint 绝对路径+sha256(`tracker_meta.py` 静态解析,fail loud)、movement_defense/category_vocab/base/dynlib 四种 hash、skill id/hash/cat、seed/num_envs/gen/updates/trunc/ppo/pfsp 全参数;`skill_spec.yaml` 拷入 run root;版本快照 payload 现含 skill_id/skill_hash/dynlib/dynlib_hash/tracker_pair(实物 sync/gen01/seat*.pt 核验) |
| S3 | **FIXED** | 视频模式不再依赖不存在的 `STRIKE_PARTS_V2.md`;overlay 改用 Skill Package 的 skill_id。实证:`roundhouse_auditfix_smoke_v2/eval/video_overlay_check/seat00.mp4` 真实产出,抽帧确认 overlay 文字 `ATK supermimic elite_m2ma_kicks_g11_roundhouse_leading_right vs DEF supermimic` |
| S4 | **FIXED** | 训练路径三处 cat 探测全部改为 clip-id 驱动:`train_league_specialist` 动态分支用 `build_role_masks`(掩码),`league_envs` 的 `own_attack_clip` 与 StrikeScorer seat_clip 用 `_attack_clip_ids_for_lib`(读 `v3_library.json` 的 attack_clip_id);obs 的 cat one-hot 词表由 harness 从库锚点动态推导(`sorted(set(a_cats))`),新类别自动获得独立维度——开放类别端到端真正落地。掩码语义与 V2 逐条核对一致(双方剔 getup、defender=movement+defense) |
| S5 | **FIXED** | hit/miss/graze rate、core/head share、knockdown_income_share 全部改为分母 0 时输出 null;实证:两个新 smoke eval 的 `exec_ends=0` 时 `hit_rate: null`/`miss_rate: null` 正确落盘;`eval_schema` 校验器强制"有限数或 null"且 `sim_minutes>0` |
| S6 | **FIXED** | eval CLI 重构为 `--run-root` 单入口:`prepare_eval_args` 从 `league_config.json` 自动恢复 dynlib 路径+skill spec+双 run 目录,tracker 名与 checkpoint 逐项比对训练 config,不一致即 raise(embodiment 一致性有了强制机制);`--atk/def-checkpoint` 参数存在但被 config 一致性约束,无法静默跨 embodiment;attacker/defender 强制同 run-root,结构性不可能跨 assay 混评 |

### 中等问题复核(M1–M8):全部 FIXED 或实质解决

| # | 判定 | 说明 |
|---|---|---|
| M1 | **FIXED** | `train_v3.sh --smoke` 现自动 `NENVS=64`(非 smoke 默认 1024),不再依赖手工传参 |
| M2 | **FIXED** | 新增 `validate_against_runtime_artifacts`:锚点 stride=5 且连续、锚点 cat 集合与 `semantics.cat` 一致、`e<=末锚点`、entry 锚点(t<=s)存在性、external npz 实际 fps/joint_names/帧数与库核对——§5.2 装载期 fail-loud 补齐。残留轻微项见 N2 |
| M3 | **FIXED** | cache key 现覆盖 atom manifest+全部 base npz+attack npz 字节;`movement_defense_hash` 改为内容 hash(npz+meta+锚点+atom 条目);新增 `dynlib_hash`;`BUILDER_SCHEMA` 升 `v3dynlib/2` 正确失效旧 cache;**重建确定性实测**:同输入重跑命中既有 cache 目录 `747419b5…` |
| M4 | **实质解决** | 新增:schema 负面测试 6 用例、n_attack=1 PFSP 坍缩逐概率断言、两进程 role→tracker 映射单测、eval schema 正/反校验测试、V2 种子表 vs V3 provider 等价性测试(groups+window 对照)。`test_v3_foundation` 10/10 通过。**但**既有 `test_league_env` 全红——见 N1,§11 回归层仍未闭合 |
| M5 | **FIXED** | `roundhouse_pintracker_smoke`:pintracker-s(攻击)×supermimic(防守)双异 tracker 训练双进程双双跑完(`DONE final_policy`),eval 产出 schema 合法 JSON 且 tracker 元数据正确——`RoleDualTracker` 真实链路首次实践验证通过 |
| M6 | **FIXED** | `post_entry_count`/`entry_count` 已聚合进 eval `diagnostics`(与 tier_hits/by_part/d_mean/defender_action_share 同层) |
| M7 | **FIXED** | 训练 stats 改名 `exec_hit_rate` 并注明口径差异;全仓无下游残留引用旧键 |
| M8 | **未变(可接受)** | 显存双空转/全版本加载为效率观察项,不影响正确性,pilot 阶段可接受 |

### 回归检查(第一轮 §3 正面项)

- 修复 diff 范围核查:`graph_harness/dual_tracker/specialist_common/strike_scoring/atom_table/league_pool` **零改动**;`league_envs` 仅三处注入点+键名修改;`league_sync` 仅加可选 metadata 参数(向后兼容);继承纯度无破坏。
- `build_role_masks` 与 V2 `build_masks` 掩码语义逐条一致(getup 双方剔除、retreat 保留);`tracker_pair_for_learner` 映射与原内联分支逻辑等价且有单测。
- config 硬编码超参与 trainer 默认值逐项核对一致(trunc 150/300、pfsp p2.0/η0.1/adp1.0/decay0.7/n0 4.0、γ0.995/λ0.97/steps16、gen16×50u×1024envs)。

### 新发现问题

**N1(中等,既存未修,非修复引入):`test_league_env` 18/18 全部崩溃——V2.2.2 继承机制的回归测试层在 harnessv3 完全不工作。**
全部错误同为 `FileNotFoundError: harnessv3/STRIKE_PARTS_V2.md`。根因:`strike_parts.py` 的 `TABLE_PATH` 仍指向 `STRIKE_PARTS_V2.md`,而 harnessv3 只带了改名后的 `STRIKE_PARTS_ELITE_SEED.md`(经 diff 二者逐字节相同);`league_envs` 的非 dynlib fallback 分支调用无参 `seat_group_matrix()` 即崩。修复前(bb39ae8d)该 fallback 已存在,属既存问题;第一轮审计只跑了 test_v3_foundation 未发现。**影响**:生产 V3 路径不走 fallback 故无功能影响,但这 18 个测试正是连续回合/五层计分/截断不变量(§11.x、第一轮 P3/P4 项)的回归保护——目前形同虚设,第一轮"确认无偏差"结论在 v3 缺乏可执行的测试层保障。**修复建议**(小成本):将 `STRIKE_PARTS_ELITE_SEED.md` 复制/软链为 `STRIKE_PARTS_V2.md`,或修正 `TABLE_PATH`;修复后需实跑确认 18 测试转绿。

**N2(轻微):cat 与 movement/defense 词表冲突未校验。** §5.3 允许任意 snake_case cat,但若恶意/错误的 Skill Package 用 `cat='advance'`(或 block/dodge/getup 等),攻击锚点会落入 `move` 集合而渗入 defender 掩码——defender 结构性无攻击动作的保证被静默破坏。建议 `validate_raw` 增加 cat ∉ MOVEMENT_CATS∪DEFENSE_CATS 校验。

**N3(轻微):external skill 相对路径在 eval 时会错解。** `load_skill_spec` 将相对 `source.path` 按 spec 文件所在目录解析;eval 用的是 run root 的**拷贝**,相对路径会失去原锚点目录。elite/绝对路径无影响;建议 config 记录原始 spec 绝对路径或要求 external 一律绝对路径并校验。

**N4(轻微,设计取舍):非默认 checkpoint 训练的 assay,eval 必须显式重传 checkpoint 才能通过一致性校验**——fail-loud 方向正确但体验冗余;更顺手的做法是用户未传时默认采用 config 的 checkpoint(仍保留显式不一致即报错)。

**N5(轻微):`league_config.json` 的超参由 shell heredoc 硬编码而非 trainer 自报。** 当前 `train_v3.sh` 不暴露这些旋钮故实际一致;但 trainer 默认值若未来演进,config 会静默失真。长期建议由 trainer 启动时自写或校验。

**N6(轻微):V2/V3 scorer 端到端对照测试仍缺。** 现有的是输入等价性测试(groups 矩阵+window 对照 seed 表),非 scorer 级别的同输入同输出全链路对照;鉴于 `strike_scoring.py` 与 V2 逐字节一致,风险低。

### 再审后的 §12 验收判定更新

- §11.7 smoke 验收(训练/sync/final export/eval/**视频**):**首次完整达成**。
- mixed-tracker 验收(impl plan M3):**达成**(pintracker×supermimic 实证)。
- 产出 spec 有效 assay 的能力:schema/config/复现性契约齐备,**达成**(待 N1 修复后可声称测试层闭环)。
- 剩余唯一中等 blocker:**N1**。

---
---

# 第一轮审计报告(存档,问题已全部修复——见上)

## 0. 总体结论

**训练主干链路坚实,评估输出层与可复现性契约严重不完整。**

- V2.2.2 机制继承**无静默污染**:计分/传感器/原子段/版本池/同步/打击部位六个核心文件与 harnessv2 逐字节一致;被修改文件的 diff 经逐行核查只有 V3 注入点。
- 混合 tracker 训练编排(SPEC §6.2 最关键新增语义)**实现正确**。
- smoke 训练闭环(3gen×2update×64envs 双进程 barrier)**真实跑通**。
- 但:**headline 指标从未被计算;eval 输出完全不符合 §8.4 schema;`league_config.json` 根本不存在;视频模式启动即崩;SPEC §5.3 开放类别这一核心创新在训练路径未落地。**
- 以 impl plan 里程碑衡量:约相当于 M1–M4 打通、M5 只有骨架、M6 未开始。当前状态**不具备产出 spec 意义下有效 assay 结果的能力**。

严重问题 6 项,中等问题 8 项,轻微/观察项 6 项。逐项如下。

---

## 1. 严重问题(阻断 SPEC 核心契约)

### S1. eval 输出不符合 §8.4 schema,headline 指标 `zero_sum_income_per_min` 缺失

**SPEC 要求**:
- §8.1:`zero_sum_income_per_min = (hit_points + 20 × knockdowns) / minutes` 是**默认首要报告指标**;
- §8.4:结果 JSON 必须含 `schema/harness_version/rules_version/skill{,id,hash,cat}/base_library/attacker_tracker/defender_tracker/training/evaluation/metrics/raw/diagnostics` 结构块。

**实现现状**(`eval_v3.py` `run_stats`,L252-281):

- `zero_sum_income_per_min` **从未被计算**。仅有 `total_score_with_ko_per_round`(按 round 不按 minute,且非 spec 指标);
- 输出是 V2 cross_eval 的平面结构 `{atk_tracker, def_tracker, atk_run, def_run, nenv, macros, seeds, seats{...}}`,spec 要求的结构块**一个都没有**;
- 无 `sim_minutes` 落盘(spec raw schema 要求);`knockdowns` 以 `ko` 命名散在 seats 下,无 `raw`/`metrics` 分层;
- skill hash、base library hash、category vocab hash 在 dynlib 的 `v3_library.json` 里**已经算好了**,但 eval 没有读出写入结果。

**证据**:`/data1/dev/combatbench_v3/runs/roundhouse_smoke/eval_stats_smoke.json` 全文可验。

**影响**:产出的数字无法回答"这是哪道题、哪个规则版本、哪个 tracker 版本",§9.1 可比性纪律失去执行基础。任何跨 tracker 对比在此输出上都不可严格解释。

---

### S2. `league_config.json` 完全未实现,assay 不可复现(§6.6 破产)

**SPEC 要求**(§6.6):run root 必须含 `league_config.json`,至少记录 git commit、工作区 dirty 标记、attacker/defender tracker 名与 checkpoint hash、movement/defense base library hash、category vocabulary hash、skill hash、base seed、num_envs、gen/update 预算、PFSP 参数、随机截断区间;同时必须拷贝 `skill_spec.yaml`。

**实现现状**:

- 全仓库 grep 无任何 `league_config` 写入;`train_v3.sh` 只产出 pid/log/sync;
- `skill_spec.yaml` 未拷贝进 run root;
- 版本快照 payload(`league_sync.py` `write_version_snapshot`)只有 `actor/legal_indices/role/gen/seat`,缺 impl plan 5.7 明确要求的 `skill_id/skill_hash/tracker_pair/dynlib_hash`。

**连带后果**:

1. §6.1 版本键 `(skill_hash, attacker_tracker_hash, defender_tracker_hash, role, gen, seed)` **无法从 run metadata 还原**(spec 允许 run-local 简化,但前提是可还原);
2. tracker checkpoint 从未解析成实际路径并记录 sha256,违反 impl plan 5.7"尤其默认 checkpoint 不能只记 null,否则 config 不可复现";
3. §9.2"attacker tracker 必须记录注册名、checkpoint 路径与内容 hash"无落点。

**证据**:实际 run `/data1/dev/combatbench_v3/runs/roundhouse_smoke/` 仅有 `attacker/ defender/ sync/ *.log *.pid` 与手工 eval 产物,无 config/spec/eval 目录。

---

### S3. eval 视频模式必然崩溃,§7.3 从未交付

**实现现状**(`eval_v3.py` `run_video`):

- L291 `rows = load_strike_table()` 无条件使用默认路径 `harnessv3/STRIKE_PARTS_V2.md`(`strike_parts.py` L67 `TABLE_PATH`)——**该文件不存在**。harnessv3 只有 `STRIKE_PARTS_ELITE_SEED.md`(impl plan 的有意命名,仅供 materialize 使用)。视频模式启动即 `FileNotFoundError`;
- 即使修掉路径,L320 overlay 用的是固定 13 行 ELITE 表的 `rows[seat]['clip_name']`,而非 §7.3 要求的 **skill_id**;且 seat 索引固定表在单技能语境下语义错误;
- §7.3 要求 overlay 五项:attacker tracker ✓、defender tracker ✓、skill_id ✗、命中窗口 ✓、倒地事件 ✓(KO tag)。

**证据**:全部 run 目录无任何 mp4;§11.7 smoke 验收链(训练→sync→final export→eval→**视频**)最后一环缺失。

---

### S4. 开放类别语义(§5.3)在训练路径未落地

**SPEC 要求**(§5.3):`semantics.cat` 只要求非空 snake_case token,**不要求**属于 ELITE 既有类别词表——"这样 V3 才能接收真正的新技能片段,而不是只换 motion 不换标签"。这是 V3 相对固定技能库的核心语义升级。

**实现现状**:

- `specialist_common.py` 与 harnessv2 **逐字节一致**(diff 证实),`attack_clip_ids()` 靠 `cat in ATTACK_CATS` 固定 14 词表探测攻击 clip;
- 该函数被训练路径三处关键位置使用:`build_masks`(决定 n_attack 与全部席位结构)、`league_envs` 的 `own_attack_clip`、StrikeScorer 的 `seat_clip` 构造;
- 一个带新类别(如 `superman_punch`)的 Skill Package → `attack_clip_ids() == []` → `build_masks` 产出空席位表 → 训练无法构造。幸而是 fail loud(KeyError/ValueError)而非静默错误,但功能上就是不支持;
- **正确的实现已经存在但未被接线**:`v3_roles.py` 按 `v3_library.json` 的 `attack_clip_id`(clip-id 驱动,cat 无关)构建掩码,只被 `eval_v3.py` 与 `test_v3_foundation.py` 引用,训练路径(`train_league_specialist.py` → `build_masks`)没有用;
- graph_harness 的 atom 攻击集**已正确**使用 clip-id(`v3info['attack_clip_id']`),与掩码/scorer 的 cat-based 路径形成实现内不一致。

**为什么 pilot 不暴露**:ELITE 13 个 clip 的 cat 均在固定词表内,cat-based 与 clip-id-based 数值上巧合一致。该缺陷会潜伏到第一个真正的新技能输入——而那正是 V3 的存在意义。

**关联偏差**:impl plan §10/4.1 要求 `specialist_common.py`"不再假设固定 13+1;改为动态构造 attacker/defender 两角色掩码",未执行。

---

### S5. rate null 规则违反(§8.1),实际输出已证实

**SPEC 要求**(§8.1):"若分母为 0(例如没有任何完结执行),对应 rate 必须写 `null`,禁止写 NaN。"

**实现现状**(`eval_v3.py` L256-268):

- `hit_rate` ✓ 正确(`exec_ends == 0` 时输出 null);
- `pass_rate_by_part` ✓ 正确;
- `miss_rate`/`graze_rate` ✗ 用 `max(exec_ends, 1e-9)` 兜底——分母为 0 时输出 `0.0` 而非 null;
- `knockdown_income_share`/`head_hit_share`/`core_share` ✗ 同样 1e-9 兜底。

**证据**:实际 smoke 输出 `exec_ends: 0.0` 时 `miss_rate: 0.0`(应为 null)——这不是边缘 case,而是冷启动 eval 的常态。

**影响**:`0.0` 与 `null` 语义截然不同("从未挥空" vs "无数据"),下游 aggregation 会把"无数据"当成"完美表现"参与统计。

---

### S6. eval 无法指定 tracker checkpoint,跨 embodiment 无防护

**实现现状**(`eval_v3.py`):

- `build_harness` L89 硬编码 `tracker_pair=((args.atk_tracker,None),(args.def_tracker,None))`——CLI 无 `--atk-checkpoint/--def-checkpoint`;而训练侧 `train_league_specialist.py` 有对应参数。任何使用非默认 checkpoint 的 candidate tracker,**评估 embodiment 必然与训练不一致**,且无任何报错;
- 直接违反 §6.2"attacker/defender 的训练 embodiment 必须与最终评估 embodiment 一致,不允许训练时同 tracker、评估时换 tracker"的可执行性——该约束目前没有机制保障,只靠人肉自律;
- eval CLI 是 `--atk-run/--def-run` 自由配对,而非 impl plan 5.9 的 `--run-root` 派生;不校验两个 policy 是否出自同一 assay run,§7.1"不需要、也不允许把其他 tracker 的 attacker/defender 混入该 run 的主指标"无防护。

**影响**:SPEC §15 pilot 第 3 项(非 supermimic candidate 对照)在当前实现下无法正确执行。

---

## 2. 中等问题(契约部分缺失 / 防护缺位)

### M1. smoke 预算 num_envs 不自适应(§6.4)

spec smoke 行为 `64 envs`;`train_v3.sh --smoke` 只切换 gen_count/updates_per_gen(经 `--smoke` 传入 trainer),num_envs 仍是默认 1024,须手工 `--num-envs 64`。实际 smoke run 的 64 即为手工传入。spec 默认值应内建于编排,否则每个 smoke 都依赖调用者记忆。

### M2. Skill Package 校验缺项(§5.2)

`skill_spec.py validate_raw` 已覆盖:schema、必填字段、source.kind、fps=50(声明值)、joint_layout(声明值)、cat 字符、atom window `0<=s<e`、打击组合法性、attack_type×groups 一致性、hash 格式。缺失:

| 规则 | 缺什么 |
|---|---|
| §5.2-1 越界窗口 | `e <= 末锚点` 在 `atom_table.py` 装载时校验 ✓ 但**不在 Skill Package 装载时**;spec 要求装载即 fail loud |
| §5.2-2 entry 锚点存在性 | 未显式校验。实际数据所有 clip 有 t=0 锚点故不显状;external 包无此保证 |
| §5.2-5 external stride=5 | `anchor_info.fragment.json` 的锚点间距未校验 |
| §5.2-6 帧数据与 joint_layout 一致性 | 仅校验 spec 声明值;npz 实际 joint_names/维数未与库核对 |

另:external clip 的锚点 cat 与 `semantics.cat` 的一致性未校验——观测 one-hot 语义依赖该一致。

### M3. dynlib cache key 输入覆盖不全

`dynamic_library.py` L90:key = BUILDER_SCHEMA + skill_hash + `clips_meta.json` 字节 + `anchor_info.json` 字节。**不含** base clip npz 内容与 atom manifest(base clip 条目会拷入产物)。base 库静态的现实下风险低,但一旦 base 库演进而 meta 未变,cache 产出陈旧库,且 hash 表面合法——与 impl plan 5.3"cache key 覆盖 base library hash"的精神有出入(当前覆盖的是 base 的元信息而非内容)。

### M4. §11 不变量测试覆盖缺口

详矩阵见 §4。主要缺口:

- **§11.6 schema 负面测试全无**:`test_skill_spec` 只测 happy path,缺 atom/非法打击组/空与非法 cat/越界窗口/错误 fps 一个都没测;
- **§11.8 结果 schema 测试无**(且因 S1 当前无对象可测);
- **§11.5 V2 fixed-table vs V3 skill-provider 计分一致性对照测试无**(impl plan 7.2 明确要求以 ELITE roundhouse 为对照)——`test_strike_scoring.py` 只测 scorer 数学本身;
- **n_attack=1 下 PFSP 坍缩测试无**:`test_league_pool.py` 是 V2 原样复制,全部用 `n_attack=13`;
- §11.1 fake tracker 测试(`test_v3_foundation.py` `DualTrackerTest`)只覆盖 facade 的 rb 路由,**不覆盖两进程 role→tracker 映射**(即 `train_league_specialist.py` L204-206 的分支正确性)——而这正是最容易接反的地方。

### M5. mixed-tracker 双异 tracker 真实链路从未实践验证

唯一 smoke(supermimic×supermimic)走 `tracker_pair[0]==tracker_pair[1]` 共享实例分支,`RoleDualTracker` 门面路径只有 fake 单测覆盖。impl plan M3 验收"same-tracker 优化与双 tracker 路径都能跑通"后者未证实。宽契约 tracker(`bind_harness`)与 facade 的交互(impl plan §8 风险表第 2 行)完全未经验。

### M6. eval 解释性指标缺失(§8.3)

- `post_entry_count`:extras 里有 `jump_post_a` 原始数据,但 eval 未聚合输出(仅训练 gen stats 有);spec 未注明它是训练专属,理应进 eval;
- `entry_hist`:spec 注明"训练期统计",gen stats 有 ✓,但 eval JSON 无 `diagnostics` 出口(schema 本身有该字段,空对象也应存在)。

### M7. `hit_rate` 训练/eval 同名不同口径

训练 stats:`hit_rate = (core_hits+limb_hits)/exec_ends`(命中执行占比);eval/spec:`hit_rate = 1 - misses/exec_ends`(非挥空率,含 graze)。eval 口径符合 spec ✓,但同名异义横跨两类产物,人工判读 gen 日志时极易误读。建议训练 stats 改名(如 `exec_hit_rate`)。

### M8. 资源/效率观察项

- `mc_tensor_adapter` 每实例内部建 2 个 per-rb impl;双异 tracker 下共 4 个 impl,其中 2 个永不被调用(每侧子 tracker 只收到固定 rb),显存浪费约 2×单 tracker。same-tracker 优化可规避,pilot 无碍,正式多 tracker 测量时是实打实成本;
- 两 learner 进程都经 `load_gen_from_sync` 装载双方全部 seat 版本(含自身 seat),自身版本永不被 PFSP 采样,白占显存;
- dynlib `frame_owners.json` 全部帧标第一锚点 cat,粗糙但仅为兼容产物,无正确性影响。

---

## 3. 审计确认无偏差的项(重要正面证据)

以下各项经逐行核对/数据验证/diff 审计,确认**符合** SPEC,列出以便后续改动时保护:

| # | 项 | 证据 |
|---|---|---|
| P1 | V2.2.2 机制继承纯度 | `strike_scoring/strike_sensor/atom_table/league_pool/league_sync/dyn_masked_categorical/strike_parts` 与 harnessv2 逐字节一致;`ruleset_freeze.json` 完整记录复制源 commit `1dc9412a` 与 sha256/impulse 审计;`graph_harness`(50 行 diff)、`league_envs`(11 行)、`rslrl_adapter`(4 行)、`train_league_specialist`(9 行)diff 逐行核查**只有 V3 注入点** |
| P2 | 混合 tracker 编排(§6.2) | attacker 进程 rb0=T_A/rb1=T_0、defender 进程 rb0=T_0/rb1=T_A,与 spec 表格逐行一致;eval canonical rb0=attacker+T_A ✓;"tracker 绑逻辑角色不绑 robot index"正确实现;same-tracker 共享实例优化正确;`bind_harness` 只绑真实子 tracker |
| P3 | 倒地重置不变量(§11.4) | `reset_fallen_in_place` 只重置倒地者物理/参考锚点/tracker history(`tracker.reset(env_ids, rb)` 正确路由 rb 槽位),未倒地方完全不动;朝向对手/1m 间距/原地均符合;`test_f5*` 回归测试在 |
| P4 | 原子段与掩码语义(§3.1/§11.2-3) | entry/interior/post 分类正确;锁定判 `f<e`;锁定期 continuation 单例;interior 在训练/对手推理/eval 三处掩码一致排除;harness 运行时硬 assert(锁定期动作≠cont、interior 成跳转目标即 raise)比测试更强;attacker 结构性选不到防守 clip、defender 选不到攻击 clip |
| P5 | PFSP 1+1 坍缩(§6.5) | attacker 恒打 defender、defender 恒打 attacker;gen1→gen0;g≥2 版本 1..g-1 上 `(1-x̂)^p`+η 均匀,`0.5×PFSP+0.5×latest` 混合;段账本零和符号判定;全部正确 |
| P6 | 动态库构建 | base=16 非攻击 clip 保序、attack clip 追加 id=16;anchor/continuation(clip 内下一锚点,末锚点 -1)/fid(累积帧号)重编号与原库语义逐一核对一致;原子写+内容寻址 cache 幂等(`test_rebuild_cache_reuses` 通过);`verify_skill_hash` 建库前强制重算,fail loud |
| P7 | 预算/种子/课表(§6.4/§4) | gen16×50u×1024envs、num_steps=16、γ=0.995/λ=0.97、截断 U{150,300} 全 bootstrap、挥空罚课表 0/0.05/0.1(gen1-4/5-8/9+)、倒地 ±20 零和+attacker 自摔 -0.5 单边、种子 base+0/base+101 ✓ |
| P8 | 奖励装配(§3) | attacker=K_core+miss_pen+S^A(含 idle 距离门控)、defender=−K_core+S^D 且不因对方挥空得分;defender 动作空间结构性无攻击 clip、无攻击动作 |
| P9 | smoke 训练闭环(部分 §11.7) | `/data1/dev/combatbench_v3/runs/roundhouse_smoke`:3gen×2u×64envs 双进程 barrier 同步完成、双方 final policy 产出、gen stats 齐全;行为上 attacker exec 非零 |
| P10 | eval 协议参数(§7.2) | 16env/300macro/seeds 100..115/stochastic rollout/标准 idle 站姿 2m 零速度/倒地原地重置打满回合——默认值与机制均正确(问题仅在输出结构,见 S1/S5) |

---

## 4. SPEC §11 不变量测试覆盖矩阵

| §11 要求 | 现状 | 评价 |
|---|---|---|
| 1. tracker 路由不变量(两进程 fake tracker) | `DualTrackerTest` 只测 facade rb 路由 | **部分**——进程级 role→tracker 分支无测试 |
| 2. 掩码不变量 | `test_atom_and_roles` 覆盖 defender 无攻击 clip、getup 剔除 | 基本覆盖(ELITE 路径);新 cat 场景因 S4 无意义 |
| 3. 原子段不变量 | harness 运行时硬 assert + `test_locked_cont_exists`/`test_free_cont_never_interior` | 覆盖 |
| 4. 倒地重置不变量 | `test_f5_non_fallen_robot_untouched`/`test_f5a_history_slot_isolation`/`test_f1/f6` | 覆盖(harness 层);mixed-tracker 下 tracker history 串扰无集成测试 |
| 5. 计分不变量(V2 vs V3 provider 一致性) | **无对照测试** | **缺失** |
| 6. schema 负面测试 | **全无** | **缺失** |
| 7. smoke 全链(训练/sync/export/eval/视频) | 训练/sync/export/eval 已跑通(手工);**视频缺失**(S3) | **部分** |
| 8. 结果 schema 测试 | **无**(且因 S1 无对象) | **缺失** |

---

## 5. SPEC §12 验收标准对照

### §12.1 工程验收(硬门槛)

| 项 | 判定 |
|---|---|
| 1+1 编排干净启动、barrier 同步、产出双方 final policy | ✅ smoke 实证 |
| mixed-tracker 训练与评估同一 role→tracker 映射 | ⚠️ 设计正确但无机制保障(S6:eval 可静默用错 checkpoint;无 config 可核对) |
| 全部不变量测试通过 | ❌ 测试本身缺 3 项(见 §4) |
| eval stats/video 产物完整,aggregation 按 (skill,tracker,seed) 汇总 | ❌ stats 不符 schema、video 不存在、aggregate 缺 skill/seed 键 |
| 不需要 cross-eval matrix 即可完成一次测量 | ⚠️ 流程上成立,但产出不可严格解释 |

### §12.2 行为验收(参考判读)

- attacker 学到使用技能:smoke 太短不足以判定(`exec_starts=1`/10 macro mini-eval),formal 未跑;
- defender 行为/视频判读:无视频无法验收;
- 异常指标触发人工 review 的机制:无(指标都不全)。

---

## 6. 修复优先级建议

**P0(不做则 pilot 数字不作数)**

1. eval 输出按 §8.4 重构:补 `zero_sum_income_per_min` headline、metrics/raw/diagnostics 分层、schema/skill/hash/training/evaluation 块;统一 rate null 规则(修 S5);
2. 写 `league_config.json`(git commit/dirty/tracker 名+checkpoint 路径+sha256/base library hash/category vocab hash/skill hash/seed/预算/PFSP/截断区间)+ 拷贝 `skill_spec.yaml` 入 run root;版本快照 payload 补 impl plan 5.7 字段(修 S2);
3. 修视频模式:overlay 改用 Skill Package 的 `skill_id/display_name` + tracker 名,删除对不存在的 `STRIKE_PARTS_V2.md` 的依赖(修 S3)。

**P1(不做则 pilot 第 3 项与新技能输入无法执行)**

4. 训练路径接入 `v3_roles`/`v3info['attack_clip_id']`,替换 `specialist_common` 三处 cat-based 探测(修 S4);
5. eval 加 `--atk-checkpoint/--def-checkpoint`,按 run-root 读取训练配置做 embodiment 一致性校验(修 S6);
6. 跑一次双异 tracker(supermimic + 任一非 supermimic)的真实 smoke,验证 `RoleDualTracker` 路径(补 M5)。

**P2(完备性)**

7. 补测试:schema 负面、n_attack=1 PFSP 坍缩、V2/V3 计分对照(ELITE roundhouse)、eval schema 校验、两进程 fake tracker 映射;
8. `aggregate_v3.py` 按 impl plan 5.10 补 skill_id/hash/seed/checkpoint 列、多 seed raw count+sim_minutes 加权聚合、异 hash 行分组标记;
9. smoke 自动 num_envs=64;`post_entry_count` 进 eval 输出;训练 stats 的 `hit_rate` 改名消歧。

---

## 附录 A:与 harnessv2 的 diff 审计明细

| 文件 | 关系 | 变化性质 |
|---|---|---|
| strike_scoring.py / strike_sensor.py / atom_table.py / league_pool.py / league_sync.py / dyn_masked_categorical.py / strike_parts.py / specialist_common.py | **逐字节一致** | 继承(注意:specialist_common 的"一致"正是 S4 的根源) |
| graph_harness.py | 50 行 diff | 仅 `tracker_pair` 注入 + v3 atom manifest/attack clip 显式输入,余不动 ✓ |
| league_envs.py | 11 行 diff | 仅 scorer groups 改 SkillSpec provider(含 V3_SKILL_SPEC env 强制)✓ |
| rslrl_adapter.py | 4 行 diff | 仅 tracker_pair 透传 ✓ |
| train_league_specialist.py | 9 行 diff | 仅 tracker CLI 参数 + 两进程 tracker_pair 分支 ✓ |

新增文件:`skill_spec.py / materialize_elite_skill.py / dynamic_library.py / dual_tracker.py / v3_roles.py / v3_strike.py / train_v3.sh / eval_v3.py / aggregate_v3.py / test_v3_foundation.py / STRIKE_PARTS_ELITE_SEED.md / ruleset_freeze.json / IMPL_PLAN_V3.md / SPEC_V3.md`。
impl plan 4.1 中 `v3_envs.py`/`train_v3_specialist.py` 未单独建文件,改为在原文件内注入——SPEC §10 注明"建议,不是目录强制",不算偏差。

## 附录 B:实际产物证据索引

- smoke run:`/data1/dev/combatbench_v3/runs/roundhouse_smoke/`(attacker/defender/sync 齐,无 league_config.json、无 skill_spec.yaml、无 eval/ 目录、无 mp4);
- mini eval:`eval_stats_smoke.json`(nenv=4/macros=10 手工冒烟,非 §7.2 协议;`exec_ends=0` 时 `miss_rate: 0.0` 实锤 S5);
- 单元测试:`test_v3_foundation` 5/5 通过(2026-12-23 审计时复跑);
- ELITE 数据事实:29 clips = 13 攻击 + 16 非攻击;所有 clip 有 t=0 锚点;攻击 clip 锚点 cat 单一且均在 ATTACK_CATS 词表(故 S4 对 ELITE pilot 不显状);block/dodge/getup 在 atom manifest 中 has_atom=True 但被 attack_clips 过滤,行为正确。
