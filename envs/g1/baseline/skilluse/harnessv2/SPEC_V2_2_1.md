# SPEC V2.2.1 —— 在 V2.2 上做小改动(放弃 V2.3 冲量制)

> 状态:草案,待用户标注/裁决。本文档不含代码改动。
> 基线:分支 `v2_2-campaign`(V2.2 + 规则提交)。V2.3 代码保留在 master `766086bb` / tag `v2.3-impulse-draft`,**不再推进**,仅取其"塑形/约束不对称"的视角。

## 0. 总原则

1. **改动要小**:V2.2 的整数分档计分、挥空罚课表、席位掩码、原子段表、PPO/league 编排全部保持。
2. **只修三类问题**:(a) 奖励信号泄漏(防守者靠对方挥空得分);(b) 计分口径不合物理直觉(脚/小腿同权、低位打击计分);(c) 训练/评测口径缺陷(无 KO 终止、评测开局污染)。
3. **塑形与约束不对称**(取自 V2.3):对防守者加重约束,对攻击者保持引导,不用同一把尺子。
4. 手部摩擦已在环境侧修改,因此 V2.2.1 **必须全 tracker 重训**,结果不可与 V2.2 直接比较。

## 1. 变更总表

| # | 变更 | 触及位置 | 量级 |
|---|---|---|---|
| C1 | 防守者 shaping 加重:朝向 0.05→0.5,超距 0.02→0.2(攻击者不变) | `league_envs.py` `_assemble_reward` | 小 |
| C2 | 手部摩擦开启(环境侧,已完成) | 环境 | 已做 |
| C3 | 挥空罚移出零和:只罚攻击者,防守者不因对方挥空得分;**挥空罚课表改为 0→0.1(gen1–4 免罚 / gen5–8 0.05 / gen9+ 0.1)** | `_assemble_reward`、`miss_penalty_for_gen` | 小 |
| C4 | 攻击部位拆分:脚 1.0 / 小腿 0.5,按 seat 标注允许部位 | `strike_parts.py`、sensor、scorer、标注表 | 中 |
| C5 | 被打方的小腿、脚不计分(踢击都是高位) | sensor/scorer 目标分类 | 小-中 |
| C6 | ~~训练加防守者倒地终止(KO)~~ **更正:训练里已经有,无需改动**(见 §2、§3);KO=100 分沿用 `r_down`。仅 eval 需要补(C8) | 无 | 无 |
| C7 | 攻击者倒地惩罚加重(保留倒地开局,让它学起身) | `_assemble_reward` `w_fs` | 小 |
| C8 | Eval 重做:双方站立开局、16 个不同种子、KO 终止、30s 上限 | `cross_eval_v22.py` | 中 |

## 2. 现状核实(2026-12 读代码所得)

- **挥空对防守者有收益**:`k_att = hit_points + miss_pen + r_down·fell_def`,防守席位 `sign=-1`,故攻击者每挥空一次(miss_pen 为负),防守者得 +|miss_pen|(gen9+ 为 +0.5)。这是"防守者退得很快、诱使对方挥空"在奖励上的直接激励(待日志验证,见 §8)。
- **防守者没有 retreat 动作**:`build_masks` 显式剔除 retreat 与 getup;其"退"来自 dodge(后跳闪避)、sidestep、bounce、turn。
- **KO 终止训练里已经有(更正我之前的错误判断)**:`graph_harness.py` 删的是 mjlab 层的 `ko` 终止项,防守者倒地终止改在 vecenv 层裁决——`rslrl_adapter.py:264-296`:`fell_def` 为真则该 env 记真终止(不 bootstrap)、先关账再显式物理复位,倒地边沿同时给一次 `r_down=100`;单测 `test_defender_fall_terminal_no_bootstrap` 覆盖。我之前说"训练里没有 KO 终止、防守者会躺着被打分"是读漏了 `rslrl_adapter.py`,**该说法不成立**。真正缺 KO 终止的只有 eval 脚本(`cross_eval_v22.py` 不经过 vecenv 层),旧 eval 的"倒地次数/分钟"因此失真。
- **攻击者已有倒地惩罚**:`shaping -= w_fs·fell_a`,`w_fs=0.5`,相对核心命中 3 分很弱。
- **打击组**:`strike_parts.py` 的 `L_FOOT/R_FOOT` 把 `foot1..7 + shin` 合并;目标只分 核心(head/torso/pelvis)与 四肢(其余全部)。
- **计分状态机**(V2.2):每次执行内 `p_j` 单调取大:核心命中补到 3;四肢命中且 `p_j==0` 记 1;窗口释放时 `p_j==0` 记挥空。
- **场地有围墙(更正我之前的错误说法)**:`arena_circular.xml` 是 16 块 plane 围成的正十六边形,内切半径≈3.41m,墙面摩擦 0.3,地面半宽 3.44m,观测里还有到场心的距离/方向 `arena_dist/arena_dir`。我之前"无物理围墙"的说法来自 `graph_harness.py:314` 的一条**过时注释**(`arena_radius = 2.5  # 无物理围墙,战斗有效半径假设`),我没有对照 XML 就沿用了。该 `arena_radius=2.5` 实际只用于开局采样(出生半径 = 2.5−0.8 = 1.7m)。**因此不需要新增出界规则**。该注释建议在 V2.2.1 实施时顺手修正。

## 3. 奖励设计(C1 / C3 / C6 / C7)

记 K_core = 命中分(含 C4/C5 口径) + R_KO·1[防守者倒地],这是唯一的零和核心。

| 角色 | 奖励 |
|---|---|
| 攻击者 | `+K_core + miss_pen(仅攻击者,≤0) + S^A` |
| 防守者 | `−K_core + S^D` |

- **C3**:`miss_pen` 不再进入 `−K`,防守者在对方挥空时得 0。挥空罚保留课表,终值降为 0.1:gen1–4 免罚 0 / gen5–8 0.05 / gen9+ 0.1(V2.2 为 0 / 0.2 / 0.5,代数分界不变,`miss_penalty_for_gen` 只改数值)。取舍:免罚探索期保留,对低频席位(seat2/6/7/8 曾灭绝)友好;终值 0.1 远轻于 V2.2 的 0.5,命中率约 9% 以上(按四肢命中 1 分口径)就不亏,抑制乱打的力度变弱,需在 supermimic 上验证 miss 率是否上升过多。中间档 0.05 是我取的折中,待你确认。段胜负账本沿用 K_core 口径(与 V2.3 实现一致;账本此前包含挥空罚,属口径变化,需在文档记录)。
- **C1**:`S^D = −0.5·θ̃ − 0.2·(d−d_free)⁺`;`S^A = −0.05·θ̃ − 0.02·(d−d_free)⁺ − idle − w_fs·fell_a`(仅 w_fs 在 C7 调整)。两项共用同一行代码,按角色分叉系数。
- **C6**:训练侧已具备(防守者骨盆 < `fall_height=0.45` → 真终止,KO 奖励 `r_down=100`),无需改动。eval 侧见 §5。
- **C7**:攻击者倒地惩罚 `w_fs` 由 0.5 提到 **2.0(暂定,待确认)**。保留攻击者倒地开局与起身动作(训练目的就是让它学起身);惩罚只作用于"站→倒"边沿,开局即倒地的状态不罚(现有 reset 逻辑已保证)。风险:惩罚过大会压制高摔倒风险的踢法,需看 gen 曲线。

## 4. 计分设计(C4 / C5)

### 4.1 部位与权重

攻击方打击组由 4 个拆为 6 个:`L_HAND, R_HAND, L_FOOT, R_FOOT, L_SHIN, R_SHIN`。

| 攻击方部位 | 权重 w_part | 几何体 |
|---|---|---|
| FOOT | 1.0 | `*_foot1..7_collision` |
| SHIN | 0.5 | `*_shin_collision` |
| HAND | 1.0 | `*_hand_collision` |

### 4.2 被打方分类

| 被打方 | tier |
|---|---|
| 核心:head / torso / pelvis | 3 |
| 四肢(手臂、大腿等) | 1 |
| **小腿、脚(`*_shin_collision`、`*_foot1..7_collision`)** | **不计分(C5)** |

- 拳法打四肢不计分(用户已确认),即拳法对四肢的 tier=0。
- 被打方小腿/脚被打中:不计分、**不算命中**。若整个窗口只碰到这些部位,则按未命中处理(记挥空),原因是踢击本就应当高位。——此点待确认。

### 4.3 单次执行得分

每个窗口内:`value = max over hits( tier(target) × w_part(attacker part) )`,`p_j` 取单调最大,按增量发放(与 V2.2 同构)。

| 情形 | 得分 |
|---|---|
| 脚 → 核心 | 3.0 |
| 小腿 → 核心 | 1.5 |
| 脚 → 四肢 | 1.0 |
| 小腿 → 四肢 | 0.5 |
| 拳 → 核心 | 3.0 |
| 拳 → 四肢 | 0 |
| 任意 → 对方小腿/脚 | 0(忽略) |

### 4.4 标注表(请你填写)

`STRIKE_PARTS_V2.md` 的 `strike_parts` 列取值扩展为 `L_FOOT / R_FOOT / L_SHIN / R_SHIN / L_HAND / R_HAND`,多值逗号分隔,**写出的部位才算有效攻击部位**;权重由代码固定(脚 1.0 / 小腿 0.5),不在表里写。下列"建议"只是我按动作名字的初稿,请你覆盖。

| seat | clip | cat | 原子段 | 现状 | 建议(待你改) |
|---|---|---|---|---|---|
| 0 | roundhouse_leading_right | roundhouse | [10,75] | R_FOOT(含小腿) | R_FOOT,R_SHIN |
| 1 | double_kick | double_kick | [10,105] | R_FOOT(含小腿) | L_FOOT,R_FOOT?(先看视频确认左右) |
| 2 | push_kick_right | push_kick | [0,65] | R_FOOT(含小腿) | **R_FOOT(仅脚,你给的例子)** |
| 3 | front_kick | front_kick | [10,60] | R_FOOT(含小腿) | R_FOOT |
| 4 | sidekick_leading_right | sidekick | [10,65] | R_FOOT(含小腿) | R_FOOT |
| 5 | back_kick | back_kick | [10,80] | R_FOOT(含小腿) | R_FOOT |
| 6 | roundhouse_left | roundhouse | [0,85] | L_FOOT(含小腿) | L_FOOT,L_SHIN |
| 7 | backfist_right | backfist | [5,55] | R_HAND | R_HAND |
| 8 | body_jab_right | jab | [10,35] | R_HAND | R_HAND |
| 9 | jab_right | jab | [15,30] | R_HAND | R_HAND |
| 10 | cross_left | cross | [10,60] | L_HAND | L_HAND |
| 11 | hook_left | hook | [20,70] | L_HAND | L_HAND |
| 12 | hook_right | hook | [10,55] | R_HAND | R_HAND |

视频:`../data/atom_skill/atom_segments_elite/videos_annotation/<clip_name>.mp4`。

### 4.5 实现影响

- sensor 需要把攻击组由 4 增至 6、目标分类由 2 类增至 3 类(核心/四肢/忽略);`seat_group_matrix()` 的返回形状与 `StrikeScorer` 的 `[n_attack,4]` 假设需要同步改为 6。**具体改动面需读 `strike_sensor.py` 后确认**,这里只给预估。
- 单测需补:脚/小腿权重、被打方小腿/脚忽略、拳打四肢=0、仅碰对方小腿时记挥空。
- 得分出现 1.5、0.5 等小数,`mean_k_per_macro` 的尺度与 V2.2 不同,不可直接比较。

## 5. 评测设计(C8)

- **开局**:双方均为站立开局。"站立"= reset 池只取 `idle`(stance)帧,零速度;我之前加的"nogetup"过滤会保留 advance/retreat/sidestep/turn/bounce 的运动中帧(带初速度),**不够严格,需要改成仅 idle**。位置采样沿用(半径 1.7m、间距 ≥1m);开局朝向是否面向对手——待定。
- **种子**:每个配对跑 16 个**不同**种子(逐 env 独立生成器决定开局;动作采样的随机性同样按 env 播种)。同一配对重跑结果可复现,不同配对共用同一批 16 个开局。
- **终止**:防守者倒地(骨盆 < 0.45)= KO,该 env 立即结束并记录首次 KO 时间;无 KO 则打满 30s(300 个 macro)。攻击者倒地不终止,可自行起身,记 `fall_self`。
- **指标**:KO 率、首次 KO 时间(中位/均值)、30s 总得分(含 KO 的 100 分与不含两种口径)、命中得分/分钟(按实际存活时长归一)、有效命中率、核心命中占比、被格挡/未命中、攻击者自摔次数、平均距离。
- **产出**:25 配对 stats + 视频(每席位每配对 1 段,种子 100,KO 后再录 1 秒收尾,最长 30s)。
- **实现状态(已完成)**:`graph_harness.py` 的 reset 池新增 `idle_idx` 额外 key(训练行为不变);`cross_eval_v22.py` 用 `seeded_reset` 逐 env 播种(种子 100..115),`alive` 掩码在 KO/超时后停止累计;`aggregate_cross_eval.py` 新增 KO 率、KO 时刻、局长、单局总分(含/不含 KO)矩阵。动作采样的随机性仍用一个全局种子(`1000+seat`),各 env 的开局由各自种子决定。

## 6. 实施顺序

1. 打 tag 保护现状(建议 `v2.2-campaign-final`),新建分支 `v2_2_1`。
2. 你填完 §4.4 标注表 → 我改 `strike_parts.py` / sensor / scorer,补单测。
3. 奖励装配(C1/C3/C7)与 KO 终止(C6),补单测,跑 smoke。
4. **在 supermimic 上先训一遍(约 2 小时)**,验证:防守者后撤行为、死席位、KO/倒地统计、攻击者自摔率、得分尺度。
5. 验证通过后串行训 holomotion → pintracker → sonic → heft(各约 2–2.4 小时),再自动跑新版 eval。总计约 11 小时,一个主链脚本无人值守。
6. 重训前确认冻结的 tracker 在新手部摩擦下仍能正常跟踪(看各席位原子段内摔倒率)。

## 7. 待你确认

- [ ] §4.2:被打方小腿/脚被打中且无其他命中 → 记挥空(我的默认),还是仅忽略不记挥空?
- [ ] §3 C7:攻击者倒地惩罚 `w_fs` 取值(默认 2.0)。
- [ ] §3 C3:段胜负账本用 K_core(不含挥空罚)口径是否接受。
- [ ] §4.4:13 个 seat 的部位标注。
- [ ] §5:开局朝向是否面向对手;30s 总得分是否含 KO 的 100 分。
- [ ] 死席位(seat6 在 4 个 tracker 上死亡,sonic 的 seat9 也死):本版本是否做缓解(例如延长 gen1–4 免罚期),还是先原样观察。

## 8. 验证清单

- 防守者每 macro 的 clip 使用分布(确认"后撤"来自哪类动作,C3 后是否下降)。
- 防守者 d_mean 与朝向偏离(C1 是否造成走位僵硬)。
- KO 率与首次 KO 时间(C6 之后是否从 0 起来)。
- 攻击者自摔率与 exec/macro(C7 是否压制出手)。
- 各席位存活(exec/macro > 0.002)与 V2.2 对比。
