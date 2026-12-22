# SPEC V2.2.1 —— Combatbench G1 技能对战系统完整形式化方案

> 本文档完整定义 V2.2.1 的系统规则,不包含任何历史变迁。
> 唯一权威实现:`strike_parts.py`、`strike_sensor.py`、`strike_scoring.py`、
> `graph_harness.py`、`rslrl_adapter.py`、`league_envs.py`、`cross_eval_v22.py`。

## 1. 时间层级与记号

| 记号 | 含义 | 数值 |
|---|---|---|
| $\delta_p$ | 物理子步 | 0.005 s(200 Hz) |
| $\delta_c$ | 控制步 | 0.02 s(50 Hz),= 4 子步 |
| $L$ | macro 长度 | 5 控制步(0.1 s) |
| $f$ | clip 帧号 | 1 帧 = 1 控制步 |
| clip | 动作片段 | 库内 29 个,其中 13 个攻击 clip |
| anchor | 宏观动作 | 467 个锚点,每 5 帧一个 |

决策在 macro 边界进行:宏观动作 = 锚点跳转;两个机器人各自独立决策。

## 2. 原子段与锁定状态机

每个攻击 clip 有一个**原子段** $[s,e)$(打击窗口,帧号,半开区间)。

机器人处于 clip $m$ 第 $f$ 帧时的**锁态**:

$$\mathrm{locked}(m,f) \iff m \text{ 有原子段} \land f < e$$

- 锁定期间唯一合法动作是原子段的续播锚点(动作掩码强制),执行不可打断;
- 到达 $f=e$ 解锁,宏观动作空间重新开放;
- clip 无原子段(移动/防守/起身类)永不锁定。

**一次执行** = 一次连续锁定(跳入原子段首锚 → 到达 $e$ 释锁)。
回合终止/截断造成的未完结执行不结算。

## 3. 打击物理事实(sensor)

### 3.1 打击部位(攻击方 geom)

6 个打击组 $\mathcal{G} = \{L\_HAND, R\_HAND, L\_FOOT, R\_FOOT, L\_SHIN, R\_SHIN\}$:

| 组 | geom |
|---|---|
| 手 | `*_hand_collision`(1 个) |
| 脚 | `*_foot1..7_collision`(7 个) |
| 小腿 | `*_shin_collision`(1 个) |

### 3.2 被打目标分类(防守方 geom)

$$\mathrm{target}(g) = \begin{cases} \text{核心} & g \in \{\text{head,torso,pelvis}\}\_\text{collision} \\ \text{忽略} & g \in \text{shin/foot}\_\text{collision} \\ \text{四肢} & \text{其余 } *\_\text{collision} \end{cases}$$

忽略类(对方小腿/脚)不产生任何记录。

### 3.3 输出矩阵

每控制步输出两张布尔矩阵,形状均为 $[n_{\text{world}}, 2, 6, 2]$
(dim1 = 方向 a击b/b击a;dim2 = 打击组;dim3 = 目标类:0 四肢、1 核心):

$$\text{touch}[w,d,g,t] = \bigvee_{s=1}^{4} \bigvee_{\text{接触 }(x,y)} [x \in g \land y \in t] \quad\text{(任意接触,不滤力)}$$

$$\text{hit}[w,d,g,t] = \bigvee_{s=1}^{4} \bigvee_{\text{接触 }(x,y)} [x \in g \land y \in t \land \lVert F_{xy} \rVert > F_{\text{th}}]$$

力 $F$ 取接触坐标系三分量模长,阈值 $F_{\text{th}} = 10\,\text{N}$。
终止控制步的接触在 auto-reset 前快照保存。

## 4. 席位与有效部位

13 个攻击席位,各绑定一个攻击 clip;每个席位有一张**有效打击部位表**
(`STRIKE_PARTS_V2.md`,用户标注):

$$\mathrm{allowed}(\text{seat}) \subseteq \mathcal{G}$$

当前标注:seat0/1/3/4/6 为 脚+小腿 同侧;seat2/5 仅脚;seat7–12 拳法为单手。
接触若经由未标注部位发生,对该席位不产生记录(既不碰到也不命中)。

防守席位(seat13)无攻击 clip,动作掩码 = 移动类 + block/dodge/duck,**不含 retreat 与 getup**;
攻击席位的掩码 = 移动类全部(含 retreat 与 getup)+ 本席位攻击 clip 的锚点。

## 5. 计分

### 5.1 单次命中分值

$$\mathrm{value}(\text{组}, \text{目标}) = \mathrm{tier}(\text{目标}) \times w_{\text{part}}(\text{组})$$

| | 核心 | 四肢 |
|---|---|---|
| 手/脚($w=1.0$) | 3.0 | 1.0(拳法为 0) |
| 小腿($w=0.5$) | 1.5 | 0.5 |

拳法(HAND 组)对四肢的 tier 为 0。

### 5.2 执行结算

执行期内维护累积量 $p_j$(初值 0,单调不减)。窗口内每控制步:

$$v_{\max} = \max_{\text{组}\in\mathrm{allowed},\,t\in\{\text{核心},\text{四肢}\}} \mathrm{value}(\text{组}, t)\cdot \mathbb 1[\text{hit}]$$

若 $v_{\max} > p_j$:发放增量 $v_{\max} - p_j$ 并更新 $p_j \leftarrow v_{\max}$(单次执行取窗口内最大分值,升级补差)。

### 5.3 碰到与挥空

维护布尔量 $\mathrm{touched}$:窗口内有效部位与有效目标(核心/四肢)有任意接触(touch 矩阵)即置真。
执行完结(释锁)时:

$$\text{miss} \iff p_j = 0 \land \lnot\,\mathrm{touched}$$

| 情形 | 后果 |
|---|---|
| 力超阈值命中 | 计分 |
| 碰到但力未达阈值 | 不得分,不算挥空 |
| 拳力超阈值打四肢 | 碰到,0 分,不算挥空 |
| 完全没碰到有效目标(含只碰到对方小腿/脚) | 挥空,罚 $-\mu$ |

### 5.4 挥空罚课表

$$\mu(\text{gen}) = \begin{cases} 0 & \text{gen} \le 4 \\ 0.05 & 5 \le \text{gen} \le 8 \\ 0.1 & \text{gen} \ge 9 \end{cases}$$

## 6. KO 与终止

| 条件 | 判定 |
|---|---|
| 防守者骨盆高度 $z < z_{\text{fall}} = 0.45$ m | **KO**:真终止,不给 bootstrap;攻击者得 $R_{\text{KO}} = 100$ |
| 攻击者倒地 | **不终止**,可自行起身;记一次自摔事件 |
| 回合超时 | 30 s(300 macro),time_out,可 bootstrap |
| 随机截断 | 每回合抽 $T \sim U\{150, 300\}$ macro,到达即截断(可 bootstrap) |

KO 优先于超时:同一 macro 同时满足按 KO 处理。终止 env 先结算完当 macro 的计分与段记账,再显式复位。

## 7. 奖励装配

### 7.1 零和核心(攻击者视角)

$$K_{\text{core}} = \underbrace{\textstyle\sum \text{命中得分增量}}_{\S5.2} + R_{\text{KO}}\cdot \mathbb 1[\text{防守者本 macro 倒地}]$$

**挥空罚不在零和核心内。**

### 7.2 学习者奖励

$$r_{\text{attacker}} = +K_{\text{core}} + r_{\text{miss}} + S^A, \qquad r_{\text{defender}} = -K_{\text{core}} + S^D$$

其中 $r_{\text{miss}} = -\mu \cdot \mathbb 1[\text{挥空}]$(防守者在对方挥空时不得分)。

### 7.3 塑形项(不对称)

$$S^X = -w_{\text{face}}^X \cdot \tilde\theta - w_{\text{dist}}^X \cdot (d - d_{\text{free}})^+ + \text{(仅攻击者)} - c_{\text{idle}}\cdot \mathbb 1[\text{free} \land d < d_{\text{atk}}] - w_{fs}\cdot \mathbb 1[\text{自摔边沿}]$$

| 系数 | 攻击者 | 防守者 |
|---|---|---|
| $w_{\text{face}}$ 朝向 | 0.05 | **0.5** |
| $w_{\text{dist}}$ 超距 | 0.02 | **0.2** |
| $d_{\text{free}}$ 自由距离 | 0.7 m | **0.85 m** |
| 朝向豁免带 | 对手在右前 $[30°, 90°]$ 扇区 | **对手在前方 $\pm 90°$ 半区** |
| $c_{\text{idle}}$ 闲置罚(每 macro) | 0.02 | — |
| $d_{\text{atk}}$ 闲置距离门 | 1.0 m | — |
| $w_{fs}$ 自摔罚(一次性/次) | 0.5 | — |

- $\tilde\theta$:对手偏离自身朝向豁免带的偏离量(弧度,带内为 0);攻击者豁免带为右前 $[30°, 90°]$ 扇区,防守者为前方 $\pm 90°$ 半区(只有对手处于后半区才受罚,正后方罚满 $\pi/2$);
- 自摔惩罚一次性:`fell` 为 macro 内"站→倒"边沿事件,倒地期间不累计;
- 防守者自身倒地的惩罚即 $-R_{\text{KO}}$ 本身(零和)。

## 8. 初始状态(训练)

reset 时从动力学状态池抽取一帧(关节位置/速度、骨盆高度/朝向、线/角速度),配随机位置与随机朝向:

- 位置:半径 $R = 2.5 - 0.8 = 1.7$ m 内均匀;双机间距 $\ge 1$ m,不满足重采;
- **攻击者**:全池 647 帧,含 getup 帧(倒地开局是训练内容,起身动作在掩码内);
- **防守者**:仅 `nogetup` 子集 461 帧(不会倒地开局);
- 开场即倒地的攻击者不罚自摔(状态初始化非边沿事件)。

## 9. League 编排

- 13 攻击席位 + 1 防守席位,各自独立 PPO;版本池以 (seat, gen) 索引;
- 对手抽样:PFSP(优先级 $p=2.0$、$\eta=0.1$),胜负账本阈值 $\theta_L$,先验 $n_0 = 4$;
- 段账本:段 = 一局(终止/截断/超时为止),段胜负按 $\sum K_{\text{core}}$(不含挥空罚)判;
- 16 代 × 每代 50 次 update;挥空罚课表见 §5.4;
- 观测:97 维基底 + 锚点类别 one-hot + 3 维锁定特征(locked/剩余/原子相位);actor MLP 512×512,掩码分类分布。

## 10. 评估协议

每个 (攻击 tracker, 防守 tracker) 有序配对(含自对战):

- **开局**:双方均严格站立——reset 池只取 idle/stance 帧;逐 env 独立种子(100..115)决定位置/朝向/帧;同批开局在所有配对、席位间复用;
- **规模**:16 env × 13 席位,每 env 最长 300 macro(30 s);
- **终止**:防守者倒地即 KO,该 env 停止累计;超时(30 s)自然结束;
- **指标**:KO 率、KO 平均时刻、平均局长、命中得分/分钟(按实际存活时长归一)、单局总分(含/不含 KO 100 分)、有效命中率、核心命中占比、miss 率、出手/分钟、攻击者自摔次数、平均距离;
- **视频**:单 env、种子 100,每席位一段,KO 后再录 1 秒收尾,最长 30 s,50 fps。

## 11. 常数总表

| 常数 | 值 | 位置 |
|---|---|---|
| $F_{\text{th}}$ 命中力阈值 | 10 N | `strike_parts.HIT_FORCE_N` |
| 核心/四肢 tier | 3 / 1 | `strike_parts.TIER_CORE/LIMB` |
| 脚/手、小腿权重 | 1.0 / 0.5 | `strike_parts.PART_WEIGHT` |
| 拳法四肢 tier | 0 | `strike_parts.GROUP_VALUES` |
| $z_{\text{fall}}$ 倒地阈值 | 0.45 m | `graph_harness.fall_height` |
| $R_{\text{KO}}$ | 100 | `league_envs r_down` |
| 挥空罚课表 | 0 / 0.05 / 0.1 | `league_envs.miss_penalty_for_gen` |
| $w_{\text{face}}, w_{\text{dist}}$ 攻击/防守 | 0.05/0.02, 0.5/0.2 | `rslrl_adapter` / `league_envs` |
| $d_{\text{free}}$(攻击/防守), $d_{\text{atk}}, c_{\text{idle}}, w_{fs}$ | 0.7/0.85, 1.0, 0.02, 0.5 | `league_envs` |
| 随机截断 | $U\{150, 300\}$ macro | `train_league_specialist` |
| macro / 控制步 / 子步 | 5 × 0.02 s × 4 | harness/env |
| 出生半径 / 间距 | 1.7 m / ≥1 m | `graph_harness` |
