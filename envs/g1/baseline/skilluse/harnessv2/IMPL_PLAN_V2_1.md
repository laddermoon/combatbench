# IMPL_PLAN_V2_1 — V2.1 实施计划

> 状态:待评审,2026-12-20。
> 配套文档:`SPEC_V2_1.md` v0.3(数学化方案,已定稿)。
> 前提:M1–M5(原子锁定+PPO 内核+league 编排+评估链路)已完成并验收,
> 本文档是在其之上的增量改造,不是重写。

---

## 1. 总览

V2.1 相对已实现 V2 的改动分九块,按依赖关系排序:

```
P0 打击部位配置解析(纯数据)
P1 打击接触 sensor(物理层,不依赖 P0)
P2 原子表限攻击 clip + 防守者掩码去起身
P3 倒地终止机制(取代 KO)
P4 初始姿态池按角色过滤
P5 打击计分状态机 + 奖励装配(依赖 P0/P1/P2/P3)
P6 PFSP 账本改签判定制(依赖 P5)
P7 对手采样攻击者只打防守者(独立,配置级)
P8 训练脚本/统计/meta 移除(收尾)
```

之后是 P9 验证套件、P10 编排 smoke、P11 正式训练准备。

**不改的东西**:锁定机制本身(`locked⇔f<e`、掩码三处一致、PPO 内核重放)、
观测维度 174、shaping 的 face/dist 项、`SPEC_V2_1.md` 已定稿的任何公式。

---

## 2. 各模块实施细节

### P0 打击部位配置解析

**产出**:`strike_parts.py` + `strike_parts.json`(由 `STRIKE_PARTS_V2.md` 表生成)。

- 解析用户已填的表:13 个攻击 clip → `strike_parts` token 集合。
- token → geom 名集合映射:
  - `L_HAND`/`R_HAND` = 手腕+手掌+手指 geoms(与 damage.py 的手部判定同族,按左右分)
  - `L_FOOT`/`R_FOOT` = foot1–7 全部 + shin(小腿),按左右分
- fail-loud:任何 clip 缺/空/未知 token → 训练启动即报错。
- 单测:13 个 clip 全部解析成功;左右分组与 G1 geom 命名实际匹配(查 entity data 验证 geom 存在)。

**关键决策**:解析结果是**静态配置**,训练期不变。geom 索引在 harness 构建时
一次性解析为索引张量。

### P1 打击接触 sensor(`strike_sensor.py`)

**设计**:seat 无关、机器人对称的原始接触事实记录器。

- mjlab Sensor 子类,`decimation=1`(每 substep 采样,contact 是瞬态的,
  不能只在 control step 边界看——damage sensor 同理)。
- 输出:每 control step 一个布尔张量 `[nworld, 2, 4, 2]`:
  - dim1:攻击方向(0 = robot_a 的击打部位碰 robot_b,1 = 反向)
  - dim2:击打组(L_HAND, R_HAND, L_FOOT+shin, R_FOOT+shin)
  - dim3:目标类别(0 = 四肢,1 = 核心=head/torso/pelvis)
  - control step 内 4 个 substep 取 OR(碰上即算)。
- 接触判定:与 damage.py 相同的 `mjwarp.contact_force` 逐 substep 机制,
  geom 对属于「击打组 × 对方全身」即记录,按目标 geom 归类四肢/核心。
- **四肢目标**含对手 foot1–7(D3 暂不剔除,用户裁决)。
- 该 sensor 只记录事实,不关心谁是攻击者、哪个 clip、什么窗口——全部留给计分层。

**注入方式**(重要,不碰共享代码):

- `graph_harness.py` 改为自行构建 env:`make_g1_combat_env_cfg()` →
  修改 cfg(见 P3 删 ko)→ `cfg.scene.sensors` 元组追加 `StrikeContactSensorCfg` →
  `ManagerBasedRlEnv(cfg=cfg, ...)`。
- `mjlab_combat/` 与 V1 零改动。

**验证**:单测构造确定场景(两机器人贴合站位),逐 geom 对注记接触,
验证输出矩阵的行列语义正确。

### P2 原子表限攻击 clip + 防守者掩码去起身

**原子表**:`atom_table.py` 装载时过滤——`has_atom` 仅当 clip 属于 ATTACK_CATS。
防守/起身 clip 的原子窗口全部丢弃,其内部锚点变为可跳入。
下游自动生效:防守者合法动作从不含攻击 clip 内部锚点 ⇒ 防守者永不锁定;
meta 已删除,无需适配。

**防守者掩码**:`league_masks.py` 防守者合法动作在现状基础上再剔除
getup 类 clip 的**全部**锚点(entry/cont 都删——反正倒地即终止,永无用)。
攻击者掩码不变(保留起身 clip)。

**注意**:防守者掩码变化同时影响 learner 采样与对手推理——现成的掩码机制自动覆盖,
无新增不一致风险。

### P3 倒地终止机制(取代 KO)

**env cfg 层**(P1 同一处定制点):删除 `ko` 终止项,保留 `round_timeout`。
HP 归零不再终止回合——HP 流制在 V2.1 完全退场。

**倒地检测**:harness 已在逐控制步统计 `fall_a_steps/fall_b_steps`
(pelvis z < 0.45),直接复用,无新增物理逻辑。

**终止执行**(关键架构决策):

- harness 角色无关(robot_a/b 对称),**不知道谁是防守者**;
  角色知识在 league_envs 层。
- 因此采用**vecenv 侧终止**:harness 在 extras 暴露逐控制步 pelvis-z 跌破阈值事件
  (已有),`league_envs` 在宏步边界聚合后判断「防守者是否在本宏步内跌倒」,
  若是则:
  1. 该宏步记为回合最后一宏步,reward/done 按真终止装配(`time_outs=0`,不 bootstrap);
  2. 调用现成的 `_force_reset_physical` + 宏状态复位(与随机截断同一复位路径);
  3. 账本按段落结算。
- 倒地发生在宏步中途时,余下几个控制步仍被物理仿真(无害,最多 4 步 = 80ms)。

**verifier 关注点**:`terminated` 的 advantage bootstrap 行为必须与普通超时相反,
rslrl storage 的 `time_outs` 写入路径已有 KO 先例可对照。

### P4 初始姿态池按角色过滤

- `_build_reset_pool` 给每个采样帧打来源 clip 类别标签,构建两个池:
  - `pool_full`(现状,含 getup 帧)——攻击者用;
  - `pool_nogetup`(剔除 getup 来源帧)——防守者用。
- `apply_random_init` 增加按机器人分池:`defender_rb` 在 vecenv 构建时传入
  (league 训练里 robot↔角色映射进程内固定:攻击者席位 robot_a=攻击者,
  防守者席位 robot_a=防守者),harness 构造参数化。
- fail-loud 校验:`pool_nogetup` 非空且帧数足够(应占总池大半,起身 clip 占比小)。

### P5 打击计分状态机 + 奖励装配

**`strike_scoring.py`(新模块,纯 torch,league_envs 层)**:

每 env 维护:
- `attacker_seat[n]`(int):本 env 攻击者的席位——攻击者席位训练时恒定;
  防守者席位训练时随对手分配变化(从 `opp_assign` 的版本 key 首元素解析)。
- 执行状态机 per env:`idle`/`in_exec`,`p_j ∈ {0,1,3}`,窗口内命中标志。

**每宏步流程**(全部向量化):

1. 从 harness extras 取:逐控制步 motion id、frame id、sensor 命中矩阵、
   锁定状态、fall 事件、pair 距离。
2. 窗口掩码:`m == c(seat) 且 s(seat) ≤ f < e(seat)`(半开,逐控制步)。
   需要 harness 新增暴露逐控制步 frame id(现状只有 motion/atom 布尔,
   实现时补齐)。
3. 击打组选择:`G(seat)` → 从 sensor 矩阵取对应列(可能多列取 OR,
   如双手 clip 目前不存在但配置允许)。
4. 命中事件:`hit_core = any(窗口内 ∧ 核心列)`,`hit_limb = any(窗口内 ∧ 四肢列)`。
   得分事件:核心命中 → 若 `p_j<3` 则发放 `3-p_j`,`p_j=3`;
   四肢命中且 `p_j==0` → 发放 1,`p_j=1`。
5. 执行边界:锁定于自己 clip 的上升沿 = 执行开始(p_j 清零);
   锁定释放沿 = 执行结束,若 `p_j==0` 发放 −1;
   回合终止/截断导致的未完结执行不罚 −1。
6. 装配 `K_t`(攻击者视角):命中得分 + `R_down`×防守者倒地;
   攻击者倒地不进 K。
7. 终端奖励:防守者倒地终止时 ±R_down 并入当宏步 K。

**奖励装配重构**:`rslrl_adapter.step` 目前在内层算 `w_dealt·credit - w_taken·taken`。
V2.1 改为:

- adapter 只暴露原语(shaping 项、mask、原语张量);
- **奖励装配整体移到 league_envs**(角色知识所在层),攻击者/防守者两套公式
  按 SPEC §6 逐字实现:
  - `r^A = +K + S^A`,`S^A = -w_face·θ̃ - w_dist·(d-d_free)⁺ - c_idle·1[free∧d<d_atk] - w_fs·F^A`
  - `r^B = -K + S^B`,`S^B = -w_face·θ̃ - w_dist·(d-d_free)⁺`(防守者无 idle 项、无倒地弱惩罚——
    防守者倒地即终止,惩罚就是 −R_down 本身)
- `w_dealt/w_taken` 超参退役(防守者也不再按受击计分,用户裁决)。

**own-shaping 的 θ̃**:沿用现状定义(面向/距离相对对手),不改。

**超参**(train_league_specialist 暴露):
`R_down=100`、`c_idle`(默认 0.02,待标定)、`d_atk=1.0`、`w_fs=0.5`、
`w_face/w_dist/d_free` 沿用 V1 口径。

### P6 PFSP 账本改签判定制

- `LeagueLedger.outcome`:弃用 θ 差值口径,改为「段落 K 和符号」:
  `Z = Σ_segment K`(攻击者视角),`Z>0` 攻击者胜,`Z<0` 防守者胜,`Z=0` 平。
- 学习者视角换算:攻击者席位直接记;防守者席位取反(零和保证一致)。
- `SegmentTracker.accumulate` 的 dealt/taken 通道重定向为 K 累积
  (dealt 通道传攻击者视角 K,taken 通道归零弃用);为最小改动,
  账本接口不动,语义改在注释与文档中显式声明。
- `margin()`/`write_version` 的概率口径随之适配(胜负平概率由符号计数出)。

### P7 对手采样攻击者只打防守者

- `attack_defender_prob`:0.7 → **1.0**(攻击者对手池只剩防守者版本)。
- 防守者侧维持现状(均匀采样 13 攻击者席位)。
- 纯配置改动,一行;但要在 smoke 中验证攻击者 gen1+ 的对手全部是 defender key。

### P8 训练脚本/统计/meta 移除

- `train_league.sh`:删 meta 阶段,13+1 席位训完即结束。
- `train_league_specialist.py`:新超参接线;退役超参移除;`make_cfg` 同步。
- 统计指标(`stats` extras 与终端打印)按 SPEC §10 新增:
  - `hit_rate`(命中执行/总执行)、`core_share`(核心命中/命中)、`miss_rate`
  - `down_end_frac`(防守者倒地终止的回合占比)
  - `down_with_hit_frac`(倒地终止中本回合有过窗口内命中的比例——C2 观察指标)
  - `exec_per_ep`(每回合执行次数)、`idle_frac`(free 且 d<d_atk 的宏步占比)
  - `fall_self_rate`(攻击者每回合倒地次数)
  - `hitrate_by_dist`(按出手距离分桶命中率)
- 退役指标:`w_dealt` 相关、`ko` 终止计数(合并入 down_end)、meta 相关。
- `atom_fall_rate` 保留(起身 clip 排除逻辑已在)。

### P9 验证套件

| 验证 | 内容 | 通过标准 |
|---|---|---|
| T-scoring 单测 | 状态机 truth table:窗口边界半开、命中升级 1→3、−1 结算、截断不罚、链式执行、防守者倒地并入 | 全部数值精确匹配 |
| T-sensor 单测 | 构造已知接触场景,验证矩阵行列语义 | 逐 geom 对正确 |
| T-mask 单测 | 防守者掩码无 getup 任何锚点;防守者永不锁定(穷举掩码×原子表不变量) | 通过 |
| T-reset 单测 | pool_nogetup 无 getup 来源帧 | 通过 |
| 接触回放验证 | 固定站姿防守者 + 攻击者按参考动作回放 roundhouse/jab,多距离档位;输出接触标注视频 | 人工目检:命中判定与画面一致 |
| smoke_v2 更新 | 奖励数值断言改写为 V2.1 公式;锁定/掩码/观测维度断言保留 | 全过 |
| test_league_pool | 适配新账本口径 | 全过 |

接触回放验证是关键交付物——打击判定是主观正确性最强的环节,
必须产出用户能直接看的视频证据。

### P10 编排 smoke

- 14 席位(13 攻击+1 防守)单卡编排 smoke,同 M4 规格;
- 验证:攻击者对手全部 defender key(P7)、无 meta 阶段、
  新统计量非 NaN、防守者席位正常进食攻击者版本。
- eval 链路(league_calib/league_ref_eval)适配:V2.1 无 meta,
  评估对象是 13+1 个 final_policy;掩码接线已是通用机制,预期只需小改。
  **注意**:跨 tracker 对比评估(A 攻击者 vs B 防守者)需要 per-robot tracker 支持,
  属于后续评估基建,不在本计划范围。

### P11 正式训练准备

- c_idle 标定:短训(数百 update)观察 exec_per_ep 与 hit_rate,
  若攻击者不出手则调低,若盲出则调高。标定方法写进训练启动文档。
- GPU 排期:V1.1 league 占用情况届时确认;单卡约可放 2 席位(num_envs=1024 待实测)。

---

## 3. 风险与缓解

| 风险 | 等级 | 缓解 |
|---|---|---|
| 攻击者早期不出手(命中稀疏,−1 主导) | 高 | c_idle 标定(P11);p_dist 持续给接近激励;监控 idle_frac |
| 防守者放弃防守(Elo 膨胀) | 中 | R_down=100 已在期望上消除动机;监控 hitrate 代际膨胀 |
| 接触判定物理伪阳性(脚碰脚等) | 中 | C4 用户裁决暂不管;回放验证视频先行暴露量级 |
| sensor 每 substep 接触力计算开销 | 低 | 与 damage sensor 同机制同量级,已验证可承受 |
| 逐控制步 frame id 暴露遗漏边界 | 低 | T-scoring 单测覆盖半开窗口边界 |

## 4. 与已实现 V2 的兼容性说明

- 锁定机制/掩码机制/PPO 内核零改动——V2.1 是配置与奖励层重构。
- `atom_fall_rate`、locked_frac 等既有统计语义不变。
- 旧版本池/快照格式不变,但 V2.0 训练产物与 V2.1 不具可比性(奖励定义不同),
  正式训练另开 run 目录。

## 5. 工作量估计(仅供参考,非承诺)

P0–P4 各约半天级;P5 是核心,约 1–1.5 天(含单测);P6–P8 约半天;
P9 验证套件约 1 天(含回放视频);P10 半天。总计约 3–4 天到 P10 完成。
