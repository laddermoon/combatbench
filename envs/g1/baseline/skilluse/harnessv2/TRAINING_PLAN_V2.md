# TRAINING_PLAN_V2 —— 原子段完整执行版 Harness(数学级)

> 来源: harnessv2/bootstrip.md + 方案讨论定稿(2026-12-18)。
> 基座: Harness V1 + League V1 r2(`../harnessv1/TRAINING_PLAN_LEAGUE_V1.md`),
> 本文只写 V2 的**增量**;未提及的一律沿用 League V1 r2。
> 数据台账: [../data/atom_skill/ATOM_SEGMENTS_V2.md](../data/atom_skill/ATOM_SEGMENTS_V2.md)(原子段相对帧号/抽取 npz/检查视频)。
> ⚑ = 实现方拍板项(用户未明确指定,取合理默认,可改)。

## 0. 目标与核心立场

```
目标:   策略的攻击/防守/起身动作必须"整招执行"——一旦起手,原子段必定打完。
立场:   这是 tracker benchmark。原子段打不完、打着摔倒,是 tracker 的能力问题,
        harness 不做补救(无中止、无体检剔除、无重锚定),只如实记录。
机制:   硬锁(决策时钟不变,锁定期掩码收缩为唯一续播动作)。
        不用奖励塑形、不用概率偏置。
```

## 1. 原子段语义

### 1.1 锚点分类(每个有原子段的 clip)

```
clip 锚点帧 f_k = 5k,k = 0..n_anchor−1;原子段 [s, e](输出 clip 帧号)
e 取整: e ← min(ceil5(e), f_last),f_last = 5·(n_anchor−1)
        (ELITE 中只有 getup_supine 0–99 触发钳位: e = 95,丢 96–99 共 4 帧,记入日志)

role(f) =
  entry     f ≤ s           可作为跳转目标;一旦跳入即上锁
  interior  s < f ≤ e       永不可作为跳转目标(只能在锁定中以续播方式经过)
  post      f > e           收招已完成,可自由跳入(V1 语义),也是解锁后的自然衔接
无原子段的 clip(移动 8 条): 全部锚点 = free,行为同 V1
```

例: 锚点 A0..A8,原子段 A2–A6 ⇒ entry={A0,A1,A2},interior={A3..A6},post={A7,A8}。
选 A0/A1/A2 任一,都从该点一直执行到 A6,之后才恢复自由选择。

### 1.2 锁定判定(无状态)

```
macro 边界,机器人指针 (m, f):
  locked(m, f) ⇔ clip m 有原子段 ∧ f < e_m
```

为什么可以不维护状态: interior 不可跳入,post 满足 f > e,所以指针能落在
f < e 的唯一途径就是从 entry 跳入后顺播。因此上锁就是指针位置本身,
reset、热切换、截断都不需要额外清理。

### 1.3 执行与锚定(沿用 V1)

```
锁定中: 合法动作 = { cont(当前锚点) }(V1 的 continuation 锚点,无缝顺播,不跳转)
锚定:   与 V1 完全一致——锚定参数(xy_offset, yaw)只在跳转时由 anchor_at_jump 设定,
        续播期间不重锚定;参考轨迹保持在起手瞬间的参考系里
        (V1 长顺播也是如此,不是 V2 新引入的行为)
摔倒:   不中止。锁定继续播到 e,之后自由选择(通常选起身)
解锁:   边界处 f = e 即自由;此时选 cont = 进入 post 段的自然衔接
```

### 1.4 适用范围

```
攻击 13 clips、防守 6 clips、起身 2 clips 全部带原子段 ⇒ 全部硬锁
移动 8 clips 无原子段 ⇒ 自由
```

## 2. 动作空间与掩码

```
静态角色掩码(同 V1): 攻击 i = C_move ∪ clip_i;防守 = (C_move \ retreat) ∪ C_defense
                    (C_move 含起身类)
跳转禁区:   J = 所有 interior 锚点
动态合法集(每 env、每机器人、每 macro 边界):
  locked  → L = { cont(cur) }
  free    → L = RoleMask \ J
  (锁定时 cont(cur) 必属于 RoleMask——它是自己 clip 的锚点)
三处同一份掩码: 学习者训练、冻结对手推理、meta 执行
                (吸取 V1 掩码泄漏的教训:对手推理也必须走动态掩码分布)
```

## 3. 观测(只加自身锁定特征)

```
在 V1 观测末尾追加 3 维(robot_a 与 robot_b 各自的 self 视角):
  lock_flag     = 1[locked]
  lock_remain   = (e − f)/5 / R_max     (剩余锁定 macro 数,R_max ⚑ = 20 归一化,未锁 = 0)
  atom_phase    = clip((f − s)/(e − s), −1, 1)   (起手段为负,原子段内 0→1;未锁 = 0)
不加对手锁定特征(本版不做;已知会带来 critic 状态混淆,留作后续消融)
```

## 4. 奖励

```
记号: in_atom_t = 1[本控制步正在播放的帧 ∈ [s_i, e_i] 且 motion = 自己的攻击 clip_i]
      (逐控制步判定;起手段 f < s 与 post 段的接触都不计)

攻击专员 i:  W = w_d·Σ_t dealt_t·in_atom_t − w_t·taken      w_d=100, w_t=50(沿用 League 2:1 ⚑)
防守专员:    W = −w_t·taken                               (同 League r2)
Meta:        W = w·(dealt − taken)                        (同 V1,全部伤害都计)
Shaping:     同 League r2(face/dist/fall),三者一致
```

## 5. PPO 改动(方案 A: 固定决策时钟 + 锁定步零梯度)

```
锁定步: 动作概率 = 1 ⇒ log π = 0,ratio ≡ 1,策略梯度 ≡ 0,熵 = 0(由动态掩码自然得到)
critic: 所有步(锁定 + 自由)照常训练
信用:   原子段内伤害经 GAE 回传到入口决策

必须的修改:
  1. storage 记录 free_t = 1[该步学习者未锁定]
  2. 优势归一化只用 free 步的均值/方差;锁定步不进策略 surrogate loss
  3. 熵加成只在 free 步上平均
  4. 超参: γ = 0.995,λ = 0.97,num_steps_per_env = 16 ⚑(16–24 区间取下界)
不做: SMDP 可变时长 transition;选项感知 GAE(λ_t=1 on locked)留作第二阶段消融
```

## 6. Meta

```
执行侧: 14 个冻结的 V2 专员(G16),同 League
锁定时: meta 合法集 = { j : cont(cur) ∈ RoleMask_j }
        攻击/防守原子段 → 唯一拥有该 clip 的专员;起身原子段 → 全部专员合法(都含 C_move)
        由此 meta 动作在锁定步同样是确定的(或选哪个都执行同一续播),同 §5 处理
自由时: 14 选 1,同 V1
奖励:   同 V1(§4)
PPO:    同 §5 的 free 掩码规则(free 以学习者机器人是否锁定为准)
```

## 7. 训练编排(全部沿用 League V1 r2)

```
14 席位、16 Gen × 50u barrier、PFSP 段胜平负账本、代边界热切换、随机截断 + truncation bootstrap、
meta 1000u、224 版本对手池——全部不变。
注意:
  - 对手必须是 V2 训练出的版本(V1 快照不懂锁定语义,不可混入)
  - num_steps 16 ⇒ 每个 update 的数据量和耗时约是 V1 的 2 倍;预算先不改 ⚑,
    首轮看 §8 的固定参照曲线再决定是否缩减 ΔU
  - 防守逃跑预案: 先修掉 League 实现评审中指出的早期误触发问题(加预热代)再复用
```

## 8. 监控与评估(V2 新增指标)

```
训练期每代(stats.json 增量):
  locked_frac           锁定步占比(学习者)
  entry_hist            入口锚点使用分布(每个原子段的 A0/A1/A2… 各被选多少)
  atom_start_count      本代起手次数;atom_dmg_share = 原子段伤害 / 全部 dealt
  atom_fall_rate[clip]  原子段执行期间摔倒的比例(逐 clip)
                        ——这是 tracker benchmark 的直接能力指标
  post_entry_count      直接跳入 post 段的次数(观察是否被当作廉价移动)
评估期: 沿用 League §9(固定参照 elite_sm1 仅作量级参照——V1 与 V2 的动作语义不同,不直接比胜负)
        + 原子段完成视频: 每专员抽 3 段完整出招(起手→e)
不变量(运行中 assert):
  锁定期间实际执行动作 ≡ cont(cur);interior 锚点从未作为跳转目标出现
```

## 9. 已知取舍(已拍板,不再讨论)

```
1. tracker 打不完/摔倒 = tracker 的问题,如实计入指标,不剔除 clip
2. 摔倒不中止锁定,锁定结束后自行起身
3. post 锚点可自由跳入
4. 锁定中不重锚定(与 V1 顺播行为一致),推/撞导致的参考漂移由 tracker 承担
5. 不观测对手锁定状态(本版)
6. 不做柔性(奖励/概率偏置)方案
```

## 10. 遗留风险

```
1. 早期信号稀疏: 攻击只计原子段内伤害,起手-命中距离长达 10–19 macro,
   初期 dealt 可能长期接近 0 ⇒ 关注 atom_dmg_share 与 entry_hist 是否塌缩到"只移动"
2. 有效样本量: locked_frac 若 > 0.6,策略侧有效样本不足 ⇒ 预案: num_steps → 24
3. critic 混淆: 不观测对手锁定 ⇒ value loss 偏高属预期;若明显阻碍学习,首个消融即加对手锁定特征
4. getup_supine 的 e 钳位丢 4 帧(§1.1),影响可忽略但需在台账注明
```
