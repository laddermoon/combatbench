# V3.1 Assay 形式化说明(v31-final1)

> 本文档是协议的形式化权威描述。实现入口 `v31_assay.py`,固定件 `protocol.yaml`。
> 与代码冲突时代码为 bug,除非显式标注"实现现状"。

## 1. 功能和输入输出

**输入**:Tracker + Clip(skill)
- Tracker = 攻击侧低层运动先验(决定 atom 执行质量),defender 侧恒为 supermimic;
- Clip = 被测技能(atom 定义:参考片段 + 执行窗口 + 打击部位);

**输出**:Result JSON(`combatbench.v31-assay/v1`)
- 主指标 `income_min` = 终代 Attacker 对全部历史代 Defender 的 income/min 最小值;
- `income_vector`(逐 defender)、代际 checkpoint 谱系(A1..A8/Afinal/D0..D8)、
  aux 诊断(hit_rate/core_share/tier/d_mean)、protocol_hash、train_updates;

**功能**:在固定总预算的交替对抗(IBR)中,测量 (tracker, skill) 组合的攻击者
被逐代升级的封堵压力充分挖掘后,对其全部历史对手的最坏穿透力。
跨细胞可比性由协议逐比特一致保证(protocol_hash 为机器级凭证)。

## 2. 主要算法流程

```
初始化:
  A_noise = 随机化 Attacker(结构拷贝+权重重随机,高熵无战术语义)
  Defender 初始化 = 随机(cold);Attacker 初始化 = 随机(cold)  [用户裁决 2026-12-24:不用 warm-start]

阶段0  D0: 训 Defender 针对 A_noise,100 update × (8 steps × 2048 envs);冻结
轮次 r = 1..8:
  A_r: 训 Attacker 针对池 {D0..D_{r-1}}(采样逻辑见 §3.1),
       100 update × (16 steps × 2048 envs),从 A_{r-1} 续训(warm);冻结
  D_r: 训 Defender 仅针对当前 A_r(单冻结对手),
       100 update × (8 steps × 2048 envs),从 D_{r-1} 续训;冻结
终代   Afinal: 从 A_8 续训 300 update,对手池 {D0..D8};冻结
评估   eval(Afinal vs D_i) ∀i∈{0..8},canonical 口径(16 envs × 300 macros)
输出   income_vector,income_min = min_i
```

预算锚点:attacker 单代 100upd ≈ 10min,defender ≈ 5min(8 steps 批量减半),
单细胞总时长 ~3-3.5h(含 9 个 eval)。

## 3. 核心细节

### 3.1 Attacker 训练时对 Defender 的采样逻辑(inv_income)

**语义**:优先打当前最打不过的 defender(max-min 优化方向),防 mixture 稀释。

机制(REVIEW 修复后定稿):
1. 池内每个 defender 作为冻结 actor 入 version_pool,key=(opp_seat, 100+i);
2. 在线收入归因:monkeypatch env.step,**step 前快照 opp_assign**
   (终止 macro 的 reassignment 在同 step 内发生,后读会错记给下一对手),
   收入口径 = extras 的 `k_att`(零和核心 hit+KO,与正式 metric 同源);
3. 滑窗 300 macro(≈30s 游戏时间)计算 per-key 每分钟收入 rate_i;
   ——不用全程累计:attacker 非平稳进化,早期样本会污染对"当前难度"的响应;
4. 权重 w_i ∝ 1/(rate_i + eps),eps=5.0(per-min 口径,≈信号强度的 1/10);
   混均匀下限:q = 0.9·w/Σw + 0.1·(1/K);
5. 采样时机:episode 结束/hot_swap 时按 q 重新分配对手(env 级)。

### 3.2 Defender 的奖励逻辑

```
r_def = −K_core + S^D
K_core = hit_points + 20×fell(defender)     # 零和核心:命中计分+击倒地定价
S^D    = −0.5·θ − 0.2·max(d − 0.7, 0)        # 面向角+距离 shaping(系数防守侧)
```
- defender **不因对方挥空得分**(miss_pen 不进防守奖励,防"钓鱼"激励);
- 倒地按 victim 身份定价(R_down=20),不做接触归因;
- shaping 引导:面向对手、控制距离不过远,但**不奖励贴靠**——贴靠/封堵策略
  完全从零和项中学出,这是"距离管理 vs 贴靠"双流派并存奖励侧原因。

### 3.3 Attacker 的奖励逻辑

```
r_atk = K_core + miss_pen + S^A
miss_pen = −0.1 × 挥空次数     # 课表终值(gen9+),probe/assay 全程用终值同制
S^A = −0.05·θ − 0.02·max(d−0.7,0) − idle − 0.5×fell(attacker)
idle = 0.02 × free × (d < 1.0)   # 近距离不行动罚(距离门控)
```
- 挥空罚只罚 attacker(不进零和),逼迫出手有效率;
- 命中计分按 tier:踢 shin0.5/mid1.0/torso3.0/head5.0;拳仅 torso3.0/head5.0;
- 命中判定:atom 执行窗口内打击部位接触力过阈(HIT_FORCE_N),窗口外不计;
- 倒地定价非对称(V2.2.2 C4 刻意设计):**defender 倒地** = 零和 ±20(attacker 得 20);
  **attacker 自摔**仅罚 0.5 shaping,defender 不获任何零和收益——防守激励被纯化为
  封堵/闪避,防止退化成"反摔流"defender。

### 3.4 其它关键细节

**拓扑非对称**:attacker 16 steps×2048 envs/update(atom 段决策,信用分配视野长);
defender 8×2048(逐步反应决策,视野短+env 多样性高,EXP002 实测该方向单调获益)。

**指标口径**:`income/min = (hit_points + 20×knockdown)/sim_min`,canonical eval
16 envs × 300 macros(≈30min 游戏时间),单一座位 seed 固定。

**episode 结构**:trunc 150-300 macro 随机截断(防无限拖);auto-reset;
部分 reset 语义(死 env 单独重置,tracker 时钟独立)。

**代际续训口径**:warm = **仅 actor 权重**继承(critic/optimizer/RNG/迭代计数全部重置,无 normalizer 状态)
(probe 训练传统,非完整 RL state continuation)——已登记为协议语义。

**状态机与可审计**:`state.json` 记录阶段+配置指纹,改参拒绝静默续跑;
中间 ckpt 即完即清(磁盘纪律);protocol_hash = sha256(yaml+计分表+commit)。

**seed 规则**:`seed + agent_id×101`(attacker 0 / defender 101),与 probe 传统一致。

## 4. 不变量(评审/修改代码时不可破坏)

1. defender 在 assay 全程**永不更新已冻结代际**——只有当前代在训;
2. attacker 的对手池只含冻结 artifact,无任何在线更新对手(非平稳性隔离);
3. 同一细胞内所有阶段的计分表/物理/奖励参数逐比特一致;
4. eval 装配与训练装配的 tracker 配置一致(defender 恒 supermimic);
5. 跨 skill 混池非法(动作空间维度不同,天然报错,不得绕过)。

## 5. 已知边界(协议层诚实声明)

1. inv_income 的 eps/floor 是启发式,未做敏感性扫描;
2. KO 项在 k_att 中但历史上 knockdowns_per_min 全为 0,实际权重行为≈纯 hit 驱动;
3. 指标语义 = 对"有限预算适应型防守谱系"的最坏穿透力,非对任意防守的 maximin;
4. **初始化语义已裁决(2026-12-24):cold/随机初始化**。指标语义 = 该 tracker 在固定
   预算内从零建设的攻击能力。注意:冷启动下 100upd/代 的绝对收入水平会系统性偏低,
   跨 tracker 相对比较仍是同制公平;A1 早期近似随机策略,D1 封堵压力相应较弱。
5. 拳踢跨族比较受分值表结构污染(拳仅 torso/head 计分),族内有效。
