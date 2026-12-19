# V2.1 League 训练启动文档(LAUNCH_V2_1)

> 配套:SPEC_V2_1.md(数学定义)/ IMPL_PLAN_V2_1.md(实现计划)/ 本文(启动与标定操作)。
> 所有数值口径以 SPEC_V2_1 §11 为准;本文只讲**怎么启动、看什么指标、怎么调**。

## 1. 启动命令

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv2
bash train_league.sh <tracker> <run_root> --gpus 1,2,3,4,5,6,7 [--seed 0]
# 冒烟(全链路验证,专员 G=3/ΔU=2/num_envs=64):加 --smoke
```

- tracker 例:`supermimic`。run_root 必须干净(不支持复用,续跑用 `train_league_specialist.py --resume-gen`)。
- 席位 14 = 13 攻击专员 + 1 防守专员(seat13);GPU 数必须整除 14(1/2/7/14),每卡 `14/N` 席。
- 编排无 meta 阶段(SPEC §1):14 专员训完即终。产物 `run_root/spec/agent{0..13}/final_policy.pt`。

### V2.1 关键超参(train_league_specialist.py CLI,均有默认)

| 参数 | 默认 | 含义(SPEC §5/§6) |
|---|---|---|
| `--r-down` | 100.0 | 防守者倒地终止奖励 ±R_down |
| `--c-idle` | 0.02 | free 且 d<d_atk 时每 macro 的 idle 成本(**待标定,见 §3**) |
| `--d-atk` | 1.0 | idle 成本生效的攻击距离阈值(米)(**待标定,见 §3**) |
| `--w-fs` | 0.5 | 攻击者自己倒地的弱惩罚 |
| `--trunc-min/max` | 150/300 | 随机截断区间(macro) |

## 2. 代际节奏与监控指标

每代结束写 `run_root/spec/agentN/genXX/stats.json`(pop_stats)。核心监控指标:

| 指标 | 口径 | 健康期望 |
|---|---|---|
| `exec_per_macro` | 每 macro 执行开始数(攻击席位) | gen1-2 后 >0 且随代际上升或稳定 |
| `hit_rate` | 命中执行/完结执行(四肢+核心) | 早期 0.1-0.4;**代际持续膨胀警惕防守者放弃**(SPEC §13-C1) |
| `core_share` | 核心命中/全部命中 | 观测用,无硬期望 |
| `miss_rate` | 未命中/完结执行 | 应随代际下降 |
| `mean_k_per_macro` | 攻击者视角 K 均值 | 应由负趋正 |
| `fall_rate_opp` / `fall_rate_self` | 每 macro 对手/自己倒地率 | 防守者倒地率异常高 → 查 §13-C2(冲撞/非打击倒地) |
| `locked_frac` | 锁定帧占比 | 攻击席位 >0;防守席位恒 0(无原子性,偏高=bug) |
| `seg_results` | 账本胜平负 | 攻击席位 gen 推进后胜率应上升 |

## 3. c_idle 标定方法(P11)

### 3.1 为什么需要标定

$c_{idle}$ 是防止「永远不出手」的唯一显性压力( SPEC §6.4 ):出手的期望收益必须超过
「站着不动」的成本,攻击者才会学出手。它设定了**出手盈亏平衡命中率**:

只打四肢时出手更优当且仅当(忽略击倒期望):

$$p_L > p^* = \frac{1 - c_{idle}\,T_i}{2}$$

其中 $T_i$ 是该技能锁定持续的 macro 数(≈ 原子段长度/5,锁定期不收 idle 成本但占用决策周期)。
例($c_{idle}=0.02$):jab($T_i{\approx}3$)$\Rightarrow p^*\approx0.47$;double_kick($T_i{\approx}8$)$\Rightarrow p^*\approx0.30$。
加上击倒期望项 $\Delta P(\text{击倒})\cdot100$ 后实际门槛更低——但 gen1 的攻击者命中全无,
**起效的是 raw 门槛**。

### 3.2 标定流程(第 1–2 代,短训数百 update)

1. **初值启动**:$c_{idle}=0.02$,$d_{atk}=1.0$。
2. **观察 gen1 的 `exec_per_macro` 与 `hit_rate`(逐席位)**:
   - `exec_per_macro ≈ 0` 且 locked_frac ≈ 0 → **不出手**:$c_{idle}$ 对当前命中能力太高,
     减半(0.01)重跑 gen1;仍不出手再减半。下限 0.005——再低等同无压力,转查他因
     (距离 shaping 是否把攻击者压进范围:`frac_d_gt_1.5` 应随训练下降)。
   - `exec_per_macro` 高但 `hit_rate` 极低且 `miss_rate` 不随代际下降 → **盲出**:
     $c_{idle}$ 太低,加倍(0.04);若 hit_rate 仍不升,检查打击判定物理伪阳性(回放视频方法,
     SPEC §13-C4)。
   - 健康区间:`exec_per_macro` 在 gen1-2 内脱离 0,`hit_rate` 代际上升。
3. **d_atk 检查**:若攻击者学会「贴身但不出手」(d_mean 小、exec 仍 0),说明距离 shaping 与
   idle 门控脱节——$d_{atk}$ 应缩到该席位技能实际打击距离附近;若远程出手率高(exec 起始时
   d 分布偏远),$d_{atk}$ 太宽。是否需要按席位细化(SPEC §13-C5)由第一轮标定结果决定,
   默认全席位统一。
4. **冻结**:标定值写回 train_league.sh 启动命令注释/run_root/league_config.json,
   全代际不再变动(中途改动会破坏跨代账本可比性)。

### 3.3 快速判据(一句话版)

| 症状 | 处方 |
|---|---|
| 不出手(exec≈0) | c_idle 减半,最多降到 0.005 |
| 盲出(exec 高、hit_rate 低且不升) | c_idle 加倍 |
| 贴身不出手(d 小、exec≈0) | d_atk 过大或打击判定有问题,先查回放 |
| 远程乱出(出手时 d 大) | d_atk 过宽,收窄 |

## 4. 跨 tracker benchmark(训练后)

最终产物是 14 个专员。对比 tracker A/B:用 A 的攻击者打 B 的防守者,再用 B 的攻击者打
A 的防守者,按席位对齐比 K/命中率/击倒率。**注意**:评测基建需要「每机器人独立 tracker」
驱动(当前 harness 单 tracker 驱动双方),这是训练后评估的待建项,不影响训练本身。
