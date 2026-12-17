# IMPL_LEAGUE_V1 —— League 方案实现说明(给实施 Agent)

> 方案真源: `TRAINING_PLAN_LEAGUE_V1.md`(r2)。本文件只讲"改哪里、怎么改、怎么验收"。
> 两者冲突时以方案文档的数学定义为准;本文件里发现方案有漏洞,停下来报告,不要自行改方案。
> 目录: `things/combatbench/envs/g1/baseline/skilluse/harnessv1/`(下文路径均相对此处)
> Python: `/data1/mono/things/combatbench/envs/g1/.venv/bin/python`

## 0. 开工前必读与硬规则

```
必读: ../../../../../CLAUDE.md(combatbench)→ CONTEXT.md → TRAINING_PLAN_LEAGUE_V1.md → HARNESS.md §5-6
硬规则:
  - Fail loud: 不 try/except 吞错,不静默兜底;状态不符合预期就 assert/raise
  - 不破坏旧流程: train_elite.sh / train_specialist.py 旧入口在默认参数下行为不变
    (新功能走新参数或新入口;唯一例外是 §1 的 time_outs 修复,它是 bug 修复)
  - 杀进程用 ps + PID 两步,禁止 pkill -f 模式匹配(heredoc 内容也在 cmdline 里,会自杀)
  - 视频编码只用 ffmpeg libx264 + yuv420p
  - 每完成一个里程碑(§8)就 git commit + push(GPU 机需 export http(s)_proxy=http://192.168.16.76:18000)
  - 完成后用 context-curator 技能更新 CONTEXT.md §5
已完成,勿重做: 对手推理掩码泄漏修复 + 随机 sentinel 删除(commit cd586316)
```

## 1. 环境层: 终止语义与随机截断(rslrl_adapter.py / graph_harness.py)

### 1.1 区分 terminal 与 truncation(bug 修复,所有路径生效)

现状: `GraphHarness.macro_step`(graph_harness.py ~L488-496)把 `terminated | time_out`
合并成 `done`;`MacroCombatVecEnv.step` 的 `extras['time_outs']` 恒为 0 ⇒ 超时被当真终止。

要求:
```
macro_step 额外返回 'terminated_any'、'timeout_any'(macro 内任一控制步)
  底层 env 终止项(mjlab_combat/env_cfg.py L82-84): ko(time_out=False)、round_timeout(time_out=True)
  注意: 当前环境没有"出界"终止项,terminal 只有 KO
adapter.step:  time_outs = (timeout_any | 随机截断) & ~terminated_any   → extras['time_outs']
rsl-rl 在 ppo.process_env_step 中用 extras['time_outs'] 做 γ·V(s) bootstrap,无需改 rsl-rl
```

### 1.2 随机截断(仅训练,参数开关)

```
新参数: MacroCombatVecEnv(trunc_min: int|None = None)   None = 关闭(旧行为/评测)
状态:   self.trunc_T[num_envs] —— 每 env 本回合截断步数,~ U{trunc_min .. 300}
        初始化时也要抽(首回合即错峰);每次该 env 回合结束重抽
触发:   episode_length_buf >= trunc_T 且本 macro 未自然结束 → 强制重置这些 env
强制重置必须同时完成:
  1. 物理/环境层: self.h.env.reset(env_ids=ids) —— 会重置该 env 的 episode_length_buf、
     termination manager、scene(需实测确认 combat_damage 的 hp/累计伤害被重置;没被重置就 raise 并报告)
     返回的 obs_buf 写回 self.h._last_obs(只更新这些 env 的行,其余 env 不受影响)
  2. harness 层: self.h.reset_envs_macro(ids)(随机状态 init + tracker reset + 历史窗)
  3. adapter 层: episode_length_buf[ids]=0、重抽 trunc_T[ids]、按 §3 关闭段并重分派对手
  4. 顺带: h.down_a / h.down_b 在 reset 的 env 上置为与新状态一致(现状 reset_envs_macro 不重置它们,
     会在重置后的第一个 macro 产生虚假"摔倒事件";自然 auto-reset 路径一并修)
```

### 1.3 已知小问题(本次可不修,但不要让它变严重)

macro 内某控制步 auto-reset 后,剩余控制步的伤害仍会累计进同一 macro 的 dealt/taken。
当前影响是 ≤4 个控制步跨回合泄漏,可接受。如果顺手修,就在 done 之后屏蔽伤害累加。

## 2. 奖励参数化(rslrl_adapter.py)

```
现状: rew = w_hit·(dealt − taken) − shaping
改为: rew = w_dealt·dealt − w_taken·taken − shaping
      默认 w_dealt = w_taken = w_hit = 100(旧行为不变)
专员 league 模式: 攻击 w_dealt=100, w_taken=50;防守 w_dealt=0, w_taken=50, w_dist=0.02
Meta:            w_dealt = w_taken = 100(就是现状)
shaping 四项不动: w_face=0.05, w_dist=0.02, d_free=0.7, w_fall=50, w_fall_opp=10
```

## 3. 对手版本池 + 段记账 + PFSP(新模块 league_pool.py)

把下面三块做成独立模块,专员和 meta 共用。纯 torch/numpy 实现,可单测。

### 3.1 版本池 `VersionPool`

```
key = (seat, gen),gen ∈ {0..16};每个 key 对应一个冻结的带掩码 actor(构造同 train_specialist._make_actor(legal))
self.actors: list[actor]; self.keys: list[(seat,gen)]; self.index: dict[key → pool_idx]
opp_assign[env] = pool_idx
推理: 只对 opp_assign 中实际出现的 pool_idx 做前向(torch.unique),不要遍历整个池
      必须走 actor(td, stochastic_output=True)(掩码生效)
显存参考: actor ≈ 0.59M 参数;238 个 ≈ 0.6GB/进程,可接受;超出时报告,不要擅自做 LRU
```

### 3.2 段记账 `SegmentTracker`(每 env 一条进行中的段)

```
每 env 维护: seg_key(对手 key)、seg_len、seg_dealt、seg_taken
每个 macro 步: seg_len += 1;seg_dealt += dealt;seg_taken += taken
段结束事件: (a) 回合结束(terminal / 自然超时 / 随机截断)  (b) 热切换
结束时产出 (key, L, dealt, taken) → Ledger.record;然后为新对手开新段
注意顺序: 回合结束这一步的 dealt/taken 先计入旧段,再关段
```

### 3.3 账本 `Ledger` + 采样 `PFSPSampler`(严格按方案 §5)

```
margin:  attacker m = 2·dealt − taken | defender m = −taken | meta m = dealt − taken
         (role 作为构造参数;注意 dealt/taken 用原始伤害,不乘 w)
θ_L = θ·L/300;x = 1 (m>θ_L) | 0.5 (|m|≤θ_L) | 0 (m<−θ_L)
record:  w = L/300;n[key] += w;S[key] += w·x
decay(λ): n *= λ;S *= λ(专员每代边界一次 λ=0.7;meta 每 100u 一次 λ=0.8)
estimate: x̄_seat = ΣS/Σn over 该 seat 已有版本(Σn==0 → 0.5)
          x̂ = (S + n0·x̄_seat)/(n + n0),n0=4;未交手 key → x̄_seat
f(x) = (1 − x)^p,p=2
专员版本分布(选定 seat s',训练 Gen g):
  g==1: 只有 (s',0)
  g≥2:  q = 0.5·onehot(g−1) + 0.5·[(1−η)·f/Σf + η/(g−1)] over g'∈{1..g−1},η=0.1
专员席位分布: 攻击者 70% 防守席 + 30% 均匀攻击席(含自己);防守者 均匀攻击席
Meta 扁平分布 over 224 key(gen 1..16):
  q = 0.2·Uniform{gen==16} + 0.7·f/Σf + 0.1·Uniform{全部}
全部超参(θ, p, η, λ, n0, 混合比例)做成 CLI 参数,默认值同上
θ 默认 0.02,但要先按 §6.1 标定后填入
持久化: Ledger.state_dict()/load_state_dict(),每代随 checkpoint 落盘(§4.3)
```

### 3.4 热切换 `hot_swap()`

```
在 update 边界调用(即两次 runner.learn() 之间):
  对全部 env: SegmentTracker 关段 → 按当前分布重抽对手 → 开新段
  不重置物理状态,不清 episode_length_buf,不改 trunc_T
```

## 4. 专员训练: 代际 barrier(train_specialist.py 新增 league 模式 或 新文件 train_league_specialist.py)

### 4.1 主循环

```
启动: 构造 env/runner → 写 sync/gen00/seat{s:02d}.pt(初始化 actor)→ barrier(0)
for g in 1..16:
    pool.load_new(gen=g−1)          # 装载 14 个 π_{·,g−1}
    if g >= 2: ledger.decay(λ)
    hot_swap()                       # 全部 env 按新分布换对手
    runner.learn(num_learning_iterations=50)
    原子写 sync/gen{g:02d}/seat{s:02d}.pt(.tmp + os.replace),内容: actor state_dict + legal_indices + role + gen
    写 run_dir/gen{g:02d}/ckpt.pt(runner.save 的完整训练状态 + ledger + trunc_T 无需)
    写 run_dir/gen{g:02d}/stats.json(§5)
    barrier(g)
最后: 照旧写 run_dir/final_policy.pt(= π_{s,16},格式兼容 load_frozen_specialists)
```

### 4.2 barrier

```
barrier(g): 轮询 sync/gen{g:02d}/ 直到 14 个 seat 文件都存在(间隔 2s),同时检查
            sync/ABORT 文件:一旦存在就立即 raise 退出
超时上限 ⚑ 30 min,超时 raise(不要无限等)
席位数从 build_masks() 推导,不要硬编码 14
```

### 4.3 断点续跑(必须支持)

```
--resume-gen g: 从 run_dir/gen{g:02d}/ckpt.pt 恢复 runner + ledger,池装载 gen ≤ g,从 Gen g+1 继续
单进程死亡 = 全局失败,所以续跑是唯一恢复手段
注意 rsl-rl 的 current_learning_iteration 在分块 learn 时会重复一个序号,不要用它推导代号
```

### 4.4 防守者逃跑预案(方案 §8)

```
防守进程每代结束算本代 d̄(全部 macro 步的平均对手距离)
参数 --def-dist-ref(elite_sm1 同口径 d̄,由 §6.1 测得)、--def-dist-factor 1.5
连续 2 代 d̄ > factor·ref → 从下一代起 w_dist = 0.2,写入 stats.json 和日志,且只切换一次
```

## 5. 每代监控产物 run_dir/gen{g:02d}/stats.json

```
每席位: mean_dealt, mean_taken(按段平均与按 macro 平均都给), 段结果分布 {win,draw,loss},
        d_mean, frac_d_gt_1.5, fall_rate_self, fall_rate_opp,
        Level2 采样熵 H(q)(按对手席位分别给), ledger 快照 {key: [n, S, x̂]},
        当前 w_dist, 本代墙钟时长、iter 平均耗时
同时写 tensorboard 标量: league/H_q, league/d_mean, league/x_hat_mean_def, league/x_hat_mean_att
```

## 6. 评测与标定脚本(新文件)

### 6.1 `league_calib.py` —— 先跑这个(θ 和 def-dist-ref 依赖它)

```
在修复后的代码上重评 elite_sm1(runs/elite_sm1/spec/agent*/final_policy.pt):
  每攻击席位 vs agent13 防守,64 env × 300 macro,关闭随机截断
产出 calib.json:
  - 每回合 m(攻击口径与防守口径)的分布、|m| 的分位数(P5/P10/P25/P50)
  - 建议 θ = "无接触回合"|m| 的上沿(给出依据,最终取值写回方案 §5.1 的 ⚑)
  - 防守对局 d̄ → def-dist-ref
  - elite_sm1 各席位 mean_dealt(§6.2 和验收门的 baseline)
```

### 6.2 `league_ref_eval.py` —— 固定参照曲线(离线,可在训练结束后跑)

```
对 sync/gen{01..16}/seat{00..12}.pt: vs elite_sm1 agent13,64 env × 300 macro → dealt/taken
对 seat13 各代: vs elite_sm1 13 个攻击专员均匀抽,64 env → taken
输出 ref_curve.csv + 一张 png(dealt vs g,每席位一条线,elite_sm1 重评值画水平虚线)
多卡并行参数化;关闭随机截断
```

### 6.3 Meta 评估

在 `meta_spec_eval.py` 基础上新增 `--league-root`:对手为 224 池分层抽样
(每席位: gen16 + 随机 2 个历史 gen),
输出 W/L/D、dealt/taken、席位使用率,以及兜底指标 `min over 对手版本 的场均净伤`。

## 7. Meta 训练(train_meta_spec.py 新增 --league-root,或新文件 train_league_meta.py)

```
执行侧 skills: 从 sync/gen16/seat*.pt 装载 14 个带掩码 actor(顺序 = seat 号)
对手侧:        VersionPool 装载 gen 1..16 全部 224 个 key;Ledger(role='meta')+ PFSPSampler(meta 扁平分布)
奖励:          w_dealt = w_taken = 100 + 标准 shaping;随机截断开启(trunc_min=150)
循环:          每 100u: ledger.decay(0.8) → hot_swap() → learn(100) → 存 u{:05d}.pt + stats.json
               总 1000u;final_policy.pt 照旧
注意: MetaVecEnv 现继承 MainVecEnv(p_defender 逻辑),league 模式下不要走 p_defender 分派
```

## 8. 编排(新文件 train_league.sh)

```
用法: bash train_league.sh <tracker> <run_root> [--gpus 0,2,3,4,5,6,7] [--smoke]
  [1] ELITE 库构建(幂等,复用 train_elite.sh 逻辑)
  [2] 14 席位按 GPU 列表每卡 2 个均分(席位数/卡数不整除时报错,不要静默不均)
      同卡第二个进程延迟 60s 启动(错开 CUDA graph 捕获)
      记录每个 PID 到 run_root/pids.txt
  [3] 监控循环(每 10s): 任一 PID 消失且其 final_policy.pt 不存在 →
      touch sync/ABORT → 按 PID kill 其余进程 → 打印死亡席位与日志尾部 → exit 1
  [4] 全部完成 → 启动 meta(单卡)→ 完成后打印评测命令
--smoke: G=3, ΔU=2, num_envs=64, meta 4u,用于全链路冒烟
```

## 9. 里程碑与验收(每项通过后 commit)

| # | 内容 | 验收标准 |
|---|---|---|
| M1 | §1 终止语义 + 随机截断 | 单测: 强制 trunc_min=trunc_max=10 跑 30 macro → 每 env 恰在第 10 步 time_outs=1、episode_length 归零、hp 复位;构造 KO → time_outs=0、done=1;trunc_min=None 时与旧代码同 seed 的 reward 序列逐元素一致 |
| M2 | §2 奖励参数化 | 默认参数下与旧代码同 seed 的 reward 逐元素一致;league 参数下手算 3 个样本吻合 |
| M3 | §3 league_pool.py | 单测覆盖: x 三分类与 θ_L 缩放;decay;收缩先验(未交手 = 席位均值);q 求和为 1;η 地板 ≥ 0.5·η/(g−1);g=1 退化;meta 三项混合;对 10k 次对手推理断言动作 ∈ 该对手 legal_indices |
| M4 | §4 barrier 专员训练 | --smoke 全 14 席位跑通 3 代;sync/gen00..03 文件齐全;热切换后 opp_assign 变化而 episode_length_buf 不归零;手动 kill 一个席位进程 → 编排器 30s 内全体退出且 exit 1;--resume-gen 2 续跑成功 |
| M5 | §6.1 标定 | calib.json 产出;把 θ、def-dist-ref 实测值写回方案文档 ⚑ 处并 commit |
| M6 | §7 meta + §8 编排 | train_league.sh --smoke 端到端跑通(专员 3 代 → meta 4u → 产出) |
| M7 | 正式跑 | 正式参数全量训练;记录每代墙钟;按根 CLAUDE.md 写 LEAGUE_V1_RUN_DETAIL.md / LEAGUE_V1_RUN_SUMMARY.md |
| M8 | §6.2 / §6.3 评测 | ref_curve.csv/png + meta 评估报告;与 elite_sm1 重评值对照 |

## 10. 需要停下来报告、不要自行决定的情况

```
- combat_damage 的 hp/累计伤害在 env.reset(env_ids) 后没被重置
- 首代 iter 耗时 > 4s(2 进程/卡),或 224 池显存放不下
- 标定后发现绝大多数回合 |m| ≤ θ(几乎全平局 ⇒ PFSP 信号缺失)
- 任意代 H(q) 接近 0(锁死),或防守逃跑预案被触发
- 方案数学定义与代码现实冲突(例如某个量拿不到)
```
