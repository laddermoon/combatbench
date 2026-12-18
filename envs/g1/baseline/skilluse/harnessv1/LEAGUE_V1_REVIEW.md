# LEAGUE_V1_REVIEW —— 给 Reviewer 的现实说明

> 这份文档刻意按“当前真实状态”写，不按理想状态写。
> 它的目标是让 Reviewer 快速判断：**哪些东西已经实现且有证据，哪些只是代码路径存在，哪些还没有被验证。**
> 如果你只有 10 分钟，先读 §0、§4、§6。

## 0. 一句话结论

League V1 的**代码实现已经完成，第一轮正式 16 代训练也已经完成**。第一轮 run 是 `runs/league_v1_sm_formal`；详细数值、图表和视频索引见 `LEAGUE_V1_RESULTS.md`。

当前证据支持的是：

- 终止/截断语义、奖励参数化、PFSP 账本、版本池、barrier 编排、meta 路由这些**机制能跑**；
- 16 代 × 50u 专员 + 1000u meta 的完整工程链路稳定，224 版本池没有跑崩；
- meta 在 League 分层对手和 elite_sm1 外部冻结参照上都取得正净伤；
- 防守逃跑 warmup 避免了早期误触发，正式训练中未触发逃跑回退。

当前证据**仍不支持**的是：

- “所有专员都比 elite_sm1 更强”——固定参照曲线显示 seat4/8/10/12 等反而退化或未提升；
- 多 seed/多初始条件下的稳健泛化；
- meta 行为一定符合人类审美或“真实出招”——视频里存在贴身缠斗，需要人工看；
- 当前窗口净伤 W/L/D 等同于严格回合制胜负。

## 1. 本次实施范围与提交

相关提交（已 push 到 `combatbench main`）：

1. `2e6afa47` — 终止语义、随机截断、奖励参数化、`league_pool` 基础设施
2. `7cc2bcb4` — 专员/meta league 训练、编排、标定、参照评测
3. `e7033031` — 标定值写回、开放问题文档、CONTEXT 更新
4. `7980d1c3` — 防守逃跑标定默认值、保持旧评估默认批量
5. `d85e33f5` — 防守逃跑 warmup，避免 Gen1-3 未训练距离误触发
6. `f352330e` 起 — League meta 对战视频脚本及 elite 对手支持

第一轮正式结果见 `LEAGUE_V1_RESULTS.md`。

本文件是实施结果说明；方案数学定义仍以 `TRAINING_PLAN_LEAGUE_V1.md` 为准，遗留问题集中见 `LEAGUE_V1_OPEN_ISSUES.md`。

## 2. 系统现在实际怎么跑

### 2.1 专员代际训练

每个席位一个进程，席位 = 13 个攻击专员 + 1 个防守专员：

```
Gen 0:
  各席位写初始化快照 sync/gen00/seatXX.pt
  barrier(0)

Gen g = 1..16:
  1. 本进程装载 gen=g-1 的 14 个席位版本(旧版本保留在池里)
  2. g>=2 时 ledger.decay(0.7)
  3. hot_swap(): 不关物理回合、不清 episode_length_buf,只重抽对手并开新段
  4. runner.learn(50 updates)(smoke 为 2)
  5. 写 sync/gen{g}/seat{XX}.pt
  6. 关闭本代进行中段,写 gen{g}/stats.json + gen{g}/ckpt.pt
  7. barrier(g)
```

防守逃跑监控默认 `def-dist-ref=1.1994`、阈值 `1.5×ref≈1.80m`，但从 **Gen4 起才计数**（`--def-escape-warmup 4`）。这是必要修正：smoke 中未训练防守席 Gen1-3 的 `d_mean≈1.82-1.83`，若没有 warmup 会被误判为逃跑。现在只有 warmup 后连续 2 代超阈值才在下一代把防守席 `w_dist` 切到 0.2。

实现文件：

- `train_league_specialist.py`
- `league_envs.py`
- `league_pool.py`
- `league_sync.py`

### 2.2 对手采样与账本

`league_pool.py` 是数学核心：

- `VersionPool`：冻结版本池，key=`(seat,gen)`；推理时只对当前 env 实际分派到的 pool index 做 forward。
- `SegmentTracker`：每 env 一条进行中段；每个 macro 先累计 dealt/taken，再处理 reset/关段。
- `Ledger`：按段记录 `n/S`，支持 decay、席位均值收缩、xhat 估计。
- `PFSPSampler`：
  - 专员：Level1 席位分布 + Level2 版本分布；
  - meta：224 个真实训练版本的扁平混合分布。

一个实现细节值得 Reviewer 注意：段在**代末/100u 统计边界**会显式关闭。这样做是为了让 `stats.json` 和 Ledger 不滞后一个窗口。边界处长度为 0 的空段不进入账本，因为它没有产生任何交互。

### 2.3 终止、截断与伤害结算

这是本次最底层的语义修正：

- KO = terminal，`time_outs=0`；
- 环境固定 300 macro 超时 = truncation，`time_outs=1`；
- 训练用随机截断 = truncation，`time_outs=1`；
- 同一 macro 同时出现 KO 和 timeout 时 KO 优先。

另外有两个容易漏看的修正：

1. **终止步伤害必须使用 pre-reset 快照**  
   mjlab auto-reset 会清零 `combat_damage` sensor；如果 reset 后读 sensor，终止控制步伤害会丢。现在读的是 termination manager 在 reset 前写入的 `env.extras['combat']` 快照。

2. **auto-reset 后同一 macro 的剩余控制步不再计入本 macro 伤害/reward**  
   物理上这些步仍会走完，但计账被 mask 掉，避免跨回合泄漏。

### 2.4 奖励

奖励接口已参数化：

```
rew = w_dealt*dealt - w_taken*taken - shaping
```

默认 `w_dealt=w_taken=w_hit=100`，所以旧入口默认公式不变。

League 使用：

- 攻击专员：`w_dealt=100, w_taken=50`
- 防守专员：`w_dealt=0, w_taken=50`
- meta：`w_dealt=100, w_taken=100`

### 2.5 Meta 训练

`train_league_meta.py`：

- 执行侧：`sync/gen{final_gen}/seat*.pt` 的 14 个冻结专员；
- 对手侧：`gen 1..final_gen` 的全部真实训练版本（正式为 224 个）；
- 每 100u：`ledger.decay(0.8)` → `hot_swap()` → `learn(100)` → checkpoint/stats；
- 输出 `uXXXXX.pt`、`uXXXXX.stats.json`、`final_policy.pt`。

## 3. 编排现实

`train_league.sh` 做的事：

- 检查/构建 ELITE 库；
- 将 14 个席位均分到 GPU 列表（默认 `0,2,3,4,5,6,7`，每卡 2 个）；
- 第二轮进程延迟 60s，错开同卡初始化；
- 按 `pids.txt` 每 10s 检查进程；
- 任一进程死掉且没有 `final_policy.pt`：写 `sync/ABORT`，按 PID kill 其他进程，打印日志尾部并 `exit 1`；
- 全部专员完成后启动 meta。

两个现实限制：

1. 编排器只接受干净 `run_root`；如果已有旧 `final_policy.pt` 会拒绝启动。续跑不是编排器的职责。
2. 单席位续跑入口是 `train_league_specialist.py --resume-gen g`，需要自行准备一致的 sync/run 目录。

## 4. 验证证据（哪些是真跑过的）

| 验证 | 结果 | 证据强度 | 局限 |
|---|---:|---|---|
| `test_league_pool.py` | 11/11 通过 | 强：覆盖 PFSP/Ledger 数学 | 不覆盖物理环境 |
| `test_league_env.py` | 4/4 通过 | 强：真实 mjlab 环境 | 小 batch、短窗口 |
| 随机截断 `trunc_min=trunc_max=3` | done/time_outs/HP reset 正确 | 强 | 未覆盖所有随机种子 |
| KO 测试 | `done=1,time_outs=0` | 强 | 人工将 HP 置 0 |
| `train_league.sh --smoke` | 14 专员×3代+meta4u 完成 | 强：工程链路 | 训练量太小，无学习效果含义 |
| `--resume-gen 1` | 单席位从 Gen1 ckpt 续跑 Gen2/3 完成 | 中强 | 用复制 sync 的受控环境，不是真实事故恢复 |
| 防守逃跑 warmup 逻辑 | Gen1-3 不计数、Gen4 起连续 2 代才触发 | 中 | 纯逻辑测试，非正式行为证据 |
| meta 段边界修正 | 每窗口段数/长度符合预期 | 中 | smoke 规模 |
| `meta_spec_eval --league-root` | 42 个分层对手接口跑通 | 弱-中 | `nenv=2,macros=2`，只是接口 smoke |
| `league_ref_eval.py` | csv/png 产出 | 弱-中 | 同样是接口 smoke |
| elite_sm1 标定 | 13 席位全量跑完 | 强 | θ 定义仍有解释空间 |
| 正式 League 训练 | 14 专员×16代+meta1000u 完成 | 强：真实全量链路 | 单 run，无多 seed |
| Meta 分层评估 | 42对手×64env×300macro 完成 | 强 | 对手来自训练版本池，非独立分布 |
| Meta vs elite_sm1 | 4 个冻结参照完成 | 中强 | 仍是窗口净伤，单 seed |
| 固定参照曲线 | 224 个 seat/gen 全部评完 | 强 | defender baseline 口径有近似 |
| 对战视频 | 5 个 60s mp4 + contact png | 中 | 数量少，需人工定性审查 |

smoke  run 目录在本地 `runs/league_smoke_test2*`，但 `runs/` 被 gitignore；这些产物不是仓库内容。

## 5. 标定结果（真实跑完）

命令口径：elite_sm1 每攻击席位 vs agent13 防守，`64 env × 300 macro`。

汇总：

- 完整回合数：832
- zero-contact 比例：27.64%
- `suggested_theta = 0.0287304`
- `def_dist_ref = 1.1994`
- 攻击口径 `|m|`：P50=0.02017，P90=6.816

各席位 `mean_dealt / env / 300macro`（用于后续 ref curve 对照）：

```
seat0  0.028   seat1  0.243   seat2  0.236   seat3  0.505
seat4  2.289   seat5  0.617   seat6  0.516   seat7  0.227
seat8  0.723   seat9  0.667   seat10 1.264   seat11 0.114
seat12 5.795
```

这些值已经写回 `TRAINING_PLAN_LEAGUE_V1.md`，并进入训练默认值。

重要 caveat：θ 的“无实质接触”定义不是方案中严格给出的数学对象。当前实现用非零接触回合总伤害最低四分位作为代理，再取 `P95(|m_attacker|)`。这合理但需要人工确认。

## 6. 目前没有完成/没有被证明的事

### 6.1 第一轮正式训练已跑，但证据还不够充分

`runs/league_v1_sm_formal` 已完成。它回答了一部分问题：

- 工程链路稳定，224 版本池和 meta 1000u 可跑；
- 防守逃跑未触发；
- meta 学会主要路由到 seat12/seat6；
- meta 在 League 分层与 elite_sm1 外部参照上均为正净伤。

但它也暴露了新的现实问题：

- 并不是所有专员都变强；固定参照中 seat4/8/10/12 相对 elite_sm1 退化或未提升；
- meta 使用高度集中（seat12 约45%、seat6 约26%），不是均衡利用全部技能；
- 只有单 run、单 seed，无法排除运气或评估协议敏感性。

### 6.2 ABORT 路径未做真实 kill 验收

代码逻辑存在，但没有为了验收真的杀一个席位进程。低风险，但不能声称已实测。

### 6.3 正式 224 版本池已实测可跑，但没有精确峰值记录

第一轮 meta 已真实装载 224 版本并完成 1000u，说明容量和速度在 4090 上可接受（约 2.0s/iter）。但没有专门记录峰值显存；如果要多卡/多进程复现，仍应补充显存 profiling。

### 6.4 评估口径仍有语义差异

- 当前 meta eval 的 W/L/D 是固定 300 macro 窗口净伤，不是严格单回合制胜负。
- W/L/D 阈值仍沿用旧口径 `0.05`，不是自动使用 PFSP θ。
- 这不影响训练机制，但影响 review 时对指标的解释。

### 6.5 reset 后首帧观测旧语义保留

`apply_random_init()` 写入随机状态后，`_last_obs` 主要来自写状态前的 observation 输出。这是旧流程已有行为。为了不改坏默认行为，本次没有修。影响大概率只有 reset 后第一帧，但 Reviewer 应该知道。

## 7. Reviewer 最应该看的点

建议按这个顺序看代码：

1. `graph_harness.py::macro_step`  
   terminal/timeout 分解、pre-reset 伤害、跨回合伤害 mask 是否正确。

2. `rslrl_adapter.py::step`  
   随机截断、强制 reset、`time_outs`、段关闭/重开的顺序是否正确。

3. `league_pool.py`  
   PFSP 数学是否严格符合方案：尤其 Level2 `0.5 latest + 0.5 PFSP`、eta 地板、meta 0.2/0.7/0.1 混合。

4. `league_envs.py`  
   `hot_swap()` 是否真的不重置物理状态/episode_length_buf；段是否在正确时机关闭。

5. `train_league_specialist.py`  
   barrier、resume、防守逃跑预案是否有竞态或状态恢复漏洞。

6. `train_league_meta.py` / `train_league.sh`  
   meta 的对手池是否确实不含 gen0；编排器失败路径是否合理。

## 8. 可复现命令

在 GPU 服务器上：

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv1
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python

# 纯数学单测(快)
$PY test_league_pool.py

# 环境层集成测试(会构造 mjlab 环境,几十秒级)
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=0 $PY test_league_env.py -v

# 全链路 smoke(需要 7 张空闲 GPU,分钟级)
bash train_league.sh supermimic runs/league_smoke_review --gpus 0,2,3,4,5,6,7 --smoke

# elite_sm1 标定(分钟级;已有本地输出 runs/elite_sm1/calib.json)
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=0 $PY league_calib.py \
  --spec-root runs/elite_sm1/spec --out runs/elite_sm1/calib.json \
  --device cuda:0 --nenv 64 --macros 300

# 参照评测接口 smoke(不是正式曲线)
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=0 $PY league_ref_eval.py \
  --sync-dir runs/league_smoke_test2/sync \
  --out-prefix /tmp/league_ref_smoke \
  --device cuda:0 --nenv 2 --macros 2 --gens 1 --seats 0,13
```

## 9. 实施者的现实建议

第一轮正式 run 已经证明“这套系统能训练出有用的 meta”，但没有证明“方案已经无问题”。我建议 Review 重点转向：

1. 为什么 seat6/seat12 变强而 seat4/10/12（elite 原强席）等固定参照退化；
2. meta 对 seat12/seat6 的高度依赖是合理路由还是技能多样性失败；
3. 视频中的贴身缠斗是否符合预期 combat 风格；
4. 是否要把评估改为真正回合制、多 seed，并加入更独立的外部对手；
5. θ 的工程标定定义仍需人工确认。

在这些复查完成前，合理表述是：**League V1 已完成首轮正式实验，meta 显示出积极结果；但专员群的均衡性和方法泛化仍未被证明。**
