# LEAGUE_V1_OPEN_ISSUES —— 实施遗留问题与需人工确认项

> 本文集中记录 League V1 实现过程中**没有自行拍板/尚未完成验证/需要后续人工决策**的问题。
> 已修掉的实现 bug 不列在这里;验收证据见各测试与 smoke 产出。

## A. 需要人工确认的语义/超参问题

### A1. θ 的“无接触噪声地板”定义不够数学化

- 方案要求:θ 取“无实质接触”的噪声地板,并用 elite_sm1 重评标定。
- 实现中发现:若严格按 `dealt==0 且 taken==0` 定义无接触,则 margin 恒为 0,给不出非零上沿。
- 当前 `league_calib.py` 使用显式代理定义:
  `0 < dealt+taken <= Q25(dealt+taken | positive)`,取该弱接触子集的 `P95(|m_attacker|)` 作为 suggested_theta。
- 实测已写入方案:θ=0.0287304,def-dist-ref=1.1994(`runs/elite_sm1/calib.json`)。
  关键分布:832 个完整回合,zero-contact 27.6%,攻击口径 |m| P50=0.02017/P90=6.816。
- 这仍是工程近似,不是方案原文的严格数学结果。正式训练前应人工检查 calib 分布并确认/调整 θ。

### A2. 评估 W/L/D 阈值仍沿用旧口径 0.05

- `meta_spec_eval.py` / 参照评估中的 W/L/D 仍用旧协议的 `net > 0.05` 阈值。
- League PFSP 的 θ 是段胜平负阈值,二者量纲相近但语义不是同一个对象。
- 若希望评估口径严格随 θ 标定变化,需要用户明确“评估胜负阈值=θ”或另定固定阈值。

### A3. meta/参照评估的 W/L/D 是 300 macro 窗口净伤,不一定是单回合胜负

- 当前评估沿用旧 harness 评估方式:固定 300 macro 窗口累计 dealt/taken,中途 KO 后 auto-reset 继续跑。
- 因此 W/L/D 是“窗口净伤”而非严格单场回合制胜负。
- `league_calib.py` 已按完整回合单独结算 margin;是否把正式评估也改成回合制,需要方案层确认。

## B. 尚未完成或只做了冒烟级验证

### B1. 正式全量训练(M7)未启动

已完成:
- `train_league.sh supermimic runs/league_smoke_test2 --gpus 0,2,3,4,5,6,7 --smoke` 端到端跑通:14 专员 ×3 代 → meta 4u → `final_policy.pt`。
- `--resume-gen 1` 单席位续跑在复制 sync 上跑通 Gen2/Gen3。
- meta 段统计边界修正后用 `/tmp/league_meta_patch_check` 验证:每窗口 8 个 env 段、mean_len=16,符合 2 updates × 8 steps。

未完成:
- 16 代 ×50u 专员 + 1000u meta 的正式训练。
- 因此没有正式 wall-clock、正式显存占用、H(q)/逃跑预案/_PFSP 退化_ 的真实训练曲线。

### B2. ABORT 全局 kill 未做破坏性实测

- `train_league.sh` 已实现:任一 PID 消失且无 final_policy → touch `sync/ABORT` → 按 `pids.txt` kill 其他席位 → 打印 tail → exit 1。
- 但本次没有为了验证而手动杀死一个正式席位进程;该路径只经过代码审查,未做端到端破坏性验收。

### B3. 224 版本池显存只按参数量推算,未做真实满载测量

- smoke 用 final_gen=3,只装载 42 个对手版本;正式 meta 是 224 个。
- 按 actor 约 0.59M 参数估算约 0.6GB/进程,理论上可接受;但正式 224 池的 fragmentation/activation/obs batch 峰值尚未实测。

## C. 已知但刻意保留的旧语义

### C1. reset 后首个观测可能是 reset 前/default 状态的观测

- `apply_random_init()` 在 env.reset 之后写入随机动力学状态,但 `_last_obs` 主要来自写状态前的 observation manager 输出。
- 这是旧流程已有行为;本次为遵守“默认参数旧行为不变”,没有改观测时序。
- 随机截断路径按实现说明执行了 `env.reset(env_ids)` 并把返回 obs 写回 `_last_obs`,但随后的 `reset_envs_macro()` 仍会再写随机状态。
- 影响大概率只限于 reset 后第一帧观测;是否要修为“随机写态后重新 compute observation”需要单独评估兼容性。

### C2. macro 内 auto-reset 后的物理步仍继续执行

- 已修:这些步的伤害/reward 不再计入本 macro,避免跨回合泄漏。
- 未改:物理上剩余控制步仍会走(auto-reset 后的新状态),这是 harness 现有结构;真正的新回合语义从下一 macro 开始。

## D. 实现口径说明(不是 bug,但 review 时应知道)

1. 终止步伤害改用 `env.extras['combat']` 的 pre-reset 快照;否则 auto-reset 会先把 combat_damage 清零,终止步伤害丢失。
2. 段在统计边界(代末/100u末)显式关闭,长度 0 的边界空段不进 Ledger;这样 stats 不滞后一个窗口。
3. `train_league.sh` 只支持干净 run_root;若检测到旧 `final_policy.pt` 会直接拒绝,防止监控误判。续跑走 `train_league_specialist.py --resume-gen`。
4. `league_ref_eval.py` 的 defender baseline 虚线是 elite_sm1 各攻击对局中 defender taken 的均值参照,不是与原方案完全逐字相同的独立实验;如需严格口径应单独定义 defender baseline。
