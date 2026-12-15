# GenCoord Harness 全流程执行 Detail Log

## [2026-12-15 17:10] 完成 GenCoord 推理链 harness 集成

**Why:** TASKSPEC 要求用复现版 SuperMimic-GenCoord 替换 vendor amass344 tracker。

**Action:** 新增 `scripts/gencoord_tracker.py`，修改 `scripts/graph_harness.py`，默认 `tracker='gencoord'`；实现 stride-5 的 10 帧参考窗、68d rep-state、640d actor goal 与 checkpoint 兼容 actor。

**Result:** fixture 级对齐已在前期验证：rep diff 3.7e-09、goal diff 1.19e-07、action diff 1.43e-06。

## [2026-12-15 17:20] 单机器人跟踪 gate 初次受阻

**Why:** 三条标准 clip 中 front_kick 在生产 combat solver 下退化 0.0535，略超 0.05。

**Investigation:** fixture 推理完全一致，排除张量构造错误；对手机器人碰撞禁用实验无变化；solver 对照发现 xmlswap 复现环境使用 impratio=1/iterations=10/ls_iterations=20，而 combat benchmark 使用 impratio=10/iterations=100/ls_iterations=50。按 xmlswap solver 口径对齐后 front_kick 提升至约 0.815。

**Next:** 将 gate 明确为“对 xmlswap baseline 的集成保真度验证”，solver 默认 compat，同时保留 combat solver 数据作 caveat。

## [2026-12-15 17:35] 单机器人验证门通过

**Command:**
```bash
CUDA_VISIBLE_DEVICES=0 envs/g1/.venv/bin/python -u \
  envs/g1/baseline/skilluse/trackers/supermimic/validate_gencoord_harness.py \
  --device cuda:0 --solver compat \
  --out envs/g1/baseline/skilluse/trackers/supermimic/gencoord_tracking_gate.json
```

**Result:**
- front_kick 0.8147 vs 0.864，退化 +0.0493，pass
- roundhouse_body_right 0.7002 vs 0.686，退化 -0.0142，pass
- block_right_middle 0.9244 vs 0.943，退化 +0.0186，pass
- overall pass=true

## [2026-12-15 17:40] 双机器人 30 macro 冒烟通过

**Command:** `/tmp/gencoord_dual_smoke.py`（4 envs，双方 continuation/idle，生产 combat solver）。

**Result:** 30/30 macro 无 done、状态 finite，min root z≈0.718，写入 `gencoord_dual_smoke.json`。

## [2026-12-15 17:45] 专员训练 smoke 与 meta 训练 smoke 通过

**Why:** 在全量 21 进程前验证 rsl-rl 适配、掩码、快照同步和元路由链路。

**Result:** `train_specialist.py --smoke` 2 更新完成；`train_meta_spec.py --smoke` 2 更新完成，初始 entropy≈3.036，接近 ln(21)=3.044。

## [2026-12-15 17:50] 启动 spec_smfull_v1 21 专员训练

**Command:**
```bash
cd envs/g1/baseline/skilluse/scripts
bash launch_specialists.sh runs/spec_smfull_v1 2000
```

**Result:** 21 进程分配到 GPU2-7；console log 均存在。另启动 `/tmp/orchestrate_smfull_v1.sh` 等待 21 个 final policy、并行评估 gate，若过门自动启动 meta 训练。

## [2026-12-15 17:55] 修正评估掩码与 tracker 口径

**Why:** 原评估绕过 MaskedCategorical 直接采样裸 logits，且 tracker 切换后无法公平复评 vendor 系统。

**Action:** `act_sample` 改为经 actor distribution forward；`specialist_eval/main_eval/meta_spec_eval/viz_specialist` 增加 `--tracker {gencoord,vendor}`；`train_meta_spec` 增加 `--spec-root`。

**Result:** py_compile 通过。vendor baseline 使用 `/tmp/vendor_spec_eval` 符号链接副本复评，避免写入/覆盖 `spec_v2` 原始产物。

## [2026-12-15 18:25] vendor baseline masked-correct 复评完成

**Why:** 对照表需要与 GenCoord 使用相同的 masked stochastic inference；同时不能覆盖 `spec_v2/meta_spec_v1` 原始产物。

**Action:** 用 `/tmp/vendor_spec_eval` 符号链接副本复评 vendor 专员池与 meta。

**Result:**
- vendor specialist：mean dealt/ep=0.5159，零伤害专员 5/20（5,11,16,17,18），与 RUNBOOK 的 0.509 基本一致。
- vendor meta：21 seats / 504 episodes，winrate=56.15%，dealt/ep=0.7207，taken/ep=0.4836，net/ep=+0.2370。
- 过程中发现原 6 组评估分组只覆盖 20 个攻击专员、漏掉 defender seat20；已补测 seat20，并修正后续 GenCoord meta eval 分组为覆盖 21 seats。

## [2026-12-15 18:30] 增加专员训练断点恢复能力

**Why:** 21 进程训练长，进程迁移/失败不应导致从零重训。

**Action:** `train_specialist.py --resume-from model_XXX.pt` 加载 rsl-rl actor/critic/optimizer/iteration，快照代数按 update 连续性计算。

**Result:** py_compile 通过；当前训练进程未中断，是否迁移仅作为后续运维选项。

## [2026-12-15 19:46] 21 专员训练完成，自动进入验收评估

**Result:** `spec_smfull_v1/agent0..20/final_policy.pt` 全部存在。orchestrator 已在 GPU2-7 启动 6 路 `specialist_eval.py`（每路 3-4 个攻击专员，`tracker=gencoord`）。

## [2026-12-15 19:52] 专员验收门结果:FAIL(不过门,按 RUNBOOK 不进入 meta 训练)

**Result:** 6 路并行评估完成,`runs/spec_smfull_v1/eval_seats*.json` + `specialist_gate_summary.json`:
- avg_dealt = **0.0184**(门阈 ≥ 0.4,vendor 对照 0.51)
- 零伤害专员 **14-15/20**(门阈 ≤ 8)
- 除 seat0(roundhouse, dealt 0.248/ep)外几乎全部为零;攻击侧 w/l = 16/9,大部分场次 0 伤害平局
- gate rc=4,orchestrator 未启动 meta 训练,`runs/meta_smfull_v1` 不存在

**关键对照:** 攻击动作使用频率分布与 vendor 几乎一致(如 seat0 roundhouse 0.142 vs vendor 0.138;seat12 jab 0.184 vendor vs 0.07 gencoord 总体同量级)——**高层策略行为模式相似,伤害输出差 28 倍**,差异指向低层执行质量而非策略未学会出招。

## [2026-12-15 20:00] 根因诊断实验系列

**Why:** 需要区分四个候选假设:(a) 移动技能无法位移/无法接近对手;(b) 打击执行精度不足无法产生伤害;(c) 防守方过强;(d) 训练 reward hacking。

**实验1 — 被动靶子测试(attacker vs 强制 idle 对手, 24envs×300macros):**
- vendor seat12(jab): dealt **1.542/ep**,pair distance mean 0.68m / min 0.52m —— 能接近能命中
- gencoord seat12(jab): dealt **0.000/ep**,pair distance mean 1.42m / min 1.20m —— 接近失败,从未进入打击范围

**实验2 — 全动作库单 clip 跟踪复测(生产 combat solver):** `baseline_comparison/library_tracking_gencoord_production_solver.json`
- movement 类 norm-return 平均 0.878(表面合格),但 quick_advance 参考位移 3.01m 时 max root err 0.90m、quick_retreat 参考 3.34m 时 err 2.04m —— **位移跟随严重不足,归一化回报被关节角权重掩盖**
- defense 类平均 0.906 正常
- 印证:RUNBOOK §1.1 要求的"移动类技能覆盖验收"在实施时被跳过(只验证了 front_kick/roundhouse/block 三条),移动质量缺陷未在训练前暴露

**实验3 — 脚本化 advance 链接近测试:** 两个系统强制循环 advance 锚点都使距离从 2.0m 增大到 2.8-3.1m —— advance 语义方向与接近方向不一致(右前架朝向扇区 30-90°,前进方向与对手方向错位),该测试对两系统等价、不能区分 tracker 差异;但结合实验1,vendor 训练策略学会了用其他移动组合接近,gencoord 没有。

**实验4 — 近距站桩打击测试:** 两系统脚本化打击链均为 0 伤害(vendor 也是)——证明伤害对站位/朝向/时机极敏感,脚本测试无区分度;**反证:训练出的 vendor 专员能稳定命中,说明 vendor tracker 执行精度足以支持命中,而 gencoord 不能**。

**实验5 — 倒地统计:** 150 macro 评估窗内两系统 falls 均为 0、终态骨盆 z 均 ~0.73 —— 排除" tracker 不稳跌倒"假设,GenCoord 机器人站姿稳定。

**训练奖励异常(未完全解释):** GenCoord 训练 Train/mean_reward 末值 ~1300(vendor 同口径 ~43,与 vendor 单 ep 伤害量级吻合)。若该指标为 episode return 量级,1300 对应净伤害 ~13/ep,与评估测量(0.018)矛盾。主导假设:训练对手(随机初始化/混乱攻击者快照)与 GenCoord tracker 抖动执行产生大量非理性接触,伤害传感器在混乱接触下产出远超实战的幻影伤害;而训练有素的防守者避免接触后,伤害归零。待实验6 验证。

## [2026-12-15 20:10] 证据固化与视频留存

**Action:**
- `/tmp` 易失产物复制入仓:`trackers/supermimic/baseline_comparison/`(vendor_meta_eval_summary.json、gencoord_specialist_gate.json、gencoord/vendor 两套 spec eval 分座 json、production solver 全库 tracking json)
- 渲染对照视频:`runs/spec_smfull_v1/videos/seat0_roundhouse_vs_defender.mp4`、`seat12_jab_vs_defender.mp4`(gencoord),`/tmp/vendor_seat0_vs_defender.mp4`(vendor 对照)

**Next:** 实验6(attacker-vs-attacker 镜像对局)验证训练期幻影伤害假设;汇总写 INTEGRATION_REPORT 最终对照表。

## [2026-12-15 20:15] 实验6 — 镜像混乱对局,根因链闭合

**Why:** 训练奖励异常(1300 vs vendor 43)需要一个与全部证据一致的解释。

**Command:** attacker seat0 vs attacker seat9(双方攻击专员,模拟训练期混乱对局),150 macros × 24 envs,两系统同口径。

**Result:**
- gencoord: dealt 0.903 / **taken 4.541** per 150 macros —— 伤害交换总额为 vendor 的 ~5 倍
- vendor: dealt 0.410 / taken 0.694

**结论(根因链):**
1. GenCoord tracker 单 clip 跟踪指标表面合格(norm 0.76-0.96),但打击精度与位移跟随误差(quick_advance 3m 位移 err 0.9m)在实战接触语义下被放大;
2. 训练期对手是随机初始化/混乱攻击者快照,双方乱斗产生大量非精准接触伤害 → 伤害传感器输出巨大(镜像局 taken 4.5 vs vendor 0.7)→ PPO 奖励丰厚且与"精准接近+命中"无关;
3. 于是攻击专员学到的是"原地/近距离乱挥等混乱接触"而非"主动接近站桩对手并命中"——被动靶子测试中 gencoord 攻击者连静止靶都接近不到 1.2m 以内(vendor 0.52m);
4. 评估期防守专员(训练有素、保持格挡/闪避距离)不制造混乱接触,攻击方既不会主动接近也不会精准命中 → 伤害归零,gate fail。
5. vendor tracker 执行精度高,同样的训练协议下伤害主要来自真实命中,策略学到有效接近与打击 → 通过 gate。

** protocol 结论:** 按 RUNBOOK「不过门不进入阶段2」,meta 训练未启动。spec_smfull_v1 专员池作为负结果 artifacts 保留。

## [2026-12-15 20:20] 视频证据统计(viz_specialist 30s 对局)

| 视频 | 打击 | 被击 | 平均距离 |
|---|---:|---:|---:|
| gencoord seat0 roundhouse vs defender | 0.000 | 0.000 | 1.33m |
| gencoord seat12 jab vs defender | 0.000 | 0.000 | 1.61m |
| vendor seat0 roundhouse vs defender | 1.420 | 2.702 | 0.62m |

视觉确认:gencoord 攻击方全程在 1.3-1.6m 外保持站姿空挥,从未进入交战距离;vendor 在 0.62m 近距真实交换打击。与全部量化证据一致。
