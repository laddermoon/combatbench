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

### B1. 第一轮正式训练已完成,但还需要多 seed/复核

已完成:
- smoke:14 专员 ×3 代 → meta 4u。
- 正式 run `runs/league_v1_sm_formal`:14 专员 ×16 代 ×50u + meta 1000u 全部完成,无 ABORT/OOM/RuntimeError。
- 正式 wall-clock:专员约 52min,meta 约 34min,总链路约 86min。
- 防守逃跑未触发;warmup 后 d_mean 稳定在约 1.32–1.41m。
- 结果汇总见 `LEAGUE_V1_RESULTS.md`。

仍需复核:
- 目前只有单 run/单 seed;PFSP、meta 路由和 seat6/12 强分化是否可复现未知。
- 固定参照显示并非所有专员都变强,不能宣称 League 全面优于 elite_sm1。

### B2. ABORT 全局 kill 未做破坏性实测

- `train_league.sh` 已实现:任一 PID 消失且无 final_policy → touch `sync/ABORT` → 按 `pids.txt` kill 其他席位 → 打印 tail → exit 1。
- 但本次没有为了验证而手动杀死一个正式席位进程;该路径只经过代码审查,未做端到端破坏性验收。

### B3. 224 版本池已实测可跑,但缺精确显存峰值

- 第一轮正式 meta 已真实装载 224 个版本并跑完 1000u,说明在 4090 上容量/速度可行。
- 但没有专门记录峰值显存;若未来改 batch、并行度或 tracker,仍需要 profiling。

## C. 已知但刻意保留的旧语义

### C1. reset 后首个观测可能是 reset 前/default 状态的观测

- `apply_random_init()` 在 env.reset 之后写入随机动力学状态,但 `_last_obs` 主要来自写状态前的 observation manager 输出。
- 这是旧流程已有行为;本次为遵守“默认参数旧行为不变”,没有改观测时序。
- 随机截断路径按实现说明执行了 `env.reset(env_ids)` 并把返回 obs 写回 `_last_obs`,但随后的 `reset_envs_macro()` 仍会再写随机状态。
- 影响大概率只限于 reset 后第一帧观测;是否要修为“随机写态后重新 compute observation”需要单独评估兼容性。

### C2. macro 内 auto-reset 后的物理步仍继续执行

- 已修:这些步的伤害/reward 不再计入本 macro,避免跨回合泄漏。
- 未改:物理上剩余控制步仍会走(auto-reset 后的新状态),这是 harness 现有结构;真正的新回合语义从下一 macro 开始。

### C3. padding 尾部 a_lut miss → clamp 误读为 anchor0(**已修复**)

**确诊是 bug(2026-03 实测验证),但实测行为影响≈0,定为 hygiene 修复。**
**已修复**:按既定方案落地——off-anchor 强制 cont=-1(任何选择都是跳转),
cat_onehot 在 off-anchor 处改用 motion 级类别(新增 motion_cat/a_last_of_motion
派生表),不 clamp 指针(padding 合法)。viz/track_render_clips.py 同类
误读一并修复(原会把非 clip0 尾部错跳进 clip0 锚点)。
验证:padding 中 current_anchors=-1、全 probe 判跳转、cat_onehot 报
clip 自身类别、在锚点续播路径回归正常、3 macro smoke 通过。

机制链(全部代码级确认):

1. 全部 29 个 clip 末锚点之后都有 13 帧 padding 尾部(padded nframes > L_annotated);
   `graph_lib.lengths()` 返回 padded 长度,指针合法可达尾部(跳入末锚点后顺播 5 帧即入尾)。
2. 尾部无任何锚点(锚点止于 max_t),`a_lut` 查表得 -1;
   `current_anchors()`(`graph_harness.py:441`)的 `.clamp(min=0)` 把 -1 静默变成 **anchor0**
   (全表第一个锚点 = clip0 roundhouse t0)。
3. 两个后果:
   a. **续播误判**:`cont = a_cont_of[0] = 1`;若策略此时恰好选 anchor1,
      `is_cont=True` → 跳转指令被静默忽略,指针继续沉底 padding(最长可卡到 padded 末)。
      仅 seat0 及 meta 路由 seat0 时能选 anchor1,其余 seat 掩码不含 anchor1,免疫此路径。
   b. **观测污染**:`cat_onehot_macro` 同样经 `current_anchors`,尾部中类别 one-hot 错报为
      roundhouse/anchor0。巧合:clip0 尾部里报错类别恰好仍是 roundhouse(正确);
      但 movement clip 尾部会错报。

实测(seat0 final vs defender final,1000 macros,baseline 正式策略):

- 决策点落入尾部频率 **6.2%**(62/1000)——尾部进入真实且频繁,不是稀有路径;
- 误判顺播 **0 次**(62/62 全部正常跳走);策略全程选 anchor1 仅 1/1000;
- 缓解因素 1:padding 不是冻结帧,是真实恢复/收势动作(关节速度 ~0.4 rad/s,
  位置持续漂移),骑 padding 本身是合法的收招阶段,设计注释"padding 物理上可播"成立;
- 缓解因素 2:anchor1(clip0 t5)是烂跳转目标,训练好的策略几乎不选它;
- 训练期探索噪声会偶尔触发(a 路径),表现为多卡一两拍 macro,被训练吸收。

**影响面结论**:V1.0/V1.1 全部已产出的训练与评估结果有效性不受影响(实测零行为差异);
但这是真实的语义违反(动作语义被非局部地污染:anchor0/1 的语义泄漏进全部 29 个 clip 的尾部)。

**修复方案(拍板:修,时机=当前 eval 链全部结束后,V1.2 之前)**:

1. off-anchor 处强制 `cont=-1`(任何选择都是跳转),消除误判路径——
   对已训练策略行为保持(它们本来就在尾部全部跳走);
2. `cat_onehot` 在 off-anchor 处改用 motion 级类别(当前 clip 自己的类别)而非 anchor0——
   观测语义更诚实;clip0 尾部不变,movement 尾部从错报修正为正确;
3. **不**把指针 clamp 到 L_annotated——padding 是合法恢复动作,设计无错。
4. 修复必须在 repeat1 eval 链完成后落地:评估链后续阶段会新起进程加载代码,
   中途改会造成 repeat1 评估内部口径不一致。

## D. 实现口径说明(不是 bug,但 review 时应知道)

1. 终止步伤害改用 `env.extras['combat']` 的 pre-reset 快照;否则 auto-reset 会先把 combat_damage 清零,终止步伤害丢失。
2. 段在统计边界(代末/100u末)显式关闭,长度 0 的边界空段不进 Ledger;这样 stats 不滞后一个窗口。
3. `train_league.sh` 只支持干净 run_root;若检测到旧 `final_policy.pt` 会直接拒绝,防止监控误判。续跑走 `train_league_specialist.py --resume-gen`。
4. `league_ref_eval.py` 的 defender baseline 虚线是 elite_sm1 各攻击对局中 defender taken 的均值参照,不是与原方案完全逐字相同的独立实验;如需严格口径应单独定义 defender baseline。
