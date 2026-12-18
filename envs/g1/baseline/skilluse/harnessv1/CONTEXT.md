# Harness V1 —— Review 背景文档

> 写给 Reviewer:本文档提供理解 skilluse/harnessv1 所需的全部上下文。
> 读完后应能回答:这是什么、为什么这么设计、各部分在哪、哪些坑已经踩过。

## 1. 这是什么

CombatBench 格斗策略 benchmark 的一个 baseline 流水线,位于
`envs/g1/baseline/skilluse/`。目标:在双 G1 人形机器人 MuJoCo 对战环境里,
训出一个**会真正出招**的格斗策略,作为衡量各类方法的上分基线。

核心范式:**动作技能库 + 底层动作模仿 tracker + 图决策 harness + 两阶段策略学习**。

```
技能库(ELITE,29段标注动作) → 锚点图(467个5帧粒度接入点)
    → tracker(物理层把机器人"开"成参考动作)
    → 高层策略只管"跳哪个锚点"(离散决策,0.1s一步)
    → 专员(每人只会一种攻击) → 元策略(14选1路由)
```

## 2. 为什么长这样(关键动机)

**端到端自由动作已被证伪**:让策略直接在全部锚点上自由重决策
(W1/L106/D397,场均输出0.003)——0.1s 重决策下,任何攻击片段都在
起手式被切碎,学不出完整招式。这是**结构性疾病**,不是调参能救的。

解法(本目录的实现):**让策略的最小决策单位是有语义的整体**。
专员制——每个攻击 clip 配一个专员,掩码限定其动作空间为
"移动全集 + 自己那一个攻击",先把单技能练精;元策略再做 14 选 1 路由,
学习"什么时候用谁"。

**tracker 是底层执行器**:一段动作模仿策略,把高层给的参考轨迹
翻译成关节 PD 目标。harness 与 tracker 解耦——任何符合
`trackers/tracker_base.py` 接口的 tracker 都能插进来直接训练/评测,
这是 benchmark 的横评基础。

## 3. 目录分工(2026-12 整理后)

```
skilluse/
  data/        数据产物 + 全部生成脚本
               atom_skill/pipeline  原始AMASS截取→npz(含标注/加速/padding)
               build_library_*.py   npz → harness 锚点库(ELITE版本)
               frame_library_elite/ ELITE锚点库产物(29clips/467锚点)
  trackers/    tracker 全部: 接口定义(tracker_base.py)/MotionChallenge
               公共桥(mc_tensor_adapter.py)/契约冒烟/27个适配器目录
  viz/         可视化工具: 对局视频/tracker×clip评测视频/渲染舰队
  harnessv1/   战斗本体(本目录):
               graph_harness.py   核心引擎(macro决策/锚点跳转/观测装配)
               train_specialist.py / train_meta_spec.py / train_elite.sh
               specialist_eval.py / meta_spec_eval.py / main_eval.py
               组件: actor/masked_categorical/specialist_common/diversity_sync
               rslrl_adapter.py   VecEnv桥(rsl-rl训练框架适配)
  docs台账:    data/atom_skill/SKILL_LIB_ELITE.md  ELITE库定义(单点真源)
```

## 4. Tracker 实体名册(历史上搞混过,以此为准)

| 名字 | 实体 | 性质 |
|---|---|---|
| `supermimic` | SuperMimic 完整复现(129k BONES clips,320k iters,129k条动作) | 排名正式参赛版 |
| `cordev` | 原研:Core数据(amass_core_v1,344 clips)+ SuperMimic方法自训 | 研发/对照,不入榜 |
| `vendor`(别名) | 同 cordev(兼容老命令) | — |
| ~~`gencoord`~~ | 已退役:曾是复现ckpt的重复封装,与supermimic数值同一 | 历史混淆产物 |

其余 25 个第三方 tracker(pintracker/sonic/protomotions/holomotion/…)
都是适配器封装的候选执行器,能力分档见 `trackers/TRACKER_ADAPTERS_STATUS.md`。

## 5. 训练流程现状

```
旧流程(保留,默认参数行为不变):
bash harnessv1/train_elite.sh <tracker> <run_root> [updates] [--smoke]

League V1(已实现,第一轮正式训练已完成):
bash harnessv1/train_league.sh <tracker> <run_root> [--gpus 0,2,3,4,5,6,7] [--smoke]
  [1] ELITE库构建(幂等) → [2] 14专员代际 barrier(16Gen×50u,同卡错峰)
  → [3] 监控/ABORT → [4] meta(冻结G16专员14选1,224版本PFSP)
```

League 已实现要点:terminal/timeout 区分+随机截断 bootstrap、非对称奖励、
版本池/段胜平负 Ledger/PFSP、代边界热切换、断点续跑、每代 stats、
elite_sm1 标定/固定参照评估/meta 分层评估。第一轮正式 run `runs/league_v1_sm_formal`:
14专员×16代+meta1000u已完成;meta League分层评估 2458/105/125(W/L/D),
对elite_sm1外部参照均为正净伤;结果见 `LEAGUE_V1_RESULTS.md`。
遗留问题统一见 `LEAGUE_V1_OPEN_ISSUES.md`。

## 6. 已踩的坑(Review 时不用怀疑这些)

```
✗ 端到端自由锚点决策        —— 结构性疾病,上面说过
✗ _jump_anchor"瞬移"是错觉   —— 它只做重锚定记账,从不写物理状态
                              (combat里瞬移=作弊;评测视频需显式写态,
                              见 viz/CLIPVIZ_GENERATION.md)
✗ 掩码泄漏                  —— 对手推理必须用masked分布,裸logits会偷招
✗ cv2 mp4v 视频编码          —— 播放器打不开,必须 ffmpeg libx264+yuv420p
✗ pkill 模式匹配             —— heredoc内容也算cmdline会自杀,必须ps+PID
✗ tracker绑定进harness      —— 已从代码上根除(harness不import任何tracker模块)
✗ 2000 updates训练量         —— tensorboard实测u1000后反而退化(对手共进化),
                              league版预算已修正为800
```

## 7. 关键文件导读(按Review顺序)

```
HARNESS.md                    系统设计与语义全貌(先读这个)
CONTEXT.md                    本文档
TRAINING_PLAN_LEAGUE_V1.md    League训练方案(数学级;第一轮正式训练已完成)
IMPL_LEAGUE_V1.md             League 方案实现说明(改哪里/怎么验收,给实施Agent)
LEAGUE_V1_REVIEW.md           给 Reviewer 的现实实施状态说明(先读)
LEAGUE_V1_RESULTS.md          第一轮正式训练结果/评估/视频索引
LEAGUE_V1_BASELINE.md         V1.0 supermimic 基线锁定说明
LEAGUE_V1_1.md               V1.1 ablation 定义:攻击专员去掉被击惩罚(w_taken 50→0),参数化实现,V1 默认行为不变
viz/viz_league_final_matrix.py  终版27视频矩阵生成:13 fighter-vs-defender + 14 meta-vs-seat;tracker 从 league_config.json 自动检测
LEAGUE_V1_OPEN_ISSUES.md      League 实施遗留问题/待人工确认项
bootstrip.md                  用户新训练思想原始稿(league方案的来源)
graph_harness.py              核心引擎,重点看 macro_step/_jump_anchor/reset 机制
league_pool.py / league_envs.py  League PFSP/段账本/热切换核心实现
train_league.sh / train_league_specialist.py / train_league_meta.py  League训练入口
league_calib.py / league_ref_eval.py  标定与固定参照评测
trackers/TRACKER_ADAPTER_GUIDE.md   接新tracker的契约手册
trackers/TRACKER_ADAPTERS_STATUS.md 各tracker能力登记
viz/CLIPVIZ_GENERATION.md     评测视频机制(为什么这样生成)
data/atom_skill/SKILL_LIB_ELITE.md  动作库台账
```

## 8. 一句话状态

ELITE 库 + tracker 适配器体系 + 训练管线**全部就位且可跑**;
第一轮全量训练(elite_sm1, supermimic, 14专员)已完成产出;
League 第一轮正式训练已完成并产出积极但有限的结果;对外 Review 的对象 = 这套 baseline 的
方法合理性、实现正确性,以及 seat6/12 强分化/meta 集中路由是否可接受。
