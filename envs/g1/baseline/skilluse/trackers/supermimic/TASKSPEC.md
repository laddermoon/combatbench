# 任务书:复现版 SuperMimic(GenCoord)接入 Harness 并跑通全流程

> 日期:2026-12-15 · 状态:待执行 · 预计总工期:集成 0.5-1 天 + 流水线 4h
> 读者:执行集成的 Agent。**先读完再动手**,§2/§3 是已完成的逆向成果,不要重新发现。
> 上游文档:
> - 复现报告(必读):`/data1/mono/things/combatbench-research/learn/reproduce/supermimic/REPRODUCTION_REPORT.md`
> - Harness V1 流水线规程:`../../HARNESS_V1_RUNBOOK.md`(本任务的阶段1-3 严格按它执行)
> - 动力学兼容证据:xmlswap 实验已证我们的 G1 XML 与该 tracker 训练动力学兼容

## 1. 任务目标

把**完整复现的 SuperMimic-GenCoord**(129,487 clips 训练,normalized return 0.9532)
接入 `envs/g1/baseline/skilluse/scripts/graph_harness.py`,替换现有的 vendor amass344 tracker,
然后按 HARNESS_V1_RUNBOOK 跑完整条流水线:21 专员训练 → 元组合主策略 → 评估验收。

checkpoint:`/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/`(actor.pt / world_model.pt / critic.pt)

**动机**:vendor amass344 是 344 clips 的小数据 tracker,复现版是 129k clips 全覆盖,
质量差距直接决定专员动作质量——而专员质量 = benchmark 的天花板。

## 2. 架构事实(已逆向,关键!)

### 2.1 两代架构不可互换

```
harness 现有(vendor supermimic):  10帧参考窗(730d=10×73) + 本体历史(103d×10) → 单体 MLP → 29d 关节目标
复现版(GenCoord):                 world model representation 编码的本体状态 + motion goal(编码器输入 640d)
                                  → actor(encoder-decoder) → 29d 关节目标
```

**不是换 checkpoint 能解决的**——输入构造、模型结构、归一化全部不同,必须在 harness
里重建复现版的整条推理链。以下链路在 xmlswap 渲染脚本里完整可见
(`/data1/mono/things/combatbench-research/learn/reproduce/supermimic/scripts/render_motion_tracking_xmlswap.py` L120-200,这是唯一的权威参考实现):

```python
runner_cfg = SuperMimicRunnerCfg(representation="gencoord", actor_obs="rep_state", history_length=1)
wm = build_world_model(runner_cfg, env, device); wm.load_bundle(torch.load(ckpt/'world_model.pt'))
actor = build_actor(runner_cfg, wm, device); actor.set_slot_mix({"motion": 1.0})
actor.load_state_dict(torch.load(ckpt/'actor.pt'))

# 每控制步(50Hz):
sensor, history = actor_sensor_and_history(wm.representation, obs, sim_ctx, runner_cfg, history)
actor_obs = build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history)
actions = actor(actor_obs)   # 29d 关节位置目标
```

关键依赖(均在 mjlab_research 的 supermimic 包内,`from supermimic.xxx import`):
- `supermimic.representations.extract_actor_goal` — 从 env 的 goal obs 提取 motion 目标
- `supermimic.tasks.task_spec.build_actor_obs_td` — actor 输入装配
- `evaluate_coverage.py` 的 `actor_sensor_and_history` / `build_actor` / `build_world_model` / `configure_eval_env` / `exact_reset_to_frames`(渲染脚本从这些 import)
- `sim_ctx = wm.sim_context.read(env.unwrapped)` — 本体状态经 world model 上下文读取

### 2.2 复现版 actor 权重结构(实测)

keys 含 `obs_normalizer.*`、`goal_normalizers.motion.*`、`encoders.motion.0.weight [2048, 640]`
→ motion 目标编码输入 640 维。归一化器随权重携带,不需要外部统计。

### 2.3 harness 侧现状

`graph_harness.py`(skilluse/scripts):
- macro 决策 0.1s,控制频率 50Hz(decimation 4,物理 200Hz)
- 每控制步调用 tracker:输入 = 当前双机器人状态 + 锚点 clip 参考窗,输出 = 双机器人各 29d 关节目标
- 参考窗构造、harness 的 cat_onehot/宏动作管理**与 tracker 无关的部分不要动**
- mjlab 1.6 vs vendor 1.2 的 shim 已有先例(L26 `update_assets` 补桩),
  复现版用的是 mjlab_research(fork 1.2 系)——**两套 mjlab 共存是最大工程坑**,
  优先考虑只复用其"纯计算"部分(representation/encoder/obs 装配),
  避免在 harness 进程里实例化他们的 env

## 3. 集成路线(建议)

```
步骤1  读懂 evaluate_coverage.py 的 actor_sensor_and_history / build_actor /
       build_world_model,确定推理链每一步的输入输出张量规格(全部记录到集成报告)
步骤2  在 harness 写 GenCoordTracker 类:复用 harness 的 G1 状态读出,
       实现 goal 构造(参考窗→motion 目标格式)、sim_ctx 等价物、history 装配
       ——纯 torch 计算,不实例化他们的 env
步骤3  单机器人验证门:harness 内顺播 3 条标准 clip(front_kick/roundhouse/block),
       跟踪质量对照 xmlswap 基线(front_kick 0.864/roundhouse 0.686 已知),
       退化 <0.05 为通过。**此门不过不许进训练**
步骤4  双机器人冒烟:macro 战斗 30 步不倒地不爆炸
步骤5  按 HARNESS_V1_RUNBOOK §3-§5 跑全流程:
       bash launch_specialists.sh runs/spec_smfull_v1 2000   # ~2.3h,GPU2-7
       python train_meta_spec.py --run-dir runs/meta_smfull_v1 --total-updates 2000 --p-defender 0.4  # ~45min
       meta_spec_eval.py 逐一对阵 + viz 视频
步骤6  产出对照报告:vs vendor amass344 的 spec_v2/meta_spec_v1 基准
       (专员平均输出 0.509,meta 胜率 56%/输出 0.689)——验证"tracker 升级的双重收益"是否实证
```

## 4. 验收标准

1. 单机器人跟踪质量达到 xmlswap 基线 ±0.05 内
2. 专员验收门过(参照 RUNBOOK §3.4:平均输出 ≥0.4,零伤害 ≤8/20)
3. meta 评估输出 vs vendor 基准的对照表——**这是本任务的科学目的**:
   tracker 质量提升能否实证转化为战斗力提升
4. 全部产物 git commit;集成报告写进本目录 INTEGRATION_REPORT.md
   (含推理链张量规格表——后续每个新 tracker 接入都要参考)

## 5. 注意事项

- 不要改动 spec_v2/meta_spec_v1 的任何产物(vendor 基准,对照组)
- 地面动作是 tracker 弱项已知(getup 俯卧 2x=0.66),不是集成 bug
- 掩码推理卫生:对手推理走带掩码 stochastic forward(train_meta_spec 已修)
- 后台启动训练务必 cwd=scripts 且验证 console.log 存在(历史踩坑:链式 & 导致第二条命令静默丢失)
