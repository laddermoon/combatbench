# Harness V2 实现报告(评审用)

> 状态:**实现完成,全链路验证通过**。日期:2026-12-18。
> 相关文档:规格 `TRAINING_PLAN_V2.md`、方案 `IMPL_V2.md`、数据台账 `../data/atom_skill/ATOM_SEGMENTS_V2.md`。

## 1. 一句话结论

Harness V2 已按规格完整实现:原子段硬锁、动态动作掩码三处一致注入、free 加权 PPO 内核、League 编排与评估链路,全部通过数值断言与端到端实跑验证;与 V1 代码完全独立(零 import),可并行迭代。

## 2. 里程碑与验证证据

| 里程碑 | 内容 | 验证 | 结果 |
|---|---|---|---|
| M1 | 独立性骨架:复制 league 文件、vendor rslrl_v2 | grep 全仓无 `harnessv1` 引用;T1 纯逻辑单测 | 8/8 PASS |
| M2 | 锁定机制:atom_table/macro_step/不变量/观测/奖励门控/对手掩码 | `smoke_v2.py` L1/L2 层 | 全 PASS |
| M3 | PPO 内核:storage 掩码重放、free 加权 loss、runner 取掩码 | `smoke_v2.py` L3 层(3 updates 端到端) | **13/13 PASS** |
| M4 | League 编排实跑:14 席位 + meta,单卡 smoke(G=3/ΔU=2) | `runs/league_v2_smoke` 全程 ~40min | **14/14 final + meta 产出,0 traceback** |
| M5 | 评估链路:calib/ref_eval 动态掩码 | `smoke_v2_eval.py` | **5/5 PASS** |
| 单测 | `test_league_pool.py`(含漏传掩码 fail-loud 用例) | unittest | 11/11 PASS |

提交:`343d3a31`(M1–M3)、`adac498e`(M5);前置数据 `731f7a03`、方案 `016cf240`。M6(正式训练)是使用活动而非实现工作,需待 GPU 资源排期。

## 3. 评审入口:关键文件地图

```
harnessv2/
├── atom_table.py            # 原子段表装载:locked/in_atom/entry-interior-post 角色,fail-loud 校验
├── dyn_masked_categorical.py# 动态掩码分布:一次性 batch bias 注入,漏设即 fail loud
├── graph_harness.py         # 锁定状态机 + macro_step 强制 cont + 运行期不变量 assert
├── rslrl_adapter.py         # vecenv 适配:奖励原子段门控、观测 atom 特征、掩码接口
├── league_envs.py           # 学习者/对手掩码合成、统计聚合、harness_seat_bias(评估用)
├── league_pool.py           # 版本池:infer 必传 mask_bias(正确性红线)
├── train_league_specialist.py / train_league_meta.py / train_league.sh  # 编排
├── league_calib.py / league_ref_eval.py  # 评估(M5)
├── smoke_v2.py / smoke_v2_eval.py        # 验证脚本(可复跑)
└── rslrl_v2/                # vendor 的 rsl-rl 5.4.2(BSD-3 LICENSE 保留)
                             # 所有改动以 `# V2-MOD` 标记,可按标记全量审查:
                             #   algorithms/ppo.py(10 处)、storage/rollout_storage.py(7 处)、
                             #   runners/on_policy_runner.py(1 处)
```

建议审查顺序:`atom_table.py` → `graph_harness.py` 的 `lock_state`/`macro_step` → `league_envs.py` 的 `get_action_mask_bias` → `rslrl_v2` 三处 V2-MOD → `smoke_v2.py` 断言设计。

## 4. 核心语义的实现要点(评审重点)

### 4.1 无状态硬锁
`locked(m,f) ⇔ has_atom(m) ∧ f < e_m`(半开);`in_atom` 为闭区间 `[s,e]` 用于计伤。二者在 roundhouse `e=75` 处的差异(f=75 不锁定但仍 in_atom)有 truth-table 单测覆盖。锁定期唯一合法动作是 `cont(cur)`;interior 锚点(`s<f≤e`)永远不能作为跳转目标;entry 位置(`f≤s`)本身满足 `f<e` 故**必已锁定**——此性质经穷举验证,保证了「free 时 cont 永不落 interior」的掩码公式完备性。

### 4.2 动态掩码三处一致(规格红线)
学习者采样(runner→PPO.act)、冻结对手推理(`league_pool.infer`,漏传 bias 直接 RuntimeError)、meta 执行(`train_league_meta` 按席位合成锚点级 bias)使用**同一份语义**:free → `RoleMask \ 全部 interior`;locked → singleton `cont(cur)`。掩码以加性 logit bias 形式一次性注入分布,采样即消费;update 时从 storage **重放当步掩码**——所见即所训,无重建误差。

### 4.3 PPO 内核改造(规格 §5)
- storage 每步存 `action_mask_bias`/`free`(惰性初始化,模式同 `distribution_params`)
- surrogate/entropy/优势归一化/KL 均值全部按 free 加权;**锁定步不进策略侧**;critic 仍在全部步上训练
- 超参:γ=0.995、λ=0.97、num_steps=16(固定时钟 0.1s×5 控制步不变)

### 4.4 运行期不变量(fail loud)
锁定期执行动作 ≠ cont、locked 但 cont=-1、库与 manifest 不一致、transition/minibatch 缺掩码,均直接抛错。M5 验证中该机制实际抓住了**测试脚本自身**的掩码泄漏,证明其在非训练路径同样有效。

### 4.5 与 V1 的 intentional deviation
**末锚点修正**:V1 中指针进入 padding 尾部时 `a_lut` clamp 到全表 anchor 0,若策略选中其 cont 会被误判为续播导致状态退化。V2 将尾部帧解析为所属 clip 的末锚点(语义:clip 播完必须跳走)。此为有意的行为偏离,评审时请确认认可。

## 5. 数据口径

原子段 `[s,e]` 来自 `ATOM_SEGMENTS_MANIFEST.json` 的 `atom_window_rel_v2lock`(输出 clip 相对坐标,已含 ceil5 对齐与末锚点钳位);**不可**直接使用 `clips_meta.json['atom_window']`(标注绝对坐标)。唯一钳位调整:`getup_supine_cmu_140_08` `[0,99]→[0,95]`——锚点网格结构性结果,与 V1 行为一致(用户已确认视觉完成点落在 padding 区不算问题)。

## 6. 已知风险与评审关注项

1. **奖励稀疏**:smoke 中 `atom_dmg_share=0.000`(随机初始策略原子段内零伤害),规格已预警;正式训练早期须盯该指标与 `atom_start_count`。
2. **有效样本率**:smoke `locked_frac≈0.42`;若正式训练 >0.6,按规格应加大 num_steps。
3. **对手锁定不可观测**:critic 部分混淆,如需可加 opponent lock features(后续迭代)。
4. 评估脚本烟雾测试用合成随机权重,数值无意义;真实口径待 M6 产出后复跑。

## 7. 复跑验证

```bash
cd harnessv2
CUDA_VISIBLE_DEVICES=<gpu> python3 smoke_v2.py        # M1-M3,约 5 分钟,13 项断言
CUDA_VISIBLE_DEVICES=<gpu> python3 smoke_v2_eval.py   # M5,约 3 分钟,5 项断言
python3 test_league_pool.py                            # 版本池单测,11 项
bash train_league.sh supermimic runs/league_v2_smoke2 --gpus 0 --smoke  # M4 编排,约 40 分钟
```
