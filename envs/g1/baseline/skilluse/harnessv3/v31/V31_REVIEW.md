# V3.1 实现深度审查报告

> 审查日期：2026-12-24
> 审查对象：`harnessv3/v31/` 全部实现（commit c8f0c322 时点）
> 语义权威：`V31_DESIGN.md` v3.0、`V31_IMPLEMENTATION.md`、`protocol.yaml` v31-final1
> 审查方法：逐文件代码审查 + 设计文档对照 + 生产运行实证（8 个首批 cell 的 driver.log / probe_meta.json / state.json）

---

## 0. 总体判断

V3.1 的**主骨架已经实现，并在生产跑法中实际走通**：D0 bootstrap、`A_r/D_r` 交替、`Afinal`、对 `D0..D_K` 全量 canonical eval、异步训练拓扑、断点续跑状态机等核心流程基本符合设计。

但它**不能称为"全面且正确实现了 v31-final1 协议"**。最关键的问题：

1. **inverse-income 采样没有实现设计意图，实际接近均匀采样**（有生产数据实证）；
2. **protocol.yaml 没有真正约束运行，protocol_hash 从未计算或写入 result.json**；
3. **初始化语义是未裁决问题，当前实现实际度量的是"替换 tracker 后的 attacker 适应效果"**；
4. **校准程序（calibrate.py）、完整输出契约、可重复性验证均未完成**；
5. 若严格按设计验收，首批 8 个 cell 应视为**内部一致的候选/变体协议**结果，不能直接称为 v31-final1 正式结果。

### 覆盖矩阵速览

| 设计项 | 状态 | 评价 |
|---|---|---|
| D0 random bootstrap | 已实现 | 近似高熵，但非显式 uniform legal sampler |
| A_r 对历史 defender pool | 已实现 | pool 组成正确，生产验证 |
| inv_income 权重 | **部分实现** | 单位、收益口径、归因时序均有问题，实际接近均匀 |
| D_r 只针对当前 A_r | 已实现 | 正确，生产验证 |
| D_r 从 D_{r-1} 继续 | 部分实现 | actor/critic 权重 warm，非完整 RL state resume |
| Afinal 对全 defender pool | 已实现 | 正确 |
| attacker/defender 异步拓扑 | 已实现 | 正确（16/8 steps × 2048） |
| canonical eval | 已实现 | 指标读取正确 |
| income_vector / income_min | 已实现 | 主指标正确 |
| aux metrics / learning curves | **未实现** | 输出契约不完整 |
| protocol.yaml 作为唯一事实源 | **未实现** | 文件目前只是说明性配置 |
| protocol_hash | **未实现** | 可比性机制缺失 |
| calibrate.py | **未实现** | W7/W8 未闭环，且 README 文件清单虚报其存在 |
| result schema 验证 | 未实现 | 无机器校验 |
| provenance / hash lineage | 弱 | checkpoint_hash 失真、meta 不完整 |
| 磁盘预算控制 | 未实现 | intermediate checkpoints 保留，违反 WBS |
| 自动化 v31 tests | 未实现 | README 声称的验证无已提交证据 |

---

## 1. 已验证正确的部分

### 1.1 IBR 状态机主干正确

`v31_assay.py` 实现了设计的完整交替结构：

- 构造/复用 `random_attacker.pt`（幂等）；
- D0 对随机 attacker 训练；
- `r=1..K`：`A_r` 对 `{D0..D_{r-1}}` 训练 → `D_r` 只对当前 `A_r` 训练且 `--init-from D_{r-1}`；
- `Afinal` 从 `A_K` 继续，对 `{D0..D_K}`（**正确包含 D_K**）；
- 对每个 `D_i` 做 canonical eval 并汇总 `income_vector` / `income_min`；
- `state.json` 阶段名幂等续跑。

**生产实证**（supermimic cell driver.log）：

- `D2` 启动命令正确携带 `--frozen-policy A2/final_policy.pt --init-from D1/final_policy.pt --num-steps 8`；
- `A2/probe_meta.json` 的 pool 正确为 `[D0, D1]`、`weight_mode=inv_income`、`--init-from A1`。

### 1.2 pool hook 机制安全

`train_probe_pool.py` 通过替换 env 实例属性 `_sample_keys` 注入自定义 pool。经核实 `_sample_keys` 的唯一调用点是 `_reassign_opponents`（episode 结束换对手 / hot_swap），无其他隐藏调用路径，hook 在当前代码下安全。pool key 命名 `(opp_seat, 100+i)` 不与 league 内部 key 冲突；单对手场景正确退化为无采样。

### 1.3 异步拓扑贯通

`train_league_specialist.py:121` 的 `make_cfg(num_steps=)` 原生支持 per-side steps；`train_probe.py` 新增的 `--init-from` / `--num-steps` 为向后兼容的可选参数，不影响 V3.0 既有调用。attacker 16×2048 / defender 8×2048 与设计一致。

### 1.4 eval 指标与装配正确

- `eval_v3.py:281` 正式指标 `zero_sum_income_per_min = (hit_points + 20*ko)/sim_min`，`v31_assay.py` 读取的正是此字段；
- eval run-root 通过 symlink 复用统一 `league_config.json` / `skill_spec.yaml` + 当次 `final_policy.pt`；
- cell tracker 只作用于 attacker 侧，defender 侧保持 supermimic，符合 tracker-replacement 测量结构。

### 1.5 其他验证

- defender + inv_income 组合正确拒绝；
- seed 公式 `seed + agent_id*101` 与 train_probe 一致（attacker 0 / defender 101，生产日志确认）；
- income attribution 的对象身份契约目前碰巧成立（scorer 每 macro 返回新 dict），但这是脆弱隐式依赖（见 §2.4）。

---

## 2. P0 问题：inverse-income 没有实现设计意图

这是最重要的发现。当前实现不是设计期望的"优先打当前最硬 defender"，而是**带微弱倾斜的近似均匀混合**。四层问题叠加：

### 2.1 `eps=0.5` 单位错误，权重被压平一个数量级

`hit_points` 是 **per-macro** income，一个 macro = 0.1s，因此 `income_per_min = income_per_macro × 600`。

当前实现（`train_probe_pool.py:136-141`）直接对 per-macro 速率施加 `w ∝ 1/(rate + 0.5)`：

- `eps=0.5` per-macro 等价于 **300 hit points/min** 的平滑强度；
- 而典型 income 只有 20–60 hit points/min；
- eps 比信号本身大一个数量级 → 逆收入权重几乎消失。

**生产实证**（7 个已完成 A2 的 cell，macro_counts vs 公式预测）：

| cell | D1 实际采样占比 | 当前公式预测 |
|---|---:|---:|
| any2track-v2 | 50.45% | 50.48% |
| grit | 51.62% | 51.39% |
| heft | 50.50% | 50.15% |
| pintracker-l | 50.57% | 50.46% |
| protomotions | 50.64% | 50.59% |
| sonic-original | 50.51% | 50.38% |
| supermimic | 50.93% | 50.90% |

以 supermimic 为例：D0 = 0.0634 hit/macro（≈38.0/min），D1 = 0.0413（≈24.8/min）。若 income 先换算 per-minute 再套 `eps=0.5`，D1 应占 **59.4%**；实际只有 **50.9%**，与错误公式的预测几乎完全一致。

**结论**：实际运行的协议是"uniform floor 10% + 极弱逆收入倾斜的近似均匀采样"，而非设计文档的 max-min 方向补丁。

### 2.2 在线 income 口径与正式 metric 不一致

在线权重使用裸 `hit_points`，但正式指标是 `(hit_points + 20*ko)/min`。环境 extras 中的 `k_att` 本就包含 KO 项却未被使用。

缓解事实：已归档的 33 份 eval_stats.json 中 `knockdowns_per_min` 全部为 0，短期实际影响为零；但语义偏差真实存在，KO 一旦出现即破坏对齐。

### 2.3 attribution 存在一步错位

`train_probe_pool.py:112-124` 在 `orig_step` 返回**之后**读取 `env.opp_assign`；但 episode 结束的 macro 内，`_reassign_opponents`（rslrl_adapter.py:280-292）已经在同一 step 中把 assignment 换成了**下一个对手**。终止 macro 的收益被记到新对手头上。

量级：episode 长度 150–300 macro，错位占比约 0.3%–0.7%，实际偏差小但系统性存在，且完全没必要——`extras` 已直接携带 `hit_points`/`k_att`/`scorer_out`（rslrl_adapter.py:305-313），正确做法是 step 前快照 `pre_assign = env.opp_assign.clone()` 并读 extras。

### 2.4 累计均值 ≠ "当前 income"

`income_sum/macro_cnt` 是整个 stage 的累计均值。attacker 在非平稳进化，早期样本长期污染权重，进一步降低 sampler 对"当前最难 defender"的响应速度。设计语义"按当前 income 反比"更自然地对应 rolling window 或 EMA。

### 2.5 修复建议（inverse-income）

```python
# step 前快照
pre_assign = env.opp_assign.clone()
out = orig_step(actions)
k_att = ex[3]['k_att']  # hit + 20*KO，与正式 metric 同口径
for seat, v in k_att.items(): ...按 pre_assign 归因...

# 速率换算到 per-minute 再加 eps
rate_per_min = income_sum[k] * 600.0 / max(macro_cnt[k], 1)
w ∝ 1 / (rate_per_min + eps)
```

并建议改用 EMA/滑窗 + 每 update 记录 pool 权重与 per-opponent rates 到 meta/tensorboard。

---

## 3. P0 问题：protocol 固定机制没有实现

设计文档把"比特级相同协议"列为跨 tracker 可比性的核心机制（V31_IMPLEMENTATION §5.3）：

```
protocol_hash = sha256(protocol.yaml + strike_parts/strike_scoring hash + commit)
```

实际状况：

- `protocol.yaml` **没有任何代码读取**（grep 全仓零引用）；
- `v31_assay.py` 无 `--protocol` 参数，实际运行靠 argparse 默认值"复述"yaml 内容——yaml 只是装饰性文档；
- result.json **无 protocol_version、无 protocol_hash、无 commit、无 scorer/spec hash、无 random attacker 构造 hash**；
- resume 时不校验配置与 state 的一致性（改 rounds/updates 重跑会被静默错误跳过）。

后果：跨 cell、跨批次、修复后重跑的可比性**只能靠口头约定**，机器层面没有任何机制证明或强制协议一致。

---

## 4. P0 问题：初始化语义未裁决，assay 含义悬空

- `protocol.yaml` 声明 `init.attacker: tracker_prior`；
- 实现实际：attacker 从 skill baseline 的 **supermimic attacker warm start**（train_probe_pool.py `--init` 默认 warm，v31_assay 无暴露参数，亦无 cold/tracker-prior 路径）；
- defender 同样 warm 自 supermimic baseline。

这改变了 assay 的科学含义：

| | 含义 |
|---|---|
| **当前实现** | 同一 supermimic 预训练 attacker 替换低层 tracker 后，经固定 budget 适应，能形成多强的 min-income 攻击能力（**tracker 替换效应**） |
| 设计字面 | tracker 独立支撑 skill 攻击能力的绝对水平 |

warm start 本身未必错误（它控制了 high-level 起点、降低方差），但必须：用户裁决 → protocol.yaml 改写为真实语义 → result 记录 baseline 资产/hash。README §5 已登记此 open issue，审查确认属实且仍未解决。

附带问题：**"续训"是 actor/critic 权重级 warm start**——optimizer、RNG、迭代计数、normalizer 全部重置。若"D_r 从 D_{r-1} 续训"意指完整 RL state continuation，则当前不满足；若是刻意为之（probe 训练传统），需写进协议。

---

## 5. P1 问题：校准缺失，验收链未闭环

- README 文件清单和 commit 0041268b 消息均声称 `calibrate.py` 存在，**实际文件从未提交**（git show --stat 确认）；
- W7/W8 要求的 grounding calibration、budget calibration、replicability calibration、最终 validation checklist 全部未落地；
- v31 无任何已提交测试（现有 test_*.py 只覆盖早期 league/strike 组件）；README §4 声称的 smoke 验证证据不可复核；
- `emit_result.py` 未作为独立文件存在（功能并入 v31_assay，可接受但未文档化）。

**核心科学风险**：没有 noise floor 估计，就无法回答"两个 tracker 的 income_min 差多少才算显著"。

---

## 6. P1 问题：输出契约只实现了一半

设计要求的 result.json（V31_DESIGN §5）vs 当前实际（v31_assay.py:146-160）：

| 字段 | 要求 | 现状 |
|---|---|---|
| tracker / skill / income_vector / income_min | ✓ | 已实现 |
| protocol_version / protocol_hash / commit | ✓ | **缺失** |
| aux：hit/min、KO/min、match_rate | ✓ | **缺失**（原始 eval json 在盘，可事后补齐） |
| learning curves：income_min@A_K / @Afinal | ✓ | **缺失**（A_K 从未被 eval，需补跑或改设计） |
| per-generation train updates | ✓ | 缺失 |
| random attacker / init 资产 hash | 隐含 | 缺失 |
| schema 验证 | 隐含 | 无 |

另一个小坑：实现计划描述的 learning curve 需要 `income_min @ A_K`，但状态机只 eval Afinal——设计文档与实现计划在此自相矛盾，需裁决。

---

## 7. P2 问题：工程与 provenance 缺陷

### 7.1 cell config 的 checkpoint_hash 失真
`cell_launcher.py` 改写 attacker tracker 的 `name`/`checkpoint` 但**不同步 `checkpoint_hash`**——非 supermimic cell 的 config 记录的是 supermimic 的 hash 配别的 tracker 的 checkpoint。当前加载链不校验 hash，**不影响运行**，但 provenance 数据是坏的确。

### 7.2 generation metadata 不完整
`probe_meta.json` 缺 `init_from`/`num_steps`/`num_envs`/资产 hash/权重时间序列；eval run-root 沿用原 skill 训练的 `config.json`，其 `run.training` 描述的是 baseline 训练而非本次 eval，会误导下游自动分析。

### 7.3 intermediate checkpoints 违反磁盘纪律
OnPolicyRunner 自动保存 `model_0/50/99.pt`（各约 9.5MB），每个 stage 约 30MB；19 stages × 104 cells 量级可观。WBS 明确要求最小化磁盘占用且无实现。

### 7.4 state.json 健壮性
仅 `{"done": [...]}`：无配置 fingerprint、无输入 artifact 存在性校验、非原子写入、无 run lock。正常无干预跑法无碍，但不是可审计的断点续跑。

### 7.5 杂项
- `cell_launcher.py` 硬编码机器绝对路径与 `cuda:0`；
- `--skill` 参数只做命名、从不与 skill config 校验，存在错标风险；
- `income_vector` 用 JSON object 存代际序列，顺序语义依赖实现细节，建议 array of `{gen, income}`。

---

## 8. 对首批 8 个生产 cell 的影响评估

截至审查时点：8 cells（any2track-v2 / grit / heft / holomotion / pintracker-l / protomotions / sonic-original / supermimic × k_g16_double_kick）已推进至 A2/D2 阶段。

1. **inverse-income 缺陷从 A2 起已经实际影响训练**。A1 的 pool 只有 D0，权重无意义；D0/A1/D1 均不受多对手采样影响。
2. **批次内部一致性尚可**：8 cells 用同一代码同一参数，相互可比——但语义是"supermimic warm-init + 近似均匀 mixture + canonical min-eval"的**候选协议**，不是文档中的 v31-final1。
3. **checkpoint_hash 失真不影响运行正确性**，只污染审计数据。
4. **protocol_hash 可部分事后重建**（输入文件与 commit 仍在盘），但属后验补算而非运行时 pinning。
5. **可复用性判断**：若用户裁决接受 warm-init 语义，D0/A1/D1 在修复 inverse-income 后理论上可保留，仅需重跑 A2 及以后——但需人工审计并处理 state，不能依赖当前 state.json 自动完成。
6. **最大科学风险是 calibration 缺失**：即使流程完全一致，也没有 noise floor 来解读 tracker 间差异。

是否停止当前进程属用户决策；本报告不替用户止损，只提供依据。

---

## 9. 修复优先级建议

### P0 — 继续大规模生产前必须完成
1. **裁决初始化语义**：接受 warm-start（改写 protocol 为 `skill_baseline_attacker_warm` 并记录资产 hash），或实现真正的 tracker-prior/cold-start 路径。
2. **修复 inverse-income**（见 §2.5）：pre-step 归因快照、用 `k_att`、per-minute 单位换算、EMA/滑窗、权重日志。
3. **protocol.yaml 成为唯一事实源**：`--protocol` 加载、删除重复默认值、计算并嵌入 protocol_hash、state resume 校验。
4. **最小 calibration**：同配置 2 seeds 的 income_min 方差 + eval 置信区间 + 100-update budget 是否越过适应噪声。

### P1 — 结果可用性
5. 补全 result.json（aux / learning curves / train_updates / hashes）+ schema validator；裁决 `income_min @ A_K` 矛盾。
6. random attacker：改为显式 uniform-legal sampler，或将随机网络构造写入协议并 hash。
7. 修复 checkpoint_hash / probe_meta / eval metadata。

### P2 — 工程健壮性
8. 原子 state 写入 + run lock + artifact 校验。
9. intermediate checkpoint 清理或 `save_interval` 调大 + 磁盘预算 enforcement。
10. 去硬编码、`--skill` 校验、v31 smoke/integration 测试入库。

---

## 10. 最终结论

- 若问"代码能不能跑、状态机是否按设计顺序跑"：**是**。
- 若问"是否全面且正确地实现了设计文档的 v31-final1 assay"：**否**。

最合理的定位：**已跑通、内部一致、可作 pilot 的 v31 候选实现**；在修复 inverse-income、初始化语义、protocol hash 与 calibration 之前，其结果不应被正式解释为最终 tracker-skill assay。
