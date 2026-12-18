# LEAGUE_V1_RESULTS —— 第一轮正式训练结果

> Run: `runs/league_v1_sm_formal`  
> Tracker: `supermimic`  
> 本报告记录**第一轮真实 16 代 League 训练**的结果。它不是“方法已被充分证明”的声明；结论和限制见 §6。

## 1. 运行完成状态

正式训练已经完成：

- 14/14 专员均产出 `final_policy.pt`
- `sync/gen00..gen16` 齐全；真实训练版本池为 224 个 `(seat,gen), gen>=1`
- meta 完成 1000 updates，产出 `meta/final_policy.pt`
- 无 `sync/ABORT`
- 训练/评估日志中无 `Traceback`、无 CUDA OOM、无 `RuntimeError`

时间口径（本机时间）：

- 专员训练启动：约 01:25
- 专员 Gen16 完成：02:17（约 52 分钟）
- meta 完成：02:51（meta 约 34 分钟）
- 总训练链路：约 86 分钟
- 后续正式评估与视频生成：08:44–09:17

## 2. 训练过程指标

### 2.1 专员训练

每代 barrier 正常，Gen16 每席位约 `2.9–3.2s/iter`。全代平均 iter 时间从 Gen1 约 `2.37s` 缓慢升到 Gen16 约 `3.00s`，符合版本池增大的预期。

防守逃跑监控：

- 阈值：`1.5 × 1.1994 ≈ 1.799m`
- warmup：Gen4 起计数
- Gen1/2/3 防守席 `d_mean` 分别为 `2.023 / 1.640 / 1.470`
- Gen4 起约 `1.32–1.41`
- 结果：`def_runaway_count=0`，未触发 `w_dist=0.2`

这正好验证了 warmup 修复是必要的：如果没有 warmup，Gen1/2 的距离会把未训练状态误判成逃跑。

### 2.2 专员伤害分化

Gen16 训练内 `mean_dealt_per_macro` 最高的是：

| seat | dealt/macro | taken/macro | d_mean | 备注 |
|---:|---:|---:|---:|---|
| 6 | 0.01404 | 0.00153 | 0.906 | 最强输出之一 |
| 12 | 0.01358 | 0.00168 | 0.973 | 最强输出之一 |
| 0 | 0.00231 | 0.00152 | 1.128 | 其余专员明显低一档 |

大部分非 6/12 攻击专员输出没有形成同等强度，存在明显技能分化。

### 2.3 Meta 训练

meta u1000 训练统计：

- `mean_dealt_per_segment = 2.515`
- `mean_taken_per_segment = 0.996`
- 净伤 `/segment = +1.518`
- 段结果：`W3148 / L861 / D638`，总计 4647 段
  - win 67.7%，loss 18.5%，draw 13.7%
- `H_q_mean = 4.423`（224 版本扁平采样熵；从 u100 的 4.92 降到 u1000 的 4.42，没有塌缩到单点）
- `sec_per_iter ≈ 2.02`

## 3. 正式评估结果

### 3.1 Meta vs League 版本池分层对手

协议：42 个分层对手（每席位终版 + 2 个历史版本），每个对手 `64 env × 300 macro`，共 2688 个窗口。

汇总：

| 指标 | 值 |
|---|---:|
| Wins | 2458 / 2688（91.4%） |
| Losses | 105 / 2688（3.9%） |
| Draws | 125 / 2688（4.7%） |
| mean dealt / window | 6.049 |
| mean taken / window | 0.801 |
| mean net / window | **+5.247** |
| min net over opponents | **+0.351** |
| min-net opponent | `seat13_gen16` |

最难的几个对手：

| opponent | net | W/L/D | dealt | taken |
|---|---:|---|---:|---:|
| `seat13_gen16` | +0.351 | 39/4/21 | 0.440 | 0.089 |
| `seat6_gen16` | +0.638 | 39/22/3 | 4.555 | 3.917 |
| `seat6_gen15` | +0.806 | 44/17/3 | 4.119 | 3.313 |
| `seat12_gen16` | +0.953 | 43/19/2 | 4.599 | 3.646 |

解释时要小心：`seat13_gen16` 的“难”主要表现为双方低伤害、平局多；真正高对抗压力来自 `seat6/seat12` 终版。

meta 平均席位使用高度集中：

- seat12：45.3%
- seat6：25.7%
- 其余席位均 <4%

这说明 meta 主要学会路由到两个强输出专员，而不是均匀使用全部技能。

### 3.2 Meta vs elite_sm1 外部冻结参照

协议：`64 env × 300 macro`，elite_sm1 冻结专员作为 robot_b。

| 对手 | net | W/L/D | dealt | taken |
|---|---:|---|---:|---:|
| elite seat13 defender | **+3.431** | 61/1/2 | 3.92 | 0.48 |
| elite seat12 | **+1.695** | 53/10/1 | 6.04 | 4.35 |
| elite seat4 | **+2.348** | 58/5/1 | 4.09 | 1.75 |
| elite seat10 | **+3.352** | 55/8/1 | 4.55 | 1.20 |

这是比“打自己训练分布内版本”更有外部意义的结果。meta 对 elite_sm1 参照全部为正净伤，尤其对防守专员优势很明显；对 elite seat12 仍有最高压力。

### 3.3 固定参照专员曲线

完整输出：

- `runs/league_v1_sm_formal/eval/ref_curve_merged.csv`
- `runs/league_v1_sm_formal/eval/ref_curve_merged.png`

Gen16 vs elite_sm1 同席位 baseline（mean dealt / env / 300macro）：

| seat | League G16 | elite_sm1 | ratio |
|---:|---:|---:|---:|
| 0 | 0.550 | 0.028 | 19.69x |
| 1 | 0.404 | 0.243 | 1.66x |
| 2 | 0.723 | 0.236 | 3.07x |
| 3 | 0.612 | 0.505 | 1.21x |
| 4 | 0.536 | 2.289 | 0.23x |
| 5 | 0.718 | 0.617 | 1.16x |
| 6 | 4.526 | 0.516 | 8.77x |
| 7 | 0.872 | 0.227 | 3.84x |
| 8 | 0.540 | 0.723 | 0.75x |
| 9 | 0.671 | 0.667 | 1.01x |
| 10 | 0.385 | 1.264 | 0.30x |
| 11 | 0.875 | 0.114 | 7.70x |
| 12 | 3.754 | 5.795 | 0.65x |

防守席 Gen16：`taken=1.074`；图中 elite 参照虚线约 `0.371`。这个参照是 elite 各攻击对局中 defender taken 的均值，不是完全独立的 defender baseline，因此只能作为粗略对照。

关键现实结论：**League 不是让所有专员都变强**。seat0/6/11 等提升很大，但 seat4/8/10/12 相对 elite_sm1 反而变弱或没有提升。meta 的整体强势很大程度来自 seat6/seat12 两个强专员。

## 4. 视频产物

目录：

`runs/league_v1_sm_formal/videos/`

全部视频均为 60 秒、25fps；每个都有对应 `*_contact.png` 四帧预览图。

| 视频 | 对手 | net | dealt | taken | 均距 |
|---|---|---:|---:|---:|---:|
| `meta_vs_seat13_gen16.mp4` | League 防守终版 | +0.685 | 1.337 | 0.652 | 0.96m |
| `meta_vs_seat12_gen16.mp4` | League seat12 终版 | +0.740 | 2.706 | 1.965 | 1.79m |
| `meta_vs_seat06_gen16.mp4` | League seat6 终版 | +0.859 | 5.861 | 5.002 | 0.56m |
| `meta_vs_elite_seat13.mp4` | elite 防守终版 | +2.518 | 2.518 | 0.000 | 0.69m |
| `meta_vs_elite_seat12.mp4` | elite seat12 | +2.267 | 4.816 | 2.549 | 1.84m |

汇总统计：`videos/meta_video_summary.json`。

从抽帧看，meta vs seat6 经常进入很近的缠斗/贴身交换；meta vs elite defender 能持续接近并输出。视频可用于人工判断动作是否“真实出招”，不能只看净伤数字。

## 5. 主要产物索引

```
runs/league_v1_sm_formal/
├── meta/final_policy.pt
├── spec/agent*/final_policy.pt
├── sync/gen00..gen16/seat*.pt
├── eval/
│   ├── summary_metrics.json
│   ├── training_overview.png
│   ├── specialist_training_stats.csv
│   ├── meta_training_stats.csv
│   ├── meta_eval.json
│   ├── meta_vs_elite_sm1.json
│   ├── ref_curve_merged.csv
│   └── ref_curve_merged.png
└── videos/
    ├── meta_vs_*.mp4
    ├── meta_vs_*_contact.png
    └── meta_video_summary.json
```

## 6. 结论与限制

可以较有把握地说：

1. League V1 正式训练链路是稳定的：16 代 barrier、224 版本池、meta 1000u 都真实跑完。
2. meta 策略在 League 分层评估和 elite_sm1 外部参照上都取得正净伤。
3. seat6/seat12 形成了明显强输出专员，meta 主要依赖它们。
4. 防守逃跑没有发生；warmup 修复避免了早期误触发。

不能过度声称：

1. 这不是“所有专员全面超过 elite_sm1”；固定参照显示多席位反而退化。
2. meta 对 League 版本的 91% 胜率部分来自训练分布匹配，不能单独当作外部泛化证据。
3. 当前 W/L/D 仍是 300 macro 窗口净伤，不是严格回合制胜负。
4. 评估是单 seed、单一窗口协议；还需要多 seed/多初始条件复核。
5. 视频显示存在贴身缠斗，需要人工判断这是否符合期望的 combat 风格，还是伤害刷分/动作退化。
