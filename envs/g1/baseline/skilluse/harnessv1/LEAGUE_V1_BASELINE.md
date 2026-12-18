# LEAGUE_V1_BASELINE —— 第一版正式基线锁定

> 结论：`runs/league_v1_sm_formal` 锁定为 **League V1.0 / supermimic 正式基线**。  
> 后续实验只读引用它，不覆盖、不续写、不改名。

## 1. 锁定对象

- 基线名：`league_v1.0_supermimic`
- git tag：`league-v1.0`（指向**含 seed 透传的代码版本**，即 V1.0 的 canonical 代码）
- 基线产物实际训练 commit：`a2426730784203985783fe0f221cdf858f8ffeac`（当时尚无显式 seed 透传；seed 透传只新增 RNG 控制，不改变默认配置语义）
- tracker：`supermimic`
- run root：`runs/league_v1_sm_formal`
- 结果报告：`LEAGUE_V1_RESULTS.md`
- 文件哈希清单：`LEAGUE_V1_BASELINE.lock.json`

`LEAGUE_V1_BASELINE.lock.json` 记录了 307 个关键文件的 size+sha256，包括：

- ELITE skill library 34 个文件
- `sync/gen00..gen16` 的 238 个版本快照
- 14 个专员 `final_policy.pt` + meta `final_policy.pt`
- 评估 json/csv/png
- 5 个对战 mp4、contact png 与视频统计

因为 `runs/` 和 skill library 数据不进 git，这个 lock manifest 是验证本地 baseline 产物有没有被改动过的依据。

## 2. 训练口径

```bash
bash train_league.sh supermimic runs/league_v1_sm_formal --gpus 0,2,3,4,5,6,7 --seed 0
```

seed 语义（自 seed 透传版本起）：

- `--seed N` 同时透传给 14 个专员进程与 meta 进程；
- 专员进程实际 seed = `N + agent_id * 101`；meta 进程 seed = `N`；
- 显式控制 `random` / `numpy` / `torch`（含 CUDA）RNG；env 内部 seed 与 PFSP sampler 派生 seed 随之一致变化；
- CUDA kernel 原子序仍可能有底层非确定性，因此同 seed 不保证 bitwise 一致，但不同 seed 是真正意义上的独立随机实验。

关键配置：

- 14 seats：13 个攻击专员 + 1 个防守专员
- 16 generations × 50 updates
- 每专员 `num_envs=1024`
- meta `1000 updates`
- 随机截断 `[150,300]`
- `theta=0.0287304`
- `def-dist-ref=1.1994`
- `def-escape-warmup=4`

## 3. 基线标准结果

后续 repeat/tracker 对照实验，至少应对比这些数：

### Meta vs League 分层版本池

42 个对手 × 64 env × 300 macro：

```text
W/L/D      = 2458 / 105 / 125
win rate   = 91.4%
mean dealt = 6.049
mean taken = 0.801
mean net   = +5.247
min net    = +0.351 (seat13_gen16)
```

### Meta vs elite_sm1 外部参照

```text
elite seat13 defender: net +3.431, W61/L1/D2
elite seat12:          net +1.695, W53/L10/D1
elite seat4:           net +2.348, W58/L5/D1
elite seat10:          net +3.352, W55/L8/D1
```

### Meta 训练末态

```text
dealt/segment = 2.515
taken/segment = 0.996
net/segment   = +1.518
H_q           = 4.423
```

## 4. 后续实验命名约定

### 稳定性复跑

目的：同代码、同 tracker、不同 seed，验证结果是否稳定。

```text
runs/league_v1_sm_repeat1   # --seed 1
runs/league_v1_sm_repeat2   # --seed 2
...
```

注意：基线 `league_v1_sm_formal` 产物本身是在显式 seeding 加入**之前**训练的，其 torch/np 进程 RNG 当时未受控；配置上它等价于 seed0 口径的一次随机实现。repeatN 使用独立受控 seed，与基线对比即构成稳定性证据。

### Tracker 对照

目的：同 League 代码、同 skill library、换 tracker，看 tracker 对最终策略影响。

建议 run root：

```text
runs/league_v1_<tracker>_x1
```

对比时必须保持：

- 同一个 git tag/代码版本
- 同一份 `frame_library_elite`
- 同 seat 定义与同评估协议
- 同 `nenv/macros/seed` 评估口径

## 5. 并行性结论

两个实验“可以”同时启动，但**不建议把它当作默认方案**：

- 单轮训练使用 7 张 GPU，每卡 2 个专员进程，训练时 GPU util 已接近 99–100%。
- 两轮并行没有 14 张空闲 GPU 可 disjoint 分配；只能共享 GPU。
- 共享后显存大概率够（正式训练每卡约 2.7GB），但计算已经饱和，吞吐不会真正翻倍，通常只是两轮都变慢。
- 并行还会让 wall-clock、显存碎片、CUDA graph 初始化和散热噪声变大，不利于判断实验稳定性。

推荐顺序：

1. 先跑稳定性 repeat；
2. 再跑另一个 tracker 对照。

如果目标只是尽快出结果而不 care 训练耗时噪声，也可以并行，但应预期总吞吐接近计算资源上限，不会接近 2 倍。

## 6. 使用约束

- 不要覆盖 `runs/league_v1_sm_formal`。
- 不要在 baseline run root 里续跑、补评估以外的训练产物。
- 若修改训练代码，必须用新分支/新 run root，不得声称仍是 V1.0。
- 若 skill library 重建，必须用 lock manifest 检查 hash；hash 不同则不是同一数据基线。
