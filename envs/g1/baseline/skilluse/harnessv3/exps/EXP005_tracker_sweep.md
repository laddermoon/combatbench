# EXP005: 全 tracker 攻击侧扫描——assay 灵敏度图谱

## 目的

在 EXP003(heft/pintracker/supermimic 三点)基础上全量铺开:所有注册 tracker
逐一作为 attacker 跑 baseline 协议,获得 assay 指标对运动先验的**完整响应图谱**。
产出:(1)tracker 攻击能力排名;(2)assay 指标判别效度的统计证据;
(3)为 assay 锁定标准 tracker 提供依据;(4)崩盘 tracker 的根因分类样本。

## 配置

- 协议: roundhouse_leading_right × seed 0,16gen×50upd,16macro×1024env,
  **attacker=<tracker>, defender=supermimic 固定**;
- tracker 清单(25): any2track-v2 bfm-zero cordev grit holomotion(本体+5版本)
  humanoid-gpt(×2) mimic-lite mosaic omnixtreme pintracker-s pmt-rgmt
  protomotions scalebfm-m sonic(×3) teleopit twist2 ufo;
  已测不计入: supermimic(基线)/heft/pintracker-l(EXP003);
- 排除: gencoord(supermimic 家族样板),GPU7(外部任务占用)。

## 调度

`harnessv3/sweep_scheduler.py`(可重入):7 个 GPU 槽位(0-6),
每槽位一条 run、双 learner 共享单卡(实测共享吞吐 0.27iter/s/GPU,
略高于独占 0.23——GPU 未饱和时共享更优)。错峰 20s 启动,
自动检测完成/失败(进程死+无 final),失败不阻塞队列。
- 状态: `/data1/dev/combatbench_v3/sweep/status.json`
- 日志: `/data1/dev/combatbench_v3/sweep/scheduler.log`
- run 根: `/data1/dev/combatbench_v3/runs/atkscan_<tracker>/`
- 预估: 25 条 × 双 learner × 800iter,共享单卡 ~99min/run,
  7 并发 → 全量 ~6-7 小时。

## 启动前修复(已提交)

tracker_meta.py 静态解析对 MotionChallenge 桥接 tracker 全部失败
(ONNX 权重无 .pt 字面量)——新增回退:读 mc_repo→runtime.mjwarp.json
的 weights_sha256,先查 mc_cache/original/<hash>/,再查物料 hash 索引
(与 adapter 运行时同一路径,metadata 即实际加载权重)。25/25 解析通过。

## 结果判读(数据到齐后填)

1. 主表: income/exec/hit/core/d_mean/tier × 25 tracker,噪声标尺 ±2.6;
2. 判别效度统计: 指标方差在 tracker 间的分布——若大量 tracker 读数
  挤在噪声带内,说明 assay 区分度集中在中段,只有首尾有信息;
3. 崩盘类(pinatk 式 hit<0.3)单独归因: 跟踪误差 vs 接口语义;
4. 与 EXP003 三点(39.5/22.3/4.1)联立成完整图谱;
5. defender 侧扫描是后续独立实验(本期不做)。

## 结果表(待填)

| tracker | income | exec | hit | core | d_mean | 状态 |
|---|---|---|---|---|---|---|
| (25 行待填) | | | | | | |
