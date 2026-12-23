# EXP002: 训练预算拓扑扫描——G/U 权衡与批量构成

## 动机

harness 的标准协议(16 gen × 50 update,16 steps × 1024 envs)是拍脑袋继承的。
本实验在**总预算不变**前提下扫描两个维度,为协议标定提供第一批实证证据。
所有 run 共用: roundhouse_leading_right × supermimic×supermimic × seed 0。

## 实验矩阵

| run | G×U(C=800) | steps×envs(样本/update) | 变量 |
|---|---|---|---|
| roundhouse_formal_v3_2gpu | 16×50 | 16×1024 (16,384) | 基线(已完成) |
| roundhouse_g32u25 | 32×25 | 16×1024 (16,384) | G/U: escalation 密度 vs 单代适应深度 |
| roundhouse_s8e2048 | 16×50 | 8×2048 (16,384) | 批量构成: 窗口减半+多样性加倍(同批量) |
| roundhouse_s8e4096 | 16×50 | 8×4096 (32,768) | 批量构成: 吞吐最大化(双倍批量) |

## 假设与判定

### H1: G/U(32×25 vs 16×50)

- 若 32×25 更优(尤其质量指标 core_share/knockdown): escalation 密度更值钱,
  最优点偏小 U——但注意 U 再小会退化为 self-play 拖尾窗(版本多样性消失);
- 若更差: 25 updates 不足以对当前对手分布形成适应,版本池变成克隆噪声;
- 先验(来自 v1 逐 update 曲线): gen1/2 在 iter50 处斜率仍正,早期代 U 可能偏少;
  但 warm-start 后期代适应更快,固定 U 本来就是近似。

### H2: 批量构成(8×2048 / 8×4096 vs 16×1024)

- 8 步窗口 < roundhouse 执行窗(~13 macro):发起→后果跨 iteration 边界,
  credit 更依赖 critic bootstrap——若最终行为显著退化,证实窗口尺度下限存在;
- 4096 envs 的去相关性与 PFSP 覆盖更全是反向收益;
- 吞吐实测(早期代): 16×1024=0.236ms/样本, 8×2048=0.192, 8×4096=0.164。

### 测量口径(重要)

- **墙钟只是成本,行为才是因变量**——协议变更后跨 run 的 headline 对比
  仍是同游戏(共同训练+同 eval),但各自内部 attacker/defender 互打有零和盲;
- 判定以 canonical eval(nenv16×300macro)指标向量为主:
  headline/exec/hit_rate/core_share/d_mean/tier 结构/knockdown;
- 辅以 exploitability 结构直觉: 均衡形态(贴靠?)是否在各协议下复现——
  若某协议产出非贴靠均衡,说明训练动力学被协议改变,这是重要信息;
- 单 seed,注意混沌噪声: 结构性差异才可解读,小幅数值差不解读。

## 结果记录(待填)

### 墙钟

| run | 全程 | s/iter | 完成时间 |
|---|---|---|---|
| v3_2gpu | ~90min(后期受并发影响 200→260s/代) | 3.87→4.3 | 已完成 |
| g32u25 | | | |
| s8e2048 | | 3.14(gen2-4) | |
| s8e4096 | | 5.33-5.43(gen1-2) | |

### eval 对照(待填)

| run | income/min | exec/min | hit_rate | core_share | d_mean | 备注 |
|---|---|---|---|---|---|---|
| v2_nosync(同协议参考) | 24.9 | 29.2 | 0.884 | 0.077 | 0.688 | |
| v3_2gpu | | | | | | |
| g32u25 | | | | | | |
| s8e2048 | | | | | | |
| s8e4096 | | | | | | |

## 边界

- 单 skill 单 seed 单 tracker 对,结论是方向性的;
- probe 体系(EXP001)的 exploitability 区间只在 16×50/16×1024 基线上测过,
  协议变更后的 probe 对照留待后续;
- 这些实验改变的是训练协议,assay 标准本身是否采纳新配置需要单独决策,
  且一旦采纳,既往结果不可比(只能整批重跑)。
