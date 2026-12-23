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

## 结果记录(进行中)

### 墙钟

| run | 全程/learner | s/iter 均值 | 状态 |
|---|---|---|---|
| v3_2gpu | 3485s(58min;并发污染前纯享期 200s/代≈4.0s/iter) | 4.36 | ✅ 完成 |
| g32u25 | 3210s(53min) | 4.01 | ✅ 完成 |
| s8e2048 | 2532s(42min) | 3.17 | ✅ 完成 |
| s8e4096 | 进行中 | 5.33-5.43(gen1-2) | 训练中 |

墙钟结论(初步): s8e2048 在同批量(16384/update)下比基线快 1.38×,
纯吞吐收益来自大 env-batch 的 kernel 利用率;但见下方行为漂移警告。

### eval 对照(canonical: nenv16 × 300macro,final×final)

| run | income/min | exec/min | hit_rate | core_share | d_mean | tier(shin/mid/torso/head) |
|---|---|---|---|---|---|---|
| v1/v2/v3 噪声基线范围 | 22.3-24.9 | 19.0-29.2 | 0.884-0.954 | 0.077-0.175 | 0.675-0.688 | 均 shin/mid 主导,head=0 |
| v3_2gpu(基线) | 22.3 | 20.2 | 0.954 | 0.109 | 0.674 | 98/173/33/0 |
| g32u25 | **29.4** | 28.4 | 0.949 | **0.039** | 0.709 | 见下方交叉矩阵:高分是 co-adaptation 假象 |
| s8e2048 | **16.4** | **11.9** | 0.923 | **0.153** | **0.611** | 46/104/27/0 |
| s8e4096 | | | | | | |

**s8e2048 差异远超噪声基线**(income −26%,exec −41%):批量构成是行为相关
的协议变量,不是中性工程旋钮。均衡形态不变(clinch/d_mean 更小/shin-mid 主导/
head=0),但攻击经济量价关系反转——低频高质 vs 基线高频低质。

### 2×2 攻防交叉矩阵(2024-12-23 补测)

动机: 配对内 eval 有零和盲,income 无法分解攻守贡献。交叉装配
(symlink run-root + canonical eval)分离两侧效应。income/min:

| 攻击方 \ 防守方 | base defender | s8 defender | 防守效应 |
|---|---|---|---|
| base attacker | 22.3 | 16.6 | **−5.7** |
| s8 attacker | 18.3 | 16.4 | −1.9 |
| 攻击效应 | −4.0 | −0.2 | |

辅助: xbase_atk_s8def hit_rate 0.863(vs 原配 0.954);xs8_atk_basedef core_share 0.086。
装配根: `/data1/dev/combatbench_v3/runs/{xbase_atk_s8def,xs8_atk_basedef}`。

**判读(置信度:方向性,单 seed)**:

1. **防守效应是主效应**: s8 defender 对未见过的 base attacker 压制 −26%,
   是泛化防守能力而非互适假象;用户视频观察("防守更强")定量确认;
2. **s8 attacker 实为更弱攻击者**(对同一 defender −4.0):低频高质路线在
   收入总量上是亏的;
3. **s8 自配对 income 16.4 是误导性读数**——主要反映防守变强而非攻击变好。
   exec 11.9 也是均衡属性而非攻击者属性:不是"少而精",是被自家更强
   defender 压得出不了手;
4. 机制假说(待验证): 2048env 多样性→defender 见过更宽攻击状态分布→鲁棒封堵;
   8 步截断对攻守伤害不对称——防守是在场姿态控制(短视损失小),
   攻击是时机性多步因果链(逼近→制造缝隙→出腿,截断伤害大)。
   s8e4096 数据到位后可分离"截断效应"与"多样性效应"。

### g32u25 2×2 交叉矩阵(2024-12-23): 负结果——纯 co-adaptation 退化

动机同上。income/min:

| 攻击方 \ 防守方 | base defender | g32 defender |
|---|---|---|
| base attacker | 22.3 | 10.4 |
| g32 attacker | **4.3** | 29.4 |

辅助指标: xg_atk_basedef hit_rate **0.179**(自配对 0.949),exec 29.8 但全部挥空;
xbase_atk_gdef hit 0.986 但 d_mean 0.555(贴死),income 仅 10.4。
装配根: `/data1/dev/combatbench_v3/runs/{xbase_atk_gdef,xg_atk_basedef}`,
四方视频: 各 run 及交叉根的 `eval/video30/seat00.mp4`。

**判读(H1 已判定,置信度:方向性单 seed)**:

1. g32u25 自配对 income 29.4(+32% 超噪声)是**假象**——交叉矩阵交互项吞噬一切:
   g32 attacker 只会打自家 defender(cross 后 hit 0.18),其高分是对特定对手
   距离/时机习惯的精准剥削,不是通用攻击能力;
2. 与 s8e2048 矩阵(主效应近似可加)对照,g32u25 矩阵全是交互项——
   **政策不可迁移**,league 未产出通用格斗能力;
3. 机制符合 H1 预测: U=25 单代适应不充分 + 32 代高频换人 → 双方只学
   "针对近几代版本的反制"而非通用技能,版本池多样性退化为克隆噪声;
4. **方法论: 交叉矩阵交互项大小本身是 league 健康度的定量度量**——
   主效应可加=可迁移=健康;交互主导=co-adaptation 退化。成本仅 2 次 eval
   (~10min),建议固化进 assay 标准流程;
5. 协议标定含义: 16×50 优于 32×25(在 C=800 预算下),escalation 密度
   收益不抵适应深度损失。U 下限存在,且比直觉高。

### 方法论收获(沉淀)

- **配对内指标无法分解攻守贡献,交叉矩阵是最低成本解**——2 次额外 eval
  (~10min)即可分离主效应,应纳入 assay 标准流程;
- 协议变更的评估口径: 墙钟便宜≠等价训练。s8e2048 快 1.38× 但训出的
  是攻守能力结构不同的另一个均衡;
- 噪声基线重要性: 没有 v1/v2/v3 三次重复(±6%),无法判定 −26% 是结构差异。

## 边界

- 单 skill 单 seed 单 tracker 对,结论是方向性的;
- probe 体系(EXP001)的 exploitability 区间只在 16×50/16×1024 基线上测过,
  协议变更后的 probe 对照留待后续;
- 这些实验改变的是训练协议,assay 标准本身是否采纳新配置需要单独决策,
  且一旦采纳,既往结果不可比(只能整批重跑)。
