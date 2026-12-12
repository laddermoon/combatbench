# 多样性分化训练方案 v1(diversity4)

> 状态：待用户评审。评审通过后按本文档实现。
> 日期:2026-12-11

## 1. 目标

训练 4 个同构但行为分化的格斗 macro 策略。分化**不靠人工指定风格方向**(不用奖励塑形),
而是靠**互斥损失**(repulsion loss)强制"同一状态下不同策略给出不同的动作分布",
由协同进化放大初始差异、自发结晶出风格。最终交付:4 个 actor + 4 个 critic,
为后续路由部署(critic 路由实验 / 元控制器)提供素材。

**首要目标是多样性,不是强度。** 验收的第一指标是行为差异度,胜率/强度是约束项(不能塌成花架子)。

## 2. 总体架构

```
GPU2 ── agent0 训练进程 ─┐
GPU3 ── agent1 训练进程 ─┤  共享目录 sync/:每 100 update 交换 actor 快照
GPU4 ── agent2 训练进程 ─┤  (a) 作为彼此的对手(opponent)
GPU5 ── agent3 训练进程 ─┘  (b) 作为互斥损失的参照系(repulsion target)
```

4 个完全独立的训练进程,配置相同,种子/初始权重不同。每个进程内部仍是
macro 动作 → tracker 的两层结构,tracker 用 amass344(policy_best.pt),动作库 amass_rf(1044 锚点)。

**每个 agent 的对手**:其余 3 个 agent 的最新快照,episode 开始时均匀三选一。
不用自己的历史版本当对手(与 v4 的 FSP 不同)——分化压力下,风格的对手覆盖已经由
其他三个 agent 天然提供;引入自史会稀释分化压力。(★评审点 1)

## 3. 互斥损失设计(repulsion)

### 3.1 数学形式

对训练 batch 内每个状态 s(取自本 agent 自己的 rollout):

```
L_repel(s) = Σ_{j≠i} JS( π_i(·|s) ‖ π_j(·|s) )
actor_loss += -λ · mean_s[ L_repel(s) ]     # 负号:最大化 JS 距离
```

- **用 Jensen-Shannon 散度,不用 KL**:JS 有界 [0, ln2]、对称、梯度温和;
  KL 非对称无界,小概率维度梯度爆炸,会导致训练不稳。
- 对**每一个**其他 agent 分别求距(不是对三者的平均分布求距)——
  否则存在"和平均分布不同但和某个体相同"的漏洞解。(★评审点 2)
- π_j 使用**快照**(上次同步点冻结的参数),不使用实时参数——静止目标消除震荡,
  100 update 的 staleness 对"风格"慢变量无影响。

### 3.2 λ 时间表

```
u0-500:    λ = 0          纯 combat 学习,先立战斗力基本盘(v4 已证前 500u 是站立+交战成型期)
u500-1000: λ 线性 0 → 0.1  ramp in,避免突变冲击
u1000+:    λ = 0.1 恒定
```

λ=0.1 的依据:JS ∈ [0,0.69×3≈2.1](3 个对手合计),梯度量级与 entropy_coef 0.03
同阶偏小——互斥是"分裂力"不是"塑造力",不能压过 combat 奖励梯度。
首跑即实验性质,λ 是首要调参对象。(★评审点 3)

### 3.3 观测归一化细节(易错点)

每个 agent 的 actor 配套自己的 obs_normalizer(running mean/std)。
计算 π_j(·|s) 时,**必须用 agent j 快照自己保存的 normalizer** 处理 s,
而不是用 agent i 的 normalizer。快照文件因此必须同时保存 actor 权重 + normalizer 统计量。

## 4. 加速方案

### 4.1 并行 env 数 512 → 4096

依据:supermimic tracker 训练在 4090 上跑到 4096 envs。但注意 combat env **每 env 有
2 个机器人**,物理成本约 2 倍,且 macro 层每 env 还有图库查询开销。
**实施前先跑 scaling probe**(1024/2048/4096 三档,各测 20 update):
记录 s/update 与显存,选吞吐拐点最高档。显存上限按 20GB 留余量。
fallback 阶梯:4096 → 2048 → 1024。(★评审点 4)

### 4.2 num_steps_per_env 32 → 8

- 每 update 批量 = 8 × 4096 = **32768 macro 转移**(现为 16384,翻倍)
- rollout wall time 约降为 1/4(env 数 parallelism 补不回的部分由批量效率补)
- episode 长度 300 macro ≫ 8 步 rollout:PPO bootstrap 处理,
  rsl-rl 原生支持,数学上无近似损失(GAE 在 rollout 边界截断处用 V 引导)
- minibatch 4 → 每 batch 8192 样本,512-512 MLP 训练成本仍低

### 4.3 轮换/同步周期 200 → 100 update

快照交换更频繁,对手跟进更及时;互斥参照系也更"新鲜"。
与 num_steps 8 配合:每代 wall time ≈ 100 × (8×4096×5 控制步的 sim 时间 + PPO 时间),
预计 3-6 分钟一代(v4 是 15 分钟)。

### 4.4 速度预算(待 probe 修正)

乐观估计每 update 1.5-2.5s(现为 4.3s),全程 wall clock 目标 **4-6 小时**(v4 为 12h)。
总 update 数待定:建议仍按 10000 update,但以 wall clock 为准可提前手动停。

## 5. 同步协议(sync/)

```
runs/diversity4_<ts>/
  sync/
    agent0_gen005_u0500.pt   # actor sd + critic sd + obs_normalizer 统计
    agent0_latest.json       # {"gen": 5, "update": 500, "path": "..."}
    agent1_...
  agent0/  # 训练输出(runner ckpt、log)
  agent1/ ...
```

- 写盘**原子化**:先写 .tmp 再 rename,防止读者读到半截文件
- 读取方每代开头检查 `agentX_latest.json` 的 update 号是否 > 已加载版本,是则热加载
- 容忍异步:各进程速度差几百 update 无所谓,快照本来就是静止近似
- gen0(随机初始化)在启动时由各进程自行生成并即刻共享,保证第一轮就有对手可打

## 6. 实现改动清单

| 文件 | 改动 |
|---|---|
| `scripts/train_diversity.py` | 新:单进程入口,参数 `--agent-id i --shared-dir sync/` |
| `scripts/rslrl_adapter.py` | 派生 `DiverseCombatVecEnv`:对手池改为读 sync/ 其他 agent 快照;移除 FSP 自快照入池逻辑 |
| rsl-rl PPO(fork) | update 内加 auxiliary repulsion loss:快照模型对 batch obs 前向(用各快照自带 normalizer),JS 散度,λ 加权 |
| `scripts/diversity_metrics.py` | 新:离线评估(见 §7) |
| `scripts/launch_diversity.sh` | 4 进程 orchestration + scaling probe 模式 |

不改:graph_harness、锚点表、tracker、奖励方案(沿用 v4 现值:w_hit 100 / w_face 0.05 / theta 60° /
w_dist 0.02 / 摔倒 -50 / 对手摔倒 +10 / entropy 0.03)。

## 7. 验收指标(diversity_metrics.py)

训练每 500 update 自动评估一次,四项:

1. **两两 JS 距离矩阵**:6 对 agent 组合,在 matched states(同一组采样的对抗局面状态)
  上计算动作分布 JS 均值。核心指标,期望随训练增长并稳定在高位
2. **语义类别分布**:每 agent 在自由对抗 100 局中的锚点类别直方图(拳/腿/移动/防守/idle 占比)。
   期望四者直方图肉眼可辨不同;**若全部接近均匀分布 = 噪声型满足,判定失败**
3. **交叉胜率矩阵**:4×4 各 20 局,约束项——任何 agent 胜率不在 [0.3, 0.7] 之外长期停留
   (差距过大说明分化牺牲了战斗力,或某风格被完克)
4. **reward 曲线**:对照基线(v4 同阶段),单 agent reward 不应低于 v4 同期的 50%

## 8. 风险与对策

| 风险 | 信号 | 对策 |
|---|---|---|
| 互斥被噪声廉价满足 | JS 高但类别直方图均匀、reward 崩 | 降 λ;或改 top-k 动作内互斥 |
| 分化了但都是花架子 | 胜率悬殊、总伤害低 | 推迟 λ ramp 起点到 u1000 |
| 4096 envs 显存/速度不达标 | probe 数据 | fallback 2048/1024 |
| 4 进程抢 CPU/PCIe | s/update 远高于单进程 | 降 env 数;绑定 CPU 核 |
| 协同进化停滞于互相模仿 | JS 曲线回落趋零 | 检查 λ 是否生效(梯度量级日志) |

## 9. 与 v4 的关系

v4 继续在 GPU6 跑(仅 1.3GB 显存,与新训练无资源冲突),作为**对照组**:
同更新数下的 reward 曲线、行为视频,用于隔离"互斥损失"这一变量的效应。
若用户要求可随时停止。(★评审点 5)

## 10. 评审点汇总(请用户确认/修改)

1. 对手构成:纯"其他 3 agent 最新快照"均匀三选一,不含自史、不含 gen0 噪声(启动期例外)
2. 互斥对每一个其他 agent 分别计算再求和(非对平均分布)
3. λ 时间表:u500 起 ramp,u1000 达 0.1 恒定
4. env 数先做 scaling probe 再定,目标 4096
5. v4 保留为对照组还是直接停掉
6. (开放)总训练量:10000 update 或按 wall clock 4-6h,先到先停?
7. (开放)entropy_coef 是否四个 agent 保持一致 0.03,还是故意错开(如 0.02/0.03/0.04/0.05)
   作为额外的分化压力——注意这违背"纯互斥"实验的干净性,建议首轮保持一致

---

# 附:后续路线(user 决策,2026-12-12 中期验收后)

## 已验证路线(v1 可用方案)= 同动作空间 + 元策略调度

4 风格共享同一锚点库(互斥分化)→ 冻结 → 元策略 4 选 1 调度。
中期验收(u800/1500)已证:元策略对全部 4 个单风格净伤害非负,选择分布随对手变化。

### 已知缺陷:移动能力的垄断与扭曲

移动类锚点(走位/闪避)在动作库里稀缺。互斥分化后,正常移动能力往往集中于
某一个风格,其他风格只能用扭曲方式移动。但整链路仍走得通:元策略调度层面
知道"什么时候哪个风格能移动",用调度补偿单风格的移动缺陷。v1 接受此缺陷。

## 备选路线(v2,暂不实施)= 异动作空间 + 免强制连贯

1. **每个风格用不同的 mocap 数据源**(不同的动作子库),动作空间天然不同,
   分化不再需要互斥损失强制——风格差异由数据先验保证
2. **元策略每 macro 步自由决策**(commit=1),不强制连贯——连贯性如果需要,
   元策略自己会学出来(拼贴行为伤害≈0,乱切换天然被 reward 惩罚,内生可学);
   学到的连贯是状态依赖的,优于固定窗口的刚性连贯;且每 update 交互量 1/5,快 5 倍
3. 风险:信用分配(换风格的收益滞后几个 macro 才兑现)——实验回答
