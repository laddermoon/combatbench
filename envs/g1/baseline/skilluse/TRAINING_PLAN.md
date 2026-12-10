# 训练方案 v1(macro skilluse 高层策略,rsl-rl + 冻结对手轮换)

> 状态：初版定稿。核心约束:**这是 Benchmark,一切简单可理解**——
> 不引入课程学习、不引入自定义训练技巧,配置全部显式列出。

## 1. 总体结构

```
robot_a(学习者)  ←→  robot_b(冻结对手)
     ↓                      ↑
  rsl-rl PPO          每 300 个 update 轮换一次:
                      对手 = 上一轮结束时的策略快照
```

- **总训练量:10000 个 update**
- **对手轮换:每 300 update 一次**,共 33 代对手(u300, u600, ..., u9900)
- **第 0-299 update(第 0 代)**:对手为**随机初始化的冻结策略**——
  与后续各代机制完全统一:初始化一份网络直接冻结,无任何特殊处理。
  (随机策略在 macro 先验结构下行为接近随机游走,天然起到木桩+扰动的作用)

## 2. 为什么这样设计(benchmark 可读性论证)

1. **冻结对手轮换是最简自博弈**:不维护策略池、不做 PFSP 匹配、不做联赛——
   "打昨天的自己"一个规则说完。任何研究者读一遍就能复现
2. **300 update 一代**:足够学习者适应当前对手并表现出代际差异,
   又不至于长到过拟合单个对手(实证校准点,见第 8 节)
3. **rsl-rl**:腿足机器人社区标准 PPO 实现,零自研训练器——
   benchmark 的可信度来自"没有地方藏技巧"
4. **单一学习者 + 轮换对手**:等价于对称自博弈的延迟近似,
   但实现只需要一份网络、一份 rollout

## 3. 环境接口(rsl-rl VecEnv 适配层)

rsl-rl 要求标准 VecEnv 接口,写一个薄适配器包住 macro harness:

```
reset()                          -> obs [nenv, obs_dim]
step(actions: 离散锚点 id)        -> obs, rew, done, info
  内部: macro_step(learner_anchors, opponent_anchors)
  奖励: REWARD_SCHEME.md 四项(仅 learner 侧)
```

- 动作空间:离散 1024(gymnasium Discrete / rsl-rl categorical)
- 观测:combat actor 观测 + 当前锚点 clip onehot(维度运行时确定,固定不变)
- episode:30s = 300 macro 步,timeout 截断;KO/摔倒 terminate
- **适配器是唯一新增代码,要求 <200 行,不含任何逻辑技巧**

## 4. 冻结对手的接入方式

- 对手与学习者**同构网络**(输入自己的视角观测:actor_b + 自己的 clip onehot)
- 环境的物理对称性保证"用同一网络打另一侧"语义成立——标准自博弈做法
- 对手推理用 **argmax(确定性)**:
  简单、可复现、每次评测对手行为一致。
  代价是学习者可利用确定性对手的固定模式——接受,benchmark 里这也是可分析的公平现象
- 轮换发生在 update 边界:300/600/900... 整除点,替换全部 env 的对手网络权重
- 对手快照同时存盘:`opponents/gen003_u900.pt`(代际编号+update 编号)

## 5. PPO 超参(rsl-rl 配置,全部显式)

| 参数 | 值 | 备注 |
|---|---|---|
| num_envs | 512 | |
| num_steps_per_env | 32 macro 步 | = 3.2s 经验/env/update |
| 每 update 样本量 | 512×32 = 16384 macro 决策 | |
| gamma | 0.99 | 10Hz 决策下有效视野 ~10s,覆盖整局的 1/3 |
| lam (GAE) | 0.95 | |
| learning rate | 3e-4 | 固定,不用 adaptive——简单 |
| entropy coef | 0.01 | 1024 路离散空间的探索压力来源,校准点 |
| clip param | 0.2 | |
| epochs / mini-batches | 5 / 4 | rsl-rl 常见配置 |
| value loss coef | 1.0 | |
| max grad norm | 1.0 | |
| 网络 | MLP [512, 512], actor/critic 各自独立 | 与 v1 一致 |
| 奖励 | REWARD_SCHEME.md 四项,无归一化技巧 | rsl-rl 内部 advantage 标准化是框架默认,保留 |

时间估算:实测吞吐 ~2500 macro步/s(512 envs,单 4090)→
每 update ≈ 16384/2500 + 更新开销 ≈ 8-10s → **10000 update ≈ 22-28 小时**。
接受:benchmark 实验本身就应该是过夜量级;如需缩短,num_envs 降 256 提速有限,
更推荐保持配置一次跑完。

## 6. 训练过程记录(benchmark 证据链)

每次 update 记录(rsl-rl 标准日志 + 自定义 channel):

- reward 四项分解(strike/struck/face/dist 各自均值)——**奖励饼图是核心健康指标**
- damage_dealt / damage_taken 总量
- jumprate(非顺播决策占比)
- episode 长度、KO/摔倒率
- 对手代际标记

每 300 update(对手轮换点)跑一次离线评测并存视频:

- vs 第 0 代随机冻结策略(基准攻击能力)
- vs 当前冻结对手(攻防平衡)
- 指标:30s 伤害差、命中数、被命中数、朝向/距离达标率

## 7. 里程碑判读标准(预先承诺,防事后解读)

| 阶段 | 成功判据 |
|---|---|
| 第 0 代结束(u300) | vs 随机策略有非零伤害——探索死锁被打破的证明 |
| u1000 | vs 木桩伤害稳定在 episode 均值 >0.5,不再"贴身龟缩" |
| u3000 | 第 3+ 代对手开始,命中/被命中比 <3(防守压力真实存在) |
| u10000 | 终版 vs 第 0 代木桩碾压、 vs 中间代对手胜率递增——代际进化证据 |

任何一档不达标:按 REWARD_SCHEME.md 第 5 节校准表处理,**不改训练框架**。

## 8. 明确不做的事(benchmark 纪律)

- 不做策略池/历史对手混合采样
- 不做 reward shaping 课程衰减(shaping 全程固定,文档已冻结)
- 不做对手观测噪声/部分可观测变体
- 不做 asymmetric actor-critic(对手信息观测已显式给出)
- 不调 learning rate schedule、不做 mid-train 超参调整
- 300 代际长度、argmax 对手、gamma 0.99 如有问题——记录为 benchmark 数据点,
  在 v2 文档中修订,不在 mid-run 偷改

## 9. 复现清单

```
envs/g1/baseline/skilluse/
  scripts/rslrl_adapter.py     # VecEnv 适配层(<200行)
  scripts/train_rslrl.py       # 启动入口,配置全显式
  scripts/rotate_opponent.py   # 对手轮换逻辑(在训练循环钩子内)
  REWARD_SCHEME.md             # 奖励冻结文档
  TRAINING_PLAN.md             # 本文档
```


## 10. v2 修订(2026-12-10,v1 策略坍缩后)

v1(u3300 早停)暴露策略坍缩:熵 6.9→0.3,动作支持缩到 1-3 个循环。
归因见会话分析:奖励对重复无惩罚 + entropy coef 与奖励量级失配 +
冻结确定性对手无多样性压力。v2 按用户决策改三处:

| 机制 | v1 | v2 |
|---|---|---|
| 对手池 | 仅最新快照(iterated best response) | **FSP 滑窗池:10 个历史策略**,episode reset 时逐 env 均匀重抽,FIFO 淘汰 |
| 对手推理 | argmax 确定性 | **stochastic 采样**(categorical 直接采样) |
| 代际长度 | 300 update | **200 update** |

熵系数/奖励量级/反单调惩罚:v1 分析中识别但用户决策**本轮不改**,
留作 v3 候选干预——v2 单独检验 FSP+stochastic 的多样性拉力是否足够。

## 11. v3 修订(2026-12-11,v2 u1300 停)

v1 矩阵分析实锤循环克制(Spearman rho=-0.155,13组三元循环,见 GEN_EVOLUTION_ANALYSIS.md);
softmax 分析实锤概率坍缩(有效动作数 p50≈1.2,采样/argmax 差异仅 14-19%)。
v2(FSP)熵仍在降,用户决策进一步加强多样性:

| 机制 | v2 | v3 |
|---|---|---|
| 对手采样 | softmax 原始分布 | **排名几何分布**:丢弃置信度,rank1=50% rank2=25% ...(熵恒定~4有效动作) |
| learner entropy_coef | 0.01 | **0.03** |

不变:FSP 10 池 / 200 update 代际。监测重点:learner 熵曲线(v1/v2 都是单调崩),
以及对手噪声地板是否被剥削(奖励通胀但矩阵评分不涨)。
