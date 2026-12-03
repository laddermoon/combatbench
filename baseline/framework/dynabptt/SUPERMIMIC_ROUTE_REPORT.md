# SuperMimic 路线验证报告：Balance（已收敛）+ Standup（进行中）

> 类型：实验记录（进行中）
> 代码库：官方 SuperMimic（mjlab 后端），本地副本 `/tmp/supermimic_mjlab`
> （开源代码，**不进本仓库**——本路线是纯验证：它的仿真器+它的 WM+BPTT
> 训练框架，只改实验侧，验证"这套东西能否抽成框架、边界在哪"）
> 对照路线：本仓库 `baseline/framework/bptt/` 自建 Dyna-BPTT（见
> `BPTT_STANDUP_RUN_OBSERVATIONS.md` 的吸收态任务负面结论）

## 路线动机

我们自建框架在 combatbench standup（吸收态任务）上证伪了"BPTT 摊薄 PPO"：
想象无法制造发现，瓶颈是真实探索供给率。但该证伪可能混入了"我们框架
哪里没做对"的嫌疑。第二条路：在**已被验证的 WM+BPTT 管线**上跑同类
实验——若官方栈能训出非动捕任务，则证的是任务结构而非机制本身。

## 实验一：Balance（纯站立平衡）——**已收敛**

### 定义

`velocity` 接口的全部 env，`standing_probability=1.0`（指令恒零）+
`motion_envs=0` + `library=None`（reset 落默认站姿+噪声）。从头训，
encoder+decoder 联合训练（官方 velocity 是迁移语义冻 decoder）。

### 结果（`outputs/balance_r1`，1024 envs，3000 iter，~5h）

| 指标 | 值 |
|---|---|
| 总 env steps | 7.71M（≈15K episode 当量） |
| 收敛点 | iter ~500-1000：terminated 100%→0% |
| 终态 | **全部 episode 跑满 10s timeout，零摔倒** |
| reward/step | 0.90（linear_tracking 0.51 + yaw 0.44 主导） |
| WM loss | 0.107 → 0.0005 |
| 物理验证 | 视频 `outputs/balance_r1/balance_demo.mp4`：两次速度踢（前 1.2m/s + 侧 1.0m/s）**零摔倒**，屈膝+展臂的真实动态平衡 |

### 判定

**BPTT 摊薄命题在其适用域成立**：~15K episode 从零到鲁棒平衡，量级
远好于 PPO 同类任务典型消耗。这确认 combatbench 的负面结论是**任务
结构问题**（吸收态+探索瓶颈），不是 BPTT 机制不行。

## 实验接缝（"能不能抽框架"的直接证据）

只改官方 3 处最小接缝 + 纯新增文件，两个任务全部落地：

| 接缝 | 位置 | 改动 |
|---|---|---|
| reset 初始状态 | `velocity_env.py` | 抽 `_initial_state(ids,count,options)` + `_post_reset_state(ids)` 钩子 |
| 任务 reward/failure | `velocity_env.py` | 抽 `_task_reward`/`_task_failure` 方法（同签名替换） |
| 想象 signals | `velocity_imagination.py` / `pure_velocity_training.py` | `signals=` 参数注入 |

新增：`rl/pure_velocity_training.py`（剥掉 VelocityTrainer 的混合双任务
半边——它硬耦合 motion_count==num_envs//2 的迁移设定）、
`mdp/standup.py`、`standup_env.py`、`rl/pure_standup_training.py`、
`scripts/train_balance.py`、`train_standup.py`、`record_balance.py`。
**复用面**：VelocityCommands（library=None + standing=1.0 天然产全零
指令+command_source=False 跳对齐）、ReplayBuffer、world_model_loss、
imagine_velocity 主体、critic/encoder、全部日志/ckpt 管线。

**结论倾向**：这套东西能抽框架——任务定义面≈"reward/failure 函数 +
reset 分布 +（可选）指令调度"三件事，其余全是通用的。

## 实验二：Standup（倒地起身）——进行中

### 设计（对照 combatbench standup）

- **Reset**：随机倒地（任意 yaw × 65-115° 水平轴 tilt，关节 ±0.6rad
  噪声，高度自适应抬升）
- **Reward**：可微分阶段势函数（替代我们框架的离散 4-stage）——
  躯干高度 + 直立度 + 门控的（离地手 + 站姿逼近 + 脚承重）+ 平滑/限位/
  角速度正则；晚期项由直立度 sigmoid 门控（直立>0.7 才计）
- **无终止**：timeout-only，`termination_probability≡0`
- 指令恒零（复用 VelocityCommands），`wm_only_iters=100` 预热

### 修的三个实测问题

1. **地面穿插弹射**（重要教训，与我们 `RandomFallenStatePlugin` 的
   初始化瞬态污染同类）：倒地姿态按固定根高采样，四肢插地 → solver
   持续上顶至 torso 1.2m——**白捡身高奖励的 reward hack 通道**。
   修：`_post_reset_state` 量全身最低点，抬根到离地 3cm 自然沉降。
   教训：任何"程序化摆初始姿态"的实验都要验证 reset 后 ~10 步内
   无 solver 伪运动。
2. **episode 统计隐身**：`training=False` 跳过相位随机化 → 全 env
   同步超时，统计只在单 collect 窗口闪现、随即被空报告覆盖。
   修：`training=True` + `randomize_initial_episode_progress`
   （StandupEnv 覆写 `_load_library`→None 挡住副作用）。
3. **critic 振荡**：初版 reward 上限 ~7.5/step（velocity 的 1.7 倍），
   survival≡1 又少了 balance 早期靠 termination 获得的 bootstrap
   阻尼 → V 目标跳变引发 critic_loss 到 ~600。修：reward 量纲对齐
   ~3.8/step + wm_only 预热。现象：单尖峰后回落稳定，非发散。

### 当前状态（`outputs/standup_r2`，pid 3619344，iter ~930/4000）

- wm_loss 0.019、critic_loss 0.01-0.02、objective 1.92→1.99 上升、
  actor grad 3-9 全稳定（修复后无再振荡）
- `standup_uprightness` 均值 0.36→0.51 爬升中（躺→坐/跪方向），
  `standup_torso_height` ~0.12（仍躺地），`standup_success` 0
- 诚实预期：这是该栈上的硬仗——同样存在"flat→lift 发现"瓶颈，
  但密集解析 reward + 无终止 + 4000 iter/1024 envs 的探索供给
  比我们框架的 128eps/update 大两个量级

## 指标监控要点

- `metric_mean_sums` 是**未除 count 的原始和**——读数要除
  `episode_statistics.velocity.count`（或直接用顶层 alias
  `velocity/standup_*`，已归一化）
- `standup_success` 早期 ~8% 疑似瞬态误报（随机动作甩出的杂技姿态
  满足三阈值），若训练后期虚高需加持续步数门槛
- 健康仪表：`crit_loss`（应<1）、`agrad`（应<50）、`obj`（应爬升）、
  `wm`（应<0.05）

## 中期结论

1. **SuperMimic 栈确实可复用作 BPTT 框架底座**：balance 从零收敛、
   standup 管线全通，官方 WM（只预测速度增量+解析积分其余）+ 想象
   链机制工作正常。
2. **任务可移植性证实**：动捕追踪任务 → 解析任务只需替换三接缝
   （reward/failure、reset 分布、指令调度），~700 行新代码。
3. 待产出：standup 能否收敛（判定"Dyna-BPTT 在吸收态任务上的能力
   边界"的关键对照——若官方栈也训不出，则我们框架的负面结论进一步
   坐实为任务类问题；若训出，则要 diff 出它赢在哪）。

## 方向备注（2026-12-01）：框架化别往 PPO 上对接

两条线的证据都指向：这个范式的接口不是"env+reward→trainer"的
gym/PPO 契约，而是**可微 MDP 的特制化定义面**。

**为什么 PPO 对接点是错的**：

- combatbench 把 BPTT 塞进 PPO 形状（channel/eps_per_update/blend），
  PPO 的账本反过来塑造实验——数据供给按 update 计，但 BPTT 的经济学
  在 reset 分布×想象 horizon×WM 可信域上；blend 兜底终成拐杖，说明
  对接点本身接错。
- 该范式的实验要求是 PPO 接口表达不了的：reward 须解析可微；
  **reset 分布即课程**（standup 成败大半由 reset 设计决定，不由
  exploration 参数决定）；termination 概率是结构性量（survival≡1
  改变 critic 动力学）；探索算子在想象里而非真实 rollout 的
  action noise 上。

**接口的暂定形状**——一个可微 MDP 的 DSL：
`(state_fn, reward_fn, failure_fn, reset_sampler, horizon, wm_spec)`。
任务作者的作业面是写这三个可微函数+一个采样器；框架负责 WM、
想象、critic、收集。PPO 层的概念（advantage、clip、黑盒 reward）
在这个面里是不存在的，也是不应该存在的。

**适用范围**（用来给框架定边界而非硬扩）：稠密解析 reward 主导、
技能在想象 horizon 内可发现、无长吸收区、动力学 WM 可学——这些
不是缺陷清单，是**框架的合同条款**：接口设计应让"不满足条款的任务"
在定义时就不可表达/报错，而不是跑了几百万 step 才诊断出来。

## 收尾（2026-12-03）——push 扰动实验 + standup 终局

### push_balance（v2_s2_balance 移植）— push_r1，12000 iter 完赛

扰动接缝成立：`disturbance_schedule` 作为外源状态编辑（根速度冲量 dv=F·dt/m）
在真实 rollout 和想象链里用同一采样器/注入算子，WM 接口零改动；
想象内每 episode 必含一次推 → 恢复训练梯度稠密化。机制验证：
想象生存率 ~0.64（想象推确实产生想象摔倒和生存梯度）。

**结果**：真实窗内摔 ~85% 起步 → iter ~10000 达峰值存活 41%（证明技能
可学），随后 ~200 iter 内快速塌陷至 ~4%，收尾 ~10% 未再恢复——
**振荡型学习**：技能出现时数据分布改变（episode 变长），策略盆地漂移。
loss 全程平滑非发散；critic_loss 恒 1.2-1.5（push 下 V 不连续，噪声大）
是结构性嫌疑。**推训练后的策略低于起点**：eval 同协议下崩溃态存活
~27% vs balance_r1 零样本 ~92%（视频对比 outputs/push_r1/）。

**协议结论**：40-100N 冲量踢对收敛 balance 策略零样本近免疫——该任务
在基线处饱和，不构成与 PPO 9.5h 课程（保 s42i 步态约束）的可比基准。

### standup — standup_r3，4000 iter 完赛未破坐姿盆地

连续坡道势函数（pelvis 高度 + 水平脚位项 + 全线性 ramp 替饱和函数）：
feet_xy 0.21→0.26 持续被优化但 torso 0.19/pelvis 0.15 未动——势函数
塑形修对方向力度不足，坐→站仍卡同一发现墙。未上 reset 课程手段，
按暂停处理。

### 两条线的范式结论汇总

- 想象稠密化能供给梯度（push 恢复技能曾出现）但**不能替代发现**：
  局部优化只能改善接近解的行为，不能发明新技能（standup 同证）
- 非平稳性是真实风险：技能出现→数据分布变→自我消退，需要稳态化机制
- BPTT 适用域画像更新：稠密 reward + 无吸收态 + 技能在策略邻近域内
  → 强；需要技能发现的任务 → 想象探索救不了，reset 课程/数据供给
  才是正解
