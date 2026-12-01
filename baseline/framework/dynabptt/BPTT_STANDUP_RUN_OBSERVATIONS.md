# BPTT Standup 实验运行观察

> 类型：实验记录（进行中）
> 实验：`v2_s1_standup_step_beta1_implicit_bptt`（79d 起身+迈步）
> 框架：`baseline/framework/bptt/`（obs-mode ego-WM Dyna-BPTT 后端）
> 对照：PPO 基线 `train_v2_s1_standup_step_beta1_implicit_ppo_20261130_112217`
> （u1500 完成，success=0.992，~768K episodes，6.25h）

## 实验配置

- `episodes_per_update=128`（PPO 的 1/4，摊薄验证旋钮）
- 两 reward channel 全部 learned head：`r_potential`（0.04·φ）+ `r_std_clip`（mocap 追踪）
- `weight_heads=("r_std_clip",)`——学习 `3·φ²` 门控；所有权重在想象 J 中 detach
- `term_channels=()`——任务无终止，alive≡1
- `imagine_channels=("r_potential",)`——clip 通道不进想象（见干预 3）
- `ppo_blend_every=5`、frontier 种子、`v_cap={"r_std_clip":300}`

## PPO 基线锚点（final_potential_mean vs 累计 episodes）

| eps | 10K | 25K | 51K | 102K | 153K | 207K | 222K |
|---|---|---|---|---|---|---|---|
| fpot | 0.10 | 0.22 | 0.31 | 0.38 | 0.65 | — | — |
| 事件 | | | | | | 首个 success | eval≥0.9 |

## 运行史与干预

### Run 1：`20261130_183435`（纯 BPTT，无 blend）

- **现象**：u1-u235，fpot 锁死 0.041-0.045，eval max_pot 在 0.22-0.33 纯振荡零趋势；
  actor 参数在变（ckpt diff max Δ0.045）但无起身进展。无 NaN、loss 全降、链路完整。
- **诊断**：结构性停滞而非 bug。~90% buffer 状态在"倒后躺平"吸收区（episode 200 步，
  倒地后剩 ~180 步躺地）。H=16 确定性想象只能在已有状态邻域内精修，起身需要 50+ 步
  连续技巧——**想象无法制造"发现"，发现只能靠真实采集的随机探索供给**，而
  128 eps/update 的探索密度只有 PPO 的 1/4。PPO 靠 advantage 把幸运翻滚序列的整段
  收益回传给每一步；BPTT 的 16 步窗结构性做不到。
- **判定**：纯 BPTT 在吸收态任务上失败（有价值的负面结论）。

### Run 2：`20261130_19xxxx`（frontier 种子 + smooth_w 0.1→0.02）

- frontier 生效指纹明显：J 0.13→0.34、r_mean 0.004→0.035（种子落在高 V 区）。
- 但 u150 后 fpot 仍 ~0.038——梯度集中到边缘了，**边缘本身不扩张**。必要不充分。

### Run 3：`20261130_19xxxx`（+ ppo_blend_every=5）

- blend 注入后突破：fpot 0.04→0.10(u158)→0.14(u197)→0.166(u236)，约 55-65% PPO
  数据效率。
- **但出现想象通胀**：`vloss_real_r_std_clip` 从 ~180 涨到 665，J 爬到 3.4 而 fpot
  停在 0.16 形成第二平台（125+ 轮）。
- **根因**：clip reward head 本质上学不准（mocap 参考 + 8 步 cad 自相关 →
  rew_mse≈0.5 噪声）→ actor 在想象里收割幻想 reward → critic V 虚高 → J 发散。
  `imag_fit=1.00` 是分布内拟合指标，对外推误差盲。
- r_potential 通道同期干净（vloss_real=0.001）——问题精确定位在 clip 通道。

### Run 4：`20261130_202028` + `r2_blend3` resume（+ imagine_channels + blend 5→3）

- clip 通道移出想象链：reward head 仍吃真实标签，critic 只吃真实 MC + blend PPO。
- 通胀根除：`vloss_real_r_std_clip` 665→~1，J 回到 ~0.1 干净水平。
- 修复的 bug：`imagine_update` 冻结全部 critic 参数后，`fit_critics_real` 对非想象
  通道 critic 需要重新 `requires_grad_(True)`。
- u435 前后 fpot 锁在 ~0.18 平台 ~200 轮 → `ppo_blend_every` 5→3（resume u450，进度保留）。
- 跑完 u1500（~192K eps）：**fpot=0.223，success=0.008**。对照 PPO 同数据量 ~0.55。
  结论：混合模式能学但慢——约 PPO 数据效率的一半以下。
- **指标解读修正**（u437 eval 误读教训）：`max_stage=3.75`/`max_pot=0.363`/`h=1.154`
  不是策略达到的——`RandomFallenStatePlugin` 随机初始化摔倒，落地前瞬间天然满足
  Stage 3/4 判定（腾空无接触+躯干高）。`final_pot` 才是诚实信号：策略在 episode 结尾
  仍躺平。**真实瓶颈是 flat→抬躯（stage 1→2）的发现**，不是站稳。
  推论：buffer 高 V 状态早期大量是初始化残留瞬态，frontier 种子可能把想象算力花在
  "如何落地"而非"如何起身"——critic 真实 MC 会缓慢纠正（摔倒=φ下降=低回报）。
- 新坑：resume 越过 `max_updates` 时循环空转静默退出（`range` 为空）——已加
  fail-loud 提示；BPTT 实验 max_updates 提到 4000。

### Run 5：`r3c_imagsample`（+ imag_sample + starts=512，u1501→~1695）

- **随机想象**：`actor.sample_action`（erfinv 重参数化，梯度穿过 μ/σ）替换
  `deterministic_action`——想象内获得与真实 rollout 同源的探索算子。`a_dev` 指标
  记录每步采样偏离（实测 2.3-4.7，σ 未塌缩）。
- smooth 罚项改用确定性均值算（`a_det`），否则 sampled Δa 里的 σ² 噪声成为
  ~25% J 规模的隐性探索税。
- 结果：u1500→1695 约 200 轮，fpot 0.223→0.23——**无突破**。更深的墙：随机想象
  给的是探索算子，但想象里的"发现"要 WM 能预测起身物理才有回报；WM 只在躺平
  数据上训练过，flat→lift 区域根本不在分布内。**探索算子 × 不可信的 WM = 仍无发现**。
- 结构性结论：本任务瓶颈是真实探索供给率，想象无法替代——减少 episodes/update
  必然比例性变慢（发现是 per-real-episode 的彩票）。

### Run 6：`r4_parity`（eps 128→512 + blend 3→2）— 运行中，自 u1696

- 目标改为"训练出来"：恢复 PPO 级发现供给（512 eps/update + 每 2 update 一次
  全量 blend）。想象继续跑（imag_sample + frontier），作为巩固/打磨层。
- 判定：能否在 PPO 的 ~768K eps 内到达 eval success≥0.9；若想象有正贡献则更快。
- 附带修复：resume 越过 `max_updates` 空转静默退出 → fail-loud 提示；
  max_updates 1500→4000（resume 在 1500 边界自杀过两次）。

## 中期结论（u388 / 49.7K eps）

1. **框架机制全部验证可用**：ego-WM、双 reward head、weight head（detach 语义）、
   无 term head、frontier 种子、blend、imagine_channels 门——无崩溃，行为符合设计。
2. **"BPTT 摊薄 PPO" 命题在吸收态任务上未兑现**：当前 ~55-65% PPO 数据效率。
   瓶颈是真实探索供给率（128 eps/update = PPO 的 1/4），不是想象算力。
3. **reward head 可信度是想象安全的第一约束**：凡依赖参考信号/历史状态的 reward
   （mocap clip、滞后期 cad），head 的条件期望误差会被 actor 系统性收割。
   `imagine_channels` 是必要的框架级防护，不是调参。
4. **适用边界**（暂定）：BPTT 适合（a）稠密可解析 reward 主导、（b）无长吸收区、
   （c）技能在想象 horizon 内可达的任务。standup 三条全不沾，混合模式是保底方案。

## 待验证/候选干预

- 阶梯爬升能否持续到 success（判别区 u400-800）。
- blend 密度（5→3）或 eps/update（128→256）可加速但进一步稀释摊薄叙事。
- 96d PPO run（pid 509985）曾竞争 CPU，rollout 时长受此影响。

### R4 收尾（u3591，2026-12-01 手动停止）

- fpot 0.327 @ ~1.9M 累计 eps（远超 PPO 222K 成功点）——即便 PPO 级数据
  供给+blend=2，从停滞点热启动的曲线仍显著慢于 PPO 原曲线。
- **原路线暂停**：负面结论已足够硬（机制可用、摊薄在吸收态任务不成立、
  热启动盆地难以逃出），专攻 SuperMimic base 路线（见
  `SUPERMIMIC_ROUTE_REPORT.md`）。
