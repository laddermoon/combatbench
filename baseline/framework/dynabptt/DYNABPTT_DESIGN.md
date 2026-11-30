# DynaBPTT 方案（最简版）

定位：**BPTT 想象训练作为 PPO 的加速后端**。同一套实验 spec，更省真实数据；
撞 BPTT 天花板时可穿插真实 PPO update 兜底（`ppo_blend_every=N`，默认关）。

## 一句话机制

`build_trajectories` 是现成的奖励标注器 → WM 的 head 把奖励/终止语义学进想象链
→ actor 在想象链上 BPTT 更新。**实验不知道自己在被 BPTT 训练。**

## 每 update 循环（复用 wmbptt 已验证骨架）

```
1. ParallelRollouter.collect(jobs)        ← 白拿：policy.sample() 原生探索
2. experiment.build_trajectories(eps)     ← 白拿：产出 reward/term/aw 标签
3. buffer.add（NaN 消毒）
4. wm_phase（真实 8 步窗）:
     delta head  ← 状态预测误差
     term head   ← BCE(is_terminated 标签)
     reward head ← MSE(r̂_c, channel reward 标签)     per channel 各一头
5. imagine phase（所有模型冻结，只 actor 更新）:
     starts = buffer 任意访问点
     s_{t+1} = s_t + Δ(s_t, a_t)          ← WM
     r_c     = 解析式(s,a,s') 或 r̂_c      ← 混合：能算的算，不能算的学
     alive_c = Π(1 − P̂_term,c)           ← term head，per channel 独立
     J = Σ_c wn_c·[Σγᵗ·alive_c·r_c + γᴴ·alive_c·V_c(s_H)]
     （wn_c = 逐帧 actor_weight 的 L1 归一）
     actor ← BPTT(loss = −J)
6. critic fit（actor 步之后）:
     想象 GAE(λ) + 真实 MC return（fix A 防通胀）
7. 导出 → on_eval → post_update → ckpt   ← 全白拿
```

## Actor 适配：同权重两路径（零 adapter）

```
采集:   policy.sample()                   ← PPO 原生探索
想象内:  actor.deterministic_action(obs)  ← 全策略族原生确定性核（mean→bound），可微
部署:   policy.act() / to_blueprint()     ← 白拿：eval/视频/exports 零改动
```

## WM 状态定义：v1 = ego-view obs（对手 = 隐变量）

v1 状态 = 轨迹 obs **原样**——96 维 ego 视角 `[self 57][opp 39]` 天然
就是"agent 眼中的世界状态"：对手维是相对量，其驱动者（对手动作）
对 ego agent 是隐变量，WM 把它边缘化进转移函数
`p(s'|s,a_self)`（deterministic delta → 学条件期望；对手静止的
balance 任务接近精确，combat 会糊——v1 已知近似）。

**直通零改动**：env blueprint、actor、critic 全部原样继承——实验
只需要声明 BPTT spec 槽。`envs/humanoid21/self_obs.py` 的
`SelfObsSimulator` 降级为 opt-in 工具（真正无对手的任务才用）。

cs-mode（observer 通道 → 最小物理状态 + learned decoder）留作 v2
升级：`WMStateObserver`（`envs/humanoid21/wm_state.py`，opt-in
plugin，`{agent_id: (D,)}` 契约支持任意编码——双视角 WMState
（self cs + 对手相对编码）属于 simulator 侧编码选择，框架无感）；
bptt 框架里 `wm_state="obs"` 以外取值 fail-loud。

## spec 槽（ExperimentDynaBPTT mixin，类属性声明，均有默认值）

```python
class BasicBalanceBPTT(ExperimentDynaBPTT, BasicBalance):  # mixin 在前（run_name 等）
    name          = "basic_balance_bptt"
    # env_blueprint / obs_dim / build_actor 全部继承——原 96 维原 env
    reward_fns    = {"r_fall": r_fall_fn}         # 解析式通道
    weight_fns    = {"r_cross": phi_sq_fn}        # 想象内逐帧门控
    failure_terms = balance_failure_terms         # 6 维提前量特征
    failure_term_dim = 6
    bptt_overrides = {"v_cap": {"r_fall": 1.0}}
```

- `reward_fns` 未覆盖的通道 → learned reward head（真实标签训练）
- `weight_fns` 未覆盖的通道 → 静态标量 = 该 update 真实轨迹 actor_weight 均值
- `term_channels=None` → 全部通道各一头；`imagine_scope="ego"`（v1 唯一值）
- `BPTTParams` 旋钮（H/starts/wm_*/warmup/blend/lr…）经 `bptt_overrides` 覆盖
- 想象内逐帧权重按 `Σ_c|w_c|=1` L1 归一（沿用 PPO per-frame 合并语义）

## 文件落点（已实现）

```
baseline/framework/bptt/
├── params.py     BPTTParams（H/starts/wm_*/warmup/v_cap/smooth/blend/lr）
├── world.py      obs-delta MLP + per-channel reward/term heads
├── buffer.py     TrajBuffer：per-agent 序列 + 窗口/起点/episode 采样
├── imagine.py    per-channel alive + L1 加权 J + GAE/MC critic fit
├── experiment.py BPTTSpec + ExperimentDynaBPTT mixin
└── loop.py       train_bptt()  ← 同 train_ppo 编排骨架 + ckpt/resume
baseline/framework/train.py   --algo bptt 第三条分发（experiments_dynabptt 注册表）
envs/humanoid21/self_obs.py   SelfObsSimulator（opt-in：obs 切片工具）
baseline/experiments_dynabptt/exp_basic_balance_bptt.py  直通实验
```

## 验证协议（"加速"必须可证伪）

实验：`exp_basic_balance`（r_fall 解析 + r_cross 状态机，同时验两条 reward 路）。
指标：到达 eval 阈值的**累计 episode 数**和**墙钟**，PPO vs BPTT 同配置对比。

## 已知近似（接受并记录）

1. 状态机 reward（r_cross）用 head 拟合 → 条件期望近似，有噪声
2. det path 用策略均值而非严格 mode → 微小语义差
3. critic per-channel 存活过程独立 → 联合死亡过程简化为逐通道乘积
4. 对手是隐变量 → WM 学的是边缘化条件期望；对手非平稳/对抗时
   想象里的对手维趋向"平均对手"（balance 下静止 → 近似精确）
