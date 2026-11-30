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
     r_c     = r̂_c(s_t, a_t)              ← reward head
     alive_c = Π(1 − P̂_term,c)           ← term head，per channel 独立
     J = Σ_c aw_c·[Σγᵗ·alive_c·r_c + γᴴ·alive_c·V_c(s_H)]
     actor ← BPTT(loss = −J)
6. critic fit（actor 步之后）:
     想象 GAE(λ) + 真实 MC return（fix A 防通胀）
7. 导出 → on_eval → post_update → ckpt   ← 全白拿
```

## Actor 适配：同权重两路径

```
采集:   policy.sample()              ← PPO 原生探索
想象内:  DetForward = mean→bound     ← adapter 抽确定性核，可微
部署:   policy.act() / to_blueprint()← 白拿：eval/视频/exports 零改动
```

## WMState 收集：opt-in Observer（不扩展 simulator 接口）

```python
# envs/humanoid21/wm_state.py — 已实现
class WMStateObserver(BaseObserverPlugin):
    # 每帧 get_core_state() → flatten → {agent_id: (55,)}
    # 状态编码定义权归 simulator 侧；外部 WM 不满意就写自己的 Observer 换掉
```

- env blueprint 里声明即用（同 `VideoRecorderPlugin` 用法）：
  `wm_state: {cls: "envs.humanoid21.wm_state:WMStateObserver"}`
- 数据走 `episode.observer_outputs["wm_state"]` → 训练侧按帧取 `(T,55)`
- 帧语义：frame[i] 是 s_{i+1}（post-action），转移对为 `(cs[i-1], act[i])→cs[i]`
- 不声明就没这个通道 —— wm_state 是显式 opt-in，实验知情但零改动

## spec 槽（ExperimentDynaBPTT 继承 PPO 实验后只需声明，均有默认值）

```python
class BasicBalanceBPTT(BasicBalance):
    wm_state  = "wm_state"     # observer 通道名（env_bp 已挂 WMStateObserver）
    reward_heads = {"r_fall": "analytic",   # 有解析式用解析式
                    "r_cross": "head"}       # 状态机 reward 用学出来的 head
    failure_terms = "default6"  # 默认 6 维提前量特征（fix B 配方）
```

## 文件落点

```
baseline/framework/bptt/
├── world.py      wm_state-delta MLP + reward heads(c) + term head
├── buffer.py     Episode → (wm_state, act, 标签) 窗口/起点/episode 采样
├── imagine.py    per-channel alive + 加权 J + GAE/MC critic fit
├── actor_wrap.py TrainablePolicy → DetForward adapter（按策略族分 shim）
├── loop.py       train_bptt()  ← 同 train_ppo 编排骨架
└── train.py      --algo bptt 第三条分发路径
```

## 验证协议（"加速"必须可证伪）

实验：`exp_basic_balance`（r_fall 解析 + r_cross 状态机，同时验两条 reward 路）。
指标：到达 eval 阈值的**累计 episode 数**和**墙钟**，PPO vs BPTT 同配置对比。

## 已知近似（接受并记录）

1. 状态机 reward（r_cross）用 head 拟合 → 条件期望近似，有噪声
2. det path 用策略均值而非严格 mode → 微小语义差
3. critic per-channel 存活过程独立 → 联合死亡过程简化为逐通道乘积
