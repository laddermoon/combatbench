# TRAINING_PLAN_LEAGUE_V1 —— 代际联盟训练方案(数学级)

> 合并来源: HARNESS.md(基础设施与流程)+ bootstrip.md(新训练思想)
> 状态: 设计定稿,待实施。不确定处已由实现方拍板,标注 ⚑。

## 0. 符号

```
库:        ELITE,A = 467 锚点,C_attack = 13 攻击clip,C_move = 移动+起身类
席位:      S = {0..13},|S| = 14;seat 0..12 = 攻击专员,seat 13 = 防守专员
代:        g ∈ {0..15},G_total = 16;每 Gen 每专员训练 ΔU = 50 updates
总预算:    U_total = 16×50 = 800 updates/专员;meta U_meta = 1000 updates
快照:      π_{s,g} —— 席位 s 第 g 代结束时的 actor
对手账本:  P_s[s',g'] —— 专员 s 对 对手席位 s' 第 g' 代版本的实时表现分(EMA)
```

## 1. 角色与掩码(不变)

```
攻击专员 i (i<13): 合法锚点 = C_move ∪ clip_i 全部锚点
防守专员 13:      合法锚点 = C_move \ {quick_retreat} ∪ C_defense 全部
动作:      MaskedCategorical over A,非法锚点概率置零(推理与训练同掩码)
```

## 2. 奖励(非对称化,本版新)

```
通用:  R_s = W_s + Shaping

攻击专员 (s<13):   W_s = w_d·dmg_dealt − w_t·dmg_taken,  w_d : w_t = 2 : 1
防守专员 (s=13):   W_s = −w_t·dmg_taken                  (无进攻项——被动接触不获益)

Shaping(两角色完全一致):
  − w_face·max(0, θ_facing − 30°)
  − w_dist·max(0, d − d_free)
  − w_fall·fall_self − w_fallopp·fall_opp

参数 ⚑:  w_d=100, w_t=50(沿用旧 w_hit=100 量级,2:1 精确);
         w_face=0.05, w_dist=0.02(防守者不再加倍——技能已裁剪,双重惩罚取消),
         d_free=0.7m, w_fall=50, w_fallopp=10
```

## 3. 表现度量(角色分口径,本版新)

```
attacker:  payoff_s = dmg_dealt        (攻击分,越高越好)
defender:  payoff_s = −dmg_taken       (防守失分取负,越接近0越好)

对手账本更新(每回合结束):
  P_s[s',g'] ← (1−β)·P_s[s',g'] + β·payoff_s     β ⚑ = 0.9(EMA)
  未交手版本: P = −∞(不参与采样分母,或按已知版本均值填充 ⚑取后者)
```

## 4. 代际课程(核心结构变化)

```
Gen g 流程(barrier 同步):
  1. 14 专员各训 ΔU=50 updates(对手池 = 当前已存全部 π_{s',g'}, g' ≤ g)
  2. 全员写出 π_{s,g} 快照(版本化保留,不覆盖)
  3. barrier: 等齐 14 个 π_{s,g} 才进入 Gen g+1

对手采样(两级,每 ~100 env 到期重分派 ⚑与现机制同节奏):
  Level1 席位:  按角色配比——攻击专员对手池: 防守席位70% + 攻击席位30%(含自己!镜像局)
               防守专员对手池: 全攻击席位均匀(含对攻击席位的Gen采样,同规则)
  Level2 版本:  对选中席位 s':
               50% 概率 → g' = 最新 Gen
               50% 概率 → g' ~ Softmax(−P_s[s',·]/τ)
                          即优先打我表现最差的版本(最难对手优先)
               τ ⚑ = max(0.05, σ(P_s[s',·])) 自适应温度
```

## 5. Meta 策略

```
动作:      14 选 1 categorical,commit=1(每 macro 可换)
观测:      同专员
奖励:      W_meta = w_d'·dealt − w_t'·taken,w_d' : w_t' = 1 : 1(均衡攻守)
           shaping 同上
对手:      全部 224 版本(14席位×16Gen)冻结
选择 ⚑:    多臂老虎机式——维护 meta 账本 P_m[s',g'](同 EMA β=0.9),
           每回合对手 ~ Softmax(−P_m/τ_m),τ_m = max(0.05, σ(P_m))
           即: 最小化我方收益采样——专打我打不过的版本,
           目标是兜底提升对全联盟的最差覆盖(minimax 方向)
预算:      1000 updates
产出:      最终策略 = meta 末端 checkpoint(评估期可用多 checkpoint 择优 ⚑)
```

## 6. 资源编排(关键路径修正)

```
GPU:       7 张 × 2 进程 = 14 席位精确均分(必须!barrier 下
           3/卡的不均衡会放大 16 次——最慢专员每代卡全员)
          ⚑ GPU 池参数化,默认取当前空闲的 7 张(含 GPU0)
环境:      1024 envs/进程,num_steps=8,macro=5 控制步
同步:      快照快照目录结构 sync/gen%02d/seat%02d.pt(barrier 以此为据)
时间预估:  专员阶段 ≈ 800u × ~2.3s(2路复用实测) ≈ 31min + barrier 等待余量
          meta 阶段 ≈ 1000u × 1.55s ≈ 26min;合计 ≈ 1h(与1小时目标吻合)
```

## 7. 与旧方案(HARNESS.md)的差异表

| 项 | 旧(v1) | 新(league_v1) |
|---|---|---|
| 攻击奖励 | dealt−taken 等权 | 2:1 非对称 |
| 防守奖励 | 含进攻项+加强距离罚 | 纯失分,shaping 对等 |
| 对手含自己 | 排除镜像 | 含镜像 |
| 同步 | 异步快照(陈旧性偏差) | Gen barrier(无陈旧) |
| 对手版本 | 仅最新 | 全 Gen 版本群+优先采样 |
| 专员预算 | 2000 | 800(16×50) |
| Meta对手 | 仅最终版专员 | 224 版本+bandit选最难 |
| GPU | 6卡不均(长尾) | 7卡均分 |

## 8. 评估门(不变的精神)

```
专员验收:  vs 冻结防守专员最新Gen, 24回合/专员, 场均 dmg_dealt > 0
Meta评估:  vs 224池分层抽样(每席位抽最新+随机1历史), W/L/D + 输出 + 席位使用率
兜底指标:  min over 对手版本的 meta 场均净伤(覆盖最差处,与bandit目标呼应)
```

## 9. 显式遗留风险

```
1. barrier 死等: 单专员崩溃会卡住全员——编排器需检测进程存活,
   死亡则报错退出(现有 train_elite.sh wait 逻辑同款思路)
2. EMA 账本冷启动: Gen0 无统计,首代对手只能是最新(只有g0)——数学上自然退化,无需特判
3. bandit τ 敏感性: τ 过大退化为均匀,过小锁死最难版本忽视其他;
   取 σ 自适应已缓解,但首批跑后应人工检查采样熵
4. 镜像局副作用: 攻击专员打自己可能学出"反自己"的奇招——这是特性不是bug,验收时关注
```

⚑ = 实现方拍板项(用户未明确指定,取了合理默认;可改)
