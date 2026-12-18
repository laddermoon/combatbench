# HarnessV1.1 —— 攻击者无被击惩罚 ablation

> 一句话：V1.1 = V1.0 唯一改动——**攻击专员奖励中去掉被攻击损失**（`attack_w_taken: 50 → 0`）。

## 动机

V1.0 视频观察：攻击专员进攻不够积极，倾向与对手保持距离。
假设：奖励里的被击惩罚（w_taken=50）让攻击者"害怕"换血，学会了保守站位而非主动进攻。
V1.1 检验：去掉恐惧项后，攻击者是否显著更激进，以及这对最终 meta 战力是利是弊。

## 精确定义（相对 V1.0 的唯一差异）

| 组件 | V1.0 | V1.1 |
|---|---|---|
| 攻击专员 w_dealt / w_taken | 100 / 50 | **100 / 0** |
| 防守专员 w_dealt / w_taken | 0 / 50 | 0 / 50（不变） |
| meta w_dealt / w_taken | 100 / 100 | 100 / 100（不变） |
| 其余全部配置 | — | 与 V1.0 完全相同 |

设计决定（有意为之）：

- **防守专员不变**：防守者的职责就是少挨打，惩罚是它的全部激励，不能去。
- **meta 不变**：V1.1 是单变量 ablation，只改攻击专员层。
  meta 是否也该"无畏"是另一个独立问题（旋钮已留好：`--meta-w-taken`），
  如需要应作为 V1.2 或单独实验，不与 V1.1 混淆。

## 实现方式

同目录参数化实现，**V1 行为零影响**：

- `train_league_specialist.py` 新增 `--attack-w-dealt/--attack-w-taken`（默认 100/50 = V1）
- `train_league_meta.py` 新增 `--meta-w-dealt/--meta-w-taken`（默认 100/100 = V1）
- `train_league.sh` 透传上述参数，并写入 `league_config.json` provenance
- 不传任何新参数时行为与 V1.0 逐比特等价（默认值即 V1 写死值）

## 启动命令

```bash
bash train_league.sh <tracker> runs/league_v1_1_<tracker>_x1 \
  --gpus 1,2,3,4,5,6,7 --seed 0 --attack-w-taken 0
```

## 对比分析计划（V1.1 vs V1.0 同 tracker 同 seed）

1. **攻击性直接证据**：
   - fighter-vs-defender 视频的 dealt / avg_dist / 接触频率（27 视频矩阵同一协议）
   - 固定参照曲线：各 seat dealt/300macro 是否上移
2. **代价**：攻击者是否变得无脑送命——taken 上升幅度、摔倒率、段长分布
3. **终局战力**：meta 分层评估 W/L/D、mean net、min net vs V1.0 基线
   （W/L/D=2458/105/125, net +5.247, min +0.351）
4. **路由变化**：meta pick 集中度是否从 seat6/seat12 双核心变得更分散

## 注意

- 去掉被击惩罚后，攻击专员的评估数字（dealt）可能上升但**不代表变强**——
  必须用 net 与对 meta 的贡献来判胜负，dealt 单指标会骗人。
- 训练动力学可能改变：无恐惧的攻击者更倾向贴身，距离 shaping（w_dist）的相对权重变相变大，
  解读结果时需注意这不是纯单变量的心理学实验，而是奖励结构整体重排。
