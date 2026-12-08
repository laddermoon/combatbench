# HoloBoxing 迁移 RESULTS

## Spike 1：vs ZeroPolicy（2026-12-08，runs/spike_vs_zero/）

- 1500/1500 步打满 30s，obs 全程有限，wall 38s（41 env-steps/s，含两步链推理）
- 红方（迁移策略）t=1–2s 站立、动态拳击姿态，蓝方（ZeroPolicy）~2s 自行瘫倒
  （零动作无法平衡，预期）；红方 t=2–3s 间被倒在脚边的蓝方绊倒/失衡倒地
- HP：100 vs 99.35（damage 0.65，命中计数 3562 多为倒地后接触）
- 结论：链路闭环正确——机器人能站、能动、姿态像拳击；倒地主因疑似被瘫倒
  对手绊倒而非链路错误

## Spike 2：自博弈（2026-12-08，runs/spike_selfmatch/）

- **双方全程 30 秒站立互搏，无 KO**，timeout 结束
- hit_count：593 vs 635；HP 99.56 vs 99.58（damage 各 ~0.4/100）
- 视频抽帧（t=6/15/25/29s）：双方全程站立、抱架、近身缠抱换拳，
  与原版"低接触消耗流"风格一致，但距离更近（长时间 clinch）
- 视频：`runs/spike_selfmatch/round.mp4`（720p）

## 判读

方案 A 链路验证**通过**：站立平衡、抱架、近身交互行为全部迁移成功，
30s 全程无倒地。剩余偏差（待量化）：

1. 双方贴得过近、clinch 偏多——可能与手部关键点 ~11cm 碰撞偏移近似、
   碰撞几何差异有关
2. HP 伤害极低（0.4/100）——mjlab HP 模型对手套打击的计分口径与
   holoboxing 裁判不同，打击有效性未在 HP 上体现
3. vs ZeroPolicy 时会被瘫倒对手绊倒——非常态赛局，不代表对抗水平

## 下一步候选

- 对 ScriptedPunchPolicy / RoboStriker 迁移版跑对抗局测攻守
- 若进攻/距离感不足：方案 B（mjlab 内 PPO 微调，复用本适配器）

## 提交包装验收（2026-12-08，submission/）

| 验收项 | 结果 |
|---|---|
| 接口形状/dtype（B=1/7） | PASS |
| 确定性（两实例逐位一致） | PASS |
| 行隔离（solo vs 嵌入 batch） | PASS |
| zip 尺寸 ≤256MB | **FAIL：1.67GB（lower.onnx 1.6GB）——合同反馈** |
| 平台 G1RoundRunner 自博弈实战 | PASS：1500 步打满，HP 99.70:99.41，hit 426:482 |

视频：`runs/submission_selfmatch/round.mp4`。
生产过程全文档：`PRODUCTION.md`。
