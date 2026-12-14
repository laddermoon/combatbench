# Any2Track v2 / OmniXtreme / TextOp

## 结论

**低优先级开放权重集合。** 三者权重公开，但不建议第一轮接入：Any2Track MotionChallenge LAFAN 0/40；OmniXtreme LAFAN 0/40、SEED 也显著低；TextOp 因实际线速度观测被 MotionChallenge 排除。

## 权重与许可

- Any2Track/OpenTrack Apache-2.0；OmniXtreme Apache-2.0；TextOp MIT。
- 本次未把这些低优先级大/专用权重纳入首批下载清单；MotionChallenge provenance 已记录精确 URL 与 SHA。

## 平台与公开证据

- Adapter 证据分别在 `MotionChallenge-any2track-v2`、`MotionChallenge-omnixtreme`、`MotionChallenge-textop`。
- Any2Track provenance 明示其 generalist v2 在训练中使用全部 40 条 LAFAN，LAFAN 不是泛化证据。
- OmniXtreme 是 transformer flow + residual policy，接口最复杂之一。
- TextOp 5 个 future steps，但使用实际 root linear velocity；仿真 harness 能提供，因此不是硬阻塞，只是外部 benchmark 不承认。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

三者都不是简单 future-window 接口，必须以各 adapter 为准。

## CombatBench 衔接成本与验收建议

只有在第一/第二梯队都失败后，作为机制多样性对照接入。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
