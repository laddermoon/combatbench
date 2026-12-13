# CombatBench / skilluse 阶段审查（2026-12-13）

范围：`envs/g1/baseline/skilluse`。静态审查代码并复算本地 JSON，未重跑训练。

## 架构

Python、PyTorch、RSL-RL、MJLab / MuJoCo Warp。`scripts/train_diversity.py` 训练四个互斥策略，`train_meta.py` 在冻结策略之上训练选择器。`graph_harness.py` 把每 100 ms 的锚点选择交给 SuperMimic，以 50 Hz 输出关节动作。当前动作表为 40 个片段、1044 个锚点。

## 结论

可以保留为候选分层 baseline，不能据此发布跟踪器排名。对四个训练对手共 58 胜 11 负 27 平，其中对 agent0 为 0 胜 3 负 21 平。该成绩按净伤害阈值统计，不是正式比赛战绩。

- `scripts/graph_harness.py:289-298,333-338`：指针已推进五帧，又用下一锚点判断顺播。应先测试请求与实际参考起始帧、重锚次数、片段末端及缺失索引。
- `scripts/train_meta.py:124-130` 把所有结束视为超时，`scripts/meta_eval.py:104-111` 忽略结束。环境仍配置 KO。用提前 KO、最后一步伤害和部分重置验证边界。
- `scripts/diversity_report.py:88-119` 只取顺序拼接的 A 方前 3000 个状态。锚点 JS 接近上限不证明物理行为不同。需分层采样、比较同状态下的动作类别及执行结果。
- `scripts/tier2_ladder.py` 的唯一对手专门针对终版四策略训练。不能据此判定 6000 次更新最优。四策略共享训练经历，不是四次独立复现。

## 下一步

冻结现有产物。先核对执行语义，再交叉测试两个跟踪器与各自训练的简单上层；固定参考测试与闭环比赛分别报告。保留独立对手、配对初态和交换站位。最后才检验四风格路由是否优于同预算直接策略和固定概率混合。
