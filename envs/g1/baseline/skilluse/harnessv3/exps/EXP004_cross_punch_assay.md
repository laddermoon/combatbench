# EXP004: cross 拳法 assay 首测——计分标定失灵(负结果)

## 配置

cross_left(e3, L_HAND, 窗口[10,60]=1.0s) × supermimic×supermimic × seed 0,
协议与 roundhouse 基线全同(16gen×50upd, 16×1024)。
run: `/data1/dev/combatbench_v3/runs/cross_formal_v1`,训练 16/16 完成,
墙钟 3250s/learner(54min,4.06s/iter),训练过程本身健康(exec 35/min 说明 attacker 高频挥拳)。

## 结果(canonical eval, 16env×300macro)

| income | exec | hit_rate | core_share | tier 总命中 | d_mean |
|---|---|---|---|---|---|
| **2.25** | 35.2 | 1.0(退化) | 1.0(退化) | **仅 torso×6** | 0.846 |

## 判读: 测量系统对拳法失灵,assay 不可用

1. 300macro×16env 全场仅登记 6 次命中——hit_rate/core 的 1.0 是分母趋零
   的退化读数,不是完美命中;
2. 几乎确定的主因: **HIT_FORCE_N 力阈值按踢腿标定**,拳头冲击质量/速度
   远低于腿,拳击接触力绝大多数过不了阈——这正是 roundhouse 复盘时
   预判的"力阈值分不出冲击类型"问题的极端版;
3. 次要嫌疑未排除: supermimic 对拳法 clip 的跟踪质量、L_HAND 碰撞几何
   (单手碰撞体 vs 脚踢脚+小腿组)覆盖差异;
4. 结论: **拳法 assay 在现有计分口径下不可用**。修复路径(按优先级):
   a. 按 attack_type 分别标定 force 阈值(需先测拳击接触力分布);
   b. 或改 impulse/峰值力连续计分(原 V2.3 搁置方案,现在动机充足);
   c. 修复后需重跑本对照才能与 roundhouse 横向比较;
5. 方法论价值: 这是"先补测量再谈行为"原则的反例验证——测量仪器
   必须先在目标技能上做计分有效性验收,再投入训练实验。
