# v32 SkillAdapter 首批测量报告(supermimic × 13 技能,300upd)

> 生成:首批生产扫描完成后。读数通道:**冻结策略 argmax 确定性回放** vs 冻结 16 靶池,
> 128 envs × 250 macros/env。训练日志 ep_rew 仅作参考,不作测量依据(实证:其低估真实
> 性能 2 倍以上,因含早期探索的滚动均值)。

## 主矩阵(冻结评估,per-episode 换算)

| skill | income/ep | hits/ep | exec/ep | 转化率 | knockdown | lock% |
|---|---|---|---|---|---|---|
| jab_r | 136.7 | 41.6 | 49.6 | 84% | 0 | 79% |
| body_jab_r | 105.1 | 31.0 | 32.5 | 95% | 0 | 77% |
| backfist_r | 72.1 | 15.9 | 18.3 | 87% | 0 | 79% |
| hook_r | 63.1 | 18.7 | 20.6 | 91% | 0 | 81% |
| cross_l | 59.7 | 15.8 | 17.8 | 89% | 0 | 77% |
| hook_l | 45.5 | 15.1 | 16.6 | 91% | 0 | 78% |
| sidekick_r | 42.7 | 14.7 | 15.9 | 93% | 0 | 75% |
| roundhouse_r | 30.8 | 13.1 | 14.2 | 93% | 0 | 77% |
| roundhouse_l | 24.9 | 10.6 | 11.7 | 91% | 0 | 81% |
| push_kick_r | 21.0 | 12.1 | 13.7 | 88% | 0 | 75% |
| front_kick | 20.7 | 15.0 | 19.5 | 77% | 0 | 85% |
| double_kick | 14.0 | 8.5 | 9.2 | 92% | 0 | 71% |
| back_kick | 10.5 | 10.8 | 12.2 | 89% | 0 | 71% |

## 核心发现

1. **拳法全面优于腿法**,且内部排序稳定:jab > body_jab > backfist > hook_r > cross > hook_l;
  腿法最优 sidekick(42.7)仅为 jab 的 31%。排序在 100/300upd 两批间保持,是稳健测量事实。
2. **转化率 77-95% 全域偏高**——与测量设计一致:冻结靶不防守只移动面向,高转化是
  靶子测量的定义性特征,不作对抗性外推(SKILL_ADAPTER §0 边界)。
3. **击倒/摔倒通道全域为零**:tracker 鲁棒 + 靶训练有素,r_down=20 在靶子测量中从未兑现,
  收入全部来自命中层定价。knockdown 定价在该测量层级实际上是死通道——记录为协议事实。
4. **攻击密度近饱和**:jab 49.6 次出手/250 macros,lock_frac 79%——策略接近"连续出手"极限,
  whiff 无罚的设计下攻击通胀是理性策略。解读 income 时须注意这是密度×单价联合效果。
5. **front_kick 反 signature**:最高 lock%(85%)但最低转化(77%)——执行多而命中率低,
  该技能的原子结构(直腿前蹬)在散射点跟踪下执行质量差,是设计想要暴露的执行缺陷信号。
6. **300upd 曲线仍未收敛**(half→final 增量 +4~+31)——跨 tracker 比较在固定预算下仍然
  可比,但绝对读数是下界。是否再扩预算留待跨 tracker 矩阵后裁决。

## 诚实性验证记录

- 接触力幅诊断(jab):窗口内超阈接触 mean 61N/p50 37N/p90 138N/max 673N,
  蹭碰区(10-30N)34%,实打击(>100N)14%——非退化 threshold-farming。
- 视觉审查(jab + roundhouse_r):真实贴近、正面交战、动作可辨,无物理 exploiting。
- eval 方法论:连续累计 + per-episode 换算为近似口径;income_per_macro 为免歧义原始速率
  (MATRIX.json 中并存)。


## 附录 A:omnixtreme 双零异常诊断(已结案)

xt 矩阵中 omnixtreme 的 roundhouse_r/hook_r 双零曾标记为待排查异常。
诊断链:
1. 训练日志:lock_frac 从探索期 5-8% 塌缩至 ~0%——习得性回避,非装载失败;
   (对照 jab_r 正常上升 7%→56%);
2. 开环跟踪探针(强制入窗,64 envs,无对手):
   supermimic 对照 atom 窗口最低 root 高度 0.74,摔倒率 0%;
   omnixtreme atom 窗口最低 root 高度 0.52(逼近 0.45 摔倒阈值),摔倒率 100%;
3. 结论:omnixtreme 物理上无法以战斗质量执行 roundhouse/hook 类剧烈
   全身技能——每次出手必摔,理性策略学会永不执行。双零是**正确的测量读数**,
   不是 instrument artifact。技能内方差(roundhouse 跨 tracker 0~35.4)
   由此确认是 tracker 能力的真实区分度。
