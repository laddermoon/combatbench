# EXP006: 全技能扫描——supermimic×supermimic × 11 技能

## 目的

锁定唯一已验证 tracker(supermimic),把 baseline 协议铺满全部技能,
产出**技能间横向可比的第一张地图**:哪些技能攻击上限高/低、均衡形态
是否随技能类型变化(clinch 是否踢系特有)、拳系 vs 踢系结构差异。
也是 assay 从单技能验证走向多技能矩阵的第一步。

## 配置

- 协议与 roundhouse 基线全同: 16gen×50upd, 16macro×1024env, seed 0,
  supermimic×supermimic;
- 技能(11): 踢系 double_kick/push_kick/front_kick/sidekick/back_kick/roundhouse_left,
  拳系 backfist/body_jab/jab_e2/hook_left/hook_right;
  已排除: roundhouse_right(基线已有) + cross_left(EXP004 已训,产物复用);
- 调度: `skill_sweep_scheduler.py`,7 GPU 槽位共享单卡,spec 自动 materialize;
- 状态: `/data1/dev/combatbench_v3/skillsweep/status.json`,ETA ~3.5h(11/7≈2轮)。

## 判读预警(先验登记)

1. **拳系 5 个技能的计分失灵已知**(EXP004: HIT_FORCE_N 按踢标定)。
   拳系收入读数会系统性偏低甚至趋零——这不是技能弱,是测量盲区。
   横向对比只在**拳系内部**有效(同标定),拳 vs 踢比较在计分修复前无效;
2. 踢系内部对比完全有效;roundhouse_left vs right 是天然的左右对称性检验;
3. 关注均衡形态差异: 拳系贴身是甜区(与踢相反),若 defender 在拳系
   进化出拉距离而非贴靠,则证明 clinch meta 是技能特异的。

## 结果表(待填)

| skill | income | exec | hit | core | d_mean | 备注 |
|---|---|---|---|---|---|---|
| (11 行待填) | | | | | | |
