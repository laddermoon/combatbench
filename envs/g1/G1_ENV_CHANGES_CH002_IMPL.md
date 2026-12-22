# G1_ENV_CHANGES_CH002_IMPL —— CH-002 手部碰撞摩擦实施记录

> 对应公告: `G1_ENV_CHANGES.md` CH-002(手部碰撞 condim 1→3)
> 状态: **已完成并生效(2026-12-21)**,commit `4c9a2434`
> 本文是面向实施者/维护者的完整记录:机制事实、改动内容、验证结果、影响边界。

## 0. 目标

让手的碰撞 geom 与任何物体接触时都有摩擦力(与脚同等待遇)。

## 1. 机制事实(实施前实测确认,勿重复调研)

1. **接触 condim 取两者 max**: 手(condim=1) vs 地面/脚(condim=3)的接触
   本来就是 dim=3、有摩擦锥——所以"手 vs 地面/墙/对方的脚"**改动前就已有摩擦**,
   唯一无摩擦的是"手 vs 身体"(对方+自身,双方 condim 均=1)。
2. **摩擦合并规则(MuJoCo 3.11 实测)**:
   - 优先级不同 → **高 priority geom 的摩擦值生效**(脚 prio=1 覆盖地面 prio=0);
   - 优先级相同 → **取元素 max**(手 1.0 vs 墙 0.3 → 1.0)。
   推论:手 geom 保持默认 friction=1.0、priority=0 即可在所有接触面上生效,
   无需像脚一样抬 priority。
3. **mjlab dict 匹配 first-match-wins**: `FULL_COLLISION.condim` 是
   `{脚regex:3, ".*_collision":1}` 的有序 dict,按序取第一个命中的 pattern。
   直接把 hand key append 到末尾会被 `.*_collision` 兜底抢先命中,永不生效——
   **必须前置插入**。这是本实现唯一容易踩的坑。

## 2. 改动内容(commit 4c9a2434)

`mjlab_common/robots.py` 两处:

```
1. 新增 hand_condim(): 读 G1_HAND_CONDIM env var,默认 3
2. make_g1_robot_cfg 内,对每个 dict 形式 condim 的 collision cfg:
     coll.condim = {HAND_CONDIM_KEY: hand_cd, **coll.condim}   # 前置插入!
   HAND_CONDIM_KEY = r"^(left|right)_hand_collision$"
```

- 覆盖范围: skill + combat 两个 env 的全部机器人(共用 make_g1_robot_cfg)。
- 摩擦值、priority、接触几何、condim 之外的参数一律未动。
- 回退通道: `G1_HAND_CONDIM=1` 恢复上游无摩擦行为。

## 3. 验证结果(tests/verify_hand_friction.py,全部通过)

| 检查 | 结果 |
|---|---|
| L1 静态(skill) | 2 个 hand_collision geom condim=3,friction=1.0 |
| L1 静态(combat) | 4 个 hand_collision geom condim=3,friction=1.0 |
| L1 隔离性 | `G1_HAND_CONDIM=1` vs `3` 两次编译,仅 2 个手 geom 的 condim 有差异,其余逐位相同 |
| L2 实测接触 | B 躯干置于 A 手部,120 步捕获 960 个手-身体接触(手-手/手-腕),**全部 dim=3、friction=1.0 生效** |

## 4. 影响边界

**语义变化(仅限手-身体接触)**:
- 命中/擦击的拳带切向拖拽;缠抱/格挡有抓力。方向真实(真实拳套 μ≈0.4-0.8)。
- 自碰撞同样生效(同 spec 内无法只开对手不开自己),通常无害。

**⚠ 已知计量偏移(未量化,L3 对局 A/B 按用户决定跳过)**:
- `damage.py` 按 `contact_force` 总模计量(`norm([法向,切向1,切向2])`),
  擦击的切向摩擦进入读数 → 同类命中的伤害值系统性偏高
  (锥面饱和理论上限 √2×,即 +41%;实际取决于擦击占比)。
- **跨版本对比伤害数据时必须标注 CH-002 前后**;
  正式训练前如需量化,用 `G1_HAND_CONDIM` 双跑冻结专员对局即可补测。

**不变的部分**:
- 手-地面(getup 手撑地):本就有摩擦,零变化;
- 手-墙、手-对方的脚:本就有摩擦,零变化;
- 手部视觉(CH-001 胶囊)与碰撞几何:未动;
- solver 成本:每手接触多 2 个切向行,可忽略;
- tracker:二阶影响(只感知反力)。

## 5. 遗留事项

- [ ] L3 对局 A/B(伤害分布定量漂移)——按用户决定暂缓,旋钮 `G1_HAND_CONDIM` 在位,随时可补。
