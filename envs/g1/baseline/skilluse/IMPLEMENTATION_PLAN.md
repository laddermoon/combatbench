# Skilluse Motion-Graph Baseline 实施计划

> 起源: `bootstrip.md`(用户想法) —— 训练好的动捕 tracker + 帧级动作库,
> 高层策略每步选择"定位到哪一帧",先验矩阵给转移概率,条件转移矩阵可训练。
> 本质: motion graph + learned motion matching。

## 已确认的前置资产(2026-12-09 侦察)

| 资产 | 位置 | 状态 |
|---|---|---|
| dense motion tracker | `supermimic/runs/` checkpoints | 86/86 clips 100% completion, return 0.9351 |
| 参考格式 | `root_joint_73_v1` schema, 10帧×73=730 维 | 已验证 |
| tracker 接口 | `policy(history, reference)`, reference 730 维 | eval_cpose.py |
| 动作库数据 | `data/robostriker/motions_mjcf/boxing_20251226/` 86 clips(43正+43镜像) | mjlab_motion_npz_v1 格式 |
| 仿真环境 | MJLab G1 skill env(97 维本体观测冻结 spec) | validated |
| CPose 变体 | cpose_c1 0.9173 | 备选意图接口,本方案不直接用 |

## 核心设计决策

1. **全局帧表**: frame_id = clip_id * MAXLEN + frame_idx(或扁平索引)。所有 clip 帧统一编号
2. **参考构造**: 给定当前帧指针,从帧库取 10 帧窗口组装 730 维 dense reference。
   帧指针跳转时窗口从新位置续取 —— 这就是"重新定位"的机制
3. **决策频率**: v0 每步都选(与 bootstrip 一致),用转移成本抑抖动;若抖动严重再降频
4. **动作空间**: N 帧离散选择,经先验 mask/偏置。初版库规模目标 1000-2500 帧(去重后)
5. **先验矩阵**: v0 启发式(同clip下一帧主导+动态近邻分概率);
   v1 用 tracker 离线实测转移误差构建(数据驱动)
6. **抖动抑制**: 非"下一帧"选择加转移成本惩罚

## 阶段划分

- **P0 帧库基建**: 帧表构建、schema 理解、去重过滤、参考窗口组装器
- **P1 物理闭环验证(最高风险先打)**: 脚本化帧跳转 + dense tracker 闭环,
  量化跳帧 vs 顺序播放的跟踪误差 —— 不通过则调整帧库密度/相似度定义
- **P2 转移矩阵测量**: 批量 rollout 测候选帧对的真实转移误差,建数据驱动先验
- **P3 高层 RL**: PPO + 先验偏置的帧选择,combat 环境

## 与 RoboStriker/X-Box 线的关系(存档结论)

X-Box 是语义命令级控制(17 命令整段播放);本方案是帧级控制,严格超集。
Isaac 线的 root-centric 重锚定经验直接适用(参照 xbox_repro 实现)。
