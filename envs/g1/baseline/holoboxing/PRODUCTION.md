# HoloBoxing 迁移策略的生产过程

本文档描述 `submission/` 中提交策略的完整生产链路：从论文复现到零训练包装迁移。

## 总览

```
InterHuman/RoboStriker mocap ──┐
                               ├─► [阶段0] 数据准备+retarget（HoloRetarget）
SMPL-H neutral 模型 ───────────┘            │
                                            ▼
                              [阶段1] AMP prior 训练（17s）
                                            │
                              [阶段2] imitation SL（12s）
                                            ▼
                              [阶段3] warmup 32 updates（203s）
                                            │
                              [阶段4] selfplay RL 640 updates（~750s）
                                            ▼
                        boxing-long.onnx（上位策略，2.36MB）
                                            │
        ┌───────────────────────────────────┘
        ▼
[阶段5] 迁移适配（零训练，本目录）──► submission/（合同批量策略）
```

阶段 0–4 在 `/data1/mono/things/combatbench-research/learn/reproduce/holoboxing/`
完成（详见该目录 RESULTS.md / LOG_DETAIL.md / TRANSFER_G1_MJLAB_EVAL.md）。

## 阶段 0–4：HoloBoxing 论文复现（摘要)

- 论文附录 A 数据精确复刻：RoboStriker 12 组 + InterHuman boxing 标注子集，
  经 HoloRetarget 重定向到 G1 29DoF；SMPL-H neutral 替代 SMPL neutral
  （fidelity 偏差账已记录）
- prior validation reconstruction 0.0478
- selfplay 延长至 640 updates（超出论文 7min 预算，已记偏差账）：
  进攻行为在 ~300+ updates 涌现（`strike_reward` 0.026）
- 产物：`runs/paper/boxing-long.onnx`（上位，输入 obs[1,1097] 输出
  target_pose[1,225]）；下位为冻结 HoloMotion V2 `model_10500.onnx`（1.6GB）
- 原生验证：自博弈 KO 1007:2；vs RoboStriker KO 胜 1002:2（消耗流风格）

## 阶段 5：零训练迁移（方案 A）

### 5.1 迁移可行性前提（TRANSFER_G1_MJLAB_EVAL.md 实测验证）

- 两侧 PD 增益逐关节组完全一致（同源 Unitree 电机参数）
- 两 XML 运动学 FK 误差 ≤0.5cm；关节名/顺序一致
- mjlab 动作 `target = raw·scale + default` 可代数求逆

### 5.2 观测重建（obs152 → obs1097）

上位策略训练时输入：10 帧历史自身 5 关键点状态（heading 系）+ 对手 5 关键点
（pelvis 体系）+ 剩余秒数 + 分差。mjlab obs152 不含绝对位置/航向，重建方法：

1. **姿态估计**：重力投影给精确俯仰/滚转；yaw 积分
   `yaw_rate = dot(-grav_b, ang_vel_b)`（该量是世界 z 分量，对 yaw 误差不变）。
   内部世界系的常数旋转误差在所有相对量中消去，不影响策略输入。
2. **自身关键点**：关节角（`joint_pos_rel + default`）+ 估计根状态 →
   MuJoCo FK（vendored `assets/g1.xml`）→ 5 关键点位置/旋转/速度，
   速度公式逐字复制部署侧 `cvel[3:] + ω × (pos − subtree_com[root])`。
3. **对手关键点**：直接用 obs152 的 pelvis 体系相对位置，
   torso→pelvis、hand→wrist、foot→ankle 映射
   （手部 ≤11cm 碰撞偏移近似，迁移主要近似源）。
4. **比赛状态**：剩余秒数 = `remaining_time_norm × 30`；分差 =
   `(hp_self_norm − hp_opp_norm) × 10`（标定系数，非标量真值）。
5. **10 帧历史**：策略内部缓冲，reset 时首帧重复 ×10（与部署一致）。

### 5.3 推理链

```
obs152 → [5.2 重建] → obs1097
       → 上位 ONNX → target_pose225（sanitize: 非有限分量置零/单位轴）
       → reference655 解码（模板固定槽校验，pelvis 系→内部世界系）
       → 下位 obs1378 构造（14 连杆局部姿态 + 5 帧未来参考 + 误差项
         + proprio：重力/角速度/关节角/速度/上一动作）
       → 下位 ONNX（KV cache 32 步归零，batch-1 逐行推理）
       → action（模型关节序）→ target = onnx_default + onnx_scale·action
       → 重排 scene 序 → raw = (target − default_mjlab)/scale_mjlab
```

关节顺序坑：下位 ONNX 内部为交错 L/R 序（元数据 joint_names），
与 scene 左分组序之间按名称映射；proprio 的 default 也是 ONNX 元数据
里的数值（与 keyframe 标称值有 ~1e-3 量级差异），必须用元数据值。

### 5.4 提交打包（submission/）

- 合同接口：`infer_batch(obs(B,152), reset(B,)) -> (B,29)` +
  `reset_seed(seed)`；逐行独立状态机（行隔离/确定性验收 PASS）
- 依赖 vendoring：`vendor/` 内含 holoboxing/holomotion 运行时纯 Python
  模块（representation/reference/sanitize/link packing），部署算术逐位一致
- 资产：upper.onnx 2.36MB、lower.onnx 1.6GB、g1.xml + meshes 19MB
- 外部依赖假设：onnxruntime-gpu、mujoco、torch、scipy 在评测环境可用
  （合同 §8.1 评测环境清单未定，此为待关闭项）

### 5.5 验收结果

| 验收项 | 结果 |
|---|---|
| 接口形状/dtype | PASS（B=1/7 前向有限） |
| 确定性 | PASS（两实例同输入逐位一致） |
| 行隔离 | PASS（solo vs 嵌入 batch 逐位一致） |
| 数值冒烟 | PASS |
| **zip 尺寸 ≤256MB** | **FAIL：1.67GB（下位 ONNX 1.6GB）** |
| 推理性能（B=1024 ≤5ms） | 未测，逐行推理不可能达标 |

**尺寸/性能偏差是本次 dogfood 的核心合同反馈**：
SOTA 运动追踪下位控制器（HoloMotion V2 transformer）体积 1.6GB、
且计算量不支持 5ms 内逐行跑 1024 行。建议合同演进方向：
(1) 大资产白名单/外部资产申报机制；(2) 性能预算按策略架构分级；
(3) 或平台侧支持 batch 化 ONNX 推理（需导出动态 batch 模型）。

### 5.6 实战验证

- spike 自博弈：双方全程 30s 站立互搏无倒地（`runs/spike_selfmatch/round.mp4`）
- 提交包装版平台 runner 自博弈：`runs/submission_selfmatch/round.mp4`
- 已知行为偏差：clinch 偏多、HP 伤害极低（mjlab HP 口径差异）
