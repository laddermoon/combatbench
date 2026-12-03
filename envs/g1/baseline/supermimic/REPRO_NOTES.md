# SuperMimic 复现调查笔记（envs/g1 + robostriker 动捕）

> 状态：复现基座完成；全量 86 clip 上的 critic 慢燃发散调查完成——**结论是数据难度
> 引发的随机性发散，不是端口接线 bug**。easy8 子集上用户目标配置（cb env + 97 维 obs）
> 正常学习。

## 已完成

- **数据适配**：`sm_port/data_prep.py` 把 robostriker `mjlab_motion_npz_v1` npz 补
  `quaternion_order="wxyz"` 并写 schema-1 manifest（`data/motions/boxing_20251226/`，
  86 clips = 43 正 + 43 镜像）。joint/body 名集与 mjlab G1 完全兼容。
- **环境端口**：`sm_port/` 全模块级注入（不动 submodule）：
  - `env_cfg.py`：`make_g1_env_cfg()` 包 mjlab tracking cfg、剥管理器项/push_robot。
  - `proprio.py`：97 维本体观测函数（CombatBench 冻结 spec：lin_vel3, ang3, grav3,
    q_rel29, qd29, prev_act29, height1；+6 维 anchor 参考 → 103）。
  - `metadata.py`：asset-zoo G1 的 FK metadata（vendored XML 的 FK 序不能用于 mjlab 机器人）。
  - `patches.py`：`apply_patches(proprio97, env)` 注入 env/kinematics `observe`、
    `RobotLayout.observation_dim`、noise、`CbMotionActor`；`SM_OBS_PROBE` 探针开关。
  - `imagination_fix.py`：`imagine` 修正拷贝——`first_action` 按 spec 布局 [67:96]
    切片（上游注释要求 actions-last，97 spec 把 height/anchor 放其后）。
- **冒烟**：86 clips 加载 → env 建 → WM 训练 → BPTT 想象 → eval → ckpt 全通；
  观测语义快检正常（gravity≈-z、height 0.71m）。

## 发散调查（核心发现）

### 表象

canonical 配置（wm_batch 2048/policy 4096/amp none/lr 2e-4）下 86-clip boxing 全集：
iter ~50-200 起 critic_loss 慢燃爆炸（1e6-1e9），V(raw) 超 cap=10 数十倍至上千倍，
imagined qd 在 32 步内 8→134 爆炸（action 有界 ~3.5），之后系统进入"退化均衡"
（r1 跑满 8700 iter：survival ~0.5 但 eval completion 卡 3-6%、0/86 success——
不 NaN 但策略学不动）。

### 两次结论修正（重要，避免重蹈）

1. **ab4* 探针矩阵作废**：所有"上游 env + 我们 obs"探针跑的是 debug 配置
   （wm_batch 256/policy 64/amp **bf16**）——该配置本身就不稳：上游 obs 在同配置
   下照样发散（vmax~103）。debug 配置下一切探针证据无效。
2. **上游 obs 复制实验也发散**：canonical 配置、seed 0 重跑上游 obs（upord 探针
   同期）于 iter~60 发散（vmax~1200）——与 ab2（cuda:2 同配置 600 iter 有界 ~13）
   结局不同。**发散是 GPU 非确定性执行下的随机事件，非确定性因果。**

### 修正后证据矩阵（canonical，upstream env，seed 0，~300 iter）

| obs | 结果 | vmax 峰值 |
|---|---|---|
| upstream 99（ab2，cuda:2） | 有界（600 iter） | ~13，末期缓升 |
| upstream 99（replica，cuda:0） | 发散 @~60 | ~1260 |
| 97 spec 真内容 | 发散 @~57 | ~3900 |
| 97 spec 死通道(zero) | 发散 @~89 | ~530 |
| 上游序 真内容 | 发散 @~105 | ~215 |
| 上游序 死通道 | 发散 @~75 | ~1500 |

所有 103 维变体都发散 + 上游 obs 也会发散 → **不能归因于接线 bug**；
数值对比确认重叠通道逐位一致（diff 0），且位置性消费者全部审计干净
（first_action 已修；obs 不进 critic/WM 输入、reward/termination 只读 state）。

### 机制判断

boxing 全集（快速、接触密集、vmax 到 1.45m/s）上 WM+BPTT 训练**本就亚稳**：
想象链一旦漂移，qd 通道归一化输入放大 actor 过激 → WM 更漂 → critic 特征爆炸，
发散时点是混沌的。我们的 97 维 obs 给的额外信息（lin_vel/height）可能加速该过程
（4/4 发散 vs 上游 1/2），但非决定性因果。**cb env 另有真实物理差异**：mjlab
asset-zoo G1 关节无 damping/armature/frictionloss（vendored RoboJuDo-Plus XML 为
0.001/0.01/0.1）——耗散为零 → 动力学更振荡，对应 ab3（cb env + 上游 obs）的慢性
劣化（wml 0.18→0.35，realr 减半）。

## easy8 验证（决定性正向信号）

`manifest_easy8.json`：4 个最稳 clip + 镜像（kangning-015/018/019/021，
根 vmax 0.37-0.55）。canonical 配置、cb env + 97 维 obs（用户目标配置）：

- iter 333：critic 有界（vmax~10）、survival_at_horizon 0.24→0.72 爬升、
  wml 5.6→0.20、eval completion 0.086→**0.150** 爬升。

**端口正确性确认**；剩余问题是全集规模下的训练稳定性。

## 调试运维备忘

- `simulator_output` 上下文把 `train_iteration` 期间 stdout 重定向到
  `<run>/simulator.log`——训练侧 print/探针要去那里看，主 log 看不到。
- canonical 配置显存 ~20.5GB（1024 envs），需要近空 GPU；本机多卡常有余量
  不足的外来进程，起 run 前查 `nvidia-smi`。
- `--no-compile` 必须：dynamo 与 mjlab 不兼容（trace 报错）。
- debug 标志：`SM_DEBUG_IMAGINE=1`（imagine 逐步幅值探针）、
  `SM_OBS_PROBE={zeroed,clamped,upstream_order,upstream_order_zeroed}`、
  `SM_PROPrio97={0,1}`、`SM_ENV={cb,upstream}`。

## 下一步候选（全集稳定化）

- `--wm-only-iters` 加长 WM 预热 / `--learning-rate 1e-4` / `--horizon 16`。
- clip 难度课程：先 easy 子集收敛后 `--resume` 扩全集。
- cb env 关节阻尼对齐（偏离"用 g1 既定环境"约束，需用户确认）。
