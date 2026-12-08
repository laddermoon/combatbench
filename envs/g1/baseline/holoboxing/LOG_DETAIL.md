# HoloBoxing 迁移 LOG_DETAIL

## [2026-12-08 15:50] 依赖准备

**Why:** mjlab venv 需要 CUDA 可用的 onnxruntime 推理两个 ONNX。

**Command:** `uv pip install onnxruntime-gpu`（先装了 1.32.0）

**Result:** 1.32.0 需要 CUDA 13（libcublasLt.so.13），本机驱动 CUDA 12.x 加载失败。

**Next:** 换装 1.22.0（与 holoboxing venv 同款），CUDA provider 验证通过。

## [2026-12-08 15:55] 接口事实核对

**Why:** 迁移链路的每个数值语义必须与部署方逐位一致，先核对再写码。

**Result:** 关键事实：
- 下位 ONNX 关节顺序是交错 L/R（`left_hip_pitch,right_hip_pitch,waist_yaw,...`），
  非 scene 的左分组顺序；用 `articulation_to_model`/`model_to_articulation` 名称映射
- 下位 proprio 用 ONNX 元数据 default_joint_pos（数值是带噪声版本 -0.313 等，
  非 keyframe 标称 -0.312），last_action 也在模型顺序
- 上位 obs：`raw_self` = omega_b(3)+cur45+vel15+prev45 = 108/帧，10 帧历史
  在 reframe_c 中转到当前 heading 系；对手 15 维在完整 pelvis 体系——
  与 obs152 的对手 keypoint 定义逐字一致
- reference 高度槽 = pelvis 世界 z；`to_targets` 校验固定槽 1e-6
- KV cache 32 步归零；action 输出在模型顺序，`target = onnx_default + onnx_scale*action`

**Next:** 发现 holoboxing 运行时模块（representation/reference/policy_output/
link_observation）在 mjlab venv 可直接 import——决定复用而非重写。

## [2026-12-08 16:05] 链路实现 + 单步烟雾测试

**Why:** 先验证端到端数值通路再跑赛局。

**Result:** 首跑两处修复：(1) env.reset() 返回 (obs, info) tuple；
(2) run_competitor 依赖 profiling session（verify_cuda_execution 读 profile
文件失败），绕过改为直接 session.run。之后 5 步链式推理全部 finite，
action absmax ~3-4（raw 空间，scale 0.35-0.55）。

## [2026-12-08 16:09] Spike：vs ZeroPolicy

**Result:** 30s 打满。视频：红方 t=1s 站立动态拳击姿态；蓝方（零动作）
~2s 瘫倒；红方 2-3s 被绊倒。HP 100:99.35。链路闭环正确性确认。

## [2026-12-08 16:12] Spike：自博弈

**Result:** **双方全程 30s 站立互搏无倒地**，timeout 结束，
hit 593:635，HP 99.56:99.58。抽帧确认抱架/近身换拳/缠抱。
方案 A spike 通过。已记录偏差：clinch 偏多、HP 伤害极低。
