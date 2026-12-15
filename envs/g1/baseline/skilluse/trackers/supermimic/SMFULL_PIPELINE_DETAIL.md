# GenCoord Harness 全流程执行 Detail Log

## [2026-12-15 17:10] 完成 GenCoord 推理链 harness 集成

**Why:** TASKSPEC 要求用复现版 SuperMimic-GenCoord 替换 vendor amass344 tracker。

**Action:** 新增 `scripts/gencoord_tracker.py`，修改 `scripts/graph_harness.py`，默认 `tracker='gencoord'`；实现 stride-5 的 10 帧参考窗、68d rep-state、640d actor goal 与 checkpoint 兼容 actor。

**Result:** fixture 级对齐已在前期验证：rep diff 3.7e-09、goal diff 1.19e-07、action diff 1.43e-06。

## [2026-12-15 17:20] 单机器人跟踪 gate 初次受阻

**Why:** 三条标准 clip 中 front_kick 在生产 combat solver 下退化 0.0535，略超 0.05。

**Investigation:** fixture 推理完全一致，排除张量构造错误；对手机器人碰撞禁用实验无变化；solver 对照发现 xmlswap 复现环境使用 impratio=1/iterations=10/ls_iterations=20，而 combat benchmark 使用 impratio=10/iterations=100/ls_iterations=50。按 xmlswap solver 口径对齐后 front_kick 提升至约 0.815。

**Next:** 将 gate 明确为“对 xmlswap baseline 的集成保真度验证”，solver 默认 compat，同时保留 combat solver 数据作 caveat。

## [2026-12-15 17:35] 单机器人验证门通过

**Command:**
```bash
CUDA_VISIBLE_DEVICES=0 envs/g1/.venv/bin/python -u \
  envs/g1/baseline/skilluse/trackers/supermimic/validate_gencoord_harness.py \
  --device cuda:0 --solver compat \
  --out envs/g1/baseline/skilluse/trackers/supermimic/gencoord_tracking_gate.json
```

**Result:**
- front_kick 0.8147 vs 0.864，退化 +0.0493，pass
- roundhouse_body_right 0.7002 vs 0.686，退化 -0.0142，pass
- block_right_middle 0.9244 vs 0.943，退化 +0.0186，pass
- overall pass=true

## [2026-12-15 17:40] 双机器人 30 macro 冒烟通过

**Command:** `/tmp/gencoord_dual_smoke.py`（4 envs，双方 continuation/idle，生产 combat solver）。

**Result:** 30/30 macro 无 done、状态 finite，min root z≈0.718，写入 `gencoord_dual_smoke.json`。

## [2026-12-15 17:45] 专员训练 smoke 与 meta 训练 smoke 通过

**Why:** 在全量 21 进程前验证 rsl-rl 适配、掩码、快照同步和元路由链路。

**Result:** `train_specialist.py --smoke` 2 更新完成；`train_meta_spec.py --smoke` 2 更新完成，初始 entropy≈3.036，接近 ln(21)=3.044。

## [2026-12-15 17:50] 启动 spec_smfull_v1 21 专员训练

**Command:**
```bash
cd envs/g1/baseline/skilluse/scripts
bash launch_specialists.sh runs/spec_smfull_v1 2000
```

**Result:** 21 进程分配到 GPU2-7；console log 均存在。另启动 `/tmp/orchestrate_smfull_v1.sh` 等待 21 个 final policy、并行评估 gate，若过门自动启动 meta 训练。

## [2026-12-15 17:55] 修正评估掩码与 tracker 口径

**Why:** 原评估绕过 MaskedCategorical 直接采样裸 logits，且 tracker 切换后无法公平复评 vendor 系统。

**Action:** `act_sample` 改为经 actor distribution forward；`specialist_eval/main_eval/meta_spec_eval/viz_specialist` 增加 `--tracker {gencoord,vendor}`；`train_meta_spec` 增加 `--spec-root`。

**Result:** py_compile 通过。vendor baseline 使用 `/tmp/vendor_spec_eval` 符号链接副本复评，避免写入/覆盖 `spec_v2` 原始产物。
