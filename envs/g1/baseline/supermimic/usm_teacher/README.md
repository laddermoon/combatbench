# UniSuperMimic Teacher Pipeline

第一阶段 CPose 蒸馏的 teacher 生产线：用 UniSuperMimic 在本地 combat 动作库上
自训 dense 全身跟踪器。2026-12-09 首次跑通。

## 资产位置

- 工作区：`/data1/dev/unisupermimic_ws/`（GPU server cvpr1，不入库）
  - `Uni-SuperMimic/` — 上游仓库 clone + uv 环境（torch 降级为 2.8.0+cu126，见坑 1）
  - `data/csv/amass_core/` — 344 clips（combat-core 172 base + 172 mirror）
  - `data/csv/boxing/` — 86 clips（robostriker 拳击）
  - `Uni-SuperMimic/runs/combat_full_001/` — 首次完整训练产出
- 本目录：`npz_to_usm_csv.py` — mjlab_motion_npz_v1 → UniSuperMimic CSV 转换器

## 正确路径（复现）

```bash
# 1. 转换数据（50Hz npz → 36 列 CSV：root xyz + quat xyzw + 29 joints in G1_JOINT_NAMES 序）
python3 npz_to_usm_csv.py <in.npz> <out.csv>   # 支持批量，见脚本尾部

# 2. 训练（430 clips 的 motion_files list 约 35KB，可直接作为单个 hydra 参数传入）
cd /data1/dev/unisupermimic_ws/Uni-SuperMimic
CUDA_VISIBLE_DEVICES=<N> uv run --no-sync unisupermimic-train \
  "env.commands.motion.motion_files=[<逗号分隔的绝对路径列表>]" \
  env.commands.motion.src_fps=50.0 \
  training.log_dir=runs/<name>
# 8000 iterations，4090 约 18.7 分钟（含一次性编译 ~4min）

# 3. 全库确定性评测（自动评所有 checkpoint）
CUDA_VISIBLE_DEVICES=<N> uv run --no-sync unisupermimic-eval --run_dir runs/<name>
# 每次约 40s/checkpoint；成功阈值 0.82 norm return
```

## 首次训练结果（combat_full_001，430 clips / 1.1h combat 数据）

| iter | norm return | failed/total |
|---|---|---|
| 2000 | 0.7588 | 28/430 |
| 4000 | 0.7928 | 24/430 |
| 6000 | 0.8000 | 18/430 |
| 8000 | **0.8081** | **18/430** |

- **全部 86 条拳击 clip 跟踪成功**；失败 18 条全部是极端动态动作：
  武术套路/卡波耶拉踢/跑跳腾空类（accad run_to_jump/leap、cmu 剧烈运动）。
- 6000→8000 收益递减（+0.008），已收敛；数据规模（1.1h vs BONES-SEED 262h）
  是质量上限的主因，扩 AMASS retarget 是后续升级路径。
- teacher checkpoint：`runs/combat_full_001/last.pt`（EMA policy 在 checkpoint["models"]["policy"]）

## 坑

1. **CUDA driver 12.4 vs torch 2.14+cu130**：uv 默认解析的 torch 太新，CUDA 初始化
   失败退化为 cpu，mjwarp 直接拒绝运行。修复：
   `uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126`
   （与 combatbench 主环境同版本，实证可用）。之后所有 `uv run` 必须加 `--no-sync`，
   否则 uv 会按 lock 把 torch 换回去。
2. **src_fps 必须显式覆盖**：本地 npz 是 50Hz，配置默认 30——不改会以错误时基
   重采样。用 `env.commands.motion.src_fps=50.0`。
3. 首次运行 world model 编译（torch.compile）一次性 ~4min，后续有缓存。
4. HF 资产下载走直连即可（huggingface.co 未被完全阻断时）；若失败设
   `https_proxy=http://192.168.16.76:18000`。

## 已知限制 / 后续

- teacher 训练在 UniSuperMimic 原生 mjwarp 动力学，**不等于 combat/skill-env 精确
  动力学**——蒸馏前需在 skill env 里验证或做动力学对齐（bootstrip 评审风险 2）。
- 评测指标是 dense 全身跟踪的 norm return，与 CPose 约束子空间的跟随质量不同；
  后者评测工具待建。
- BONES-SEED（288h）因 license 资格未确认暂缓；AMASS 全库（33,610 clips 已在本地
  `mocap/amass`）自扩 retarget 是零摩擦规模化路径。
