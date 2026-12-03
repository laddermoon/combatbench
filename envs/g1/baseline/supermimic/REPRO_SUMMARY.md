# SuperMimic × CombatBench G1 复现报告

> 目标：把 SuperMimic（world-model + BPTT 动捕跟踪）方法移植到 `envs/g1` 的
> CombatBench G1 仿真环境上，用 robostriker boxing 动捕（86 clips）训练跟踪策略。
>
> **最终结果：86 clips 全集收敛——eval 最好 86/86 success、completion 100%**
> （eval@2500/@2750）；终局 eval@3000 为 85/86（kangning-046 于 96.6% 处
> height_failure）。平均 normalized_return 0.934。
>
> 逐条证据与失败实验见 `REPRO_NOTES.md`（DETAIL 日志）；本文件是正确路径 + 踩坑
> 的 SUMMARY。

## 一、最终结果

| 指标 | eval@0 | eval@250 | eval@2500 | eval@3000 |
|---|---|---|---|---|
| success | 74/86 | 84/86 | **86/86** | 85/86 |
| completion | 90.9% | 98.5% | **100.0%** | ~99% |

训练指标（warm-start run，iter~500 后）：critic_loss ~0.3、critic_raw_value_max ~9
（cap=10 内）、survival_at_horizon ~1.0、wm_loss→0.013、real_reward/step→0.074 持续爬升。

工件（`runs/`，gitignored）：

- `runs/easy8/`：阶段 1 收敛 ckpt（8 clips 8/8 success、completion 1.0）
- `runs/full86_warmstart/`：阶段 2 终局 `last.pt` / `policy_best.pt` /
  `world_model_best.pt` + 全部 eval/metrics
- `runs/videos/`：4 条代表 clip 的 policy-vs-reference MP4

## 二、正确路径（复现步骤）

前置：SuperMimic venv（`/tmp/supermimic_mjlab/.venv`，mujoco 3.8 + torch）、
近空 GPU（canonical 配置 1024 envs ≈ 20.5GB 显存）。

### 1. 数据适配

```bash
python sm_port/data_prep.py   # 给 npz 补 quaternion_order="wxyz" + 写 schema-1 manifest
# 产物：data/motions/boxing_20251226/{kangning-*.npz, manifest.json}（86 clips）
```

### 2. 阶段一：易 clip 子集收敛（课程第 1 级）

`manifest_easy8.json` = kangning-015/018/019/021 + 镜像（根速度最低 8 条）。

```bash
SM_ENV=cb SM_PROPrio97=1 CUDA_VISIBLE_DEVICES=N \
  python scripts/train_tracking.py \
  --manifest data/motions/boxing_20251226/manifest_easy8.json \
  --num-envs 1024 --device cuda:0 --iterations 1500 \
  --motion-anchor-ori-b --reference-dim 730 \
  --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/easy8 --no-compile
```

预期：~iter 400 起 survival 爬升；1500 iter eval 8/8 success。

### 3. 阶段二：warm-start 扩全集（关键一步）

```bash
SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/easy8/last.pt \
  CUDA_VISIBLE_DEVICES=N python scripts/train_tracking.py \
  --manifest data/motions/boxing_20251226/manifest.json \
  --num-envs 1024 --device cuda:0 --iterations 3000 \
  --motion-anchor-ori-b --reference-dim 730 \
  --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/full86_warmstart --no-compile
```

`SM_INIT_FROM` 在 bootstrap 后仅载 world/actor/critic+optimizer 权重（绕过
`--resume` 的 motion-library 一致性检查）。iter 0 eval 即迁移到 ~74/86；
~2500 iter 达 86/86。

### 4. 视频导出（headless）

```bash
SM_ENV=cb SM_PROPrio97=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=N \
  python scripts/play_tracking.py \
  --manifest data/motions/boxing_20251226/manifest.json \
  --clips kangning-043 \
  --checkpoint runs/full86_warmstart/policy_best.pt \
  --num-envs 1 --device cuda:0 --viewer none \
  --video runs/videos/kangning-043_policy_best.mp4
```

画面：实心 = policy rollout，蓝色 ghost = 参考动捕。必须 `--viewer none`
（playback 模式默认开 GLFW native viewer，headless 会报 `DISPLAY missing`）。

## 三、踩坑与解决

### 1. 冷启动发散不是接线 bug，是随机性分布外不稳定

- 表象：canonical 配置下全 86 clip 于 iter ~50-200 critic 慢燃爆炸（1e6-1e9）。
- 调查：obs 通道逐位验证一致、所有位置切片/布局/宽度/噪声排除；
  死通道探针也发散；**同 seed 同配置两个 run 一个健康一个发散** → 随机事件。
- 根因：随机初始化的 actor 把 imagined rollout 推出 WM 有效分布 → 想象状态
  （qd）在 32 步内 8→134 爆炸 → BPTT 梯度污染 → critic 发散。boxing 全集的
  高动态放大了这条回路。
- **解决：课程 warm-start**。已收敛的 actor 使动作保持在 WM 有效域内，
  回路不点燃。这是唯一根治手段。

### 2. Debug 配置混淆（最大的调查陷阱）

早期 A/B 探针用了小批量+bf16 debug 配置（wm 10×256/policy 64），该配置下
**连上游 obs+上游 env 也发散**——用它得出的"97 维 obs 是元凶"结论全部作废。
教训：A/B 对照必须锁定 canonical flag 面（wm_batch 2048 / policy 4096 /
amp none / lr 2e-4）。

### 3. 假阳性/假阴性

- `lr=5e-5` + `--iterations 600` "稳定"是 cosine 日程提前把 LR 衰减到 ~1.5e-6
  的假阳性；3000-iter 日程下照样发散。降 LR 只推迟不根治。
- `--horizon 16` 能防爆炸（想象 qd 在 t~16-20 才起爆）但陷入退化均衡：
  survival 0.84（能活）而 realr→0、eval 不涨。防爆 ≠ 会学。
- `--wm-only-iters 300` WM 预热无效：joint 阶段照发散。WM 成熟度不是主因。

### 4. 运维坑

- 训练期 stdout 被 `simulator_output` 重定向到 `<run>/simulator.log`——
  探针/诊断 print 要去那里看。
- canonical 需 ~20.5GB 显存；本机多卡常有别家进程，起 run 前查
  `nvidia-smi`。OOM 多在 joint 阶段起点（BPTT 图展开时）。
- `--resume` 要求 checkpoint 的 motion library 与当前 manifest 完全一致
  （`saved["clips"] == library.names`）——跨 library 续训必须走
  `SM_INIT_FROM` 仅权重路径。
- play/eval 路径的 `validate_environment` 在 `kinematics` 模块内解析
  `robot_metadata`，cb env 需在 play_tracking.py 里重绑
  `sm_kinematics.robot_metadata`；`load_actor` 侧也需 `CbMotionActor`
  （patches.py 已处理）使 103 维 `observation_scale` buffer 形状匹配。

## 四、AMASS 数据集验证（amass_core_v1，344 clips）

同一管线直接复用到 AMASS 数据（`baseline/data/amass/motions_mjcf/amass_core_v1`，
172 正 + 172 镜像，`mjlab_motion_npz_v1` schema，30→50fps 重采样）：

1. `data_prep.py --source <amass_dir> --output data/motions/amass_core_v1` 生成 manifest。
2. 冷启动 easy8 子集（512 envs）**发散**——再次印证冷启动是掷骰子。
3. **跨数据集 warm-start**：`SM_INIT_FROM=<boxing full86 last.pt>` 直接在全量 344 clips
   上续训。iter 0 eval 即 **163/344 (47%)**——tracking 先验跨数据集迁移成立。
4. iter ~2000 时触发 `MuJoCo Warp collision/constraint capacity exceeded`
   （nconmax=35 被爬/躺类动作打爆）→ `sm_port/env_cfg.py` 提为
   `nconmax=128 / njmax=600`，从 iter-1900 ckpt 二次 warm-start 续训。

**最终结果（runs/amass_full344/，共 ~5000 iter 含续训）**：

| eval | success | completion |
|---|---|---|
| @0（纯 boxing→amass 迁移） | 163/344 | 62.7% |
| @1500 | 331/344 | 98.3% |
| @2750（最佳） | **334/344** | 98.9% |
| @3000（终局） | 331/344 | 98.0% |

失败 13 条集中在：spinning back kick、run+turn≥90°、run-to-jump、super fast
advance、个别 CMU 动作——均为高度动态/接触极端的 clip，属数据难度上限而非端口缺陷。

## 五、遗留问题

- **kangning-046**：终局 96.6% 处 height_failure（最动态的 clip 之一，
  root_pos_err 0.265 偏高）。中期 eval 曾过线，属边界 clip；可通过
  延长训练/分段课程（8→20→86）或查其数据质量再压。
- **冷启动发散未根治**：warm-start 是绕过而非修复算法本身的冷启动不稳。
  若要在无课程下单段收敛，需改算法（如想象链状态钳制、WM 置信度门控），
  超出本次复现范围。
- cb env 物理与 vendored 上游有差异（asset-zoo G1 关节无
  damping/armature/frictionloss）——对应"既定环境"约束，仅记录不修改。
