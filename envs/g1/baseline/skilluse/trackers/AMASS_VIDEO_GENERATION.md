# AMASS tracker 对比视频生成说明

> 对应产物：`/data1/dev/tracker_scout/amass_tracker_eval/videos/`  
> 指标表：`/data1/dev/tracker_scout/amass_tracker_eval/SUMMARY.md`  
> CSV：`/data1/dev/tracker_scout/amass_tracker_eval/summary.csv`  
> 浏览器索引：`/data1/dev/tracker_scout/amass_tracker_eval/index.html`

本文说明这批“每个 tracker 跟踪 40 个 AMASS padded skill clips”的视频是如何生成的，以及对应代码位置。

## 1. 输入数据

输入是 CombatBench 已经预处理好的 40 个 padded AMASS/ACCAD 技能片段：

```text
/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf/padded_clips/*.npz
```

这些 npz 是 `mjlab_motion_npz_v1` 风格数据，主要包含：

- `joint_pos` / `joint_vel`：29 个 G1 关节，50Hz
- `body_pos_w` / `body_quat_w`：身体 link 世界位姿，四元数 wxyz
- `body_lin_vel_w` / `body_ang_vel_w`
- `joint_names` / `body_names` / `fps` / `quaternion_order`

所谓 padded，是指 clip 尾部有少量保持帧，方便 tracker/harness 在 clip 末端做参考窗 clamp。

## 2. 两条生成路径

这批视频不是全部用同一条 pipeline 生成的，而是分两类：

### A. MotionChallenge tensor-ready tracker：24 个 video sets

绝大多数 tracker 使用 pinned MotionChallenge MJWarp tensor adapter rollout，然后把 rollout trace 渲染成左右对比视频。

覆盖例如：

- SONIC original / low-latency / v1.1
- ScaleBFM-M
- HEFT
- Humanoid-GPT / Transformer216
- GRIT
- MimicLite
- ProtoMotions
- HoloMotion 多版本
- MOSAIC/GMT、TWIST2、BFM-Zero、UFO、PMT-RGMT、Any2Track-v2、OmniXtreme、TeleopIT

### B. PinTracker：2 个 video sets

`pintracker-s` 和 `pintracker-l` 不在 MotionChallenge 里，所以使用 PinTracker 作者自己的 mjlab evaluator + renderer。

PinTracker 视频形式是：

```text
实体机器人 + 蓝色半透明 reference ghost 叠加在同一个画面里
```

MotionChallenge 视频形式是：

```text
左画面: actual simulated tracker rollout
右画面: kinematic reference clip
```

因此两类视频的视觉呈现不完全一样。

## 3. MotionChallenge 视频的完整生成流程

### 3.1 把 padded clips 转成 MotionChallenge pose cache

核心代码：

```text
things/combatbench/envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py
```

其中 `build-dataset` 子命令会读取 padded npz，提取：

- pelvis 世界位置 `xyz`
- pelvis 世界四元数，转换成 MotionChallenge 需要的 `xyzw`
- 29 个关节角

然后拼成每帧 36 维：

```text
[root_pos xyz (3), root_quat xyzw (4), joint_pos (29)]
```

输出：

```text
/data1/dev/tracker_scout/mc_amass_prepared/poses.npy
/data1/dev/tracker_scout/mc_amass_prepared/dataset.json
```

当时使用的命令形态：

```bash
cd /data1/mono/things/combatbench

PYTHONPATH=/data1/dev/tracker_scout/MotionChallenge-Core-py311/src \
envs/g1/.venv/bin/python \
  envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py \
  build-dataset \
  --input-dir envs/g1/baseline/skilluse/data/frame_library_amass_rf/padded_clips \
  --output /data1/dev/tracker_scout/mc_amass_prepared
```

### 3.2 用每个 MotionChallenge tracker rollout 40 个 clips

核心代码同样是：

```text
things/combatbench/envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py
```

`run` 子命令做的事情：

1. 读取某个 pinned tracker repo 的 `runtime.mjwarp.json`；
2. 根据 SHA-256 找本地物料中的原始 checkpoint/artifact；
3. 通过 MotionChallenge 的 `converted_weights()` 转成 tensor runtime 权重；
4. import 该 repo 的 `tensor_adapter.py`；
5. 在 MJWarp 物理里 rollout `mc_amass_prepared` 中的 40 个 clips；
6. 记录逐帧 `qpos` trace 和 metrics。

输出目录形如：

```text
/data1/dev/tracker_scout/amass_tracker_eval/rollouts/<tracker>/
├── result.json
├── protocol.json
├── runtime.json
└── trace-00000.npz ...
```

单个 tracker 的代表命令：

```bash
cd /data1/mono/things/combatbench

PYTHONPATH=/data1/dev/tracker_scout/MotionChallenge-Core-py311/src \
envs/g1/.venv/bin/python \
  envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py \
  run \
  --model-root /data1/dev/tracker_scout/repos/MotionChallenge-grit \
  --prepared /data1/dev/tracker_scout/mc_amass_prepared \
  --output /data1/dev/tracker_scout/amass_tracker_eval/rollouts/grit \
  --cache /data1/dev/tracker_scout/mc_cache \
  --device cuda:0
```

批量运行时用的本地并行驱动脚本：

```text
/data1/dev/tracker_scout/run_mc_batch.py
```

它只是遍历 `/data1/dev/tracker_scout/repos/MotionChallenge-*/runtime.mjwarp.json` 中有 `tensor_entrypoint` 的模型，把不同 tracker 分配到 8 张 GPU 上并行跑，并把日志写到：

```text
/data1/dev/tracker_scout/amass_tracker_eval/logs/<tracker>.rollout.log
```

批量摘要：

```text
/data1/dev/tracker_scout/amass_tracker_eval/batch_rollout_summary.json
```

### 3.3 把 rollout trace 渲染成左右对比视频

核心渲染代码：

```text
things/combatbench/envs/g1/baseline/skilluse/scripts/render_mc_trace_videos.py
```

它做以下几件事：

1. 读取 `rollouts/<tracker>/trace-*.npz` 中记录的 actual `qpos`；
2. 读取 `mc_amass_prepared/poses.npy` 中的 reference pose；
3. 用 MuJoCo 离线 kinematic rendering：
   - 左画面写入 actual qpos；
   - 右画面写入 reference qpos；
4. 左右拼接成一个画面；
5. 用 `imageio + ffmpeg/libx264` 写成 mp4；
6. 每个 clip 输出一个视频；
7. 每个 tracker 输出一个 `render_manifest.json`。

视频参数：

- 单 pane 默认 `640x360`
- 左右拼接后画面更宽
- `stride=2`，源数据 50Hz，因此视频约 25fps
- 编码：H.264/libx264

单个 tracker 的代表命令：

```bash
cd /data1/mono/things/combatbench

MUJOCO_GL=egl envs/g1/.venv/bin/python \
  envs/g1/baseline/skilluse/scripts/render_mc_trace_videos.py \
  --result-dir /data1/dev/tracker_scout/amass_tracker_eval/rollouts/grit \
  --prepared /data1/dev/tracker_scout/mc_amass_prepared \
  --output-dir /data1/dev/tracker_scout/amass_tracker_eval/videos \
  --tracker-name grit \
  --workers 8
```

批量渲染驱动脚本：

```text
/data1/dev/tracker_scout/render_mc_batch.py
```

它并行遍历所有已有 `rollouts/<tracker>/result.json`，为每个 tracker 调一次上面的 renderer。摘要：

```text
/data1/dev/tracker_scout/amass_tracker_eval/batch_render_summary.json
```

## 4. PinTracker 视频的生成流程

PinTracker 的作者仓库在：

```text
/data1/dev/tracker_scout/repos/upstream-PinTracker/
```

关键代码：

```text
/data1/dev/tracker_scout/repos/upstream-PinTracker/scripts/track.py
/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/track.py
/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/render.py
/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/motion.py
/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/env.py
```

生成流程：

1. 把 CombatBench padded clips 转成 PinTracker 作者 evaluator 需要的 50Hz npz 格式；
2. 转换后的 clips 放在：

   ```text
   /data1/dev/tracker_scout/pintracker_clips/
   ```

3. 用作者 `scripts/track.py` 加载 checkpoint；
4. 用作者 `TrackingEnv` 在 mjlab/MuJoCo Warp 中 rollout 40 个 clips；
5. 用作者 renderer 写视频：实体 simulated robot + 蓝色 reference ghost。

PinTracker-S 权重：

```text
/data1/dev/tracker_scout/materials/pintracker/pintracker_g1_small_full.pt
```

PinTracker-L 权重：

```text
/data1/dev/tracker_scout/materials/pintracker/pintracker_g1_big_full.pt
```

作者 CLI 的形式是：

```bash
cd /data1/dev/tracker_scout/repos/upstream-PinTracker

python scripts/track.py \
  --ckpt /data1/dev/tracker_scout/materials/pintracker/pintracker_g1_small_full.pt \
  --clips /data1/dev/tracker_scout/pintracker_clips \
  --out /data1/dev/tracker_scout/amass_tracker_eval/rollouts/pintracker-s-result.json \
  --videos /data1/dev/tracker_scout/amass_tracker_eval/videos/pintracker-s \
  --device cuda:2
```

实际批量运行时按同样方式分别跑了 small/big 两个 checkpoint；日志在：

```text
/data1/dev/tracker_scout/amass_tracker_eval/logs/pintracker-s.log
/data1/dev/tracker_scout/amass_tracker_eval/logs/pintracker-l.log
```

## 5. 汇总表和 HTML 索引怎么生成

汇总与索引脚本：

```text
/data1/dev/tracker_scout/build_eval_index.py
```

它做三件事：

1. 遍历 `videos/<tracker>/*.mp4`，统计视频数量和字节数；
2. 对每个 tracker 读取相应 `result.json`，提取 success/completion/MPKPE 等；
3. 写出：

   ```text
   /data1/dev/tracker_scout/amass_tracker_eval/summary.csv
   /data1/dev/tracker_scout/amass_tracker_eval/summary.json
   /data1/dev/tracker_scout/amass_tracker_eval/SUMMARY.md
   /data1/dev/tracker_scout/amass_tracker_eval/index.html
   /data1/dev/tracker_scout/amass_tracker_eval/index_pages/
   ```

`index_pages/` 里有两种页面：

- `tracker_<name>.html`：看同一个 tracker 的 40 个 clips；
- `clip_<name>.html`：同一个 clip 下并排比较所有 tracker。

## 6. 代码位置总表

| 功能 | 代码 |
|---|---|
| padded clips → MotionChallenge pose cache | `things/combatbench/envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py` |
| MotionChallenge tracker rollout | 同上，`run` 子命令 |
| MotionChallenge trace → mp4 | `things/combatbench/envs/g1/baseline/skilluse/scripts/render_mc_trace_videos.py` |
| MotionChallenge 批量 rollout 驱动 | `/data1/dev/tracker_scout/run_mc_batch.py` |
| MotionChallenge 批量 render 驱动 | `/data1/dev/tracker_scout/render_mc_batch.py` |
| 汇总表/HTML 索引生成 | `/data1/dev/tracker_scout/build_eval_index.py` |
| PinTracker 作者 CLI | `/data1/dev/tracker_scout/repos/upstream-PinTracker/scripts/track.py` |
| PinTracker rollout/evaluator | `/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/track.py` |
| PinTracker renderer | `/data1/dev/tracker_scout/repos/upstream-PinTracker/pintracker/render.py` |
| MotionChallenge Core | `/data1/dev/tracker_scout/MotionChallenge-Core-py311/src/motion_challenge/` |
| 各 tracker pinned tensor adapter | `/data1/dev/tracker_scout/repos/MotionChallenge-*/tensor_adapter.py` |

注意：`mc_amass_benchmark.py` 和 `render_mc_trace_videos.py` 是已经进 combatbench 仓库的核心代码；`run_mc_batch.py`、`render_mc_batch.py`、`build_eval_index.py` 是当时为了批量实验写的小型本地驱动脚本，和生成产物一起放在 `/data1/dev/tracker_scout/`，不属于 tracker 接口实现。

## 7. 结果解释注意事项

1. 这批视频是 **local engineering smoke evaluation**，主要用于视觉初筛和接口验证。
2. MotionChallenge rows 使用本地 Python 3.11 / torch 2.8 / warp 1.17 / patched no-linear-velocity protocol，不是官方 leaderboard result。
3. PinTracker rows 使用作者 native evaluator；它的 `completion` 列实际对应 PinTracker `kept_up` 口径，MPJPE 也和 MotionChallenge MPKPE 不是完全同一个指标。
4. `bfm-zero` 因本地 torch 版本重新导出 ONNX，导出 hash 与上游固定 hash 不同；当时是通过本地导出 hash 跑通的。
5. 视频适合看跟踪风格、是否摔倒、是否明显跟不上；不应把这类 smoke 指标当作严格论文级排名。
