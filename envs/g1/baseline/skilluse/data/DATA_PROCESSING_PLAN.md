# 动作库数据处理方案(当前版:amass_combat_right_front_v1)

> **版本说明**:本文档描述当前实际使用的动作库。早期 v4 方案(kangning/robostriker
> 数据 + 镜像扩增,1024 锚点)已被取代——因为抱架语义不统一,见 §1。
> 历史版本见 git 历史。起身 clips 的入库记录保留在文末 §10。

## 1. 当前库总览

| 项 | 值 |
|---|---|
| 库名 | `amass_combat_right_front_v1` |
| 构建规格 | `amass_clips_right_front_v1.yaml`(rev3,2026-12-11) |
| 人工选段规格 | `amassdata_right_front.md`(手写,含逐 clip 截取说明) |
| clips | **40**(movement 8 / defense 12 / kicks 10 / punches 10) |
| 有效时长 | 106.2s(原始截取前 135.1s) |
| 锚点总数 | **1044**(间距 5 帧 = 0.1s = macro 决策周期) |
| 帧库产物 | `frame_library_amass_rf/`(clips/padded_clips/anchor_frames/anchor_info/clips_meta/frame_owners/videos) |

## 2. 关键设计决策:单面抱架,不做镜像

**所有 clip 保持右前架(right-lead):右手在前,不做镜像扩增。**

原因:攻击动作的语义依赖抱架手位——右前架下 jab=右前手快拳、cross=左后手重拳。
v4 时代的镜像扩增把同一动作镜像成两种手位,导致"抱架语义混乱":
策略学到的动作与身体朝向的对应关系不一致,面向 shaping 无从下手。
单面化的直接后果之一就是现在的面向惩罚得以精确定义:
对手应位于自己右前方 30°~90° 扇区(见 rslrl_adapter 的 theta_lo/theta_hi)。

选段时按右前架语义选取:jab/backfist/body_jab 选 right 版,
roundhouse_leading/push_kick 选 right 版(rev3 相对 rev2 的主要修订)。

## 3. 数据源

| 数据 | 路径 | 说明 |
|---|---|---|
| 运动数据 | AMASS/ACCAD retargeted npz,`envs/g1/baseline/supermimic/data/motions/amass_core_v1/` | 50fps,mjlab_motion_npz_v1 schema(joint_pos/body_pos_w/...) |
| 人工选段 | `data/amassdata_right_front.md` | 手写,逐 clip 标注截取区间(如"内转外转各取前2.5秒","bounce取前2秒") |
| 核对视频 | `baseline/data/amass/videos/amass_core_v1/` | 仅人工核对内容用 |
| 构建产物规格 | `data/amass_clips_right_front_v1.yaml` | 结构化版本:每 clip 的 trim_start/trim_end/fps/subtype/user_note |

## 4. 类别构成(40 clips)

| 类别 | clips | 时长 | 内容 |
|---|---|---|---|
| movement | 8 | 22.1s | 站姿到抱架/侧移/内外转/前进后退/跳步 |
| defense | 12 | 31.5s | 格挡高中低×左右/闪避左右/下蹲左右 |
| kicks | 10 | 27.3s | roundhouse×2/double/push/crescent/front/side/spinning_back/back/capoeira |
| punches | 10 | 25.3s | jab×2/cross×2/hook×3/uppercut×2/backfist |

## 5. 锚点构建

- 每 clip 按 trim 区间截取后,以 5 帧间距布设锚点,总长 1044 锚点
- `padded_clips/`:clip 尾部 padding,使任意锚点都能顺播至少一个完整决策窗口
- `frame_owners.json`:锚点→clip/帧归属;`anchor_frames.npy`:锚点帧索引
- 攻击专员掩码即按 clip 归属生成(见 specialist_common.build_masks)

## 10. 倒地起身 clips(getup,2026-12-15 入库)

### 来源

| 项 | 值 |
|---|---|
| 原始数据 | AMASS CMU 140 子集,`baseline/data/amass/motions_mjcf/amass_core_v1/cmu_140_01.npz`(俯卧起身)、`cmu_140_08.npz`(仰卧起身),50fps,mjlab_motion_npz_v1 schema |
| 内容核对视频 | `baseline/data/amass/videos/amass_core_v1/cmu_140_01.mp4` / `cmu_140_08.mp4` |
| 人工标定时间窗 | cmu_140_01:**1.5s–5s**(俯卧起身);cmu_140_08:**1.0s–5s**(仰卧起身)。标定方式:人工看回放视频确定,帧号 = 秒 × 50 |
| 截取验证 | 起点骨盆高度 0.11m/0.16m(贴地)→ 终点 0.74m/0.66m(站立),内容正确 |

### 处理:2x 时间加速(决策:采用加速版)

人工评审认为原速起身(3.5-4s)对格斗节奏太慢,做 2 倍加速:

- **时间轴**:隔帧抽样 `[::2]`,fps 保持 50 → 时长减半(俯卧 1.76s,仰卧 2.0s)
- **速度场**:`joint_vel / body_lin_vel_w / body_ang_vel_w` **×2**(时间压缩的物理一致性,速度信息不修正会导致参考运动失真)
- 产物:`baseline/data/amass/motions_mjcf/getup_candidates_v1_2x/getup_{prone,supine}_cmu_140_{01,08}.npz`
- (原速版保留在 `getup_candidates_v1/` 作对照,不入库)

### SuperMimic 跟踪验收(复现版 checkpoint,xmlswap=我们动力学的 G1 XML)

| clip | 原速 | 2x | 判定 |
|---|---|---|---|
| getup_prone(俯卧) | 0.788 | **0.662** | 可用(与 crawl 0.76 同档,地面动作本就是 tracker 弱项) |
| getup_supine(仰卧) | 0.478 | 0.432 | 跟踪分为 tracker 能力度量,数据正常入库 |

跟踪视频:`/tmp/getup_clips/tracking_videos_2x/`(侧比,左实际右参考);渲染管线:
`combatbench-research/learn/reproduce/supermimic/scripts/render_motion_tracking_xmlswap.py`

### 备注

- 起身 clip 入库后,T2(倒地起身机制)的 harness 侧改动才可开工:倒地不再终结,进入起身流程
- 跟踪分高低是 tracker 能力的体现而非数据质量判决;仰卧版分数低意味着 tracker 在此动作上的发挥空间有限,随 tracker 升级可复验
