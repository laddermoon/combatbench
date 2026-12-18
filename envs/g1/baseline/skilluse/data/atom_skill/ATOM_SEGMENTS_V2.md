# ATOM_SEGMENTS_V2 —— ELITE 原子段数据与检查视频台账

> 由 `pipeline/build_atom_segments_elite.py` 生成;重跑脚本会重建本文件与全部抽取产物。
> 本文档中的“相对帧号”均指 **ELITE 输出 clip 帧号**,即 `skill_start` 为 0,50fps,闭区间。

## 1. 数据位置

| 数据 | 位置 | 说明 |
|---|---|---|
| Harness 实际消费动作库 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite` | V1 训练直接消费的 ELITE 库;本文 npz 从这里的 `padded_clips/*.npz` 抽取 |
| 锚点表 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite/anchor_info.json` | 467 个锚点,stride=5,含 continuation |
| clip 元信息 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite/clips_meta.json` | 注意其中 `atom_window` 仍是标注绝对帧号,不能直接当输出相对帧号 |
| pipeline padded npz | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/pipeline/out_elite/npz` | pipeline 直接产物;runtime 库在此基础上补 `quaternion_order` |
| pipeline manifest | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/pipeline/out_elite/MANIFEST.json` | 逐 clip 的标注窗/原子段绝对帧号、L/n_anchor/T/填充信息 |
| pre-padding 检查视频 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/pipeline/out_elite/videos_raw` | 帧号与输出 clip 的 `0..L-1` 对齐,是本文抽取视频的来源 |
| post-padding 完整视频 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/pipeline/out_elite/videos_padded` | 用于对照原子段结束后的后续帧/填充段 |
| 人工标注 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_annotations.json` | `skill_start/skill_end/atom_start/atom_end` 均是对齐视频绝对帧号 |
| 原始 AMASS npz | `/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1` | 344 个源 npz,50fps |
| 原子段抽取产物 | `/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite` | 本文生成的独立原子段 npz 与检查视频 |

## 2. 坐标口径

```text
标注绝对帧号: atom_start / atom_end       (对齐参考视频时间轴)
输出相对帧号: s_rel = atom_start - skill_start
             e_rel = atom_end   - skill_start
精确标注段:   [s_rel, e_rel] 闭区间

V2 硬锁生效段: [s_rel, e_v2] 闭区间
             e_v2 = min(ceil5(e_rel), 5·(n_anchor−1))
```

当前 ELITE 中 20/21 条原子段的 `e_rel` 已经是 5 的倍数,因此精确标注段与 V2 硬锁段相同;
唯一例外是 `getup_supine_cmu_140_08`: `e_rel=99`,按规则先 ceil 到 100 再钳到最后锚点 95,
所以 V2 硬锁段丢失标注末尾 96–99 共 4 帧。

## 3. 抽取产物

```text
/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite/
  npz_annotation/       精确人工标注段 [s_rel,e_rel]
  videos_annotation/    对应检查视频(优先看这套,验证人工标注是否偏)
  npz_v2lock/           V2 硬锁实际生效段 [s_rel,e_v2]
  videos_v2lock/        对应检查视频(验证训练语义下实际锁到哪)
  ATOM_SEGMENTS_MANIFEST.json
```

视频文件名与 clip 同名。两套视频均来自 `pipeline/out_elite/videos_raw`,
未重新渲染、未改变速度;转身/起身 clip 的 2x 加速语义已经包含在 `videos_raw` 中。

## 4. 原子段总表(21 条)

| clip | 类型 | skill 绝对窗 | atom 绝对窗 | 相对标注段 [s,e] | 长度 | V2 [s,e] | 长度 | entry | interior | post | 检查视频 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `accad_m2ma_kicks_g11_roundhouse_leading_right` | 攻击-腿法 | 30–125 | 40–105 | [10,75] | 66 | [10,75] | 66 | A0..A2 | A3..A15 | A16..A19 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g11_roundhouse_leading_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g11_roundhouse_leading_right.mp4) |
| `accad_m2ma_kicks_g16_double_kick` | 攻击-腿法 | 10–130 | 20–115 | [10,105] | 96 | [10,105] | 96 | A0..A2 | A3..A21 | A22..A24 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g16_double_kick.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g16_double_kick.mp4) |
| `accad_m2ma_kicks_g18_push_kick_right` | 攻击-腿法 | 0–80 | 0–65 | [0,65] | 66 | [0,65] | 66 | A0 | A1..A13 | A14..A16 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g18_push_kick_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g18_push_kick_right.mp4) |
| `accad_m2ma_kicks_g3_front_kick` | 攻击-腿法 | 5–85 | 15–65 | [10,60] | 51 | [10,60] | 51 | A0..A2 | A3..A12 | A13..A16 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g3_front_kick.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g3_front_kick.mp4) |
| `accad_m2ma_kicks_g3_sidekick_leading_right` | 攻击-腿法 | 0–93 | 10–65 | [10,65] | 56 | [10,65] | 56 | A0..A2 | A3..A13 | A14..A18 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g3_sidekick_leading_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g3_sidekick_leading_right.mp4) |
| `accad_m2ma_kicks_g5_back_kick` | 攻击-腿法 | 0–90 | 10–80 | [10,80] | 71 | [10,80] | 71 | A0..A2 | A3..A16 | A17..A18 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g5_back_kick.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g5_back_kick.mp4) |
| `accad_m2ma_kicks_g8_roundhouse_left` | 攻击-腿法 | 0–100 | 0–85 | [0,85] | 86 | [0,85] | 86 | A0 | A1..A17 | A18..A20 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_kicks_g8_roundhouse_left.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_kicks_g8_roundhouse_left.mp4) |
| `accad_m2ma_punches_e12_backfist_right` | 攻击-拳法 | 30–108 | 35–85 | [5,55] | 51 | [5,55] | 51 | A0..A1 | A2..A11 | A12..A15 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e12_backfist_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e12_backfist_right.mp4) |
| `accad_m2ma_punches_e15_body_jab_right` | 攻击-拳法 | 15–65 | 25–50 | [10,35] | 26 | [10,35] | 26 | A0..A2 | A3..A7 | A8..A10 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e15_body_jab_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e15_body_jab_right.mp4) |
| `accad_m2ma_punches_e2_jab_right` | 攻击-拳法 | 20–100 | 35–50 | [15,30] | 16 | [15,30] | 16 | A0..A3 | A4..A6 | A7..A16 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e2_jab_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e2_jab_right.mp4) |
| `accad_m2ma_punches_e3_cross_left` | 攻击-拳法 | 20–100 | 30–80 | [10,60] | 51 | [10,60] | 51 | A0..A2 | A3..A12 | A13..A16 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e3_cross_left.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e3_cross_left.mp4) |
| `accad_m2ma_punches_e5_hook_left` | 攻击-拳法 | 20–105 | 40–90 | [20,70] | 51 | [20,70] | 51 | A0..A4 | A5..A14 | A15..A17 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e5_hook_left.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e5_hook_left.mp4) |
| `accad_m2ma_punches_e6_hook_right` | 攻击-拳法 | 30–110 | 40–85 | [10,55] | 46 | [10,55] | 46 | A0..A2 | A3..A11 | A12..A16 | [标注](atom_segments_elite/videos_annotation/accad_m2ma_punches_e6_hook_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_m2ma_punches_e6_hook_right.mp4) |
| `accad_mawt_e11_block_left_high` | 防守 | 20–108 | 35–75 | [15,55] | 41 | [15,55] | 41 | A0..A3 | A4..A11 | A12..A17 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e11_block_left_high.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e11_block_left_high.mp4) |
| `accad_mawt_e13_block_right_high` | 防守 | 20–103 | 20–80 | [0,60] | 61 | [0,60] | 61 | A0 | A1..A12 | A13..A16 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e13_block_right_high.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e13_block_right_high.mp4) |
| `accad_mawt_e15_block_left_middle` | 防守 | 25–95 | 25–65 | [0,40] | 41 | [0,40] | 41 | A0 | A1..A8 | A9..A14 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e15_block_left_middle.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e15_block_left_middle.mp4) |
| `accad_mawt_e16_block_right_middle` | 防守 | 25–83 | 35–70 | [10,45] | 36 | [10,45] | 36 | A0..A2 | A3..A9 | A10..A11 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e16_block_right_middle.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e16_block_right_middle.mp4) |
| `accad_mawt_e19_dodge_left_t2` | 防守 | 20–100 | 30–90 | [10,70] | 61 | [10,70] | 61 | A0..A2 | A3..A14 | A15..A16 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e19_dodge_left_t2.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e19_dodge_left_t2.mp4) |
| `accad_mawt_e20_dodge_right` | 防守 | 15–100 | 25–85 | [10,70] | 61 | [10,70] | 61 | A0..A2 | A3..A14 | A15..A17 | [标注](atom_segments_elite/videos_annotation/accad_mawt_e20_dodge_right.mp4) / [V2](atom_segments_elite/videos_v2lock/accad_mawt_e20_dodge_right.mp4) |
| `getup_prone_cmu_140_01` | 起身 | 0–85 | 10–85 | [10,85] | 76 | [10,85] | 76 | A0..A2 | A3..A17 | — | [标注](atom_segments_elite/videos_annotation/getup_prone_cmu_140_01.mp4) / [V2](atom_segments_elite/videos_v2lock/getup_prone_cmu_140_01.mp4) |
| `getup_supine_cmu_140_08` | 起身 | 0–99 | 0–99 | [0,99] | 100 | [0,95] | 96 | A0 | A1..A19 | — | [标注](atom_segments_elite/videos_annotation/getup_supine_cmu_140_08.mp4) / [V2](atom_segments_elite/videos_v2lock/getup_supine_cmu_140_08.mp4) |

锚点编号 `Ak` 表示输出 clip 帧 `5k`;entry/interior/post 按 V2 生效端点 `e_v2` 划分。

## 5. 无原子段 clip(8 条,全部锚点 free)

| clip | 类型 | skill 绝对窗 | L | n_anchor |
|---|---:|---:|---:|---:|
| `accad_m2ma_stances_d1_stand_to_ready` | stance | 20–80 | 61 | 13 |
| `accad_mawt_e10_side_step_right` | sidestep | 10–95 | 84 | 17 |
| `accad_mawt_e1_turn_around_right` | turn | 5–55 | 51 | 11 |
| `accad_mawt_e2_turn_around_left` | turn | 10–60 | 51 | 11 |
| `accad_mawt_e4_quick_advance` | advance | 25–75 | 51 | 11 |
| `accad_mawt_e6_quick_retreat` | retreat | 50–95 | 46 | 10 |
| `accad_mawt_e8_bounce` | bounce | 20–65 | 46 | 10 |
| `accad_mawt_e9_side_step_left` | sidestep | 20–90 | 71 | 15 |

## 6. 构建期校验

脚本每次运行都会硬校验,失败即退出:

- `videos_raw/<clip>.mp4` 帧数等于 `L_annotated`
- pipeline npz 与 runtime library npz 的六个时间序列键逐元素一致
- 输出 mp4 帧数等于闭区间长度 `end-start+1`
- 输出 npz 的六个时间序列键首维等于闭区间长度
- 原子段相对区间不越出 pre-padding 标注段
- 所有 V2 生效端点不越出最后一个锚点

本次覆盖: 29 个 ELITE clip,其中 21 条有原子段、8 条移动/姿态类无原子段。
