# SKILL_LAB:技能数据台账(v2 规划版)

> 本文档是技能数据的单一事实来源:每个技能的**来源、截取、加速等处理**全部登记在册。
> 配套:v2 三项改进 = 起身技能(含倒地初始状态训练)+ 原子技能化 + 防守者技能裁剪。
> atomization 原则(见 bootstrip.md):技能有若干入口和一个出口,进入后必须执行到出口,
> 中间帧数必须是 5 的倍数(macro 决策周期对齐)。

## 0. 数据源:单一源头原则

**一切技能数据只追溯到一个源头目录:`envs/g1/baseline/data/amass/`**——
不引用 supermimic 或其他项目目录下的拷贝,避免数据无法溯源。

### 0.1 源头内部结构

| 层 | 路径 | 说明 |
|---|---|---|
| 格斗技能原数据 | `data/amass/motions_mjcf/amass_core_v1/*.npz` | **全部 40 个格斗 clip 与 2 个起身 clip 的原始 npz 都在这里**(已核实 40/40 齐套)。50fps,mjlab_motion_npz_v1 schema |
| 核对视频 | `data/amass/videos/amass_core_v1/*.mp4` | 与 npz 同名,人工核对/标定时间窗用 |
| 上游加工链 | `data/amass/README.md` + `data/amass/scripts/` | AMASS smplx(在 combatbench/mocap/amass/)→ G1 retargeting 管线,clip 选择来自 172-clip combat Core manifest(combatbench/mocap/humanoid21/gmr/build_core.py) |

### 0.2 从源头到技能的加工链(每条的详细处理见 §1-§5)

```
AMASS smplx 原数据(combatbench/mocap/amass/)
  → [retarget 管线, data/amass/scripts/] → amass_core_v1 npz(本源头)
  → [人工定时间窗, 帧号=秒×50] → 截取
  → [可选加速: 隔帧抽样+速度场同步缩放] → 技能 clip 成品
  → [原子化标注: 入口帧/出口帧, 帧数 5 的倍数] → v2 原子技能
```

统一抱架语义:**单面右前架(右手在前),不做镜像**——jab=右前手,cross=左后手。
v4 时代镜像扩增导致抱架语义混乱已证伪,不再使用。

人工选段规格(手写):v1 版 `data/amassdata_right_front.md`,v2 草稿 `atom_skill/bootstrip.md`;
结构化规格(机器可读):`data/amass_clips_right_front_v1.yaml`(rev3,v1 实际构建参数权威记录)。

## 1. 移动/转身/姿态(8 clips,v1 合计 22.1s)

| clip | v1 截取(s) | 时长 | v2 草稿批注 | subtype |
|---|---|---|---|---|
| accad_m2ma_stances_d1_stand_to_ready | 0.0→2.92 | 2.92s | 站姿到抱架 | stance |
| accad_mawt_e9_side_step_left | 0.0→2.24 | 2.24s | 左右移动 | sidestep |
| accad_mawt_e10_side_step_right | 0.0→1.88 | 1.88s | 左右移动 | sidestep |
| accad_mawt_e1_turn_around_right | 0→2.5 | 2.50s | 内转外转,取前2.5秒;**已 2x 加速** → 63帧/1.26s,见 §5.1 | turn+2x |
| accad_mawt_e2_turn_around_left | 0→2.5 | 2.50s | 内转外转,取前2.5秒;**已 2x 加速** → 63帧/1.26s,见 §5.1 | turn+2x |
| accad_mawt_e4_quick_advance | 0.0→3.72 | 3.72s | 抱架下前进 | advance |
| accad_mawt_e6_quick_retreat | 1.0→5.32 | 4.32s | 抱架下后退,取第1秒开始到最后 | retreat |
| accad_mawt_e8_bounce | 0→2.0 | 2.00s | 原地跳步,取前两秒 | bounce |

## 2. 防守(12 clips,v1 合计 31.5s)

| clip | v1 截取(s) | 时长 | v2 草稿批注 | subtype |
|---|---|---|---|---|
| accad_mawt_e11_block_left_high | 0.0→2.64 | 2.64s | 防守 | block |
| accad_mawt_e13_block_right_high | 0.0→3.04 | 3.04s | 防守 | block |
| accad_mawt_e15_block_left_middle | 0.0→2.28 | 2.28s | 防守 | block |
| accad_mawt_e16_block_right_middle | 0.0→2.48 | 2.48s | 防守 | block |
| accad_mawt_e19_dodge_left_t2 | 0.0→2.54 | 2.54s | 防守 | dodge |
| accad_mawt_e19_dodge_left | 0.0→2.18 | 2.18s | 防守 | dodge |
| accad_mawt_e20_dodge_right | 0.0→2.74 | 2.74s | 防守 | dodge |
| accad_mawt_e21_duck_left | 0.0→2.72 | 2.72s | 防守 | duck |
| accad_mawt_e22_duck_right | 0.0→2.52 | 2.52s | 防守 | duck |
| accad_mawt_e14_block_right_low | 0.0→2.92 | 2.92s | 防守 | block |
| accad_mawt_e17_block_middle_high | 0.0→2.52 | 2.52s | 防守 | block |
| accad_mawt_e18_block_middle_low | 0.0→2.94 | 2.94s | 防守 | block |

## 3. 攻击-腿法(10 clips,v1 合计 27.3s)

| clip | v1 截取(s) | 时长 | v2 草稿批注 | subtype |
|---|---|---|---|---|
| accad_m2ma_kicks_g3_front_kick | 0.0→2.28 | 2.28s | 腿法 | front_kick |
| accad_m2ma_kicks_g3_sidekick_leading_right | 0.0→1.94 | 1.94s | 腿法 | sidekick |
| accad_m2ma_kicks_g4_spinning_back_kick | 0.0→2.72 | 2.72s | 腿法 | spinning_back_kick |
| accad_m2ma_kicks_g5_back_kick | 0.0→2.24 | 2.24s | 腿法 | back_kick |
| accad_m2ma_kicks_g8_roundhouse_left | 0.0→2.52 | 2.52s | 腿法 | roundhouse |
| accad_m2ma_kicks_g11_roundhouse_leading_right | 0.0→3.32 | 3.32s | 腿法 | roundhouse |
| accad_m2ma_kicks_g16_double_kick | 0.0→3.94 | 3.94s | 腿法 | double_kick |
| accad_m2ma_kicks_g7_capoera | 0.0→2.3 | 2.30s | 腿法 | capoeira |
| accad_m2ma_kicks_g18_push_kick_right | 0.0→2.84 | 2.84s | 腿法 | push_kick |
| accad_m2ma_kicks_g19_reverse_spin_cresent_left | 0.0→3.22 | 3.22s | 腿法 | crescent_kick |

## 4. 攻击-拳法(10 clips,v1 合计 25.3s)

| clip | v1 截取(s) | 时长 | v2 草稿批注 | subtype |
|---|---|---|---|---|
| accad_m2ma_punches_e2_jab_right | 0.0→2.82 | 2.82s | 拳法 | jab |
| accad_m2ma_punches_e3_cross_left | 0.0→3.24 | 3.24s | 拳法 | cross |
| accad_m2ma_punches_e5_hook_left | 0.0→2.68 | 2.68s | 拳法 | hook |
| accad_m2ma_punches_e6_hook_right | 0.0→2.54 | 2.54s | 拳法 | hook |
| accad_m2ma_punches_e7_uppercut_left | 0.0→2.54 | 2.54s | 拳法 | uppercut |
| accad_m2ma_punches_e8_uppercut_right | 0.0→2.54 | 2.54s | 拳法 | uppercut |
| accad_m2ma_punches_e9_body_hook_left | 0.0→2.72 | 2.72s | 拳法 | hook |
| accad_m2ma_punches_e12_backfist_right | 0.0→2.42 | 2.42s | 拳法 | backfist |
| accad_m2ma_punches_e14_body_cross_left_t2 | 0.0→2.14 | 2.14s | 拳法 | cross |
| accad_m2ma_punches_e15_body_jab_right | 0.0→1.68 | 1.68s | 拳法 | jab |

## 5. 倒地起身(新增,v2 入库,2 clips)

| clip | 来源 | 截取 | 处理 | 跟踪验收 |
|---|---|---|---|---|
| getup_prone_cmu_140_01 | cmu_140_01.npz 1.5s-5s(俯卧起身) | 175帧/3.5s | **2x 加速**:隔帧抽样+速度场×2 → 88帧/1.76s | SuperMimic 0.662 可用 |
| getup_supine_cmu_140_08 | cmu_140_08.npz 1.0s-5s(仰卧起身) | 200帧/4.0s | 同上 → 100帧/2.0s | SuperMimic 0.432 |

产物:`baseline/data/amass/motions_mjcf/getup_candidates_v1_2x/`;详细验收记录见 DATA_PROCESSING_PLAN.md §10。
注意:(a) 时间加速必须同步缩放速度场,否则参考运动失真;(b) 跟踪分是 **tracker 能力的度量,
不是数据质量的判决**——分低只说明当前 tracker 对该动作的跟踪能力有限,数据本身无问题;
按竞赛哲学,tracker 能力差异正是要考核的对象;(c) 入库后训练需配套"以倒地姿态为初始状态"的
回合初始化,否则技能空有数据无使用场景(v2 改进点 1)。


## 5.1 加速技能(2x): 转身 ×2 —— 已完成

| clip | 源 | 原时长 | 加速后 | 产物 |
|---|---|---|---|---|
| accad_mawt_e1_turn_around_right | amass_core_v1 同名 npz,帧 0-125(v1 窗口) | 125帧/2.5s | 63帧/1.26s | `motions_mjcf/accelerated_v1_2x/` |
| accad_mawt_e2_turn_around_left | 同上 | 125帧/2.5s | 63帧/1.26s | 同上 |

处理管线与起身相同(隔帧抽样 stride=2 + 速度场×2,可复现脚本 `accelerated_v1_2x/make_accelerated.py`)。
标注系统中的视频: 从库内 `_ref.mp4` 隔帧抽取生成(帧号与加速后 npz 精确 1:1);
annotator/server.py 以加速版**覆盖**同名库内条目(列表中 subtype 显示 `turn+2x`,63 帧)。
注意: 加速版暂无 tracker 跟踪验收分;若后续入库替代原速版,需重走 xmlswap 验证。

## 6. v2 处理待办(从 bootstrip.md 草稿提取,待确认)

- ~~内转/外转(turn_around)标注"需要加速"~~ **已完成**: 2x 加速,产物在 `motions_mjcf/accelerated_v1_2x/`,见 §5.1
- atomization 切分:每个技能的核心段划为原子段(入口→出口,帧数 5 的倍数),
  需要逐 clip 标注入口帧与出口帧——**这是 v2 最大的数据工作量**
- 防守者技能裁剪(v2 改进点 3):从防守专员掩码中去掉 quick_advance/quick_retreat/side_step,
  机制级禁止逃跑(纯掩码层面,不动数据本身)

