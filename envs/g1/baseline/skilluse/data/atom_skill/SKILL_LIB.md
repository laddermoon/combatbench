# SKILL_LIB:v2 动作基础库数据台账

> 本文档是 v2 动作库每条数据的**截取溯源说明**。所有帧数据直接出自原始源
> `envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1/`,不经过 v1 库的中间加工。
> **表中时间为原始源 npz 时间轴上的秒数**(50fps)。构建管线: `pipeline/build_clips.py`(可全量复现),
> 逐 clip 机器可读链: `pipeline/out/MANIFEST.json`。

## 总览

```
数据源头:  envs/g1/baseline/data/amass/(上游: AMASS smplx → retarget G1,50fps)
标注:      atom_annotations.json(在帧对齐 ref 视频上人工标注)
截取:      [skill_start, skill_end] 闭区间;标注帧号经溯源链换算回源帧后直接切片
加速:      仅转身×2、起身×2 —— 隔帧抽样(stride=2)+速度场×2 保持物理一致性
padding:   T = n_anchor*5 + 9(n_anchor=ceil(L/5)),空缺优先源后续帧,源耗尽重复末帧
移除:      mawt_e21_duck_left / mawt_e22_duck_right(蹲闪) + mawt_e19_dodge_left(原版,保留_t2)
规模:      39 clips(移动8 + 防守9 + 腿10 + 拳10 + 起身2)
```

## 溯源换算链(已逐帧零误差验证)

| 链 | 适用 | 换算 |
|---|---|---|
| direct | 35 个普通 clip | 标注帧f → 源帧 f0+f(仅 quick_retreat f0=50,其余 f0=0) |
| accel2x | 转身×2 | 标注帧a → 源帧 2a |
| accel2x | 起身×2 | 标注帧a → 源帧 W0+2a(prone W0=75=1.5s,supine W0=50=1.0s) |

列说明: **源截取窗** = 原始源时间轴上的起止;**加速** = stride-2 隔帧(输出时长约为源窗一半);
**原子段** = 输出 clip 帧号(0 起于输出 clip 开头,供原子版使用,基础版不用);— = 无原子段(移动/姿态类)。

## 移动/转身/姿态(8 clips,合计 11.2s 含padding)

| clip | 源文件 | 源截取窗(源时间轴) | 加速 | 标注段L | 锚点 | 原子段 |
|---|---|---|---|---|---|---|
| accad_m2ma_stances_d1_stand_to_ready | accad_m2ma_stances_d1_stand_to_ready | 0.40s–1.60s | — | 61帧/1.22s | 13 | — |
| accad_mawt_e10_side_step_right | accad_mawt_e10_side_step_right | 0.20s–1.86s | — | 84帧/1.68s | 17 | — ⚠️end钳位 |
| accad_mawt_e1_turn_around_right | accad_mawt_e1_turn_around_right | 0.20s–2.20s | 2x | 51帧/1.02s | 11 | — |
| accad_mawt_e2_turn_around_left | accad_mawt_e2_turn_around_left | 0.40s–2.40s | 2x | 51帧/1.02s | 11 | — |
| accad_mawt_e4_quick_advance | accad_mawt_e4_quick_advance | 0.50s–1.50s | — | 51帧/1.02s | 11 | — |
| accad_mawt_e6_quick_retreat | accad_mawt_e6_quick_retreat | 2.00s–2.90s | — | 46帧/0.92s | 10 | — |
| accad_mawt_e8_bounce | accad_mawt_e8_bounce | 0.40s–1.30s | — | 46帧/0.92s | 10 | — |
| accad_mawt_e9_side_step_left | accad_mawt_e9_side_step_left | 0.40s–1.80s | — | 71帧/1.42s | 15 | — |

## 防守(9 clips,合计 17.5s 含padding)

| clip | 源文件 | 源截取窗(源时间轴) | 加速 | 标注段L | 锚点 | 原子段 |
|---|---|---|---|---|---|---|
| accad_mawt_e11_block_left_high | accad_mawt_e11_block_left_high | 0.40s–2.16s | — | 89帧/1.78s | 18 | 15–55 |
| accad_mawt_e13_block_right_high | accad_mawt_e13_block_right_high | 0.40s–2.06s | — | 84帧/1.68s | 17 | 0–60 |
| accad_mawt_e14_block_right_low | accad_mawt_e14_block_right_low | 0.50s–2.20s | — | 86帧/1.72s | 18 | 0–30 |
| accad_mawt_e15_block_left_middle | accad_mawt_e15_block_left_middle | 0.50s–1.90s | — | 71帧/1.42s | 15 | 0–40 |
| accad_mawt_e16_block_right_middle | accad_mawt_e16_block_right_middle | 0.50s–1.66s | — | 59帧/1.18s | 12 | 10–45 |
| accad_mawt_e17_block_middle_high | accad_mawt_e17_block_middle_high | 0.00s–2.00s | — | 101帧/2.02s | 21 | 15–90 |
| accad_mawt_e18_block_middle_low | accad_mawt_e18_block_middle_low | 0.40s–2.60s | — | 111帧/2.22s | 23 | 10–90 |
| accad_mawt_e19_dodge_left_t2 | accad_mawt_e19_dodge_left_t2 | 0.40s–2.00s | — | 81帧/1.62s | 17 | 10–70 |
| accad_mawt_e20_dodge_right | accad_mawt_e20_dodge_right | 0.30s–2.00s | — | 86帧/1.72s | 18 | 10–70 |

## 攻击-腿法(10 clips,合计 21.6s 含padding)

| clip | 源文件 | 源截取窗(源时间轴) | 加速 | 标注段L | 锚点 | 原子段 |
|---|---|---|---|---|---|---|
| accad_m2ma_kicks_g11_roundhouse_leading_right | accad_m2ma_kicks_g11_roundhouse_leading_right | 0.60s–2.50s | — | 96帧/1.92s | 20 | 10–75 |
| accad_m2ma_kicks_g16_double_kick | accad_m2ma_kicks_g16_double_kick | 0.20s–2.60s | — | 121帧/2.42s | 25 | 10–105 |
| accad_m2ma_kicks_g18_push_kick_right | accad_m2ma_kicks_g18_push_kick_right | 0.00s–1.60s | — | 81帧/1.62s | 17 | 0–65 |
| accad_m2ma_kicks_g19_reverse_spin_cresent_left | accad_m2ma_kicks_g19_reverse_spin_cresent_left | 0.00s–2.10s | — | 106帧/2.12s | 22 | 10–85 |
| accad_m2ma_kicks_g3_front_kick | accad_m2ma_kicks_g3_front_kick | 0.10s–1.70s | — | 81帧/1.62s | 17 | 10–60 |
| accad_m2ma_kicks_g3_sidekick_leading_right | accad_m2ma_kicks_g3_sidekick_leading_right | 0.00s–1.86s | — | 94帧/1.88s | 19 | 10–65 |
| accad_m2ma_kicks_g4_spinning_back_kick | accad_m2ma_kicks_g4_spinning_back_kick | 0.20s–2.20s | — | 101帧/2.02s | 21 | 10–85 |
| accad_m2ma_kicks_g5_back_kick | accad_m2ma_kicks_g5_back_kick | 0.00s–1.80s | — | 91帧/1.82s | 19 | 10–80 |
| accad_m2ma_kicks_g7_capoera | accad_m2ma_kicks_g7_capoera | 0.00s–1.60s | — | 81帧/1.62s | 17 | 0–65 |
| accad_m2ma_kicks_g8_roundhouse_left | accad_m2ma_kicks_g8_roundhouse_left | 0.00s–2.00s | — | 101帧/2.02s | 21 | 0–85 |

## 攻击-拳法(10 clips,合计 18.1s 含padding)

| clip | 源文件 | 源截取窗(源时间轴) | 加速 | 标注段L | 锚点 | 原子段 |
|---|---|---|---|---|---|---|
| accad_m2ma_punches_e12_backfist_right | accad_m2ma_punches_e12_backfist_right | 0.60s–2.16s | — | 79帧/1.58s | 16 | 5–55 |
| accad_m2ma_punches_e14_body_cross_left_t2 | accad_m2ma_punches_e14_body_cross_left_t2 | 0.10s–1.20s | — | 56帧/1.12s | 12 | 5–30 |
| accad_m2ma_punches_e15_body_jab_right | accad_m2ma_punches_e15_body_jab_right | 0.30s–1.30s | — | 51帧/1.02s | 11 | 10–35 |
| accad_m2ma_punches_e2_jab_right | accad_m2ma_punches_e2_jab_right | 0.40s–2.00s | — | 81帧/1.62s | 17 | 15–30 |
| accad_m2ma_punches_e3_cross_left | accad_m2ma_punches_e3_cross_left | 0.40s–2.00s | — | 81帧/1.62s | 17 | 10–60 |
| accad_m2ma_punches_e5_hook_left | accad_m2ma_punches_e5_hook_left | 0.40s–2.10s | — | 86帧/1.72s | 18 | 20–70 |
| accad_m2ma_punches_e6_hook_right | accad_m2ma_punches_e6_hook_right | 0.60s–2.20s | — | 81帧/1.62s | 17 | 10–55 |
| accad_m2ma_punches_e7_uppercut_left | accad_m2ma_punches_e7_uppercut_left | 0.30s–2.10s | — | 91帧/1.82s | 19 | 15–65 |
| accad_m2ma_punches_e8_uppercut_right | accad_m2ma_punches_e8_uppercut_right | 0.20s–2.00s | — | 91帧/1.82s | 19 | 10–60 |
| accad_m2ma_punches_e9_body_hook_left | accad_m2ma_punches_e9_body_hook_left | 0.60s–2.20s | — | 81帧/1.62s | 17 | 15–65 |

## 倒地起身(2 clips,合计 4.2s 含padding)

| clip | 源文件 | 源截取窗(源时间轴) | 加速 | 标注段L | 锚点 | 原子段 |
|---|---|---|---|---|---|---|
| getup_prone_cmu_140_01 | cmu_140_01 | 1.50s–4.90s | 2x | 86帧/1.72s | 18 | 10–85 |
| getup_supine_cmu_140_08 | cmu_140_08 | 1.00s–4.96s | 2x | 100帧/2.00s | 20 | 0–99 |

## 处理备注

- **总锚点数: 656**(v1 为 1044;标注瘦身+移除3条后缩减)
- **加速语义**: 标注"2x"的 clip,源窗是原始动作的时间范围,数据按隔帧抽取(姿态/位置采样 stride=2,
  速度场 joint_vel/body_lin_vel_w/body_ang_vel_w ×2 补偿),输出 clip 时长 ≈ 源窗一半,动作速度快一倍。
- **quick_retreat**: v1 库窗口本身从源帧 50 开始(f0=50),标注帧号已含此偏移,表中是换算后的绝对源时间。
- **side_step_right**: 标注 end 落在 v1 padding 冻结区,已钳到最后真实帧;源仅 94 帧,
  padding 尾部 10 帧为重复冻结;sidekick_leading_right 尾部 10 帧中 3 帧真实后续、7 帧重复冻结;其余 37 clips 填充全部为源真实后续帧。
- **起身两条的源**: cmu_140_01/08 是 CMU 长序列;atom 段"起身一旦开始必须完成"的语义在原子版生效。

## 文件布局

```
atom_skill/
  atom_annotations.json     人工标注(帧号基于对齐视频)
  pipeline/
    clip_pipeline.py        共用构建实现(截取/padding/视频)
    build_clips.py          全量 v2 管线(复现入口) → out/
    build_clips_elite.py    ELITE 子集入口 → out_elite/(不覆盖 out/)
    out/
      npz/                  padded npz(T帧,唯一npz产物)
      videos_raw/           pre-padding 视频(L帧)
      videos_padded/        post-padding 视频(T帧,与npz逐帧一致)
      MANIFEST.json         逐 clip 机器可读链
```
