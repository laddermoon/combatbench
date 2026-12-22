# 攻击 clip 打击部位表(由用户填写,程序直接读取)

> 用途:SPEC_V2_1 §3 命中判定只检查「该 clip 打击部位」与对手的碰撞,打击部位以本表为唯一来源。
> 程序解析规则:只读下方表格的 `seat` 与 `strike_parts` 两列;`strike_parts` 为空或含非法取值时训练启动直接报错。

## 填写说明

`strike_parts` 一列填以下取值之一,多个用英文逗号分隔(例如二连踢左右脚都踢:`L_FOOT,R_FOOT`):

| 取值 | 对应的 G1 碰撞几何体(攻击方) |
|---|---|
| `L_HAND` | `left_hand_collision` |
| `R_HAND` | `right_hand_collision` |
| `L_FOOT` | `left_foot1..7_collision` + `left_shin_collision`(脚+小腿,按已确认的「踢腿算脚+小腿」) |
| `R_FOOT` | `right_foot1..7_collision` + `right_shin_collision` |

左右指**机器人自身解剖学左右**(与视频中人物自身左右一致,不是画面左右)。
检查视频:`../data/atom_skill/atom_segments_elite/videos_annotation/<clip_name>.mp4`(只含原子段)。

## 表格

| seat | clip_id | clip_name | cat | 原子段 [s,e] | 时长 | strike_parts |
|---|---|---|---|---|---|---|
| 0 | 0 | accad_m2ma_kicks_g11_roundhouse_leading_right | roundhouse | [10,75] | 1.30s | R_FOOT,R_SHIN |
| 1 | 1 | accad_m2ma_kicks_g16_double_kick | double_kick | [10,105] | 1.90s | R_FOOT,R_SHIN |
| 2 | 2 | accad_m2ma_kicks_g18_push_kick_right | push_kick | [0,65] | 1.30s | R_FOOT |
| 3 | 3 | accad_m2ma_kicks_g3_front_kick | front_kick | [10,60] | 1.00s | R_FOOT,R_SHIN |
| 4 | 4 | accad_m2ma_kicks_g3_sidekick_leading_right | sidekick | [10,65] | 1.10s | R_FOOT,R_SHIN |
| 5 | 5 | accad_m2ma_kicks_g5_back_kick | back_kick | [10,80] | 1.40s | R_FOOT |
| 6 | 6 | accad_m2ma_kicks_g8_roundhouse_left | roundhouse | [0,85] | 1.70s | L_FOOT,L_SHIN |
| 7 | 7 | accad_m2ma_punches_e12_backfist_right | backfist | [5,55] | 1.00s | R_HAND |
| 8 | 8 | accad_m2ma_punches_e15_body_jab_right | jab | [10,35] | 0.50s | R_HAND |
| 9 | 9 | accad_m2ma_punches_e2_jab_right | jab | [15,30] | 0.30s | R_HAND |
| 10 | 10 | accad_m2ma_punches_e3_cross_left | cross | [10,60] | 1.00s | L_HAND |
| 11 | 11 | accad_m2ma_punches_e5_hook_left | hook | [20,70] | 1.00s | L_HAND |
| 12 | 12 | accad_m2ma_punches_e6_hook_right | hook | [10,55] | 0.90s | R_HAND |
