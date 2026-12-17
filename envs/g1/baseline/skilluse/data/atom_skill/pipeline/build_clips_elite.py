#!/usr/bin/env python3
"""v2 ELITE 精英动作库构建入口。

ELITE 与全量 v2 使用完全相同的源数据、截取、加速和 padding 规则,只减少 clips 范围。
产物独立写入 out_elite/,不会覆盖 build_clips.py 生成的 out/。
复现: python3 build_clips_elite.py
"""
import os
from clip_pipeline import HERE, build_library

OUT = os.path.join(HERE, 'out_elite')

# 相对 v2 全量 39 clips,ELITE 额外移除的 10 条(见 ../SKILL_LIB_ELITE.md 文首)。
ELITE_EXTRA_EXCLUDE = {
    'accad_mawt_e14_block_right_low',
    'accad_mawt_e17_block_middle_high',
    'accad_mawt_e18_block_middle_low',
    'accad_m2ma_kicks_g19_reverse_spin_cresent_left',
    'accad_m2ma_kicks_g4_spinning_back_kick',
    'accad_m2ma_kicks_g7_capoera',
    'accad_m2ma_punches_e14_body_cross_left_t2',
    'accad_m2ma_punches_e7_uppercut_left',
    'accad_m2ma_punches_e8_uppercut_right',
    'accad_m2ma_punches_e9_body_hook_left',
}

if __name__ == '__main__':
    build_library(OUT, ELITE_EXTRA_EXCLUDE)
