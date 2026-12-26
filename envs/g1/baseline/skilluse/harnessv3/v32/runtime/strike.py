"""v32 打击计分 canonical 数据(V32AdapterSpec §5 协议固定量)。

数据来源(协议常量,非代码继承):
  - 打击部位表:STRIKE_PARTS_ELITE_SEED.md(用户填写,唯一权威来源)
  - 目标分层/定价:V2.2.2 C7 定稿(踢表/拳表 × 部位权重)
  - atom 窗口:atom_annotations.json + ATOM_SEGMENTS_V2 的 v2lock 规则,
    帧号为输出 clip 相对帧(50fps,锚点网格 stride 5)

这些量是测量仪器的刻度定义,全部入协议指纹;改动 = 新一代测量。
"""
from __future__ import annotations

HIT_FORCE_N = 10.0  # 命中接触力阈值

# ---- 打击组(攻击方 geom)→ 部位权重 ----
GROUP_NAMES = ('L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT', 'L_SHIN', 'R_SHIN')
GROUP_GEOMS = {
    'L_HAND': {'left_hand_collision'},
    'R_HAND': {'right_hand_collision'},
    'L_FOOT': {f'left_foot{i}_collision' for i in range(1, 8)},
    'R_FOOT': {f'right_foot{i}_collision' for i in range(1, 8)},
    'L_SHIN': {'left_shin_collision'},
    'R_SHIN': {'right_shin_collision'},
}
PART_WEIGHT = {'L_HAND': 1.0, 'R_HAND': 1.0, 'L_FOOT': 1.0, 'R_FOOT': 1.0,
               'L_SHIN': 0.5, 'R_SHIN': 0.5}

# ---- 目标分层(防守方 geom);foot = 忽略层(不产生任何记录) ----
TIER_NAMES = ('shin', 'mid', 'torso', 'head')
SHIN_TARGET_GEOMS = {'left_shin_collision', 'right_shin_collision',
                     'left_linkage_brace_collision', 'right_linkage_brace_collision'}
TORSO_TARGET_GEOMS = {'torso_collision'}
HEAD_TARGET_GEOMS = {'head_collision'}
IGNORED_TARGET_GEOMS = {f'{s}_foot{i}_collision' for s in ('left', 'right')
                        for i in range(1, 8)}
# mid = 其余全部 *_collision(pelvis/thigh/hip/手臂,含 wrist/shoulder/elbow)

# ---- 定价表:碰撞价值 = 目标层定价 × 部位权重 ----
KICK_TIER_VALUES = {'shin': 0.5, 'mid': 1.0, 'torso': 3.0, 'head': 5.0}
PUNCH_TIER_VALUES = {'shin': 0.0, 'mid': 0.0, 'torso': 3.0, 'head': 5.0}


def group_tier_values() -> dict[str, tuple[float, float, float, float]]:
    """每组命中各目标层的碰撞价值(已乘部位权重),顺序 = TIER_NAMES。"""
    out = {}
    for g in GROUP_NAMES:
        table = PUNCH_TIER_VALUES if 'HAND' in g else KICK_TIER_VALUES
        out[g] = tuple(table[t] * PART_WEIGHT[g] for t in TIER_NAMES)
    return out


# ---- 13 个攻击 clip 的 canonical 表(右架,phase 1) ----
# atom_window = v2lock 生效段 [s, e](输出 clip 相对帧,闭区间);
# strike_groups = 该 clip 的合法打击组(其余组接触不计分)。
# 帧-锚点换算:锚点 k ↔ 帧 5k;entry 锚点 = 帧 ≤ s 的锚点。
ATTACK_CLIPS: dict[str, dict] = {
    'accad_m2ma_kicks_g11_roundhouse_leading_right': {
        'short': 'roundhouse_r', 'atom_window': (10, 75), 'strike_groups': ('R_FOOT', 'R_SHIN')},
    'accad_m2ma_kicks_g16_double_kick': {
        'short': 'double_kick', 'atom_window': (10, 105), 'strike_groups': ('R_FOOT', 'R_SHIN')},
    'accad_m2ma_kicks_g18_push_kick_right': {
        'short': 'push_kick_r', 'atom_window': (0, 65), 'strike_groups': ('R_FOOT',)},
    'accad_m2ma_kicks_g3_front_kick': {
        'short': 'front_kick', 'atom_window': (10, 60), 'strike_groups': ('R_FOOT', 'R_SHIN')},
    'accad_m2ma_kicks_g3_sidekick_leading_right': {
        'short': 'sidekick_r', 'atom_window': (10, 65), 'strike_groups': ('R_FOOT', 'R_SHIN')},
    'accad_m2ma_kicks_g5_back_kick': {
        'short': 'back_kick', 'atom_window': (10, 80), 'strike_groups': ('R_FOOT',)},
    'accad_m2ma_kicks_g8_roundhouse_left': {
        'short': 'roundhouse_l', 'atom_window': (0, 85), 'strike_groups': ('L_FOOT', 'L_SHIN')},
    'accad_m2ma_punches_e12_backfist_right': {
        'short': 'backfist_r', 'atom_window': (5, 55), 'strike_groups': ('R_HAND',)},
    'accad_m2ma_punches_e15_body_jab_right': {
        'short': 'body_jab_r', 'atom_window': (10, 35), 'strike_groups': ('R_HAND',)},
    'accad_m2ma_punches_e2_jab_right': {
        'short': 'jab_r', 'atom_window': (15, 30), 'strike_groups': ('R_HAND',)},
    'accad_m2ma_punches_e3_cross_left': {
        'short': 'cross_l', 'atom_window': (10, 60), 'strike_groups': ('L_HAND',)},
    'accad_m2ma_punches_e5_hook_left': {
        'short': 'hook_l', 'atom_window': (20, 70), 'strike_groups': ('L_HAND',)},
    'accad_m2ma_punches_e6_hook_right': {
        'short': 'hook_r', 'atom_window': (10, 55), 'strike_groups': ('R_HAND',)},
}
