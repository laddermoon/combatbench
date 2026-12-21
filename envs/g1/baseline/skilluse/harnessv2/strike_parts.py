"""打击部位配置(strike_parts.py)——SPEC_V2_1 §3 的 seat→打击组映射唯一来源。

数据流:
  STRIKE_PARTS_V2.md(用户填写) → load_strike_table() → seat_groups()
  → [n_attack, 6] 布尔矩阵,dim1 顺序 = GROUP_NAMES。

打击组(攻击方 geom,V2.2.1 脚/小腿拆分):
  L_HAND/R_HAND = 单侧 hand_collision
  L_FOOT/R_FOOT = 单侧 foot1..7_collision(仅脚)
  L_SHIN/R_SHIN = 单侧 shin_collision(小腿)

目标分类(防守方 geom):
  核心 = head/torso/pelvis_collision;
  忽略 = 小腿 shin_collision + foot1..7_collision(踢击都是高位,打到不计命中);
  其余 *_collision geom = 四肢。

单次命中分值 = 目标 tier(核心 3 / 四肢 1)× 攻击部位权重(手/脚 1.0,小腿 0.5);拳打四肢 = 0。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import os as _os

GROUP_NAMES = ('L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT', 'L_SHIN', 'R_SHIN')

GROUP_GEOMS = {
    'L_HAND': {'left_hand_collision'},
    'R_HAND': {'right_hand_collision'},
    'L_FOOT': {f'left_foot{i}_collision' for i in range(1, 8)},
    'R_FOOT': {f'right_foot{i}_collision' for i in range(1, 8)},
    'L_SHIN': {'left_shin_collision'},
    'R_SHIN': {'right_shin_collision'},
}

CORE_TARGET_GEOMS = {'head_collision', 'torso_collision', 'pelvis_collision'}
IGNORED_TARGET_GEOMS = (
    {f'{s}_foot{i}_collision' for s in ('left', 'right') for i in range(1, 8)}
    | {'left_shin_collision', 'right_shin_collision'})

# 攻击部位权重 × 目标 tier ⇒ GROUP_VALUES[group] = (四肢分, 核心分);顺序 = GROUP_NAMES
# 命中力阈值(N):对方核心/四肢接触力(接触坐标系 3 分量模长)超过才算命中得分;
# 没到阈值只算「碰到」——既不得分也不算挥空。
HIT_FORCE_N = 20.0
TIER_CORE, TIER_LIMB = 3.0, 1.0
PART_WEIGHT = {'L_HAND': 1.0, 'R_HAND': 1.0, 'L_FOOT': 1.0, 'R_FOOT': 1.0, 'L_SHIN': 0.5, 'R_SHIN': 0.5}
GROUP_VALUES = tuple(
    (0.0 if g.endswith('HAND') else TIER_LIMB * PART_WEIGHT[g], TIER_CORE * PART_WEIGHT[g])
    for g in GROUP_NAMES)

TABLE_PATH = Path(__file__).resolve().parent / 'STRIKE_PARTS_V2.md'

_ROW_RE = re.compile(r'^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*\[(\d+),(\d+)\]\s*\|\s*(\S+)\s*\|\s*([^|]*)\|')


def load_strike_table(path=TABLE_PATH):
    """解析用户填写的打击部位表。返回 {seat: {'clip_id':int,'clip_name':str,'groups':tuple,'window':(s,e)}}。

    fail-loud:seat 缺失/重复、strike_parts 为空或含非法 token 直接报错。
    """
    rows = {}
    for line in open(path):
        m = _ROW_RE.match(line.strip())
        if not m:
            continue
        seat, clip_id, clip_name, cat, s, e, _dur, parts = m.groups()
        seat, clip_id, s, e = int(seat), int(clip_id), int(s), int(e)
        tokens = tuple(t.strip() for t in parts.split(',') if t.strip())
        if not tokens:
            raise RuntimeError(f'strike_parts 表 seat {seat}({clip_name})strike_parts 为空')
        bad = [t for t in tokens if t not in GROUP_GEOMS]
        if bad:
            raise RuntimeError(f'strike_parts 表 seat {seat}({clip_name})非法 token: {bad}')
        if seat in rows:
            raise RuntimeError(f'strike_parts 表 seat {seat} 重复')
        rows[seat] = {'clip_id': clip_id, 'clip_name': clip_name, 'groups': tokens, 'window': (s, e)}
    if len(rows) != 13:
        raise RuntimeError(f'strike_parts 表应有 13 行攻击 clip,实际解析到 {len(rows)} 行')
    return rows


def seat_group_matrix(lib=None):
    """返回 (groups[n_attack,6] bool list-of-lists, windows[n_attack,2])。

    fail-loud 校验:表内 seat↔clip_id 顺序必须与 specialist_common.attack_clip_ids 一致。
    """
    from specialist_common import attack_clip_ids
    if lib is None:
        from specialist_common import LIB
        lib = LIB
    clips = attack_clip_ids(lib)
    rows = load_strike_table()
    if len(clips) != len(rows):
        raise RuntimeError(f'库内攻击 clip 数({len(clips)}) != 打击部位表行数({len(rows)})')
    groups, windows = [], []
    for seat, cid in enumerate(clips):
        row = rows.get(seat)
        if row is None:
            raise RuntimeError(f'打击部位表缺 seat {seat}')
        if row['clip_id'] != cid:
            raise RuntimeError(
                f'seat {seat} 表内 clip_id={row["clip_id"]} 与库顺序 attack_clip_ids={cid} 不一致,'
                '请核对 STRIKE_PARTS_V2.md 或库版本')
        groups.append([g in row['groups'] for g in GROUP_NAMES])
        windows.append(row['window'])
    return groups, windows


if __name__ == '__main__':
    groups, windows = seat_group_matrix()
    print(f'seats: {len(groups)}')
    for seat, (g, w) in enumerate(zip(groups, windows)):
        active = [GROUP_NAMES[i] for i, x in enumerate(g) if x]
        print(f'  seat {seat:2d} window={w} groups={active}')
