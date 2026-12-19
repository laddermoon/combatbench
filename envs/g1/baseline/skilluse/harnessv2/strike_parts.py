"""打击部位配置(strike_parts.py)——SPEC_V2_1 §3 的 seat→打击组映射唯一来源。

数据流:
  STRIKE_PARTS_V2.md(用户填写) → load_strike_table() → seat_groups()
  → [n_attack, 4] 布尔矩阵,dim1 顺序 = GROUP_NAMES。

打击组(攻击方 geom):
  L_HAND/R_HAND = 单侧 hand_collision
  L_FOOT/R_FOOT = 单侧 foot1..7_collision + shin_collision(踢腿算脚+小腿,用户确认)

目标分类(防守方 geom):
  核心 = head/torso/pelvis_collision;其余所有 *_collision geom = 四肢。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import os as _os

GROUP_NAMES = ('L_HAND', 'R_HAND', 'L_FOOT', 'R_FOOT')

GROUP_GEOMS = {
    'L_HAND': {'left_hand_collision'},
    'R_HAND': {'right_hand_collision'},
    'L_FOOT': {f'left_foot{i}_collision' for i in range(1, 8)} | {'left_shin_collision'},
    'R_FOOT': {f'right_foot{i}_collision' for i in range(1, 8)} | {'right_shin_collision'},
}

CORE_TARGET_GEOMS = {'head_collision', 'torso_collision', 'pelvis_collision'}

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
    """返回 (groups[n_attack,4] bool list-of-lists, windows[n_attack,2])。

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
