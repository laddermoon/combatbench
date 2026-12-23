"""打击部位配置(strike_parts.py)——SPEC_V2_1 §3 的 seat→打击组映射唯一来源。

数据流:
  STRIKE_PARTS_V2.md(用户填写) → load_strike_table() → seat_groups()
  → [n_attack, 6] 布尔矩阵,dim1 顺序 = GROUP_NAMES。

打击组(攻击方 geom,V2.2.1 脚/小腿拆分):
  L_HAND/R_HAND = 单侧 hand_collision
  L_FOOT/R_FOOT = 单侧 foot1..7_collision(仅脚)
  L_SHIN/R_SHIN = 单侧 shin_collision(小腿)

目标分类(防守方 geom,V2.2.2 C7 五层):
  忽略 = foot1..7_collision(唯一全忽略层,打到不产生任何记录);
  小腿 = shin_collision + linkage_brace_collision(连杆物理上就是小腿下段);
  中段 = pelvis/thigh/hip/手臂等其余 *_collision;躯干 = torso;头 = head。

单次命中分值 = 目标层分(踢表: 小腿0.5/中段1/躯干3/头5;拳表: 0/0/3/5)× 攻击部位权重(手/脚 1.0,小腿 0.5);
拳打小腿/中段 = 0 分但算碰到(免挥空)。一次执行所有接触独立计分取最大。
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

# ---- V2.2.2 C7:被打目标五层(sensor dim3 顺序 = TIER_NAMES) ----
# 脚=忽略层(不计入五层,不产生任何记录);小腿含 linkage_brace(物理上就是小腿下段);
# 中段=pelvis+大腿+hip+手臂等其余 *_collision;躯干/头独立定价。
TIER_NAMES = ('shin', 'mid', 'torso', 'head')   # sensor dim3 索引 0..3
SHIN_TARGET_GEOMS = {'left_shin_collision', 'right_shin_collision',
                     'left_linkage_brace_collision', 'right_linkage_brace_collision'}
TORSO_TARGET_GEOMS = {'torso_collision'}
HEAD_TARGET_GEOMS = {'head_collision'}
IGNORED_TARGET_GEOMS = {f'{s}_foot{i}_collision' for s in ('left', 'right') for i in range(1, 8)}
# 向后兼容:旧代码引用 CORE_TARGET_GEOMS 的地方(若有)按 躯干+头 理解。
CORE_TARGET_GEOMS = TORSO_TARGET_GEOMS | HEAD_TARGET_GEOMS

# 踢/拳分表:值 = 目标层分;攻击部位权重另乘。拳打小腿/中段 = 0 分但算碰到(免挥空)。
KICK_TIER_VALUES = {'shin': 0.5, 'mid': 1.0, 'torso': 3.0, 'head': 5.0}
PUNCH_TIER_VALUES = {'shin': 0.0, 'mid': 0.0, 'torso': 3.0, 'head': 5.0}
PART_WEIGHT = {'L_HAND': 1.0, 'R_HAND': 1.0, 'L_FOOT': 1.0, 'R_FOOT': 1.0, 'L_SHIN': 0.5, 'R_SHIN': 0.5}

# GROUP_VALUES[g] = [shin, mid, torso, head] 该组命中各目标层的分值(已乘部位权重);顺序 = GROUP_NAMES。
# 手→拳表;脚/小腿→踢表。
HIT_FORCE_N = 10.0
def _group_values():
    out = []
    for g in GROUP_NAMES:
        table = PUNCH_TIER_VALUES if g.endswith('HAND') else KICK_TIER_VALUES
        out.append(tuple(table[t] * PART_WEIGHT[g] for t in TIER_NAMES))
    return tuple(out)
GROUP_VALUES = _group_values()

TABLE_PATH = Path(__file__).resolve().parent / 'STRIKE_PARTS_V2.md'
if not TABLE_PATH.exists():
    # harnessv3 中同一份表以种子语料命名保存(materialize 用),V2 回归测试的
    # 固定表 fallback 共用此真源,避免双拷贝漂移。
    TABLE_PATH = Path(__file__).resolve().parent / 'STRIKE_PARTS_ELITE_SEED.md'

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
