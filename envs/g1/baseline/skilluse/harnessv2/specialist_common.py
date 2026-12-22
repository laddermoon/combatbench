"""专员角色与掩码表(specialist_common.py)。

角色编排(benchmark harness v1):
  agent 0..N-1: 攻击专员,N = 攻击 clip 数(20),每专员绑定一个攻击 clip
  agent N:      防守专员(唯一)
掩码:
  攻击专员 i: 移动类全部锚点 + 第 i 个攻击 clip 的全部锚点
  防守专员:   移动类全部 + block/dodge/duck 全部
  主策略:     无掩码(全库)
"""
from __future__ import annotations

import json
from pathlib import Path

import os as _os
LIB = Path(_os.environ.get(
    'SKILL_LIB', '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_elite'))

MOVEMENT_CATS = ('advance', 'retreat', 'sidestep', 'turn', 'bounce', 'idle', 'getup')
DEFENSE_CATS = ('block', 'dodge', 'duck')
ATTACK_CATS = ('jab', 'cross', 'hook', 'uppercut', 'backfist',
               'front_kick', 'roundhouse', 'push_kick', 'sidekick', 'back_kick',
               'crescent_kick', 'spinning_back_kick', 'double_kick', 'capoeira')


def load_anchor_table(lib=LIB):
    d = json.load(open(Path(lib) / 'anchor_info.json'))
    return d['anchors']


def attack_clip_ids(lib=LIB):
    """攻击 clip id 列表(排序唯一)——专员编号即此列表序号。"""
    anchors = load_anchor_table(lib)
    clips = sorted({x['clip'] for x in anchors if x['cat'] in ATTACK_CATS})
    return clips


def clip_cat(lib, clip_id):
    """该攻击 clip 的主类别(取第一个攻击类锚点的 cat)。"""
    for x in load_anchor_table(lib):
        if x['clip'] == clip_id and x['cat'] in ATTACK_CATS:
            return x['cat']
    return '?'


def build_masks(lib=LIB):
    """返回 (masks, n_attack): masks[agent_id] = 合法锚点索引列表。"""
    anchors = load_anchor_table(lib)
    clips = attack_clip_ids(lib)
    move_idx = [i for i, x in enumerate(anchors) if x['cat'] in MOVEMENT_CATS]
    def_idx = [i for i, x in enumerate(anchors) if x['cat'] in DEFENSE_CATS]
    masks = {}
    for seat, cid in enumerate(clips):
        atk_idx = [i for i, x in enumerate(anchors) if x['clip'] == cid]
        masks[seat] = sorted(set(move_idx) | set(atk_idx))
    # V2.2.2:C1 攻击者也剔 getup(倒地原地重置,起身永远用不到);
    # C6 防守者 retreat 回归(r2 塑形已封死风筝经济账,后退是合法防御工具);
    # getup 对双方全部剔除。
    getup_idx = {i for i, x in enumerate(anchors) if x['cat'] == 'getup'}
    for seat in masks:
        masks[seat] = sorted(set(masks[seat]) - getup_idx)
    masks[len(clips)] = sorted((set(move_idx) | set(def_idx)) - getup_idx)  # 防守专员: retreat 保留,getup 剔除
    return masks, len(clips)


def role_of(agent_id: int, n_attack: int) -> str:
    return 'defender' if agent_id == n_attack else 'attacker'


def role_desc(agent_id: int, n_attack: int, lib=LIB) -> str:
    if role_of(agent_id, n_attack) == 'defender':
        return 'defender'
    return f'attacker[{clip_cat(lib, attack_clip_ids(lib)[agent_id])}#{attack_clip_ids(lib)[agent_id]}]'


if __name__ == '__main__':
    masks, n = build_masks()
    print(f'attack clips: {n}, defender seat: {n}')
    for seat in sorted(masks):
        print(f'  seat {seat:2d} {role_desc(seat, n):28s} legal={len(masks[seat])}')
