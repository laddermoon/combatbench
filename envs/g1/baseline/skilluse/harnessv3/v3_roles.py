"""V3 两角色动作掩码。内部 seat: 0=attacker, 1=defender。"""
from __future__ import annotations
import json
from pathlib import Path

ATTACKER_SEAT=0; DEFENDER_SEAT=1; N_ATTACK=1
MOVEMENT_CATS=('advance','retreat','sidestep','turn','bounce','idle','getup')
DEFENSE_CATS=('block','dodge','duck')

def load_v3_library(dynlib_root): return json.load(open(Path(dynlib_root)/'v3_library.json'))
def load_anchor_info(dynlib_root): return json.load(open(Path(dynlib_root)/'anchor_info.json'))
def attack_clip_ids(dynlib_root): return [int(load_v3_library(dynlib_root)['attack_clip_id'])]

def build_role_masks(dynlib_root):
    d=load_anchor_info(dynlib_root); anchors=d['anchors']; atk=int(load_v3_library(dynlib_root)['attack_clip_id'])
    move={i for i,a in enumerate(anchors) if a['cat'] in MOVEMENT_CATS}
    defence={i for i,a in enumerate(anchors) if a['cat'] in DEFENSE_CATS}
    attack={i for i,a in enumerate(anchors) if a['clip']==atk}
    getup={i for i,a in enumerate(anchors) if a['cat']=='getup'}
    return {ATTACKER_SEAT:sorted((move|attack)-getup), DEFENDER_SEAT:sorted((move|defence)-getup)}

def role_of(agent_id:int,n_attack:int=1):
    if agent_id==ATTACKER_SEAT: return 'attacker'
    if agent_id==DEFENDER_SEAT: return 'defender'
    raise ValueError(f'V3 只有 seat 0/1,得到 {agent_id}')


def tracker_pair_for_learner(agent_id: int, n_attack: int, attacker: tuple, defender: tuple) -> tuple:
    """训练进程 rb0/rb1 tracker 排列:robot_a 是本进程学习角色,robot_b 是对手。

    attacker learner -> rb0 attacker/rb1 defender;
    defender learner -> rb0 defender/rb1 attacker。
    """
    return (defender, attacker) if int(agent_id)==int(n_attack) else (attacker, defender)
