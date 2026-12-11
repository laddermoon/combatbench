"""diversity 训练的跨进程快照同步协议。

目录结构:
  sync/agent{i}_gen{g:03d}_u{u}.pt    actor state_dict(含 obs_normalizer buffer)
  sync/agent{i}_latest.json           {"gen": g, "update": u, "file": "agent{i}_gen...pt"}

写盘原子化:.tmp + rename。读取方容忍staleness,按 update 号判断是否热加载。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch


def write_snapshot(sync_dir: str | Path, agent_id: int, gen: int, update: int,
                   actor_state: dict) -> Path:
    """原子写快照 + latest 指针。actor_state 应为 cpu 侧 state_dict(含 normalizer)。"""
    sync_dir = Path(sync_dir)
    sync_dir.mkdir(parents=True, exist_ok=True)
    fname = f'agent{agent_id}_gen{gen:03d}_u{update:05d}.pt'
    fpath = sync_dir / fname
    tmp = sync_dir / (fname + '.tmp')
    torch.save({'gen': gen, 'update': update, 'actor': actor_state}, tmp)
    os.replace(tmp, fpath)
    meta = {'gen': gen, 'update': update, 'file': fname}
    mtmp = sync_dir / f'agent{agent_id}_latest.json.tmp'
    with open(mtmp, 'w') as f:
        json.dump(meta, f)
    os.replace(mtmp, sync_dir / f'agent{agent_id}_latest.json')
    return fpath


def read_latest(sync_dir: str | Path, agent_id: int) -> dict | None:
    """读某 agent 最新快照元信息;不存在或损坏返回 None。"""
    p = Path(sync_dir) / f'agent{agent_id}_latest.json'
    if not p.exists():
        return None
    try:
        return json.load(open(p))
    except (json.JSONDecodeError, OSError):
        return None


def load_snapshot_actor(sync_dir: str | Path, meta: dict, make_actor_fn, device):
    """按元信息加载 actor(含 normalizer),eval + 冻结。"""
    blob = torch.load(Path(sync_dir) / meta['file'], map_location='cpu', weights_only=False)
    actor = make_actor_fn().to(device)
    actor.load_state_dict(blob['actor'])
    for p in actor.parameters():
        p.requires_grad_(False)
    actor.eval()
    return actor, blob['update']


def scan_others(sync_dir: str | Path, self_id: int, n_agents: int = 4) -> dict[int, dict]:
    """扫出其他 agent 的最新元信息 {agent_id: meta}。"""
    out = {}
    for i in range(n_agents):
        if i == self_id:
            continue
        meta = read_latest(sync_dir, i)
        if meta is not None:
            out[i] = meta
    return out
