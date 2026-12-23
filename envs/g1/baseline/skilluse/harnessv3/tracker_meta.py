"""Tracker checkpoint 解析与内容 hash(用于可复现 config/eval metadata)。

静态 best-effort 解析,避免为拿路径而实例化大模型。解析失败必须 fail loud,
调用方应要求显式 checkpoint,而不是把 null 当作可复现配置。
"""
from __future__ import annotations

import hashlib,re
from pathlib import Path

TRACKERS_ROOT=Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/trackers')
COMBATBENCH_ROOT=Path('/data1/mono/things/combatbench')

def sha256_file(path: str|Path) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def _abs_pt_paths(text: str) -> list[str]:
    return re.findall(r'(/[^\'"\s]+?\.pt)',text)

def resolve_tracker_checkpoint(name: str, explicit: str|None=None) -> str:
    if explicit:
        p=Path(explicit).expanduser()
        if not p.exists(): raise FileNotFoundError(f'{name} checkpoint 不存在: {p}')
        return str(p.resolve())
    adp=TRACKERS_ROOT/name/'adapter.py'
    if not adp.exists():
        # 注册名不必等于目录名(如 pintracker-s/pintracker-l 同目录):扫描 name 字面量。
        matches=[]
        for cand in TRACKERS_ROOT.glob('*/adapter.py'):
            if f"name = '{name}'" in cand.read_text() or f'name = "{name}"' in cand.read_text():
                matches.append(cand)
        if len(matches)==1: adp=matches[0]
        else: raise FileNotFoundError(f'未知 tracker 或缺 adapter: {name} ({adp}); matches={len(matches)}')
    text=adp.read_text()
    # 已知非单 literal 的 tracker 特例:保持显式而非猜测。
    if name=='cordev':
        p=COMBATBENCH_ROOT/'envs/g1/baseline/supermimic/runs/amass344/policy_best.pt'
        if p.exists(): return str(p)
    paths=_abs_pt_paths(text)
    if name in ('pintracker-s','pintracker_small'):
        paths=[p for p in paths if 'small' in p] or paths
    elif name in ('pintracker-l','pintracker_large'):
        paths=[p for p in paths if 'big' in p or 'large' in p] or paths
    # 优先 DEFAULT*_CKPT 所在行中的路径,其次全文唯一路径。
    default_lines=[ln for ln in text.splitlines() if re.search(r'(DEFAULT|default).*(CKPT|CHECKPOINT|checkpoint)',ln)]
    line_paths=[]
    for ln in default_lines: line_paths.extend(_abs_pt_paths(ln))
    for cand in line_paths+paths:
        if Path(cand).exists(): return str(Path(cand).resolve())
    raise RuntimeError(f'无法静态解析 tracker {name} 的默认 checkpoint;请显式传 checkpoint')

def tracker_meta(name: str, checkpoint: str|None=None) -> dict:
    ck=resolve_tracker_checkpoint(name,checkpoint)
    return {'name':name,'checkpoint':ck,'checkpoint_hash':sha256_file(ck)}
