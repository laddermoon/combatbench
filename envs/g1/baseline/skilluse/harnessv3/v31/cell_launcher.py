"""V3.1 细胞装配+启动器:为 (tracker,skill) 组装 run root 并启动 v31_assay。

run root 组装:复用 skill 基线 run root 的 dynlib/spec,league_config 中
attacker tracker 替换为被测 tracker(defender 固定 supermimic)。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'
FOCUS = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3/tracker_focus.json')
RUNS = Path('/data1/dev/combatbench_v3/v31_runs')


def assemble(tracker: str, skill_root: Path, out_root: Path):
    """组装细胞 run root:符号链接基线全部内容,league_config 深拷贝改 tracker。"""
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(skill_root / 'league_config.json'))
    focus = json.load(open(FOCUS))
    tinfo = focus['trackers'][tracker]
    cfg['trackers']['attacker']['name'] = tracker
    cfg['trackers']['attacker']['checkpoint'] = tinfo['checkpoint']
    # REVIEW-P1 修复:checkpoint_hash 同步为被测 tracker 的 sha256(原为 supermimic 的 hash,审计数据失真)
    if 'checkpoint_hash' in cfg['trackers']['attacker'] or 'checkpoint_sha256' in tinfo:
        cfg['trackers']['attacker']['checkpoint_hash'] = tinfo.get('checkpoint_sha256')
    for f in skill_root.iterdir():
        dst = out_root / f.name
        if f.name == 'league_config.json' or dst.exists():
            continue
        if f.is_dir() and f.name in ('attacker', 'defender'):
            dst.mkdir(exist_ok=True)
            for sub in f.iterdir():
                if not (dst / sub.name).exists():
                    os.symlink(sub.resolve(), dst / sub.name)
        elif f.is_file():
            os.symlink(f.resolve(), dst)
    json.dump(cfg, open(out_root / 'league_config.json', 'w'), indent=2)
    return out_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--skill', required=True)
    ap.add_argument('--skill-run-root', required=True)
    ap.add_argument('--device', required=True)
    ap.add_argument('--extra-args', default='')
    args = ap.parse_args()

    cell = f'{args.tracker}__{args.skill}'
    out = RUNS / cell
    out.mkdir(parents=True, exist_ok=True)
    cell_root = assemble(args.tracker, Path(args.skill_run_root), out / 'cell_root')
    log = out / 'assay.log'
    cmd = [VENV_PY, HERE / 'v31_assay.py', '--tracker', args.tracker, '--skill', args.skill,
           '--skill-run-root', cell_root, '--device', 'cuda:0',
           '--out-dir', out / 'run'] + args.extra_args.split()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    with open(log, 'w') as lf:
        p = subprocess.Popen([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, env=env)
    (out / 'pid').write_text(str(p.pid))
    print(f'[launcher] {cell} pid={p.pid} dev={args.device}', flush=True)


if __name__ == '__main__':
    main()
