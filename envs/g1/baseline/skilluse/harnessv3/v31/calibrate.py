"""V3.1 标定实验驱动(V31_DESIGN §5):地基/预算/噪声三合一。

三件套:
  foundation   defender 预算渐近曲线(单 skill,2-3x 标尺预算档位,验证封堵渐近假设)
  budget      2-3 档预算组合 × supermimic/heft/pintracker 对照,选区分度最大档
  noise       同协议 2 种子复制品,测 run 间噪声
每格 = 一次 v31_assay 调用(预算覆写),产出落 calib_results/ 供人工判读。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'

TRACKER_ROOTS = {   # 对照 tracker 的参照 run root(攻击侧 warm init 来源)
    'supermimic': None,   # 缺省用 skill run root 自身
}


def run_cell(tag, args, budgets, seed=0, device='cuda:0'):
    out = Path(args.out_dir) / tag
    cmd = [VENV_PY, HERE / 'v31_assay.py',
           '--tracker', args.tracker, '--skill', args.skill,
           '--skill-run-root', args.skill_run_root,
           '--rounds', budgets.get('rounds', 3),
           '--budget-boot', budgets['boot'], '--budget-atk', budgets['atk'],
           '--budget-def', budgets['def'], '--budget-extra', budgets['extra'],
           '--seed', seed, '--device', device, '--out-dir', out]
    r = subprocess.run([str(c) for c in cmd], capture_output=True)
    return {'tag': tag, 'rc': r.returncode, 'out': str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', default='supermimic')
    ap.add_argument('--skill', required=True)
    ap.add_argument('--skill-run-root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    results = []
    # 1) 地基:渐近曲线(预算阶梯, def 侧拉长)
    for mult, tag in ((1.0, 'found_1x'), (2.0, 'found_2x'), (3.0, 'found_3x')):
        results.append(run_cell(tag, args, {'boot': 150, 'atk': 250,
                                            'def': int(125 * mult), 'extra': 250, 'rounds': 3},
                                device=args.device))
    # 2) 噪声:基线档 2 种子
    for seed in (0, 1):
        results.append(run_cell(f'noise_s{seed}', args,
                                {'boot': 150, 'atk': 250, 'def': 125, 'extra': 250, 'rounds': 3},
                                seed=seed, device=args.device))
    json.dump(results, open(Path(args.out_dir) / 'calib_index.json', 'w'), indent=2)
    print('[calibrate] all cells launched, index written', flush=True)


if __name__ == '__main__':
    main()
