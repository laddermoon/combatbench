#!/usr/bin/env python3
"""批量冻结评估:对指定目录下全部完成细胞跑 eval_adapter,汇成矩阵 json。
用法: python eval_all.py --glob 'adapters_xt/*_s0' --gpus 0,1,2,3,4,5,6,7
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='adapters_xt/*_s0')
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--macros', type=int, default=250)
    args = ap.parse_args()
    gpus = [int(x) for x in args.gpus.split(',')]
    cells = sorted(HERE.glob(args.glob))
    cells = [c for c in cells if (c / 'policy.pt').exists() and (c / 'unit_meta.json').exists()]
    print(f'{len(cells)} completed cells to eval', flush=True)

    queue = list(cells)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            with lock:
                if not queue:
                    return
                cell = queue.pop(0)
            out = HERE / 'eval_xt' / f'{cell.name}.json'
            if out.exists():
                continue
            cmd = [VENV_PY, str(HERE / 'eval_adapter.py'), '--adapter-dir', str(cell),
                   '--num-envs', '128', '--max-macros', str(args.macros),
                   '--device', f'cuda:{gpu}', '--out', str(out)]
            log = HERE / f'eval_{cell.name}.log'
            with open(log, 'w') as lf:
                rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                     cwd=str(HERE.parent))
            print(f'[gpu{gpu}] {"OK" if rc == 0 else "FAIL"} eval {cell.name}', flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 汇总矩阵
    rows = {}
    for c in cells:
        out = HERE / 'eval_xt' / f'{c.name}.json'
        if out.exists():
            rows[c.name] = json.loads(out.read_text())
    matrix = HERE / 'eval_xt' / 'MATRIX.json'
    matrix.write_text(json.dumps(rows, indent=1))
    print(f'matrix written: {matrix} ({len(rows)} cells)', flush=True)


if __name__ == '__main__':
    main()
