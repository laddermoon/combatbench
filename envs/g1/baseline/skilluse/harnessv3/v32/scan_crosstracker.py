#!/usr/bin/env python3
"""跨 tracker SkillAdapter 扫描调度器:18 tracker × 3 技能 = 54 cells。

协议:与 supermimic 基线严格同构——2048 envs / 16 steps / 300 upd / lr 3e-4 /
冻结 16 靶池 / seed 0。唯一自变量 = tracker 身份。产出可比矩阵。

调度:每 GPU 一个 worker,从队列取 cell,完成即取下一个。
跳过已完成 cell(有 policy.pt + unit_meta.json)——可重入续扫。
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HV3 = HERE.parent
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'

TRACKERS = ['sonic-original', 'protomotions', 'supermimic', 'holomotion-v1-5-0',
            'humanoid-gpt', 'bfm-zero', 'any2track-v2', 'twist2', 'scalebfm-m',
            'mosaic', 'heft', 'omnixtreme', 'pmt-rgmt', 'teleopit', 'pintracker-l',
            'ufo', 'mimic-lite', 'grit']
SKILLS = {
    'jab_r': 'accad_m2ma_punches_e2_jab_right',
    'roundhouse_r': 'accad_m2ma_kicks_g11_roundhouse_leading_right',
    'hook_r': 'accad_m2ma_punches_e6_hook_right',
}
GPUS = [int(x) for x in (sys.argv[1].split(',') if len(sys.argv) > 1 else '0,1,2,3,4,5,6,7'.split(','))]
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def cells():
    out = []
    for t in TRACKERS:
        for short, clip in SKILLS.items():
            out.append((t, short, clip))
    return out


def cell_done(t, short):
    d = HERE / 'adapters_xt' / f'{t}_{short}_s{SEED}'
    return (d / 'policy.pt').exists() and (d / 'unit_meta.json').exists()


def claim(t, short):
    """mkdir 原子认领;带 pid 存活性检查的 stale 回收。多实例调度安全。"""
    d = HERE / 'adapters_xt' / f'{t}_{short}_s{SEED}'
    d.mkdir(parents=True, exist_ok=True)
    lock = d / 'INPROGRESS'
    for _ in range(2):
        try:
            os.mkdir(lock)
            (lock / 'pid').write_text(str(os.getpid()))
            return True
        except FileExistsError:
            pf = lock / 'pid'
            stale = False
            if pf.exists():
                try:
                    pid = int(pf.read_text().strip())
                    os.kill(pid, 0)
                except (ProcessLookupError, ValueError):
                    stale = True
            else:
                stale = True
            if stale:
                import shutil
                shutil.rmtree(lock, ignore_errors=True)
                continue
            return False
    return False


def unclaim(t, short):
    import shutil
    shutil.rmtree(HERE / 'adapters_xt' / f'{t}_{short}_s{SEED}' / 'INPROGRESS',
                  ignore_errors=True)


def worker(gpu, queue, lock, active):
    while True:
        with lock:
            if not queue:
                return
            t, short, clip = queue.pop(0)
            active[gpu] = f'{t}/{short}'
        if cell_done(t, short):
            print(f'[gpu{gpu}] skip done {t}/{short}', flush=True)
            continue
        if not claim(t, short):
            print(f'[gpu{gpu}] skip claimed {t}/{short}', flush=True)
            continue
        out = HERE / 'adapters_xt' / f'{t}_{short}_s{SEED}'
        out.mkdir(parents=True, exist_ok=True)
        log = HERE / f'xt_{t}_{short}_s{SEED}.log'
        cmd = [VENV_PY, str(HERE / 'train_skill_adapter.py'),
               '--attack-clip', clip, '--tracker', t,
               '--num-envs', '2048', '--num-updates', '300',
               '--seed', str(SEED), '--device', f'cuda:{gpu}',
               '--out-dir', str(out)]
        print(f'[gpu{gpu}] start {t}/{short} {time.strftime("%H:%M:%S")}', flush=True)
        with open(log, 'w') as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(HV3))
        status = 'OK' if (rc == 0 and cell_done(t, short)) else f'RC{rc}'
        print(f'[gpu{gpu}] {status} {t}/{short} {time.strftime("%H:%M:%S")}', flush=True)
        unclaim(t, short)


def main():
    queue = cells()
    lock = threading.Lock()
    active = {}
    done_before = sum(1 for t, s, c in queue if cell_done(t, s))
    print(f'[scan] 54 cells, {done_before} already done, launching on {len(GPUS)} GPUs', flush=True)
    threads = [threading.Thread(target=worker, args=(g, queue, lock, active)) for g in GPUS]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    print('[scan] ALL DONE', flush=True)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    main()
