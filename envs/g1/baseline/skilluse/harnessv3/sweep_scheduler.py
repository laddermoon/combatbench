"""EXP005 全 tracker 扫描调度器:attacker=X defender=supermimic,7 GPU 各跑一条(双 learner 共享单卡)。

用法: nohup python sweep_scheduler.py > /data1/dev/combatbench_v3/sweep/scheduler.log 2>&1 &
状态: /data1/dev/combatbench_v3/sweep/status.json (实时更新)
"""
import json, os, subprocess, time
from pathlib import Path

H3 = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3')
RUNS = Path('/data1/dev/combatbench_v3/runs')
SWEEP = Path('/data1/dev/combatbench_v3/sweep')
SKILL = RUNS / 'roundhouse_formal_v3_2gpu/skill_spec.yaml'
GPUS = [0, 1, 2, 3, 4, 5, 6]  # GPU7 被外部任务占
TRACKERS = ('any2track-v2 bfm-zero cordev grit holomotion holomotion-v1-3-1 holomotion-v1-3-2 '
            'holomotion-v1-4-1 holomotion-v1-5-0 holomotion-v2-0-0 humanoid-gpt humanoid-gpt-transformer-216 '
            'mimic-lite mosaic omnixtreme pintracker-s pmt-rgmt protomotions scalebfm-m sonic-low-latency '
            'sonic-original sonic-v1-1 teleopit twist2 ufo').split()

def safe(n): return n.replace('-', '_')

def pid_alive(p):
    try: os.kill(int(p), 0); return True
    except Exception: return False

def run_state(root):
    root = Path(root)
    fin = (root/'attacker/final_policy.pt').exists() and (root/'defender/final_policy.pt').exists()
    if fin: return 'done'
    pids = []
    for f in ['attacker.pid', 'defender.pid']:
        pf = root/f
        if pf.exists():
            try: pids.append(int(pf.read_text().strip().split()[0]))
            except Exception: pass
    if pids and any(pid_alive(p) for p in pids): return 'running'
    if pids: return 'failed'
    return 'running'  # pid 文件还没写出来=启动中

def launch(tracker, gpu):
    name = f'atkscan_{safe(tracker)}'
    root = RUNS / name
    root.mkdir(parents=True, exist_ok=True)
    cmd = ['bash', 'train_v3.sh', '--skill', str(SKILL), '--run-root', str(root),
           '--gpus', f'{gpu},{gpu}', '--seed', '0', '--atk-tracker', tracker]
    with open(root/'launch.log', 'w') as lf:
        subprocess.Popen(cmd, cwd=H3, stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return str(root)

def main():
    SWEEP.mkdir(parents=True, exist_ok=True)
    queue = list(TRACKERS)
    # 跳过已完成的(可重入)
    active = {}  # gpu -> (tracker, root)
    done, failed = [], []
    for t in list(queue):
        r = RUNS / f'atkscan_{safe(t)}'
        if r.exists() and run_state(r) == 'done':
            queue.remove(t); done.append(t)
    while queue or active:
        for gpu in GPUS:
            if gpu not in active and queue:
                t = queue.pop(0)
                root = launch(t, gpu)
                active[gpu] = (t, root)
                print(f'[sweep] launch {t} on gpu{gpu}', flush=True)
                time.sleep(20)  # 错开启动高峰(权重转换 IO)
        time.sleep(60)
        for gpu in list(active):
            t, root = active[gpu]
            st = run_state(root)
            if st in ('done', 'failed'):
                (done if st == 'done' else failed).append(t)
                print(f'[sweep] {t} {st} (gpu{gpu} freed)', flush=True)
                del active[gpu]
        status = {'done': done, 'failed': failed,
                  'active': {str(g): v[0] for g, v in active.items()},
                  'queued': queue, 'updated': time.strftime('%H:%M:%S')}
        (SWEEP/'status.json').write_text(json.dumps(status, indent=1, ensure_ascii=False))
    print('[sweep] ALL FINISHED', flush=True)

if __name__ == '__main__':
    main()
