"""EXP006 全技能扫描调度器:supermimic×supermimic × 11 个技能,baseline 协议,7 GPU 槽位。

nohup python skill_sweep_scheduler.py > /data1/dev/combatbench_v3/skillsweep/scheduler.log 2>&1 &
状态: /data1/dev/combatbench_v3/skillsweep/status.json
"""
import json, os, subprocess, time
from pathlib import Path

H3 = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3')
RUNS = Path('/data1/dev/combatbench_v3/runs')
SWEEP = Path('/data1/dev/combatbench_v3/skillsweep')
GPUS = [0, 1, 2, 3, 4, 5, 6]
CLIPS = ('accad_m2ma_kicks_g16_double_kick accad_m2ma_kicks_g18_push_kick_right '
         'accad_m2ma_kicks_g3_front_kick accad_m2ma_kicks_g3_sidekick_leading_right '
         'accad_m2ma_kicks_g5_back_kick accad_m2ma_kicks_g8_roundhouse_left '
         'accad_m2ma_punches_e12_backfist_right accad_m2ma_punches_e15_body_jab_right '
         'accad_m2ma_punches_e2_jab_right accad_m2ma_punches_e5_hook_left '
         'accad_m2ma_punches_e6_hook_right').split()

def short(c): return c.replace('accad_m2ma_kicks_','k_').replace('accad_m2ma_punches_','p_')

def pid_alive(p):
    try: os.kill(int(p), 0); return True
    except Exception: return False

def run_state(root):
    root = Path(root)
    if (root/'attacker/final_policy.pt').exists() and (root/'defender/final_policy.pt').exists():
        return 'done'
    pids = []
    for f in ['attacker.pid', 'defender.pid']:
        pf = root/f
        if pf.exists():
            try: pids.append(int(pf.read_text().strip().split()[0]))
            except Exception: pass
    if pids and any(pid_alive(p) for p in pids): return 'running'
    if pids: return 'failed'
    return 'running'

def materialize(clip):
    spec = SWEEP/'specs'/f'{clip}.yaml'
    if not spec.exists():
        spec.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['/data1/mono/things/combatbench/envs/g1/.venv/bin/python', '-B',
                        'materialize_elite_skill.py', '--clip', clip, '--out', str(spec)],
                       cwd=H3, check=True, capture_output=True, env={**os.environ, 'PYTHONPATH': str(H3)})
    return spec

def launch(clip, gpu):
    name = f'skill_{short(clip)}'
    root = RUNS / name
    root.mkdir(parents=True, exist_ok=True)
    spec = materialize(clip)
    cmd = ['bash', 'train_v3.sh', '--skill', str(spec), '--run-root', str(root),
           '--gpus', f'{gpu},{gpu}', '--seed', '0']
    with open(root/'launch.log', 'w') as lf:
        subprocess.Popen(cmd, cwd=H3, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    return str(root)

def main():
    SWEEP.mkdir(parents=True, exist_ok=True)
    queue = list(CLIPS)
    active, done, failed = {}, [], []
    for c in list(queue):
        r = RUNS / f'skill_{short(c)}'
        if r.exists() and run_state(r) == 'done':
            queue.remove(c); done.append(c)
    while queue or active:
        for gpu in GPUS:
            if gpu not in active and queue:
                c = queue.pop(0)
                try:
                    root = launch(c, gpu)
                    active[gpu] = (c, root)
                    print(f'[sweep] launch {short(c)} on gpu{gpu}', flush=True)
                except Exception as e:
                    failed.append(c)
                    print(f'[sweep] {short(c)} LAUNCH_FAIL {e}', flush=True)
                time.sleep(20)
        time.sleep(60)
        for gpu in list(active):
            c, root = active[gpu]
            st = run_state(root)
            if st in ('done', 'failed'):
                (done if st == 'done' else failed).append(c)
                print(f'[sweep] {short(c)} {st} (gpu{gpu} freed)', flush=True)
                del active[gpu]
        status = {'done': [short(c) for c in done], 'failed': [short(c) for c in failed],
                  'active': {str(g): short(v[0]) for g, v in active.items()},
                  'queued': [short(c) for c in queue], 'updated': time.strftime('%H:%M:%S')}
        (SWEEP/'status.json').write_text(json.dumps(status, indent=1, ensure_ascii=False))
    print('[sweep] ALL FINISHED', flush=True)

if __name__ == '__main__':
    main()
