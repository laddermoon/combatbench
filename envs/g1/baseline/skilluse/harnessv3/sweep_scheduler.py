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
TRACKERS = ('any2track-v2 bfm-zero cordev grit heft holomotion holomotion-v1-3-1 holomotion-v1-3-2 '
            'holomotion-v1-4-1 holomotion-v1-5-0 holomotion-v2-0-0 humanoid-gpt humanoid-gpt-transformer-216 '
            'mimic-lite mosaic omnixtreme pintracker-s pintracker-l pmt-rgmt protomotions scalebfm-m '
            'sonic-low-latency sonic-original sonic-v1-1 teleopit twist2 ufo').split()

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
    name = f'atkscanfx_{safe(tracker)}'
    root = RUNS / name
    root.mkdir(parents=True, exist_ok=True)
    cmd = ['bash', 'train_v3.sh', '--skill', str(SKILL), '--run-root', str(root),
           '--gpus', f'{gpu},{gpu}', '--seed', '0', '--atk-tracker', tracker]
    with open(root/'launch.log', 'w') as lf:
        subprocess.Popen(cmd, cwd=H3, stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return str(root)

SKILL_RUNS = ('skill_k_g16_double_kick skill_k_g18_push_kick_right skill_k_g3_front_kick '
              'skill_k_g3_sidekick_leading_right skill_k_g5_back_kick skill_k_g8_roundhouse_left '
              'skill_p_e12_backfist_right skill_p_e15_body_jab_right skill_p_e2_jab_right '
              'skill_p_e5_hook_left skill_p_e6_hook_right').split()

def wait_skill_sweep():
    print('[sweep] waiting for EXP006 skill sweep to finish...', flush=True)
    while True:
        pending = [r for r in SKILL_RUNS
                   if not ((RUNS/r/'attacker/final_policy.pt').exists() and (RUNS/r/'defender/final_policy.pt').exists())]
        alive = subprocess.run(['pgrep','-f','train_league_specialist'],capture_output=True).returncode == 0
        if not pending and not alive:
            print('[sweep] EXP006 finished, starting tracker sweep', flush=True)
            return
        print(f'[sweep] still waiting: pending={len(pending)} alive={alive}', flush=True)
        time.sleep(300)

def main():
    SWEEP.mkdir(parents=True, exist_ok=True)
    wait_skill_sweep()
    queue = list(TRACKERS)
    # 跳过已完成的(可重入)
    active = {}  # gpu -> (tracker, root)
    done, failed = [], []
    for t in list(queue):
        r = RUNS / f'atkscanfx_{safe(t)}'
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
