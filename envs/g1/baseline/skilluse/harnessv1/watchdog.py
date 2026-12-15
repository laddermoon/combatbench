"""训练看门狗:监控进度 + 里程碑自动评测。

每 10 分钟检查一次:
- 进程存活/奖励趋势(平坦或NaN报警)
- 到达里程碑 update 时自动跑 viz_checkpoint 出视频+诊断
日志写在 run 目录 watchdog.log。
"""
import re
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(sys.argv[1])
MILESTONES = [300, 1000, 3000, 6000, 10000]
PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'
HERE = Path(__file__).parent
LOG = RUN / 'watchdog.log'


def log(msg):
    line = time.strftime('[%H:%M] ') + msg
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def read_progress():
    txt = (RUN / 'train.log').read_text(errors='ignore') if (RUN / 'train.log').exists() else ''
    rews = [float(m) for m in re.findall(r'Mean reward:\s*(-?[\d.]+)', txt)]
    return len(rews), rews


done_ms = set()
last_n = 0
stall_count = 0
while True:
    n, rews = read_progress()
    alive = subprocess.run(['pgrep', '-f', 'train_rslrl.py'], capture_output=True).returncode == 0
    if not alive:
        log(f'ALERT: 训练进程消失 at u{n}')
        if n >= 9990:
            log('训练完成,看门狗退出')
            break
    if n != last_n:
        if rews:
            tail = rews[-20:]
            log(f'u{n} reward mean20={sum(tail)/len(tail):.2f} max20={max(tail):.2f}')
        last_n = n
        stall_count = 0
    else:
        stall_count += 1
        if stall_count >= 3 and alive:
            log(f'WARN: 30分钟无新 update (u{n})')
    for ms in MILESTONES:
        if n >= ms and ms not in done_ms:
            done_ms.add(ms)
            ckpt = RUN / f'model_{ms - ms % 50}.pt'
            if not ckpt.exists():
                cks = sorted(RUN.glob('model_*.pt'), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
                ckpt = cks[-1] if cks else None
            if ckpt:
                log(f'里程碑 u{ms}: 评测 {ckpt.name}')
                r = subprocess.run(
                    [PY, str(HERE / 'viz_checkpoint.py'), '--ckpt', str(ckpt), '--steps', '150'],
                    capture_output=True, text=True, cwd=str(HERE),
                    env={'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': '6'})
                out = [l for l in r.stdout.splitlines() if '伤害' in l or '距离' in l or 'video' in l]
                for l in out:
                    log('  ' + l)
                if r.returncode != 0:
                    log('  评测失败: ' + r.stderr.strip().splitlines()[-1][:150] if r.stderr.strip() else '  评测失败')
    if n >= 10000:
        log('到达 u10000,看门狗退出')
        break
    time.sleep(600)
