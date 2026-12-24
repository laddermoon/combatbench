"""V3.1 assay 驱动器:单细胞全流程(交替 IBR + 终代评估 + JSON)。

协议见 V31_DESIGN v3.0 §2。状态机幂等重入:run 目录 state.json 记录已完成阶段,
中断后重跑同命令自动续。每阶段产物 final_policy.pt 落盘即 checkpoint。

阶段序列(K 轮):
  D0    defender vs 随机 attacker(单对手 train_probe)
  循环 r=1..K:
    A_r attacker vs 池 {D0..D_{r-1}}(train_probe_pool,inv_income 加权)
    D_r defender 续训 vs A_r 单对手(train_probe,--init-from D_{r-1})
  Afinal attacker 续训 vs 池 {D0..D_K}(train_probe_pool,--init-from A_K,B_extra)
  eval  Afinal vs 每只 D_i 逐个 canonical eval -> income_vector,min 入 JSON
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
H3 = HERE.parent
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'


def sh(cmd, log_path):
    with open(log_path, 'a') as lf:
        lf.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        lf.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f'阶段失败(rc={r.returncode}),见 {log_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--skill', required=True)
    ap.add_argument('--skill-run-root', required=True,
                    help='该 skill 的参照 run root(supermimic 基线,提供 config/spec/warm init)')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--budget-boot', type=int, default=150)
    ap.add_argument('--budget-atk', type=int, default=250)
    ap.add_argument('--budget-def', type=int, default=125)
    ap.add_argument('--budget-extra', type=int, default=250)
    ap.add_argument('--num-envs', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--weight-mode', default='inv_income', choices=('uniform', 'inv_income'))
    ap.add_argument('--atk-num-envs', type=int, default=None, help='非对称拓扑:attacker envs(缺省=num-envs)')
    ap.add_argument('--atk-num-steps', type=int, default=16)
    ap.add_argument('--def-num-envs', type=int, default=None, help='非对称拓扑:defender envs(缺省=num-envs)')
    ap.add_argument('--def-num-steps', type=int, default=8, help='defender 视野短,默认更小')
    ap.add_argument('--eval-nenv', type=int, default=16)
    ap.add_argument('--eval-macros', type=int, default=300)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.json'
    state = json.load(open(state_path)) if state_path.exists() else {'done': [], 't0': time.time()}
    log = out / 'driver.log'

    def mark(stage):
        state['done'].append(stage)
        json.dump(state, open(state_path, 'w'), indent=2)

    def done(stage):
        return stage in state['done']

    root = args.skill_run_root
    # ---- D0: defender vs 随机 attacker ----
    rand_pol = out / 'random_attacker.pt'
    if not rand_pol.exists():
        sh([VENV_PY, HERE / 'random_attacker_gen.py', '--template',
            Path(root) / 'attacker' / 'final_policy.pt', '--out', rand_pol, '--seed', args.seed], log)
    if not done('D0'):
        sh([VENV_PY, H3 / 'train_probe.py', '--run-root', root, '--probe-role', 'defender',
            '--frozen-policy', rand_pol, '--num-updates', args.budget_boot,
            '--num-envs', args.def_num_envs or args.num_envs, '--num-steps', args.def_num_steps,
            '--seed', args.seed, '--device', args.device,
            '--out-dir', out / 'D0'], log)
        mark('D0')

    # ---- K 轮交替 ----
    for r in range(1, args.rounds + 1):
        a, d = f'A{r}', f'D{r}'
        if not done(a):
            pool = [out / f'D{i}' / 'final_policy.pt' for i in range(0, r)]
            init = ['--init-from', str(out / f'A{r-1}' / 'final_policy.pt')] if r > 1 else []
            sh([VENV_PY, HERE / 'train_probe_pool.py', '--run-root', root, '--probe-role', 'attacker',
                '--pool'] + pool + ['--weight-mode', args.weight_mode,
                '--num-updates', args.budget_atk, '--num-envs', args.atk_num_envs or args.num_envs, '--num-steps', args.atk_num_steps,
                '--seed', args.seed, '--device', args.device,
                '--out-dir', out / a] + init, log)
            mark(a)
        if not done(d):
            sh([VENV_PY, H3 / 'train_probe.py', '--run-root', root, '--probe-role', 'defender',
                '--frozen-policy', out / a / 'final_policy.pt',
                '--init-from', out / f'D{r-1}' / 'final_policy.pt',
                '--num-updates', args.budget_def, '--num-envs', args.def_num_envs or args.num_envs, '--num-steps', args.def_num_steps,
                '--seed', args.seed, '--device', args.device,
                '--out-dir', out / d], log)
            mark(d)

    # ---- Afinal 加训 ----
    if not done('Afinal'):
        pool = [out / f'D{i}' / 'final_policy.pt' for i in range(0, args.rounds + 1)]
        sh([VENV_PY, HERE / 'train_probe_pool.py', '--run-root', root, '--probe-role', 'attacker',
            '--pool'] + pool + ['--weight-mode', args.weight_mode,
            '--init-from', out / f'A{args.rounds}' / 'final_policy.pt',
            '--num-updates', args.budget_extra, '--num-envs', args.atk_num_envs or args.num_envs, '--num-steps', args.atk_num_steps,
            '--seed', args.seed, '--device', args.device,
            '--out-dir', out / 'Afinal'], log)
        mark('Afinal')

    # ---- eval:Afinal vs 每只 D_i ----
    # 装配法:symlink run root(EXP001 已验证),eval_v3 canonical 口径
    incomes = {}
    for i in range(0, args.rounds + 1):
        stage = f'eval_D{i}'
        eroot = out / f'evalroot_D{i}'
        if not done(stage):
            for sub in ('attacker', 'defender'):
                (eroot / sub).mkdir(parents=True, exist_ok=True)
            import os
            src_a, src_d = out / 'Afinal' / 'final_policy.pt', out / f'D{i}' / 'final_policy.pt'
            for src, dst in ((src_a, eroot / 'attacker' / 'final_policy.pt'),
                             (src_d, eroot / 'defender' / 'final_policy.pt'),
                             (Path(root) / 'skill_spec.yaml', eroot / 'skill_spec.yaml'),
                             (Path(root) / 'league_config.json', eroot / 'league_config.json')):
                if dst.exists():
                    dst.unlink()
                os.symlink(Path(src).resolve(), dst)
            sh([VENV_PY, H3 / 'eval_v3.py', '--mode', 'stats', '--run-root', eroot,
                '--nenv', args.eval_nenv, '--macros', args.eval_macros,
                '--out', eroot / 'eval_stats.json', '--device', args.device], log)
            mark(stage)
        st = json.load(open(eroot / 'eval_stats.json'))
        incomes[f'D{i}'] = st['metrics']['zero_sum_income_per_min']

    imin = min(incomes.values())
    result = {
        'schema': 'combatbench.v31-assay/v1',
        'tracker': args.tracker, 'skill': args.skill, 'seed': args.seed,
        'rounds': args.rounds,
        'budgets': {'boot': args.budget_boot, 'atk': args.budget_atk,
                    'def': args.budget_def, 'extra': args.budget_extra},
        'metric': {'income_min': imin, 'income_vector': incomes,
                   'argmin_defender': min(incomes, key=incomes.get)},
        'generations': {
            'attackers': [{'gen': r, 'ckpt': str(out / f'A{r}' / 'final_policy.pt')} for r in range(1, args.rounds + 1)] +
                         [{'gen': 'final', 'ckpt': str(out / 'Afinal' / 'final_policy.pt')}],
            'defenders': [{'gen': i, 'ckpt': str(out / f'D{i}' / 'final_policy.pt')} for i in range(0, args.rounds + 1)],
        },
        'wall_time_s': time.time() - state['t0'], 'run_dir': str(out),
    }
    json.dump(result, open(out / 'result.json', 'w'), indent=2)
    print(f"[v31] DONE income_min={imin:.2f} vector={incomes}", flush=True)


if __name__ == '__main__':
    main()
