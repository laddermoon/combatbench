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


def load_protocol(path):
    """protocol.yaml 为唯一事实源(REVIEW-P0):CLI 仅作覆写,默认值以 yaml 为准。"""
    try:
        import yaml
        return yaml.safe_load(open(path))
    except ImportError:
        # 无 yaml 依赖时的极简解析(本协议文件为扁平两层结构)
        import json as _j
        proto, stack = {}, [(0, None)]
        for line in open(path):
            if line.strip().startswith('#') or not line.strip():
                continue
            indent = len(line) - len(line.lstrip())
            key, _, val = line.strip().partition(':')
            val = val.strip().strip('"').strip("'")
            while stack and indent <= stack[-1][0] and stack[-1][1] is not None:
                stack.pop()
            parent = stack[-1][1]
            tgt = parent if parent is not None else proto
            if val == '':
                tgt[key] = {}
                stack.append((indent, tgt[key]))
            elif val.startswith('{'):
                tgt[key] = {k.strip(): (float(v) if v.strip().replace('.', '').isdigit() else v.strip())
                            for k, v in val.strip('{}').split(',')}
            else:
                try:
                    tgt[key] = float(val) if '.' in val else int(val)
                except ValueError:
                    tgt[key] = val
        return proto


def protocol_hash(proto, extra_files):
    """sha256(protocol 规范化 + 计分表 hash + commit),可比性的机器级凭证。"""
    import hashlib
    h = hashlib.sha256()
    h.update(__import__('json').dumps(proto, sort_keys=True, default=str).encode())
    for f in extra_files:
        fp = Path(f)
        if fp.exists():
            h.update(fp.read_bytes())
    return h.hexdigest()[:16]


def sh(cmd, log_path):
    with open(log_path, 'a') as lf:
        lf.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        lf.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f'阶段失败(rc={r.returncode}),见 {log_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', default=str(HERE / 'protocol.yaml'), help='协议 yaml(唯一事实源)')
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--skill', required=True)
    ap.add_argument('--skill-run-root', required=True,
                    help='该 skill 的参照 run root(supermimic 基线,提供 config/spec/warm init)')
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--budget-boot', type=int, default=100)
    ap.add_argument('--budget-atk', type=int, default=100)
    ap.add_argument('--budget-def', type=int, default=100)
    ap.add_argument('--budget-extra', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=2048)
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

    proto = load_protocol(args.protocol)
    _pb, _tp = proto.get('budgets', {}), proto.get('topology', {})
    # CLI 默认与 yaml 对齐:yaml 优先,CLI 显式值覆盖(简易合并:yaml 为准,因 CLI 默认值已同步)
    for key, grp in (('rounds', None),):
        pass
    if 'rounds' in proto and args.rounds == 8:
        args.rounds = int(proto['rounds'])
    for bud, key in (('boot', 'budget_boot'), ('atk', 'budget_atk'), ('def', 'budget_def'), ('extra', 'budget_extra')):
        if bud in _pb:
            setattr(args, key, int(_pb[bud]))
    args.budget_atk_first = int(_pb.get('atk_first', args.budget_atk))
    args.gate_a1_income = float(proto.get('gate', {}).get('a1_income_min', 2.0))
    if 'attacker' in _tp:
        args.atk_num_envs = int(_tp['attacker'].get('num_envs', 2048))
        args.atk_num_steps = int(_tp['attacker'].get('num_steps', 16))
    if 'defender' in _tp:
        args.def_num_envs = int(_tp['defender'].get('num_envs', 2048))
        args.def_num_steps = int(_tp['defender'].get('num_steps', 8))
    _os = proto.get('opponent_sampling', {})
    if _os.get('weight_mode'):
        args.weight_mode = str(_os['weight_mode'])

    p_hash = protocol_hash(proto, [H3 / 'strike_parts.py', H3 / 'strike_scoring.py'])
    fingerprint = {'rounds': args.rounds, 'boot': args.budget_boot, 'atk': args.budget_atk,
                   'atk_first': int(_pb.get('atk_first', args.budget_atk)),
                   'def': args.budget_def, 'extra': args.budget_extra,
                   'atk_topo': [args.atk_num_envs, args.atk_num_steps],
                   'def_topo': [args.def_num_envs, args.def_num_steps],
                   'tracker': args.tracker, 'skill': args.skill, 'seed': args.seed,
                   'protocol_hash': p_hash}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'state.json'
    state = json.load(open(state_path)) if state_path.exists() else {'done': [], 't0': time.time()}
    # REVIEW-P1 修复:resume 时校验配置指纹一致,不一致则拒绝静默续跑
    if state.get('fingerprint') and state['fingerprint'] != fingerprint:
        raise RuntimeError(f'state 指纹与当前配置不一致,拒绝续跑(防止改参后静默跳阶段)。'
                           f'旧={state["fingerprint"]} 新={fingerprint}')
    state['fingerprint'] = fingerprint
    json.dump(state, open(state_path, 'w'), indent=2)
    log = out / 'driver.log'

    def mark(stage):
        state['done'].append(stage)
        json.dump(state, open(state_path, 'w'), indent=2)
        # REVIEW-P2 磁盘纪律:阶段完成后删除 runner 中间 ckpt(final_policy.pt 已落盘)
        stage_dir = out / stage
        if stage_dir.is_dir():
            for ck in stage_dir.glob('model_*.pt'):
                ck.unlink()

    def done(stage):
        return stage in state['done']

    root = args.skill_run_root
    # ---- A0:攻击谱系祖先(随机初始化 artifact,V31Spec §2)----
    # 同一 artifact 双重角色:D0 的冻结对手 + A1 的训练起点。
    a0_pol = out / 'A0.pt'
    if not a0_pol.exists():
        sh([VENV_PY, HERE / 'random_attacker_gen.py', '--template',
            Path(root) / 'attacker' / 'final_policy.pt', '--out', a0_pol, '--seed', args.seed], log)
    if not done('D0'):
        sh([VENV_PY, H3 / 'train_probe.py', '--run-root', root, '--probe-role', 'defender',
            '--init', 'cold',
            '--frozen-policy', a0_pol, '--num-updates', args.budget_boot,
            '--num-envs', args.def_num_envs or args.num_envs, '--num-steps', args.def_num_steps,
            '--seed', args.seed, '--device', args.device,
            '--out-dir', out / 'D0'], log)
        mark('D0')

    # ---- K 轮交替 ----
    for r in range(1, args.rounds + 1):
        a, d = f'A{r}', f'D{r}'
        if not done(a):
            pool = [out / f'D{i}' / 'final_policy.pt' for i in range(0, r)]
            init = ['--init-from', str(out / f'A{r-1}' / 'final_policy.pt')] if r > 1 else ['--init-from', str(a0_pol)]
            a_budget = args.budget_atk_first if r == 1 else args.budget_atk   # 初代 200upd(协议决议)
            sh([VENV_PY, HERE / 'train_probe_pool.py', '--run-root', root, '--probe-role', 'attacker',
                '--pool'] + pool + ['--weight-mode', args.weight_mode,
                '--num-updates', a_budget, '--num-envs', args.atk_num_envs or args.num_envs, '--num-steps', args.atk_num_steps,
                '--seed', args.seed, '--device', args.device,
                '--out-dir', out / a] + init, log)
            mark(a)
            # §3.5 初代熔断门:A1 对 D0 穿透速率低于门限,中止细胞(级联污染止损)
            if a == 'A1':
                import json as _j
                pm = out / 'A1' / 'probe_meta.json'
                rates = _j.load(open(pm)).get('final_income_rates', {}) if pm.exists() else {}
                best = max(rates.values()) if rates else 0.0
                if best < args.gate_a1_income:
                    state['aborted'] = f'gate_a1_income: best={best:.2f} < {args.gate_a1_income}'
                    _j.dump(state, open(state_path, 'w'), indent=2)
                    with open(log, 'a') as lf:
                        lf.write(f'[gate] A1 收入 {best:.2f}/min 低于门限 {args.gate_a1_income},'
                                 f'细胞熔断(谱系级联污染止损),详见 spec §3.5\n')
                    return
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
    argmin_d = min(incomes, key=incomes.get)
    # REVIEW-P1: aux 指标从 argmin 局 eval 补齐
    aux = {}
    try:
        st_aux = json.load(open(out / f'evalroot_{argmin_d}' / 'eval_stats.json'))
        m_aux, dg_aux = st_aux.get('metrics', {}), st_aux.get('diagnostics', {})
        aux = {'hit_rate': m_aux.get('hit_rate'), 'exec_per_min': m_aux.get('exec_per_min'),
               'knockdowns_per_min': m_aux.get('knockdowns_per_min'),
               'core_share': dg_aux.get('core_share'), 'd_mean': dg_aux.get('d_mean'),
               'tier_hits': dg_aux.get('tier_hits')}
    except Exception:
        pass
    train_updates = {'D0': args.budget_boot}
    for r in range(1, args.rounds + 1):
        train_updates[f'A{r}'] = args.budget_atk
        train_updates[f'D{r}'] = args.budget_def
    train_updates['Afinal'] = args.budget_extra
    result = {
        'schema': 'combatbench.v31-assay/v1',
        'tracker': args.tracker, 'skill': args.skill, 'seed': args.seed,
        'rounds': args.rounds,
        'protocol_hash': p_hash,
        'protocol_file': str(args.protocol),
        'budgets': {'boot': args.budget_boot, 'atk': args.budget_atk,
                    'def': args.budget_def, 'extra': args.budget_extra},
        'train_updates': train_updates,
        'metric': {'income_min': imin, 'income_vector': incomes,
                   'argmin_defender': argmin_d, 'aux': aux},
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
