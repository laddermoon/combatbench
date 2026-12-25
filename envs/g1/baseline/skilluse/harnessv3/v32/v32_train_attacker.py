"""V32 attacker 单细胞驱动:装配 cell root + train_probe_pool(attacker vs 8 defender 池)。

与 v31 cell_launcher 同构,但只跑一次 attacker probe(无 defender 谱系、无 assay 状态机):
  - 对手池 = v32/defenders/def_00..07/final_policy.pt(8 个 face+balance defender,全 skill 共用)
  - weight-mode=uniform(协议:对手均匀取 8 defender)
  - init=cold(随机初始化 attacker actor;低层 tracker 由 cell 的 tracker_pair 决定)
  - 预算 300 updates,attacker 拓扑 2048 envs × 16 steps(沿用 v31 protocol topology)
产物: <out-dir>/attacker/final_policy.pt + probe_meta.json + train.log
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent          # harnessv3/v32
H3 = HERE.parent                      # harnessv3
V31 = H3 / 'v31'
VENV_PY = '/data1/mono/things/combatbench/envs/g1/.venv/bin/python'
DEF_POOL_DIR = HERE / 'defenders'     # 默认池:右架 def_00..07 + 左架 def_left_00..07 混合
# 独立 defender(163/195)经 defender_adapter 适配进任意 skill 战斗世界(165+/250+),
# 锚点 0-194 逐位对齐,cross/jab/roundhouse 四 skill 通用同一池。
N_DEFENDERS = 8


def defender_pool(pool_dir: Path):
    paths = ([pool_dir / f'def_0{i}' / 'final_policy.pt' for i in range(N_DEFENDERS)]
             + [pool_dir / f'def_left_0{i}' / 'final_policy.pt' for i in range(N_DEFENDERS)])
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f'V32 defender 池未就绪: {missing}')
    return [str(p) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracker', required=True)
    ap.add_argument('--skill', required=True)
    ap.add_argument('--skill-run-root', required=True)
    ap.add_argument('--device', required=True, help='CUDA_VISIBLE_DEVICES 槽位')
    ap.add_argument('--num-updates', type=int, default=300)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--def-pool-dir', default=str(DEF_POOL_DIR),
                    help='defender 池目录(须与该 skill 的 n_choices 匹配)')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(V31))
    from cell_launcher import assemble   # 复用 v31 细胞装配(league_config 改 tracker + symlink)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cell_root = assemble(args.tracker, Path(args.skill_run_root), out / 'cell_root')

    atk_dir = out / 'attacker'
    atk_dir.mkdir(parents=True, exist_ok=True)
    log_path = out / 'train.log'
    cmd = [VENV_PY, str(V31 / 'train_probe_pool.py'),
           '--run-root', str(cell_root),
           '--probe-role', 'attacker',
           '--pool'] + defender_pool(Path(args.def_pool_dir)) + [
           '--weight-mode', 'uniform',
           '--init', 'cold',
           '--num-updates', str(args.num_updates),
           '--num-envs', str(args.num_envs),
           '--num-steps', str(args.num_steps),
           '--seed', str(args.seed),
           '--device', 'cuda:0',
           '--out-dir', str(atk_dir)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    with open(log_path, 'w') as lf:
        p = subprocess.Popen([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, env=env)
    (out / 'pid').write_text(str(p.pid))
    print(f'[v32-launcher] {args.tracker}__{args.skill} pid={p.pid} dev={args.device}', flush=True)


if __name__ == '__main__':
    main()
