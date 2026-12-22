"""meta-vs-meta 对决: 两侧都挂完整 league 栈(meta + 14 专员), 各自使用自己的 tracker。

用于 5-tracker × 2-seed 组内循环赛: 检验 seed 分组间的排名一致性。
确定性语义(部署口径): 双侧 meta 与专员均 argmax;q>0 时续播覆盖作为环境规则生效(本批 run 均为 V1.1 q=0)。

用法:
  python meta_vs_meta_eval.py --run-a runs/league_v1_1_sm_mu10_x1 --run-b runs/league_v1_1_holo_mu10_x1 \
      --nenv 10 --macros 300 --out /tmp/mvm_a_vs_b.json
输出 net/dealt/taken 均为 robot_a(run-a) 视角。
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'trackers'))
import cont_bias  # noqa: E402
from meta_spec_eval import load_meta_actor  # noqa: E402
from train_league_meta import load_league_skills  # noqa: E402
from specialist_common import build_masks  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402


@torch.no_grad()
def run_match_mvm(h, stack_a, stack_b, nenv, macros, dev):
    """双侧 meta 栈对决;返回 robot_a 视角指标。"""
    meta_a, skills_a = stack_a
    meta_b, skills_b = stack_b

    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    dealt = torch.zeros(nenv, device=dev)
    taken = torch.zeros(nenv, device=dev)
    falls_a = torch.zeros(nenv, device=dev)
    falls_b = torch.zeros(nenv, device=dev)
    dist_sum = torch.zeros(nenv, device=dev)
    pick_hist = {'a': Counter(), 'b': Counter()}
    for t in range(macros):
        acts = [None, None]
        for rb, (meta, skills) in enumerate(((meta_a, skills_a), (meta_b, skills_b))):
            obs = obs_cat(rb)
            pick = cont_bias.actor_logits(meta, obs).argmax(dim=1)
            for idx in pick.cpu().tolist():
                pick_hist['ab'[rb]][idx] += 1
            cand = cont_bias.candidates(h, rb)
            act = torch.zeros(nenv, dtype=torch.long, device=dev)
            for seat in torch.unique(pick).cpu().tolist():
                sel = (pick == seat).nonzero(as_tuple=False).squeeze(-1)
                if len(sel) == 0:
                    continue
                act[sel] = cont_bias.det_forward(skills[seat], obs[sel], cand[sel])
            acts[rb] = act
        _, _, _, ex = h.macro_step(acts[0], acts[1])
        dealt += ex['dmg_dealt']
        taken += ex['dmg_taken']
        falls_a += ex['fell_a'].float()
        falls_b += ex['fell_b'].float()
        d = h.pair_distance()
        dist_sum += d.squeeze(-1) if d.dim() > 1 else d
    net = (dealt - taken).cpu()
    return {
        'dealt_per_ep': dealt.mean().item(), 'taken_per_ep': taken.mean().item(),
        'net_mean': net.mean().item(), 'net_std': net.std().item(),
        'wins': int((net > 0.05).sum()), 'losses': int((net < -0.05).sum()),
        'draws': int((net.abs() <= 0.05).sum()),
        'avg_dist': (dist_sum / macros).mean().item(),
        'falls_a_per_ep': falls_a.mean().item(), 'falls_b_per_ep': falls_b.mean().item(),
        'pick_a': {str(k): v for k, v in pick_hist['a'].items()},
        'pick_b': {str(k): v for k, v in pick_hist['b'].items()},
    }


def load_stack(run_root, n_seats, num_obs, n_anchors, dev, final_gen=16):
    run_root = Path(run_root)
    skills = load_league_skills(run_root / 'sync', final_gen, n_seats, num_obs, n_anchors, dev)
    meta, _ = load_meta_actor(run_root / 'meta' / 'final_policy.pt', num_obs, len(skills), dev)
    return meta, skills


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-a', required=True)
    p.add_argument('--run-b', required=True)
    p.add_argument('--tracker-a', required=True)
    p.add_argument('--tracker-b', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--nenv', type=int, default=10)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--final-gen', type=int, default=16)
    p.add_argument('--out', required=True)
    p.add_argument('--stiffhip', action='store_true', help='hip_pitch 增益 40.2→99.1 因果干预')
    args = p.parse_args()
    dev = args.device
    if args.stiffhip:
        import stiffhip
        stiffhip.apply()

    from graph_harness import GraphHarness, TRACKED_BODIES
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, lib=AMASS_RF,
                     tracker=args.tracker_a)
    if args.tracker_b != args.tracker_a:
        from tracker_base import make_tracker, validate_body_requirements
        tb = make_tracker(args.tracker_b, None, dev, args.nenv, h.action_spec)
        validate_body_requirements(tb, TRACKED_BODIES)
        if hasattr(tb, 'bind_harness'):
            tb.bind_harness(h)
        h._trackers_by_rb = {0: h.tracker, 1: tb}
        print(f'[mvm] dual tracker: rb0={args.tracker_a} rb1={args.tracker_b}', flush=True)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats
    masks, n_attack = build_masks()
    n_seats = n_attack + 1

    stack_a = load_stack(args.run_a, n_seats, num_obs, h.n_anchors, dev, args.final_gen)
    stack_b = load_stack(args.run_b, n_seats, num_obs, h.n_anchors, dev, args.final_gen)

    h.reset()
    h.reset_macro()
    res = run_match_mvm(h, stack_a, stack_b, args.nenv, args.macros, dev)
    res.update({'run_a': args.run_a, 'run_b': args.run_b,
                'tracker_a': args.tracker_a, 'tracker_b': args.tracker_b,
                'nenv': args.nenv, 'macros': args.macros, 'sampling': 'deterministic'})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[mvm] {Path(args.run_a).name} vs {Path(args.run_b).name}: "
          f"net {res['net_mean']:+.3f} W{res['wins']}/L{res['losses']}/D{res['draws']} "
          f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f}", flush=True)


if __name__ == '__main__':
    main()
