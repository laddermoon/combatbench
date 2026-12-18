"""跨 tracker 对决评估:两套 meta+skills 体系各用各的 tracker 同场对战。

科学问题:tracker 是 embodiment 的一部分——stratified eval 只能测体系内强度,
跨 tracker 对决回答"哪套训练体系 embodiment+policy 整体更强"。

实现:GraphHarness 单 tracker 假设不破坏——DualTracker 门面按 rb 分发 act(),
window 在建在 act 内(用各自 tracker 的 ref_spec),harness 主循环零改动。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from league_envs import load_version_actor  # noqa: E402
from meta_spec_eval import load_meta_actor  # noqa: E402
from rslrl_adapter import AMASS_RF  # noqa: E402


class DualTracker:
    """按 rb 分发到两个子 tracker 的门面。

    needs_raw_window=False 告诉 harness 主循环不要建 window(它只会用单一 ref_spec,
    对双 tracker 必错一边);真正的 window 在 act() 内用本子 tracker 自己的 ref_spec 建。
    """

    needs_raw_window = False

    def __init__(self, harness, tracker_a, tracker_b):
        self.h = harness
        self.ta = tracker_a  # 服务 rb=0
        self.tb = tracker_b  # 服务 rb=1

    def act(self, entity, window, rb):
        t = self.ta if rb == 0 else self.tb
        if getattr(t, 'needs_raw_window', True):
            w = self.h.graph_lib.build_raw_ref_window(
                self.h.motion_id[:, rb], self.h.frame_id[:, rb], rb, t.ref_spec)
        else:
            w = None
        return t.act(entity, w, rb)

    def reset(self, env_ids, rb=None):
        # harness 语义:rb=None 表示两机器人都要重置。各子 tracker 只服务自己的 rb 槽。
        if rb is None or rb == 0:
            self.ta.reset(env_ids, 0)
        if rb is None or rb == 1:
            self.tb.reset(env_ids, 1)


def act_sample(actor, obs):
    td = TensorDict({'policy': obs}, batch_size=[obs.shape[0]])
    return actor(td, stochastic_output=True).squeeze(-1).long()


@torch.no_grad()
def run_ensemble(h, meta_a, skills_a, meta_b, skills_b, nenv, macros, dev):
    """双侧 meta+skills 对决。返回 robot_a 视角统计。"""
    def obs_cat(rb):
        base = h._last_obs['actor_a'] if rb == 0 else h._last_obs['actor_b']
        return torch.cat((base, h.cat_onehot_macro(rb)), dim=-1)

    def ensemble_acts(meta, skills, obs):
        picks = act_sample(meta, obs)
        acts = torch.zeros(obs.shape[0], dtype=torch.long, device=dev)
        for seat in torch.unique(picks).cpu().tolist():
            sel = (picks == seat).nonzero(as_tuple=False).squeeze(-1)
            if len(sel) == 0:
                continue
            td = TensorDict({'policy': obs[sel]}, batch_size=[len(sel)])
            acts[sel] = skills[seat](td, stochastic_output=True).squeeze(-1).long()
        return acts, picks

    dealt = torch.zeros(nenv, device=dev)   # a 输出(打在 b 身上)
    taken = torch.zeros(nenv, device=dev)   # a 受到
    dist_sum = torch.zeros(nenv, device=dev)
    picks_a_hist, picks_b_hist = {}, {}
    for _ in range(macros):
        obs_a, obs_b = obs_cat(0), obs_cat(1)
        act_a, pa = ensemble_acts(meta_a, skills_a, obs_a)
        act_b, pb = ensemble_acts(meta_b, skills_b, obs_b)
        for i in pa.cpu().tolist():
            picks_a_hist[i] = picks_a_hist.get(i, 0) + 1
        for i in pb.cpu().tolist():
            picks_b_hist[i] = picks_b_hist.get(i, 0) + 1
        _, _, _, ex = h.macro_step(act_a, act_b)
        dealt += ex['dmg_dealt']
        taken += ex['dmg_taken']
        d = h.pair_distance()
        dist_sum += d.squeeze(-1) if d.dim() > 1 else d
    net = (dealt - taken).cpu()
    return {
        'dealt_per_ep': dealt.mean().item(), 'taken_per_ep': taken.mean().item(),
        'net_mean': net.mean().item(), 'net_std': net.std().item(),
        'wins': int((net > 0.05).sum()), 'losses': int((net < -0.05).sum()),
        'draws': int((net.abs() <= 0.05).sum()),
        'avg_dist': (dist_sum / macros).mean().item(),
        'picks_a': {str(k): v for k, v in sorted(picks_a_hist.items())},
        'picks_b': {str(k): v for k, v in sorted(picks_b_hist.items())},
    }


def load_ensemble(run_dir, num_obs, n_anchors, dev):
    run = Path(run_dir)
    meta, _ = load_meta_actor(run / 'meta' / 'final_policy.pt', num_obs, 14, dev)
    skills = []
    for seat in range(14):
        actor, _ = load_version_actor(run / 'spec' / f'agent{seat}' / 'final_policy.pt',
                                      num_obs, n_anchors, dev)
        skills.append(actor)
    return meta, skills


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-a', required=True, help='robot_a 体系 run 目录(其 tracker 服务 rb0)')
    p.add_argument('--run-b', required=True)
    p.add_argument('--tracker-a', required=True)
    p.add_argument('--tracker-b', required=True)
    p.add_argument('--nenv', type=int, default=64)
    p.add_argument('--macros', type=int, default=300)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--out', default=None)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    dev = args.device

    from graph_harness import GraphHarness
    from tracker_base import make_tracker

    # harness 用 tracker_a 构造(主 tracker 之后会被 DualTracker 替换)
    h = GraphHarness(num_envs=args.nenv, device=dev, auto_reset=True, seed=args.seed,
                     lib=AMASS_RF, tracker=args.tracker_a)
    # 第二 tracker 用同一 action_spec 实例化
    tb = make_tracker(args.tracker_b, None, dev, args.nenv, h.action_spec)
    ta = h.tracker  # harness 已建好的 tracker_a
    h.tracker = DualTracker(h, ta, tb)
    h.reset()
    h.reset_macro()
    num_obs = h._last_obs['actor_a'].shape[-1] + h.n_cats

    meta_a, skills_a = load_ensemble(args.run_a, num_obs, h.n_anchors, dev)
    meta_b, skills_b = load_ensemble(args.run_b, num_obs, h.n_anchors, dev)

    res = run_ensemble(h, meta_a, skills_a, meta_b, skills_b, args.nenv, args.macros, dev)
    res['run_a'] = str(args.run_a)
    res['run_b'] = str(args.run_b)
    res['tracker_a'] = args.tracker_a
    res['tracker_b'] = args.tracker_b
    res['nenv'] = args.nenv
    res['macros'] = args.macros
    print(f"[xtrack] A({args.tracker_a}) vs B({args.tracker_b}): "
          f"net {res['net_mean']:+.3f} W{res['wins']}/L{res['losses']}/D{res['draws']} "
          f"dealt {res['dealt_per_ep']:.2f} taken {res['taken_per_ep']:.2f} dist {res['avg_dist']:.3f}",
          flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(args.out, 'w'), indent=1)
        print(f'[xtrack] saved {args.out}', flush=True)
    h.env.close()


if __name__ == '__main__':
    main()
