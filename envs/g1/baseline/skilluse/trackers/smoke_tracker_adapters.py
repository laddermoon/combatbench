"""Contract smoke for registered CombatBench tracker adapters.

Builds one shared harness environment, then checks every selected adapter for:
registration/construction, (n,29) finite canonical actions on both robots, and one
integrated macro_step.  This is an interface smoke test, not a tracking-quality gate.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'harnessv1'))  # graph_harness 等代码件

from graph_harness import GraphHarness  # noqa: E402
import tracker_base  # noqa: E402
from tracker_base import HarnessActionSpec  # noqa: E402


def action_spec_from_env(h: GraphHarness) -> HarnessActionSpec:
    ent = h.env.scene['robot_a']
    term = h.env.action_manager.get_term('robot_a_joint_pos')
    target = tuple(term.target_names)
    sc = term.scale
    scale = (sc[0] if torch.is_tensor(sc) and sc.dim() > 0
             else torch.full((len(target),), float(sc))).to(h.device).float()
    djp = ent.data.default_joint_pos[0].to(h.device).float()
    idx = [list(ent.joint_names).index(j) for j in target]
    djp = djp[torch.as_tensor(idx, device=h.device)]
    return HarnessActionSpec(target, h.graph_lib.lib_joint_names, djp, scale)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tracker', action='append', default=[], help='test one name; repeatable')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--lib', default='/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf')
    p.add_argument('--skip-gencoord', action='store_true')
    args = p.parse_args()

    h = GraphHarness(num_envs=1, device=args.device, tracker='cordev', lib=args.lib)
    spec = action_spec_from_env(h)
    tracker_base.scan_tracker_adapters()
    names = args.tracker or sorted(tracker_base.TRACKERS)
    rows = []
    for name in names:
        if name == 'gencoord' and args.skip_gencoord:
            continue
        t0 = time.time()
        try:
            ad = tracker_base.make_tracker(name, None, args.device, 1, spec)
            h.tracker = ad
            h.tracker_type = name
            h.reset()
            h.reset_macro()
            maxabs = 0.0
            for rb, which in ((0, 'robot_a'), (1, 'robot_b')):
                window = h.graph_lib.build_raw_ref_window(
                    h.motion_id[:, rb], h.frame_id[:, rb], rb, ad.ref_spec)
                act = ad.act(h.env.scene[which], window, rb)
                if act.shape != (1, 29):
                    raise AssertionError(f'{name} rb{rb} bad action shape {tuple(act.shape)}')
                if not torch.isfinite(act).all():
                    raise AssertionError(f'{name} rb{rb} nonfinite action')
                maxabs = max(maxabs, float(act.abs().max().detach().cpu()))
            idle = torch.full((1,), int(h.a_idle), dtype=torch.long, device=args.device)
            h.macro_step(idle, idle)
            rows.append((name, 'ok', f'maxabs={maxabs:.3f}', f'{time.time()-t0:.1f}s'))
            del ad
            h.tracker = None
        except Exception as exc:
            rows.append((name, 'FAIL', type(exc).__name__, str(exc)[:240].replace('\n', ' ')))
            traceback.print_exc(limit=3)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(rows[-1], flush=True)

    print('\nSUMMARY')
    for row in rows:
        print(*row, sep='\t')
    ok = sum(r[1] == 'ok' for r in rows)
    print(f'ok_count {ok} fail {len(rows)-ok}')
    return 0 if ok == len(rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
