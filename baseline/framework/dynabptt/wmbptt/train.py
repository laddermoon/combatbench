"""Balance-standing BPTT trainer — official SuperMimic loop, our task spec.

Per update:
    1. collect N episodes (natural standing reset, actor + sigma noise)
       -> episodic replay buffer
    2. WM phase: several batches of 8-step autoregressive windows
    3. policy phase: imagine H steps from replayed seeds -> ONE actor
       step (BPTT along the WM chain) -> critic fit on the same
       imagined trajectory (GAE targets, continuation = 1 - P_term)
    4. periodic deployment eval: deterministic rollouts from natural
       reset, metric = survival steps

Run:  PYTHONPATH=. python3 -m baseline.framework.dynabptt.wmbptt.train \
          --updates 600 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..hybrid_ppo import gencoord as gc
from ..smbptt.task import analytic_phi
from . import collect as C
from .buffer import ReplayBuffer, make_mask
from .imagine import fit_critic_real, update as imagine_update
from .models import Actor, Critic
from .world import WorldModel, rollout_states, world_model_loss

WINDOW = 8
BP_YAML = ("baseline/humanoid21/blueprints/"
           "basic_balance_v2_phi_dual_env.yaml")


def ep_to_gpu(ep: dict, device: str) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in ep.items()}


def try_step(opt, params) -> bool:
    """Clip + step only if the total grad norm is finite.

    clip_grad_norm_ on NaN grads returns a NaN scale and smears NaN into
    every weight — one bad batch then permanently kills the model (run6
    died this way at u111). Non-finite grads mean the batch was poisoned;
    skipping is the fail-safe, and wm_skip count stays visible in logs.
    """
    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if not torch.isfinite(gnorm):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


def wm_phase(world, buf, opt_w, batches, batch, gen) -> dict:
    parts_acc, n, skips = {}, 0, 0
    for _ in range(batches):
        b = buf.sample_windows(batch, WINDOW, gen)
        if b is None:
            break
        mask = make_mask(b["terminated"])
        pred = rollout_states(world, b["state57"][:, 0], b["action"], mask)
        logits = world.termination(pred)["termination_logit"]
        loss, parts = world_model_loss(
            pred, logits, b["next_state"], b["terminated"], mask)
        opt_w.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skips += 1
            continue
        loss.backward()
        skips += 0 if try_step(opt_w, world.parameters()) else 1
        for k, v in parts.items():
            parts_acc[k] = parts_acc.get(k, 0.0) + float(v)
        n += 1
    out = {k: v / max(n, 1) for k, v in parts_acc.items()}
    if skips:
        out["skip_nan"] = float(skips)
    return out


def real_r_mean(eps_gpu) -> float:
    """Mean per-step r_fall (0.03*phi) on real collected data."""
    rs = []
    for e in eps_gpu:
        rep = gc.represent(e["cs"][1:])
        rs.append(0.03 * analytic_phi(rep).clamp(0.0, 1.0))
    return float(torch.cat(rs).mean()) if rs else 0.0


def eval_deploy(bp, pool, actor, workers, seed, max_steps, n_eps=8):
    """Deterministic policy from natural reset -> survival steps."""
    sd = {k: v.cpu() for k, v in actor.state_dict().items()}
    eps = C.collect(pool, n_eps, min(workers, n_eps), seed, max_steps,
                    actor_sd=sd, sigma=0.0)
    lens = np.array([len(e["act"]) for e in eps])
    return {"eval_steps": float(lens.mean()),
            "eval_min": float(lens.min()), "eval_max": float(lens.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--episodes-per-update", type=int, default=16)
    ap.add_argument("--buffer-capacity", type=int, default=65536)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--warmup-episodes", type=int, default=64)
    ap.add_argument("--warmup-wm-updates", type=int, default=300)
    ap.add_argument("--wm-batches", type=int, default=6)
    ap.add_argument("--wm-batch", type=int, default=256)
    ap.add_argument("--starts", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--real-critic-eps", type=int, default=8,
                    help="episodes sampled per update for real-data critic fit")
    ap.add_argument("--real-critic-batches", type=int, default=8,
                    help="minibatches of real MC-return regression per update")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--actor-lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    bp = str(Path(__file__).resolve().parents[4] / BP_YAML)
    out_dir = Path(args.out_dir or
                   f"baseline/framework/dynabptt/wmbptt/runs/"
                   f"run_{time.strftime('%m%d_%H%M')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    logf = open(out_dir / "metrics.jsonl", "a", buffering=1)

    world = WorldModel().to(dev)
    actor = Actor().to(dev)
    critic = Critic().to(dev)
    opt_w = torch.optim.Adam(world.parameters(), lr=args.lr)
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    buf = ReplayBuffer(dev, capacity=args.buffer_capacity)

    pool = C.make_pool(bp, args.workers)
    sd = {k: v.cpu() for k, v in actor.state_dict().items()}

    # --- warmup: coverage data + WM pretrain ------------------------------
    t0 = time.time()
    eps = C.collect(pool, args.warmup_episodes, args.workers, args.seed,
                    args.max_steps, actor_sd=sd, sigma=0.3,
                    uniform_frac=0.5)
    for e in eps:
        buf.add(ep_to_gpu(e, dev))
    n_tr = sum(len(e["act"]) for e in eps)
    print(f"warmup: {len(eps)} eps / {n_tr} transitions "
          f"({time.time()-t0:.0f}s)", flush=True)

    s = torch.cat([torch.cat((e["cs"][:-1], e["feet"][:-1]), -1)
                   for e in buf.eps])
    a = torch.cat([e["act"] for e in buf.eps])
    ns = torch.cat([torch.cat((e["cs"][1:], e["feet"][1:]), -1)
                    for e in buf.eps])
    world.fit_normalization(s, a, ns)

    for u in range(args.warmup_wm_updates):
        parts = wm_phase(world, buf, opt_w, 1, args.wm_batch, gen)
        if (u + 1) % 100 == 0:
            print(f"wm_warmup {u+1}: {parts}", flush=True)

    # --- main loop ---------------------------------------------------------
    for u in range(1, args.updates + 1):
        rec = {"u": u}
        sd = {k: v.cpu() for k, v in actor.state_dict().items()}
        eps_np = C.collect(pool, args.episodes_per_update, args.workers,
                           args.seed + u, args.max_steps, actor_sd=sd,
                           sigma=args.sigma)
        eps_gpu = [ep_to_gpu(e, dev) for e in eps_np]
        dropped = sum(
            1 for e in eps_gpu if buf.add(e) < len(e["act"]))
        if dropped:
            rec["buf_dropped"] = float(dropped)
        lens = np.array([len(e["act"]) for e in eps_np])
        rec["ep_len"] = float(lens.mean())
        rec["real_r"] = real_r_mean(eps_gpu)
        rec["buf_eps"] = len(buf.eps)
        rec["buf_tr"] = buf.transitions

        rec.update({f"wm_{k}": v for k, v in
                    wm_phase(world, buf, opt_w, args.wm_batches,
                             args.wm_batch, gen).items()})

        starts = buf.sample_starts(args.starts, gen)
        if starts is not None:
            stats = imagine_update(world, actor, critic, opt_a, opt_c,
                                   starts, horizon=args.horizon,
                                   device=dev)
            rec.update(stats)
        # fix A: real-data critic grounding — MC returns, no bootstrap,
        # anchors V so imagined-model errors cannot inflate it.
        rec["vloss_real"] = fit_critic_real(
            critic, opt_c, buf.sample_episodes(
                args.real_critic_eps, gen), gen,
            batch=args.real_critic_batches)

        # fail-loud tripwire: a NaN in any weight means a guard above
        # missed something — better to die here than train garbage on.
        for name, net in (("world", world), ("actor", actor),
                          ("critic", critic)):
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise RuntimeError(
                    f"non-finite {name} weights at update {u}")
        if u % args.eval_every == 0 or u == args.updates:
            rec.update(eval_deploy(bp, pool, actor, args.workers,
                                   args.seed + 10_000 + u,
                                   args.max_steps))
        if u % args.ckpt_every == 0:
            torch.save({"world": world.state_dict(),
                        "actor": actor.state_dict(),
                        "critic": critic.state_dict(),
                        "update": u},
                       out_dir / f"ckpt_u{u:05d}.pt")
        rec["s"] = round(time.time() - t0, 1)
        logf.write(json.dumps(rec) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in rec.items()}), flush=True)

    pool.terminate()
    torch.save({"world": world.state_dict(), "actor": actor.state_dict(),
                "critic": critic.state_dict(), "update": args.updates},
               out_dir / "ckpt_final.pt")
    print(f"done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
