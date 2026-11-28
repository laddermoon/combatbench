"""WM benchmark trainer — faithful official protocol on our env data.

Pipeline:
  1. load episodes npz (wmbench.collect)
  2. 90/10 episode split (stratified by mode)
  3. fit input/delta normalization on train transitions
  4. train on 8-step autoregressive windows (state MSE + termination BCE)
  5. qualification gate vs constant-velocity baseline at H=1/8/32

Run:  python -m baseline.framework.dynabptt.wmbench.run \
          --data wm_data.npz --updates 4000 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .wm import (DELTA_DIM, WorldModel, integrate, normalized_state_error,
                 rollout_baseline, rollout_states, state_delta_targets,
                 world_model_loss)

WINDOW = 8
EVAL_HORIZONS = (1, 8, 32)


def load_episodes(path: str, device: str):
    d = np.load(path, allow_pickle=True)
    eps = []
    for i in range(len(d["cs"])):
        eps.append({
            "cs": torch.as_tensor(d["cs"][i], device=device),
            "act": torch.as_tensor(d["act"][i], device=device),
            "term": torch.as_tensor(d["term"][i], device=device),
            "mode": str(d["mode"][i]),
        })
    return eps


def split_episodes(eps, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for mode in ("uniform", "rwalk", "stand", "idle"):
        idx = [i for i, e in enumerate(eps) if e["mode"] == mode]
        rng.shuffle(idx)
        k = max(1, int(len(idx) * val_frac))
        val += idx[:k]
        train += idx[k:]
    return [eps[i] for i in train], [eps[i] for i in val]


def window_starts(eps, length):
    """(ep_idx, start) for all fully-valid windows of `length`."""
    pairs = []
    for i, e in enumerate(eps):
        pairs += [(i, t) for t in range(0, len(e["act"]) - length + 1)]
    return pairs


def gather_window(eps, ep_idx, start, length):
    e = eps[ep_idx]
    return {
        "state": e["cs"][start:start + length],          # (L, 55)
        "action": e["act"][start:start + length],        # (L, 21)
        "next_state": e["cs"][start + 1:start + length + 1],
        "terminated": e["term"][start:start + length],
    }


def batch_windows(eps, pairs, batch, length, generator):
    idx = torch.randint(len(pairs), (batch,), generator=generator,
                        device=eps[0]["cs"].device)
    ws = [gather_window(eps, *pairs[int(i)], length) for i in idx]
    return {k: torch.stack([w[k] for w in ws]) for k in ws[0]}


def make_mask(terminated: torch.Tensor) -> torch.Tensor:
    """Valid transitions: a transition is valid unless a done occurred
    strictly before it (the terminating transition itself is real data)."""
    done_before = torch.cat(
        (torch.zeros_like(terminated[:, :1]), terminated[:, :-1]), 1)
    return (~done_before.cumsum(1).bool())


def evaluate(model, val_eps, device, batch_size=64, windows_per_h=256,
             seed=0):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    report = {"horizons": {}}
    with torch.no_grad():
        for h in EVAL_HORIZONS:
            pairs = window_starts(val_eps, h)
            if not pairs:
                report["horizons"][h] = {"available": False}
                continue
            sel = torch.randperm(len(pairs), generator=gen,
                                 device=device)[:windows_per_h]
            nrm_m, nrm_b, brier_m, brier_b = [], [], [], []
            qdrift, modes_seen = 0.0, set()
            for s in range(0, len(sel), batch_size):
                batch_pairs = [pairs[int(i)] for i in sel[s:s + batch_size]]
                ws = [gather_window(val_eps, *p, h) for p in batch_pairs]
                modes_seen.update(val_eps[p[0]]["mode"] for p in batch_pairs)
                state = torch.stack([w["state"] for w in ws])[:, 0]
                actions = torch.stack([w["action"] for w in ws])
                target = torch.stack([w["next_state"] for w in ws])
                term = torch.stack([w["terminated"] for w in ws])
                mask = make_mask(term)
                pred_m = rollout_states(model, state, actions, mask)
                pred_b = rollout_baseline(state, h, mask)
                final_t = target[:, -1]
                nrm_m.append(normalized_state_error(pred_m[:, -1], final_t))
                nrm_b.append(normalized_state_error(pred_b[:, -1], final_t))
                logits = model.termination(pred_m)["termination_logit"]
                p = logits.sigmoid().clamp(1e-6, 1 - 1e-6)
                brier_m.append(((p - term.float()) ** 2).mean(-1))
                prior = term.float().mean().clamp(1e-6, 1 - 1e-6)
                brier_b.append(((prior - term.float()) ** 2).mean(-1))
                qn = (pred_m[..., 3:7].norm(dim=-1) - 1).abs().max()
                qdrift = max(qdrift, float(qn))
            nm, nb = torch.cat(nrm_m), torch.cat(nrm_b)
            report["horizons"][h] = {
                "available": True,
                "windows": len(sel),
                "modes": sorted(modes_seen),
                "model_nrmse": float(nm.mean()),
                "baseline_nrmse": float(nb.mean()),
                "ratio": float(nm.mean() / nb.mean().clamp_min(1e-12)),
                "model_brier": float(torch.cat(brier_m).mean()),
                "prior_brier": float(torch.cat(brier_b).mean()),
                "max_quat_norm_error": qdrift,
            }
    checks = {
        f"beats_baseline_{h}": (
            report["horizons"][h].get("available")
            and report["horizons"][h]["model_nrmse"]
            < report["horizons"][h]["baseline_nrmse"])
        for h in (1, 8)
    }
    checks["stable_32"] = (
        report["horizons"].get(32, {}).get("available", False)
        and report["horizons"][32]["max_quat_norm_error"] < 1e-4)
    checks["mode_coverage"] = all(
        set(report["horizons"][h].get("modes", []))
        == {"uniform", "rwalk", "stand", "idle"}
        for h in EVAL_HORIZONS if report["horizons"][h].get("available"))
    report["qualification"] = {
        "checks": checks, "candidate_for_bptt": all(checks.values())}
    model.train()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    eps = load_episodes(args.data, args.device)
    train_eps, val_eps = split_episodes(eps, seed=args.seed)
    n_tr = sum(len(e["act"]) for e in train_eps)
    print(f"train {len(train_eps)} eps / {n_tr} transitions | "
          f"val {len(val_eps)} eps", flush=True)

    model = WorldModel().to(args.device)
    gen = torch.Generator(device=args.device).manual_seed(args.seed)

    # normalization from train transitions (flattened)
    idx = torch.randperm(n_tr, generator=gen, device=args.device)[:65536]
    flat_s, flat_a, flat_n = [], [], []
    cnt = 0
    for e in train_eps:
        take = max(0, min(len(e["act"]), 65536 // max(1, len(train_eps)) + 8))
        flat_s.append(e["cs"][:-1][:take])
        flat_a.append(e["act"][:take])
        flat_n.append(e["cs"][1:][:take])
        cnt += take
        if cnt >= len(idx):
            break
    model.fit_normalization(
        torch.cat(flat_s), torch.cat(flat_a), torch.cat(flat_n))

    pairs = window_starts(train_eps, WINDOW)
    print(f"{len(pairs)} train windows of {WINDOW}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.updates, eta_min=args.lr * 0.01)

    t0 = time.time()
    history = []
    for u in range(1, args.updates + 1):
        b = batch_windows(train_eps, pairs, args.batch, WINDOW, gen)
        mask = make_mask(b["terminated"])
        pred = rollout_states(model, b["state"][:, 0], b["action"], mask)
        logits = model.termination(pred)["termination_logit"]
        loss, parts = world_model_loss(
            pred, logits, b["next_state"], b["terminated"], mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if u % args.log_every == 0 or u == 1:
            rec = {"u": u, "loss": float(loss), "state": float(parts["state"]),
                   "term": float(parts["termination"]),
                   "grad": float(norm), "lr": sched.get_last_lr()[0],
                   "s": time.time() - t0}
            history.append(rec)
            print(json.dumps(rec), flush=True)
        if u % args.eval_every == 0 or u == args.updates:
            rep = evaluate(model, val_eps, args.device, seed=args.seed)
            line = {f"h{h}": {"m": round(rep["horizons"][h].get(
                        "model_nrmse", -1), 4),
                    "b": round(rep["horizons"][h].get(
                        "baseline_nrmse", -1), 4)}
                    for h in rep["horizons"]}
            print(json.dumps({"eval_u": u, "nrmse": line,
                              "qual": rep["qualification"]}), flush=True)

    out = args.out or str(Path(args.data).with_suffix(".wm.pt"))
    torch.save({"model": model.state_dict(), "history": history}, out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
