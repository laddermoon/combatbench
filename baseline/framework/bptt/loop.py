"""DynaBPTT training loop for ``ExperimentDynaBPTT`` experiments.

Same orchestration skeleton as ``train_ppo`` — jobs → rollout →
trajectories → update → eval → checkpoint — but the update is
Dyna-style: the trajectories label the world model's heads, the actor
is trained by one BPTT step through an imagined WM chain, and critics
are fitted on imagined λ-returns + real-data MC returns (fix A).

Per update ``u``:

    1. build_jobs(policy_bp, ...)   — experiment contract, unchanged
    2. rollouter.collect(jobs)      — ParallelRollouter, unchanged
    3. build_trajectories(episodes) — the labeler: per-channel reward /
       is_terminated / actor_weight sequences
    4. wm_phase — window batches: state-MSE + per-channel term-BCE +
       reward-MSE (real labels only; heads never train on imagination)
    5. imagine — freeze world+critics, H-step differentiable rollout,
       ONE actor step on J = Σ_c wn_c·(Σγᵗ·alive_c·r_c + γᴴ·alive_c·V_c)
    6. critics — per-channel λ-return fit on the imagined trajectory
       + real-episode MC-return regression (fix A)
    7. optional blend: ``ppo_blend_every=N`` — every N updates also run
       one REAL PPO update on this update's trajectories (accelerator
       fallback — pulls the policy back onto the true objective)
    8. export u{u:05d} → periodic eval via build_jobs(stochastic=False)
       → on_eval (best-of-run, video) → post_update → checkpoint

Checkpoint format is ``algorithm: "bptt"`` — actor + critics + world
model + optimizers + experiment state + RNG.  The episodic buffer is
NOT persisted (v1): a resumed run refills it within a few updates.
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing.process
import os
import random
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from envs.framework.policy import PolicyBlueprint

from baseline.framework.rollout import Episode, ParallelRollouter
from baseline.framework.ppo.experiment import (
    CommonParams, UpdateArtifacts, resolve_update_params,
)
from baseline.framework.ppo.loop import _episode_stats, _spawn_video_render
from baseline.framework.ppo.trainer import set_seed

from .buffer import TrajBuffer
from .experiment import BPTTSpec, ExperimentDynaBPTT
from .imagine import ChanCtx, fit_critics_real, update as imagine_update
from .params import BPTTParams
from .world import WorldModel, rollout_states, wm_loss


# ---------------------------------------------------------------------------
# Config / checkpoints
# ---------------------------------------------------------------------------

def save_run_config_bptt(experiment, run_dir: Path, *,
                         smoke: bool = False) -> None:
    cp = experiment.common_params()
    bp = experiment.bptt_params()
    spec = experiment.bptt_spec()
    channels = experiment.reward_channels()
    payload = {
        "experiment": {
            "name": cp.name,
            "reward_channels": [
                {"name": ch.name, "gamma": ch.gamma,
                 "gae_lambda": ch.gae_lambda}
                for ch in channels],
            "common_params": dataclasses.asdict(cp),
            "bptt_params": dataclasses.asdict(bp),
            "bptt_spec": {
                "wm_state": spec.wm_state,
                "reward_fns": sorted(spec.reward_fns),
                "weight_fns": sorted(spec.weight_fns),
                "weight_heads": list(spec.weight_heads),
                "term_channels": (list(spec.term_channels)
                                  if spec.term_channels is not None
                                  else "all"),
                "failure_term_dim": spec.failure_term_dim,
                "imagine_scope": spec.imagine_scope,
            },
            "state": experiment.state(),
        },
        "algorithm": "bptt",
        "smoke": smoke,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)


def save_checkpoint(ckpt_path: Path, *, actor, critics, world,
                    actor_optimizer, critic_optimizers, world_optimizer,
                    experiment, cp: CommonParams, update: int,
                    n_evals_done: int = 0) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "algorithm": "bptt",
            "checkpoint_format": 1,
            "actor_state_dict": actor.state_dict(),
            "critics_state_dict": {
                k: v.state_dict() for k, v in critics.items()},
            "world_state_dict": world.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "critic_optimizers_state_dict": {
                k: v.state_dict() for k, v in critic_optimizers.items()},
            "world_optimizer_state_dict": world_optimizer.state_dict(),
            "experiment_name": cp.name,
            "state": experiment.state(),
            "update": update,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else []),
            },
            "loop_state": {"n_evals_done": int(n_evals_done)},
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(ckpt_path: Path, *, actor, critics, world,
                    actor_optimizer, critic_optimizers, world_optimizer,
                    experiment, cp: CommonParams,
                    reset_update: bool = False,
                    resume_ctx: Optional[Dict[str, Any]] = None) -> int:
    payload = torch.load(ckpt_path, map_location="cpu",
                         weights_only=False)
    if payload.get("algorithm") != "bptt":
        raise RuntimeError(
            f"checkpoint {ckpt_path} is algorithm="
            f"{payload.get('algorithm')!r}, not 'bptt'")
    actor.load_state_dict(payload["actor_state_dict"])
    saved = payload["critics_state_dict"]
    for k, v in critics.items():
        if k in saved:
            v.load_state_dict(saved[k])
        else:
            print(f"[checkpoint] critic '{k}' not in checkpoint -> "
                  "fresh init", flush=True)
    if "world_state_dict" in payload:
        world.load_state_dict(payload["world_state_dict"])
    else:
        print("[checkpoint] no world_state_dict — WM starts fresh "
              "(normalization refits on warmup data)", flush=True)
    try:
        actor_optimizer.load_state_dict(
            payload["actor_optimizer_state_dict"])
        for pg in actor_optimizer.param_groups:
            pg["lr"] = cp.learning_rate
    except (RuntimeError, ValueError) as e:
        print(f"[checkpoint] actor optimizer state mismatch: {e}",
              flush=True)
    for k, opt in critic_optimizers.items():
        try:
            opt.load_state_dict(
                payload["critic_optimizers_state_dict"][k])
            for pg in opt.param_groups:
                pg["lr"] = cp.critic_learning_rate
        except (RuntimeError, ValueError, KeyError) as e:
            print(f"[checkpoint] critic '{k}' optimizer mismatch: {e}",
                  flush=True)
    try:
        world_optimizer.load_state_dict(
            payload["world_optimizer_state_dict"])
    except (RuntimeError, ValueError, KeyError) as e:
        print(f"[checkpoint] world optimizer mismatch: {e}", flush=True)

    if reset_update:
        payload["update"] = 0
        state = payload.get("state", {})
        state["update"] = 0
        payload["state"] = state

    saved_exp = payload.get("experiment_name", "")
    if saved_exp == cp.name:
        experiment.load_state(payload.get("state", {}))
        print("[checkpoint] restored experiment state", flush=True)
    else:
        print(f"[checkpoint] experiment changed ({saved_exp} -> "
              f"{cp.name}), resetting state", flush=True)

    if not reset_update:
        rng_state = payload.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch_cpu"])
            cuda_states = rng_state.get("torch_cuda") or []
            if cuda_states and torch.cuda.is_available() and \
                    len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        if resume_ctx is not None:
            resume_ctx["n_evals_done"] = int(
                (payload.get("loop_state") or {}).get("n_evals_done", 0))

    if reset_update:
        return 1
    next_update = int(payload.get("update", 0)) + 1
    print(f"[checkpoint] resuming from update {next_update} "
          f"(checkpoint was at update {payload.get('update', 0)})",
          flush=True)
    return next_update


# ---------------------------------------------------------------------------
# Update internals
# ---------------------------------------------------------------------------

def _try_step(opt, params) -> bool:
    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if not torch.isfinite(gnorm):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


def wm_phase(world, buf: TrajBuffer, opt_w, bp: BPTTParams,
             ch_index: Dict[str, int], reward_heads: Tuple[str, ...],
             term_chs: Tuple[str, ...], gen,
             weight_heads: Tuple[str, ...] = ()) -> Dict[str, float]:
    parts_acc, n, skips = {}, 0, 0
    for _ in range(bp.wm_batches):
        b = buf.sample_windows(bp.wm_batch, bp.wm_window, gen)
        if b is None:
            break
        pred = rollout_states(
            world, b["state"][:, 0], b["action"], b["mask"])
        loss, parts = wm_loss(world, pred, b, ch_index,
                              reward_heads, term_chs, weight_heads)
        opt_w.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skips += 1
            continue
        loss.backward()
        if not _try_step(opt_w, world.parameters()):
            skips += 1
        for k, v in parts.items():
            parts_acc[k] = parts_acc.get(k, 0.0) + float(v)
        n += 1
    out = {k: v / max(n, 1) for k, v in parts_acc.items()}
    if skips:
        out["wm_skip_nan"] = float(skips)
    return out


def _traj_channels(traj, reward_keys: Tuple[str, ...]) -> list:
    """Trajectory -> per-channel label tuples in reward order.

    ``None`` marks a channel absent from this trajectory — its heads
    and critic see no labels from it.
    """
    T = int(traj.actions.shape[0])
    out = []
    for name in reward_keys:
        cd = traj.channels.get(name)
        if cd is None:
            out.append(None)
        else:
            out.append((cd.reward, cd.is_terminated, cd.actor_weight))
    return out


def _resolve_chans(channels, spec: BPTTSpec, bp: BPTTParams,
                   trajs) -> List[ChanCtx]:
    """Assemble per-update channel contexts.

    Static actor weight per channel = mean actor_weight across this
    update's real trajectories (the scalar fallback when no
    ``weight_fns`` override exists).
    """
    aw_sum = {ch.name: 0.0 for ch in channels}
    aw_n = {ch.name: 0 for ch in channels}
    for t in trajs:
        for ch in channels:
            cd = t.channels.get(ch.name)
            if cd is None:
                continue
            aw_sum[ch.name] += float(np.asarray(
                cd.actor_weight, dtype=np.float64).mean())
            aw_n[ch.name] += 1
    term = (tuple(ch.name for ch in channels)
            if spec.term_channels is None else spec.term_channels)
    weight_heads = set(spec.weight_heads)
    return [
        ChanCtx(
            name=ch.name,
            gamma=ch.gamma,
            lam=ch.gae_lambda,
            aw=aw_sum[ch.name] / max(aw_n[ch.name], 1),
            analytic=spec.reward_fns.get(ch.name),
            weight_fn=spec.weight_fns.get(ch.name),
            has_weight_head=ch.name in weight_heads,
            has_term_head=ch.name in term,
            v_cap=bp.cap_for(ch.name),
        )
        for ch in channels
    ]


def _frontier_starts(buf: TrajBuffer, critics: Dict[str, nn.Module],
                     chans: List[ChanCtx], bp: BPTTParams, gen):
    """Frontier-biased imagination seeds.

    Oversample uniform buffer starts, score each seed by the combined
    critic value ``Σ_c |aw_c|·V_c(s) / Σ_c|aw_c|`` (same L1 weighting
    as the imagined J), take the top ``frontier_frac`` and fill the
    remainder uniformly for coverage.  While V is still flat the
    ranking is noise → degrades gracefully to uniform sampling.
    """
    n = int(bp.starts)
    frac = float(bp.frontier_frac)
    if frac <= 0.0:
        return buf.sample_starts(n, gen)
    n_top = min(int(round(n * frac)), n)
    n_pool = max(n * int(bp.frontier_oversample), n + n_top)
    pool = buf.sample_starts(n_pool, gen)
    if pool is None:
        return None
    with torch.no_grad():
        wsum = sum(abs(c.aw) for c in chans) or 1.0
        score = torch.zeros(pool["obs"].shape[0],
                            device=pool["obs"].device)
        for c in chans:
            score = score + (abs(c.aw) / wsum) * critics[c.name](
                pool["obs"]).squeeze(-1)
        sel = [torch.topk(score, n_top).indices,
               torch.randint(n_pool, (n - n_top,), generator=gen,
                             device=pool["obs"].device)]
        sel = torch.cat(sel)
    return {"obs": pool["obs"][sel],
            "prev_act": pool["prev_act"][sel]}


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train_bptt(
    experiment,
    *,
    run_dir: Path,
    resume_from: Optional[Path] = None,
    reset_update: bool = False,
    param_patches: Optional[List[Tuple[int, str, Any]]] = None,
) -> None:
    if not isinstance(experiment, ExperimentDynaBPTT):
        raise TypeError(
            f"--algo bptt requires an ExperimentDynaBPTT experiment; "
            f"got {type(experiment).__name__}")

    cp = experiment.common_params()
    pp = experiment.ppo_params()          # consumed only by the blend path
    bp = experiment.bptt_params()
    spec = experiment.bptt_spec()
    channels = experiment.reward_channels()
    reward_keys = tuple(ch.name for ch in channels)
    ch_index = {ch.name: i for i, ch in enumerate(channels)}
    head_chs = tuple(
        ch.name for ch in channels if ch.name not in spec.reward_fns)
    term_chs = (reward_keys if spec.term_channels is None
                else tuple(spec.term_channels))

    def _shutdown_handler(signum, frame):
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGKILL)
        else:
            try:
                kids = [
                    p.pid for p in list(multiprocessing.process._children)
                    if p.pid is not None
                ]
            except Exception:
                kids = []
            for pid in kids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    set_seed(cp.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=str(device)).manual_seed(cp.seed)

    actor = experiment.build_actor(device)
    if not hasattr(actor, "deterministic_action"):
        raise TypeError(
            f"--algo bptt requires the actor to expose "
            f"deterministic_action(obs); got {type(actor).__name__}")
    if bp.imag_sample and not hasattr(actor, "sample_action"):
        raise TypeError(
            f"imag_sample=True requires the actor to expose "
            f"sample_action(obs); got {type(actor).__name__}")
    state_dim = int(getattr(actor, "obs_dim"))
    act_dim = int(getattr(actor, "action_dim"))
    critics = {
        ch.name: experiment.build_critic(ch.name, device)
        for ch in channels
    }
    world = WorldModel(
        state_dim=state_dim, act_dim=act_dim,
        reward_channels=head_chs, weight_channels=tuple(spec.weight_heads),
        term_channels=term_chs,
        feat_fn=spec.failure_terms,
        feat_dim=spec.failure_term_dim or None,
    ).to(device)

    actor_lr = bp.actor_lr if bp.actor_lr is not None else cp.learning_rate
    critic_lr = (bp.critic_lr if bp.critic_lr is not None
                 else cp.critic_learning_rate)
    opt_a = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    opt_c = {
        ch.name: torch.optim.Adam(critics[ch.name].parameters(),
                                  lr=critic_lr)
        for ch in channels
    }
    opt_w = torch.optim.Adam(world.parameters(), lr=bp.wm_lr)

    buf = TrajBuffer(str(device), capacity=bp.buffer_capacity)

    start_update = 1
    resume_ctx: Dict[str, Any] = {}
    if resume_from is not None:
        start_update = load_checkpoint(
            Path(resume_from), actor=actor, critics=critics, world=world,
            actor_optimizer=opt_a, critic_optimizers=opt_c,
            world_optimizer=opt_w, experiment=experiment, cp=cp,
            reset_update=reset_update, resume_ctx=resume_ctx)
        print(f"[resume] loaded from {resume_from}, "
              f"starting at update={start_update}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    policy_dir = run_dir / "policy"
    ckpt_dir = run_dir / "checkpoints"
    video_dir = run_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    n_evals_done = resume_ctx.get("n_evals_done", 0)
    last_video_proc = None
    print(f"run_dir={run_dir} experiment={cp.name} algo=bptt", flush=True)
    print(f"[DEBUG] horizon={bp.horizon} starts={bp.starts} "
          f"wm_batches={bp.wm_batches}x{bp.wm_batch} "
          f"reward_heads={head_chs} weight_heads={tuple(spec.weight_heads)} "
          f"term_heads={term_chs} "
          f"ppo_blend_every={bp.ppo_blend_every}", flush=True)

    rollouter = ParallelRollouter(
        num_workers=cp.rollout_workers,
        rollout_inference=cp.rollout_inference,
    )

    def _export(u: int) -> PolicyBlueprint:
        return actor.to_blueprint(
            dest_path=str(run_dir / "policy_exports" / f"u{u:05d}"))

    def _ingest(trajs) -> int:
        kept = 0
        for t in trajs:
            if t.obs.shape[-1] != state_dim:
                raise RuntimeError(
                    f"trajectory obs dim {t.obs.shape[-1]} != "
                    f"actor obs_dim {state_dim} — env obs and actor "
                    "input contract disagree (check env blueprint / "
                    "spec slicing)")
            kept += buf.add(t.obs, t.actions, t.last_obs,
                            _traj_channels(t, reward_keys))
        return kept

    def _fit_normalization() -> None:
        s = torch.cat([e["obs"][:-1] for e in buf.eps])
        a = torch.cat([e["act"] for e in buf.eps])
        ns = torch.cat([e["obs"][1:] for e in buf.eps])
        world.fit_normalization(s, a, ns)

    with rollouter:
        policy_bp = _export(start_update - 1)

        # --- warmup: coverage collection + WM pretrain ---------------
        # Skipped on resume (the world model comes back from the
        # checkpoint; the buffer refills within a few updates).
        if resume_from is None and bp.warmup_episodes > 0 and buf.transitions == 0:
            t0 = time.perf_counter()
            jobs = experiment.build_jobs(
                policy_bp, cp.seed - 1, bp.warmup_episodes,
                update=0, stochastic=True)
            warm_eps = rollouter.collect(jobs)
            warm_trajs = experiment.build_trajectories(warm_eps)
            _ingest(warm_trajs)
            print(f"[warmup] {buf.transitions} transitions from "
                  f"{len(warm_eps)} eps ({time.perf_counter()-t0:.0f}s)",
                  flush=True)
            _fit_normalization()
            for i in range(bp.warmup_wm_updates):
                parts = wm_phase(world, buf, opt_w,
                                 dataclasses.replace(bp, wm_batches=1),
                                 ch_index, head_chs, term_chs, gen,
                                 tuple(spec.weight_heads))
                if (i + 1) % 100 == 0:
                    print(f"[warmup] wm {i+1}: {parts}", flush=True)

        u = start_update
        while True:
            t_update_start = time.perf_counter()

            # --- per-update param resolution (CommonParams/PPOParams
            #     patches; BPTTParams stays construction-time only) ---
            exp_ovr = experiment.param_overrides(u)
            cli_ovr = {k: v for frm, k, v in (param_patches or [])
                       if frm <= u}
            cp_u, pp_u, applied_ovr = resolve_update_params(
                cp, pp, {**(exp_ovr or {}), **cli_ovr})
            if u > cp_u.max_updates:
                if u == start_update:
                    print(f"[done] start update {u} > max_updates "
                          f"{cp_u.max_updates} — nothing to run",
                          flush=True)
                break
            if applied_ovr:
                print(f"[params] u{u} effective overrides: {applied_ovr}",
                      flush=True)
            lr_spec = experiment.lr_schedule(u)
            if lr_spec is not None:
                if lr_spec.actor_lr is not None:
                    for pg in opt_a.param_groups:
                        pg["lr"] = lr_spec.actor_lr
                if lr_spec.critic_lr is not None:
                    for copt in opt_c.values():
                        for pg in copt.param_groups:
                            pg["lr"] = lr_spec.critic_lr

            # --- 1. rollout -------------------------------------------
            t0 = time.perf_counter()
            rollout_seed = cp.seed + u * cp_u.episodes_per_update
            jobs = experiment.build_jobs(
                policy_bp, rollout_seed, cp_u.episodes_per_update,
                update=u)
            episodes: List[Episode] = rollouter.collect(jobs)
            t_rollout = time.perf_counter() - t0
            ep_stats = _episode_stats(episodes)

            # --- 2. label + ingest ------------------------------------
            t0 = time.perf_counter()
            trajs = experiment.build_trajectories(episodes)
            kept = _ingest(trajs)
            t_buffer = time.perf_counter() - t0

            # --- 3. WM phase -------------------------------------------
            t0 = time.perf_counter()
            wm_stats = wm_phase(world, buf, opt_w, bp, ch_index,
                                head_chs, term_chs, gen,
                                tuple(spec.weight_heads))
            t_wm = time.perf_counter() - t0

            # --- 4. imagine + critic fit --------------------------------
            t0 = time.perf_counter()
            stats: Dict[str, float] = dict(wm_stats)
            chans = _resolve_chans(channels, spec, bp, trajs)
            imag_chans = (chans if spec.imagine_channels is None else
                          [c for c in chans
                           if c.name in spec.imagine_channels])
            starts = _frontier_starts(buf, critics, imag_chans, bp,
                                      gen)
            if starts is not None and kept > 0:
                stats.update(imagine_update(
                    world, actor, critics, opt_a, opt_c, starts,
                    imag_chans, bp))
            real_eps = buf.sample_episodes(bp.real_critic_eps, gen)
            for k, v in fit_critics_real(
                    critics, opt_c, real_eps, chans, ch_index, gen,
                    batches=bp.real_critic_batches).items():
                stats[f"vloss_real_{k}"] = v
            t_imag = time.perf_counter() - t0

            # --- 5. optional PPO blend ---------------------------------
            ppo_stats = None
            t_ppo = 0.0
            if bp.ppo_blend_every > 0 and u % bp.ppo_blend_every == 0 \
                    and trajs:
                from baseline.framework.ppo.trainer import (
                    PPOBuffer, ppo_update)
                t0 = time.perf_counter()
                ppo_buf = PPOBuffer(
                    trajectories=trajs, actor=actor, device=device,
                    reward_keys=reward_keys)
                ppo_stats = ppo_update(
                    actor=actor, critics=critics,
                    actor_optimizer=opt_a, critic_optimizers=opt_c,
                    buf=ppo_buf, reward_channels=channels, pp=pp_u,
                    grad_clip_norm=cp_u.grad_clip_norm, device=device,
                    update_index=u)
                t_ppo = time.perf_counter() - t0
                stats["ppo_blend"] = 1.0

            # --- 6. export ----------------------------------------------
            t0 = time.perf_counter()
            trained_bp = _export(u)
            policy_bp = trained_bp
            t_export = time.perf_counter() - t0

            # --- 7. eval ------------------------------------------------
            eval_info = None
            t_eval = 0.0
            stop = False
            if u % cp_u.eval_interval == 0:
                t0 = time.perf_counter()
                eval_seed = cp.seed + 100_000 + u * 97
                eval_jobs = experiment.build_jobs(
                    policy_bp, eval_seed, cp_u.eval_episodes,
                    update=u, stochastic=False)
                eval_episodes = rollouter.collect(eval_jobs)
                result = experiment.on_eval(eval_episodes, u)
                eval_info = result.get("info", {})
                is_new_best = result.get("is_new_best", False)

                if result.get("stop_training", False):
                    stop_ckpt = ckpt_dir / f"checkpoint_u{u:05d}.pt"
                    save_checkpoint(
                        stop_ckpt, actor=actor, critics=critics,
                        world=world, actor_optimizer=opt_a,
                        critic_optimizers=opt_c, world_optimizer=opt_w,
                        experiment=experiment, cp=cp, update=u,
                        n_evals_done=n_evals_done)
                    experiment.post_update(
                        stats, u,
                        artifacts=UpdateArtifacts(
                            policy_bp=trained_bp,
                            checkpoint_path=stop_ckpt))
                    print(f"[early_stop] update {u}", flush=True)
                    stop = True

                info_parts = [
                    f"{k}={v:.3f}" if isinstance(v, float)
                    else f"{k}={v}" for k, v in eval_info.items()]
                eval_line = f"[eval {u:4d}] " + " ".join(info_parts)
                if is_new_best:
                    if hasattr(actor, "export_policy_artifacts"):
                        actor.export_policy_artifacts(
                            policy_dir=policy_dir,
                            extra_payload={
                                "algorithm": "bptt",
                                "experiment": cp_u.name,
                                "update": u,
                                "best_eval_info": eval_info,
                            })
                    else:
                        actor.to_blueprint(dest_path=str(policy_dir))
                    eval_line += "  [new_best]"
                print(eval_line, flush=True)
                t_eval = time.perf_counter() - t0

                n_evals_done += 1
                if (
                    cp_u.video_eval_interval > 0
                    and n_evals_done % cp_u.video_eval_interval == 0
                ):
                    if last_video_proc is not None \
                            and last_video_proc.poll() is None:
                        print("  [video_skip:prev_running]", flush=True)
                    elif eval_jobs:
                        v_job = eval_jobs[0]
                        video_path = video_dir / f"u{u:05d}.mp4"
                        log_path = video_dir / f"u{u:05d}.log"
                        v_env_path = video_dir / "video_env_blueprint.yaml"
                        v_p_a_path = video_dir / "video_policy_a.yaml"
                        v_p_b_path = video_dir / "video_policy_b.yaml"
                        v_job.env_bp.save(v_env_path)
                        v_job.policy_a_bp.save(v_p_a_path)
                        v_job.policy_b_bp.save(v_p_b_path)
                        v_options_path = None
                        if v_job.episode_options:
                            v_options_path = video_dir / "video_options.json"
                            with open(v_options_path, "w") as f:
                                json.dump(v_job.episode_options, f)
                        last_video_proc = _spawn_video_render(
                            env_blueprint=v_env_path,
                            policy_a_blueprint=v_p_a_path,
                            policy_b_blueprint=v_p_b_path,
                            video_path=video_path,
                            seed=v_job.seed,
                            log_path=log_path,
                            options_json=v_options_path,
                        )
                        if last_video_proc is not None:
                            print(f"  [video:{video_path.name}]",
                                  flush=True)
            if stop:
                break

            # --- 8. post_update + checkpoint ------------------------------
            exp_metrics = experiment.post_update(
                stats, u,
                artifacts=UpdateArtifacts(
                    policy_bp=trained_bp,
                    checkpoint_path=(
                        ckpt_dir / f"checkpoint_u{u:05d}.pt"
                        if u % cp_u.eval_interval == 0 or u == 1
                        else None),
                ))

            if u % cp_u.eval_interval == 0 or u == 1:
                save_checkpoint(
                    ckpt_dir / f"checkpoint_u{u:05d}.pt",
                    actor=actor, critics=critics, world=world,
                    actor_optimizer=opt_a, critic_optimizers=opt_c,
                    world_optimizer=opt_w, experiment=experiment, cp=cp,
                    update=u, n_evals_done=n_evals_done)

            # --- 9. logging ----------------------------------------------
            t_total = time.perf_counter() - t_update_start
            print(
                f"[update {u:4d}] "
                f"[episodes={ep_stats['n_episodes']} "
                f"len={ep_stats['ep_len_mean']:.1f} "
                f"(min={ep_stats['ep_len_min']}, "
                f"max={ep_stats['ep_len_max']})] "
                f"[trajs={len(trajs)} kept={kept} "
                f"buf={len(buf.eps)}eps/{buf.transitions}tr]",
                flush=True)
            print(
                f"  [BPTT  ] J={stats.get('J', 0.0):+.4f} "
                f"alive_H={stats.get('alive_H', 0.0):.3f} "
                f"imag_fit={stats.get('imag_fit_frac', 0.0):.2f}"
                + (f" | actor_skip_nan"
                   if stats.get("actor_skip_nan") else "")
                + (f" | wm_skip_nan={stats['wm_skip_nan']:.0f}"
                   if stats.get("wm_skip_nan") else ""),
                flush=True)
            for c in chans:
                print(
                    f"    - {c.name:<12} | "
                    f"vloss={stats.get(f'vloss_{c.name}', 0.0):.4f} "
                    f"vloss_real={stats.get(f'vloss_real_{c.name}', 0.0):.4f} "
                    f"v_last={stats.get(f'v_last_{c.name}', 0.0):+.3f} "
                    f"aw={c.aw:.3f}",
                    flush=True)
            for k in sorted(stats):
                if k.startswith(("term_", "rew_", "state")) \
                        and isinstance(stats[k], float):
                    print(f"    wm.{k}={stats[k]:.5f}", flush=True)

            raw_log_dict = {
                "update": u,
                "algo": "bptt",
                "episode_stats": ep_stats,
                "buffer_stats": {
                    "n_trajectories": len(trajs),
                    "kept_transitions": kept,
                    "episodes": len(buf.eps),
                    "transitions": buf.transitions,
                },
                "stats": {
                    "actor_lr": opt_a.param_groups[0]["lr"],
                    "critic_lr": next(iter(opt_c.values()))
                    .param_groups[0]["lr"] if opt_c else 0.0,
                    "wm_lr": opt_w.param_groups[0]["lr"],
                    **{k: v for k, v in stats.items()
                       if isinstance(v, (int, float))},
                },
                "timing": {
                    "total": round(t_total, 2),
                    "rollout": round(t_rollout, 2),
                    "buffer": round(t_buffer, 2),
                    "wm": round(t_wm, 2),
                    "imagine": round(t_imag, 2),
                    "ppo_blend": round(t_ppo, 2),
                    "export": round(t_export, 2),
                    "eval": round(t_eval, 2),
                },
            }
            if exp_metrics:
                raw_log_dict["experiment"] = exp_metrics
            if eval_info is not None:
                raw_log_dict["eval_info"] = eval_info
            if applied_ovr:
                raw_log_dict["param_overrides"] = applied_ovr
            if ppo_stats is not None:
                raw_log_dict["ppo_blend_stats"] = ppo_stats.to_log_dict()
            print(f"__RAW_STATS__ {json.dumps(raw_log_dict, default=str)}",
                  flush=True)
            print(
                f"  | time: total={t_total:.1f}s"
                f" rollout={t_rollout:.1f}s"
                f" buffer={t_buffer:.2f}s"
                f" wm={t_wm:.2f}s"
                f" imagine={t_imag:.2f}s"
                f" ppo={t_ppo:.2f}s"
                f" eval={t_eval:.1f}s",
                flush=True)

            # fail-loud tripwire — a NaN weight means a guard missed
            for name, net in (("world", world), ("actor", actor),
                              *[ (f"critic.{k}", v)
                                 for k, v in critics.items()]):
                if not all(torch.isfinite(p).all()
                           for p in net.parameters()):
                    raise RuntimeError(
                        f"non-finite {name} weights at update {u}")

            u += 1
