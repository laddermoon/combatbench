"""Differentiable imagination for DynaBPTT — per-channel, obs-mode.

Per update:
  1. freeze world + critics (graph stays live — gradients flow through
     them to the actor but never update there)
  2. roll H steps from replayed seed states: a = actor det-path(s),
     s' = WM(s,a).  obs-mode ⇒ the state IS the actor input.
  3. one actor step on -J where per channel c:

       J_c = Σ_t γ_c^t · alive_c(t) · r_c(t)
             + γ_c^H · alive_c(H) · V_c(s_H)
       alive_c = Π(1 - P̂_term,c)    — soft termination, no hard stops
       r_c = analytic_c(s,a,s')  or  r̂_c(s,a,s')
       J   = Σ_c aw_c · J_c  − smooth regularizer

  4. critics fit λ-returns on the SAME imagined trajectory (per channel,
     continuation = 1 - P̂_term,c) + real-data MC-return regression
     (fix A grounding — bootstrap anchored to real labels).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
from torch import Tensor, nn

from .params import BPTTParams


@dataclass
class ChanCtx:
    """Per-channel context resolved once per update."""
    name: str
    gamma: float
    lam: float
    aw: float                       # static actor weight (real-traj mean)
    analytic: Optional[Callable[[Tensor, Tensor, Tensor], Tensor]] = None
    weight_fn: Optional[Callable[[Tensor, Tensor, Tensor], Tensor]] = None
    has_weight_head: bool = False
    has_term_head: bool = True
    v_cap: float = 10.0


def _try_step(opt, params) -> bool:
    """Clip + step only if the total grad norm is finite — a NaN norm
    smears NaN into every weight (run6 failure mode)."""
    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if not torch.isfinite(gnorm):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


class Imagination:
    """H-step differentiable rollout from buffer seeds.

    ``actor`` is the experiment's TrainablePolicy; the deterministic
    path is ``actor.deterministic_action(obs)`` — the universal
    convention across the PPO policy families (mean → bound), and it
    stays differentiable for BPTT.
    """

    def __init__(self, world, actor, critics: Dict[str, nn.Module],
                 chans: List[ChanCtx], bp: BPTTParams):
        self.world, self.actor = world, actor
        self.critics, self.chans = critics, chans
        self.bp = bp

    def rollout(self, starts: Dict[str, Tensor]):
        state = starts["obs"]                       # (B,S)
        obs = state
        prev_a_det = starts["prev_act"]             # (B,A)
        B = state.shape[0]
        dev = state.device
        H = self.bp.horizon

        alive = {c.name: torch.ones(B, device=dev) for c in self.chans}
        J = torch.zeros(B, device=dev)
        states, rewards, conts = [], [], []
        rewards_c = {c.name: [] for c in self.chans}
        conts_c = {c.name: [] for c in self.chans}
        dev_sq = 0.0

        # obs-noise scale: per-dim std of the seed batch
        noise_std = starts["obs"].std(0, unbiased=False).clamp_min(1e-3) \
            if self.bp.obs_noise > 0.0 else None

        for t in range(H):
            if self.bp.imag_sample:
                # Reparameterized sampling (pathwise gradient through
                # μ,σ — same exploration operator as real rollouts).
                a_det = self.actor.deterministic_action(obs)
                a = self.actor.sample_action(obs)[0]
                dev_sq = dev_sq + float(
                    (a - a_det).square().sum(-1).mean()) / H
            else:
                a_det = a = self.actor.deterministic_action(obs)
            s_next = self.world(state, a)
            term = self.world.termination(s_next)
            smooth = -self.bp.smooth_w * self.bp.step_dt * (
                a_det - prev_a_det).square().sum(-1)
            if self.chans:
                alive_joint = torch.stack(
                    [alive[c.name] for c in self.chans]).mean(0)
                J = J + (0.99 ** t) * alive_joint * smooth

            # Per-step channel weights — L1-normalized across channels
            # (PPO's per-frame combination semantics).  Resolution:
            # analytic fn -> learned weight head -> static mean.
            # Weights are ALWAYS detached: the weight is a constant
            # multiplier of the objective, never a gradient channel —
            # the true MDP's weight structure has no ∂J/∂w path, and a
            # learned ŵ would let the actor inflate J by chasing head
            # error instead of reward.
            ws = {}
            for c in self.chans:
                if c.weight_fn is not None:
                    w = c.weight_fn(state, a, s_next)
                elif c.has_weight_head:
                    w = self.world.weight(c.name, state, a, s_next)
                else:
                    w = torch.full((B,), float(c.aw), device=dev)
                ws[c.name] = w.detach()
            wsum = torch.stack([w.abs() for w in ws.values()]).sum(0) \
                .clamp_min(1e-8)

            for c in self.chans:
                r = c.analytic(state, a, s_next) if c.analytic is not None \
                    else self.world.reward(c.name, state, a, s_next)
                p = term[c.name] if (c.has_term_head and c.name in term) \
                    else torch.zeros(B, device=dev)
                wn = ws[c.name] / wsum
                J = J + wn * (c.gamma ** t) * alive[c.name] * r
                alive[c.name] = alive[c.name] * (1.0 - p)
                rewards_c[c.name].append(r)
                conts_c[c.name].append(1.0 - p)

            states.append(state)
            obs = s_next
            if noise_std is not None:
                obs = obs + (torch.rand_like(obs) * 2 - 1) * noise_std
            state = s_next
            prev_a_det = a_det

        # Bootstrap at H with the LAST step's normalized weights (the
        # weight mapping is time-agnostic — reuse the final step's).
        for c in self.chans:
            v_last = self.critics[c.name](state).squeeze(-1).clamp(
                -c.v_cap, c.v_cap)                       # keeps grad
            wn_last = ws[c.name] / wsum if self.chans else 0.0
            J = J + wn_last * (c.gamma ** H) * alive[c.name] * v_last
        loss = -J.mean()

        # implausible imagined states: WM divergence occasionally produces
        # nonphysical rollouts — exclude them from regression targets.
        all_states = torch.stack(states, 0).detach()      # (H,B,S)
        plausible = torch.isfinite(all_states).all(-1)
        crit = {
            "states": all_states,
            "rewards": {c.name: torch.stack(rewards_c[c.name], 0).detach()
                        for c in self.chans},
            "conts": {c.name: torch.stack(conts_c[c.name], 0).detach()
                      for c in self.chans},
            "last_state": state.detach(),
            "fit_mask": plausible,
        }
        stats = {
            "J": float(J.mean()),
            "alive_H": float(torch.stack(
                list(alive.values())).mean()) if self.chans else 0.0,
            "r_mean": float(torch.stack(
                [torch.stack(rewards_c[c.name])
                 for c in self.chans]).mean()) if self.chans else 0.0,
            "a_dev": dev_sq,
        }
        return loss, stats, crit

    def gae_targets(self, c: ChanCtx, crit) -> Tensor:
        """λ-returns on the imagined trajectory — time-major (H,B).

        target_{H-1} = r_{H-1} + g·cont_{H-1}·V(s_H)
        target_t     = r_t + g·cont_t·[(1-λ)·V(s_{t+1}) + λ·target_{t+1}]
        """
        states = crit["states"]
        rewards, conts = crit["rewards"][c.name], crit["conts"][c.name]
        H = states.shape[0]
        with torch.no_grad():
            vals = self.critics[c.name](
                states.reshape(-1, states.shape[-1])).squeeze(-1) \
                .reshape(H, -1).clamp(-c.v_cap, c.v_cap)
            v_last = self.critics[c.name](
                crit["last_state"]).squeeze(-1).clamp(-c.v_cap, c.v_cap)
            targets = torch.empty_like(vals)
            ret = v_last
            for t in reversed(range(H)):
                v_next = v_last if t + 1 == H else vals[t + 1]
                ret = rewards[t] + c.gamma * conts[t] * (
                    (1.0 - c.lam) * v_next + c.lam * ret)
                targets[t] = ret
        return targets.clamp(-c.v_cap, c.v_cap)


def real_mc_return(ep: Dict[str, Tensor], ch_idx: int, gamma: float,
                   v_cap: float) -> Tensor:
    """Monte-Carlo return per state along a real trajectory — no
    bootstrap, so the critic anchor cannot inflate itself."""
    rew, done = ep["rew"][:, ch_idx], ep["done"][:, ch_idx].float()
    ret = torch.empty_like(rew)
    g = torch.zeros((), device=rew.device)
    for t in reversed(range(len(rew))):
        g = rew[t] + gamma * g * (1.0 - done[t])
        ret[t] = g
    return ret.clamp(max=v_cap)


def fit_critics_real(critics: Dict[str, nn.Module],
                     opt_c: Dict[str, torch.optim.Optimizer],
                     eps: list, chans: List[ChanCtx],
                     ch_index: Dict[str, int],
                     gen: torch.Generator, batches: int = 8,
                     mb_size: int = 1024) -> Dict[str, float]:
    """Real-episode MC-return regression per channel (fix A)."""
    out = {}
    for c in chans:
        # The imagine phase froze critic params; channels excluded from
        # imagination are only trained HERE (and by ppo_blend) — their
        # grads must be re-enabled before any backward.
        for p in critics[c.name].parameters():
            p.requires_grad_(True)
        xs, ys = [], []
        for e in eps:
            if not bool(e["present"][ch_index[c.name]]):
                continue          # channel absent on this trajectory
            xs.append(e["obs"][:-1])
            ys.append(real_mc_return(
                e, ch_index[c.name], c.gamma, c.v_cap))
        if not xs:
            out[c.name] = 0.0
            continue
        X, y = torch.cat(xs), torch.cat(ys)
        loss, n = 0.0, 0
        for _ in range(batches):
            idx = torch.randint(len(y), (mb_size,), generator=gen,
                                device=y.device)
            l = ((critics[c.name](X[idx]).squeeze(-1) - y[idx]) ** 2).mean()
            opt_c[c.name].zero_grad(set_to_none=True)
            if not torch.isfinite(l):
                continue
            l.backward()
            if _try_step(opt_c[c.name], critics[c.name].parameters()):
                loss += float(l)
                n += 1
        out[c.name] = loss / max(n, 1)
    return out


def update(world, actor, critics, opt_a, opt_c,
           starts: Dict[str, Tensor], chans: List[ChanCtx],
           bp: BPTTParams) -> Dict[str, float]:
    """One imagine → actor step → per-channel critic fit."""
    for p in list(world.parameters()) + [
            q for c in critics.values() for q in c.parameters()]:
        p.requires_grad_(False)
    actor.train()

    imag = Imagination(world, actor, critics, chans, bp)
    loss, stats, crit = imag.rollout(starts)
    opt_a.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward()
        for p in actor.parameters():
            if p.grad is not None:
                p.grad.clamp_(-bp.grad_elem_clip, bp.grad_elem_clip)
        if not _try_step(opt_a, actor.parameters()):
            stats["actor_skip_nan"] = 1.0
    else:
        stats["actor_skip_nan"] = 1.0

    # --- per-channel critic fit on the imagined trajectory ----------
    stats["imag_fit_frac"] = float(crit["fit_mask"].float().mean())
    for c in chans:
        critic = critics[c.name]
        for p in critic.parameters():
            p.requires_grad_(True)
        targets = imag.gae_targets(c, crit)
        keep = crit["fit_mask"].reshape(-1)
        X = crit["states"].reshape(-1, crit["states"].shape[-1])[keep]
        y = targets.reshape(-1)[keep]
        n = len(y) // bp.critic_minibatches * bp.critic_minibatches
        vloss = 0.0
        for _ in range(0 if n < bp.critic_minibatches else bp.critic_epochs):
            perm = torch.randperm(n, device=X.device)
            for mb in perm.view(bp.critic_minibatches, -1):
                l = ((critic(X[mb]).squeeze(-1) - y[mb]) ** 2).mean()
                opt_c[c.name].zero_grad(set_to_none=True)
                if not torch.isfinite(l):
                    stats[f"critic_skip_nan_{c.name}"] = 1.0
                    continue
                l.backward()
                if _try_step(opt_c[c.name], critic.parameters()):
                    vloss += float(l)
                else:
                    stats[f"critic_skip_nan_{c.name}"] = 1.0
        stats[f"vloss_{c.name}"] = vloss / max(
            bp.critic_epochs * bp.critic_minibatches, 1)
        with torch.no_grad():
            stats[f"v_last_{c.name}"] = float(
                critic(crit["last_state"]).mean())

    for p in world.parameters():
        p.requires_grad_(True)
    return stats
