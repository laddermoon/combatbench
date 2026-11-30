"""Differentiable imagination — official loop, balance-task spec.

Per update:
  1. freeze world+critic weights (graph stays live), roll H steps from
     replayed seed states; obs history is rebuilt each step from the
     predicted state via compose_obs (no MuJoCo anywhere in the chain)
  2. one actor step on -J where
        J = sum_t gamma^t * alive(t) * r_t + gamma^H * alive(H) * V(s_H)
     alive = cumprod(1 - P_term) — soft termination, no hard stops
  3. critic fits GAE targets computed on the SAME imagined trajectory,
     with continuation = 1 - P_term sitting in the (1-done) slot

Balance spec: r_t = 0.03 * phi(s_{t+1}) - 0.1*dt*||a_t - a_{t-1}||^2,
phi analytic on rep (exact, no learned reward head). V_cap = r_max/(1-g).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn

from ..hybrid_ppo import gencoord as gc
from ..smbptt.task import OBS_NOISE_HALF, analytic_phi, compose_obs
from .world import CS_DIM, FEET, STEP_DT, WorldModel

R_PHI = 0.03               # w_fall(3.0) * 0.01 — PPO r_fall channel
SMOOTH_W = 0.1             # action-smoothness regularizer (official-style)
V_CAP = R_PHI / (1.0 - 0.99)   # r_max/(1-gamma) = 3.0


class Imagination:
    def __init__(self, world: WorldModel, actor: nn.Module,
                 critic: nn.Module, horizon: int = 16,
                 gamma: float = 0.99, lam: float = 0.95,
                 v_cap: float = V_CAP, obs_noise: float = 1.0,
                 device: str = "cuda:0"):
        self.world, self.actor, self.critic = world, actor, critic
        self.H, self.gamma, self.lam = int(horizon), gamma, lam
        self.v_cap = float(v_cap)
        self.obs_noise = float(obs_noise)
        self.noise_half = torch.as_tensor(
            OBS_NOISE_HALF, dtype=torch.float32, device=device)

    def rollout(self, starts: Dict[str, Tensor]):
        """Returns (loss, stats, critic_data). Keeps the graph live."""
        state = starts["state57"]                # (B,57)
        hist = starts["history"]                 # (B,HISTORY,57)
        prev_a = starts["prev_act"]              # (B,21)
        B = state.shape[0]

        alive = torch.ones(B, device=state.device)
        J = torch.zeros(B, device=state.device)
        states, rewards, conts = [], [], []
        for t in range(self.H):
            a = self.actor(hist)
            s_next = self.world(state, a)
            rep = gc.represent(s_next[..., :CS_DIM])
            r = (R_PHI * analytic_phi(rep).clamp(0.0, 1.0)
                 - SMOOTH_W * STEP_DT * (a - prev_a).square().sum(-1))
            p_term = self.world.termination(
                s_next)["termination_probability"]
            J = J + (self.gamma ** t) * alive * r
            alive = alive * (1.0 - p_term)
            states.append(state)
            rewards.append(r)
            conts.append(1.0 - p_term)
            obs = compose_obs(rep, s_next[..., :7], s_next[..., FEET])
            if self.obs_noise > 0.0:
                obs = obs + (torch.rand_like(obs) * 2 - 1) * (
                    self.noise_half * self.obs_noise)
            hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
            state, prev_a = s_next, a

        v_last = self.critic(state).clamp(
            -self.v_cap, self.v_cap)                      # keeps grad
        J = J + (self.gamma ** self.H) * alive * v_last
        loss = -J.mean()

        # implausible imagined states: WM divergence occasionally produces
        # nonphysical rollouts; their V extrapolates unboundedly and would
        # detonate the critic fit — exclude them from regression targets.
        all_states = torch.stack(states, 0).detach()     # (H,B,57)
        plausible = (
            torch.isfinite(all_states).all(-1)
            & (all_states[..., 2] > 0.1) & (all_states[..., 2] < 3.0)
            & (all_states[..., :2].abs().amax(-1) < 20.0)
            & (all_states[..., 3:7].norm(dim=-1).sub(1.0).abs() < 0.5))
        crit = {
            "states": all_states,                        # (H,B,57)
            "rewards": torch.stack(rewards, 0).detach(),  # (H,B)
            "conts": torch.stack(conts, 0).detach(),      # (H,B)
            "last_state": state.detach(),
            "fit_mask": plausible,                        # (H,B)
        }
        stats = {
            "J": float(J.mean()),
            "r_mean": float(torch.stack(rewards).mean()),
            "alive_H": float(alive.mean()),
            "p_term": float(torch.stack(
                [1 - c for c in conts]).mean()),
        }
        return loss, stats, crit

    def gae_targets(self, crit) -> Tensor:
        """lambda-returns on the imagined trajectory — time-major (H,B).

        target_{H-1} = r_{H-1} + g*cont_{H-1}*V(s_H)
        target_t     = r_t + g*cont_t*[(1-lam)*V(s_{t+1}) + lam*target_{t+1}]
        """
        states, rewards, conts = (
            crit["states"], crit["rewards"], crit["conts"])
        H = states.shape[0]
        with torch.no_grad():
            vals = self.critic(
                states.reshape(-1, states.shape[-1])).reshape(H, -1)
            vals = vals.clamp(-self.v_cap, self.v_cap)
            v_last = self.critic(crit["last_state"]).clamp(
                -self.v_cap, self.v_cap)
            targets = torch.empty_like(vals)
            ret = v_last
            for t in reversed(range(H)):
                v_next = v_last if t + 1 == H else vals[t + 1]
                ret = rewards[t] + self.gamma * conts[t] * (
                    (1.0 - self.lam) * v_next + self.lam * ret)
                targets[t] = ret
        return targets.clamp(-self.v_cap, self.v_cap)


def real_returns(ep: Dict[str, Tensor], gamma: float,
                 v_cap: float = V_CAP) -> Tensor:
    """Monte-Carlo return per state along a real episode — NO bootstrap,
    so the critic anchor cannot inflate itself. r_t = 0.03*phi(s_{t+1})
    - smooth penalty, masked by the recorded termination flags."""
    cs, feet, act, term = ep["cs"], ep["feet"], ep["act"], ep["term"]
    rep = gc.represent(cs[1:, :CS_DIM])
    phi = analytic_phi(rep).clamp(0.0, 1.0)
    prev = torch.cat((torch.zeros_like(act[:1]), act[:-1]), 0)
    r = (R_PHI * phi - SMOOTH_W * STEP_DT * (act - prev).square().sum(-1))
    ret = torch.empty_like(r)
    g = torch.zeros((), device=r.device)
    for t in reversed(range(len(r))):
        g = r[t] + gamma * g * (1.0 - term[t].float())
        ret[t] = g
    return ret.clamp(max=v_cap)


def fit_critic_real(critic: nn.Module, opt_c,
                    eps: list, gen: torch.Generator, batch: int = 4,
                    mb_size: int = 1024, gamma: float = 0.99,
                    v_cap: float = V_CAP) -> float:
    """Regression on real Monte-Carlo returns — grounds the bootstrap
    so imagined-model errors cannot corrupt V."""
    xs, ys = [], []
    for e in eps:
        xs.append(torch.cat((e["cs"][:-1], e["feet"][:-1]), -1))
        ys.append(real_returns(e, gamma, v_cap))
    X = torch.cat(xs)
    y = torch.cat(ys)
    loss = 0.0
    n = 0
    for _ in range(batch):
        idx = torch.randint(len(y), (mb_size,), generator=gen,
                            device=y.device)
        l = ((critic(X[idx]) - y[idx]) ** 2).mean()
        opt_c.zero_grad(set_to_none=True)
        if not torch.isfinite(l):
            continue
        l.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        if torch.isfinite(gnorm):
            opt_c.step()
        else:
            opt_c.zero_grad(set_to_none=True)
        loss += float(l)
        n += 1
    return loss / max(n, 1)


def update(world: WorldModel, actor: nn.Module, critic: nn.Module,
           opt_a, opt_c, starts: Dict[str, Tensor],
           horizon: int = 16, gamma: float = 0.99, lam: float = 0.95,
           critic_epochs: int = 5, critic_minibatches: int = 4,
           grad_elem_clip: float = 0.1, device: str = "cuda:0",
           obs_noise: float = 1.0) -> Dict[str, float]:
    """One imagine -> actor step -> critic fit (official update order)."""
    for p in list(world.parameters()) + list(critic.parameters()):
        p.requires_grad_(False)
    actor.train()
    imag = Imagination(world, actor, critic, horizon, gamma, lam,
                       device=device, obs_noise=obs_noise)
    loss, stats, crit = imag.rollout(starts)
    opt_a.zero_grad(set_to_none=True)
    if torch.isfinite(loss):
        loss.backward()
        for p in actor.parameters():
            if p.grad is not None:
                p.grad.clamp_(-grad_elem_clip, grad_elem_clip)
        gnorm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        if torch.isfinite(gnorm):
            opt_a.step()
        else:
            opt_a.zero_grad(set_to_none=True)
            stats["actor_skip_nan"] = 1.0
        stats["actor_gnorm"] = float(gnorm)
    else:
        stats["actor_skip_nan"] = 1.0

    # --- critic: GAE targets on the same imagined trajectory ----------
    targets = imag.gae_targets(crit)                     # (H,B)
    keep = crit["fit_mask"].reshape(-1)
    X = crit["states"].reshape(-1, crit["states"].shape[-1])[keep]
    y = targets.reshape(-1)[keep]
    critic.train()
    for p in critic.parameters():
        p.requires_grad_(True)
    n = len(y) // critic_minibatches * critic_minibatches
    stats["imag_fit_frac"] = float(keep.float().mean())
    vloss = 0.0
    for _ in range(0 if n < critic_minibatches else critic_epochs):
        perm = torch.randperm(n, device=X.device)
        for mb in perm.view(critic_minibatches, -1):
            l = ((critic(X[mb]) - y[mb]) ** 2).mean()
            opt_c.zero_grad(set_to_none=True)
            if not torch.isfinite(l):
                stats["critic_skip_nan"] = 1.0
                continue
            l.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 1.0)
            if torch.isfinite(gnorm):
                opt_c.step()
            else:
                opt_c.zero_grad(set_to_none=True)
                stats["critic_skip_nan"] = 1.0
            vloss += float(l)
    stats["vloss"] = vloss / (critic_epochs * critic_minibatches)
    with torch.no_grad():
        stats["v_last"] = float(critic(crit["last_state"]).mean())
    for p in list(world.parameters()) + list(critic.parameters()):
        p.requires_grad_(True)
    return stats
