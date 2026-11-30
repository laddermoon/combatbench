"""basic_balance_bptt — BasicBalance trained by DynaBPTT (PPO backend
swap, task spec unchanged).

Passthrough experiment: inherits EVERYTHING from the PPO
``BasicBalance`` (jobs, trajectory labels, eval, state) and declares
only the BPTT spec:

  - env: ``basic_balance_v2_phi_selfobs_env.yaml`` — SelfObsSimulator
    emits the 57-dim self-observation; both agents' trajectories feed
    the buffer as independent single-agent data.
  - r_fall: ANALYTIC — 0.01·φ(s') computed on the imagined state
    (φ = -g_b_z·z/1.28, obs dims 44/45) — zero head error.
  - r_cross: LEARNED HEAD — CrossSupportBalanceRewarder is a state
    machine; the head fits its conditional expectation on real labels.
  - actor weight of r_cross: φ²(s') analytic gate — same semantics as
    the PPO per-step weight.
  - termination heads: fed by a compact 6-dim failure-feature map of
    the state (height/uprightness/velocities/φ/feet asymmetry).

Launch::

    PYTHONPATH=. python3 baseline/framework/train.py \
        --experiment basic_balance_bptt --algo bptt --smoke
"""
from __future__ import annotations

import torch

from baseline.framework.bptt.experiment import ExperimentDynaBPTT
from baseline.framework.ppo.policies.truncated_normal_mlp import (
    TruncatedNormalPolicy,
)
from baseline.experiments_ppo.exp_basic_balance import BasicBalance

# --- obs layout (57-dim self-observation of humanoid21) ---------------
_GBZ, _Z = 44, 45          # projected_gravity[2], root height
_VB = slice(46, 49)        # body linear velocity (sqrt-space)
_WB = slice(49, 52)        # body angular velocity (sqrt-space)
_FEET = slice(52, 54)      # feet forces
STANDING_HEIGHT = 1.28


def _phi(s: torch.Tensor) -> torch.Tensor:
    """φ = uprightness * z / standing_height on raw obs."""
    uprightness = -s[..., _GBZ]
    return (uprightness * s[..., _Z] / STANDING_HEIGHT).clamp(0.0, 1.0)


def r_fall_fn(s: torch.Tensor, a: torch.Tensor,
              s_next: torch.Tensor) -> torch.Tensor:
    """r_fall(t) = 0.01 * φ(s_{t+1}) — matches build_trajectories' label
    convention (observer output at the post-step state)."""
    return 0.01 * _phi(s_next)


def r_cross_weight_fn(s: torch.Tensor, a: torch.Tensor,
                      s_next: torch.Tensor) -> torch.Tensor:
    """r_cross actor weight = 1.0 * φ² at the post-step state — the
    same gate the PPO experiment applies per real frame."""
    return _phi(s_next).square()


def balance_failure_terms(s: torch.Tensor) -> torch.Tensor:
    """Compact 'about to fall' feature map for the termination heads:
    height error, uprightness error, |v_b|, |w_b|, 1-φ, feet asymmetry."""
    phi = _phi(s)
    return torch.stack([
        (s[..., _Z] - STANDING_HEIGHT).abs(),
        (s[..., _GBZ] + 1.0).abs(),
        s[..., _VB].norm(dim=-1),
        s[..., _WB].norm(dim=-1),
        1.0 - phi,
        (s[..., _FEET][..., 0] - s[..., _FEET][..., 1]).abs(),
    ], dim=-1)


class BasicBalanceBPTT(ExperimentDynaBPTT, BasicBalance):
    # Mixin first: its run_name/bptt_* must win over ExperimentPPO's
    # defaults; BasicBalance supplies the whole PPO task spec.

    name = "basic_balance_bptt"

    env_blueprint = "basic_balance_v2_phi_selfobs_env.yaml"
    obs_dim = 57            # self-observation only — env emits it already

    # Collection budget — Dyna amortizes each episode through imagination,
    # so per-update collection is much smaller than PPO's 1024 eps.
    episodes_per_update: int = 32

    # --- BPTT spec slots ---
    reward_fns = {"r_fall": r_fall_fn}          # analytic; r_cross -> head
    weight_fns = {"r_cross": r_cross_weight_fn} # φ² gate inside imagination
    failure_terms = balance_failure_terms
    failure_term_dim = 6
    bptt_overrides = {
        # r_fall return is bounded: 0.01·φ per step at γ=0.99 -> [0, 1].
        # r_cross keeps the generic 10.0 bound.
        "v_cap": {"r_fall": 1.0, "r_cross": 10.0},
    }

    def build_actor(self, device) -> TruncatedNormalPolicy:
        # The default blueprint pins obs_dim=96 — the self-obs env emits
        # 57, so construct the actor directly (same policy family + arch).
        return TruncatedNormalPolicy(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_dim=self.actor_hidden_dim,
            device=str(device),
        )


EXPERIMENT_CLASS = BasicBalanceBPTT
