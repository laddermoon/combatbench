"""v2_s1_standup_step_beta1_implicit trained by DynaBPTT.

Passthrough experiment — the whole PPO spec is inherited
(V2Simulator 79-dim obs, K=3 mixture actor, dual-agent fallen-start
collection, trajectories, eval).  BPTT-specific spec only:

  - NO analytic reward fns: r_potential's 4-stage φ needs contact /
    hand-foot-distance internals not present in obs, and r_std_clip
    needs the mocap reference — both channels are learned heads.
  - r_std_clip's φ² gate: the real aw = 3·(4-stage φ)² is likewise
    obs-incomputable → declared a LEARNED weight head trained on the
    trajectory actor_weight labels (detached inside imagination).
  - NO termination heads: both channels emit is_terminated=False
    (episodes always run to the 200-step timeout) → term_channels=()
    and alive ≡ 1 inside imagination.
  - episodes_per_update stays at PPO parity (512): a 128-episode
    variant starved real discovery on this absorbing-state task —
    imagination polishes and (with imag_sample) explores around the
    frontier, but cannot manufacture the flat→lift transition the
    WM has never seen.  See BPTT_STANDUP_RUN_OBSERVATIONS.md.
  - v_cap per channel: r_potential return ≤ 1.0; r_std_clip real
    returns reached ~233 in the PPO baseline — generic 10.0 would
    silently cripple the clip critic.

PPO baseline for comparison:
    baseline/runs/train_v2_s1_standup_step_beta1_implicit_ppo_20261130_112217
    (u1500: eval success=0.992, clip=0.555, cycles=15.1)

Launch::

    PYTHONPATH=. python3 baseline/framework/train.py \
        --experiment v2_s1_standup_step_beta1_implicit_bptt \
        --algo bptt --smoke
"""
from __future__ import annotations

from baseline.framework.bptt.experiment import ExperimentDynaBPTT
from baseline.experiments_ppo.exp_v2_s1_standup_step_beta1_implicit import (
    V2S1StandupStepBeta1Implicit,
)


class V2S1StandupStepBeta1ImplicitBPTT(ExperimentDynaBPTT,
                                     V2S1StandupStepBeta1Implicit):
    name = "v2_s1_standup_step_beta1_implicit_bptt"

    episodes_per_update: int = 512
    max_updates: int = 4000           # resume-continuation headroom

    # --- BPTT spec slots ---
    term_channels = ()                  # no termination in this task
    weight_heads = ("r_std_clip",)      # learn the 3·φ² gate on aw labels
    # Imagine ONLY the dense potential channel: r_std_clip's reward is
    # reference+history dependent — its head is exploitable fantasy
    # (observed: vloss_real_r_std_clip → 600+ while J inflated with
    # real fpot flat).  The clip channel still trains on real data via
    # real-MC critic fit and the PPO blend.
    imagine_channels = ("r_potential",)
    bptt_overrides = {
        "v_cap": {"r_potential": 1.0, "r_std_clip": 300.0},
        # Absorbing-state fix: ~90% of frames are "lying flat", so
        # uniform imagination seeds mostly train "lie still".  Bias
        # 70% of seeds to the critic-value frontier (top of a 4x
        # oversampled pool); the rest stay uniform for coverage.
        "frontier_frac": 0.7,
        "frontier_oversample": 4,
        # The -0.005·||Δa||² smoothness penalty rewards inaction during
        # the discovery phase — relax it for standup.
        "smooth_w": 0.02,
        # Stochastic imagination: the discovery fix.  Deterministic
        # actor+WM rollouts can only polish the neighbourhood of
        # already-visited states; sampling through the policy's
        # reparam path gives imagination the SAME exploration operator
        # real rollouts use — the WM becomes an exploration amplifier
        # (cheap, frontier-seeded).  starts 256→512 doubles imagined
        # exploration mass to ~8K sampled steps/update.
        "imag_sample": True,
        "starts": 512,
        # Skill-discovery backstop: pure BPTT imagination cannot expand
        # the frontier on absorbing-state tasks (real runs at u235 and
        # u150 both flat — it polishes, never discovers).  One real PPO
        # update on the same trajectories every 5 updates injects
        # stochastic-discovery advantage signal.
        "ppo_blend_every": 2,
    }


EXPERIMENT_CLASS = V2S1StandupStepBeta1ImplicitBPTT
