"""BPTTParams — the knobs of the DynaBPTT update path.

These are the BPTT-side equivalents of ``PPOParams``: everything the
imagination update needs that the PPO contract does not carry.
Experiments declare them via ``ExperimentDynaBPTT.bptt_params()``;
defaults follow the recipe validated in ``wmbptt`` (run5/run6).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Union


@dataclass(frozen=True)
class BPTTParams:
    """World-model BPTT hyperparameters.

    horizon:        imagined rollout length per update (H).
    starts:         imagined trajectories per update (batch of seeds).
    wm_batches / wm_batch / wm_window:
                    WM-phase batches per update, transitions per batch,
                    autoregressive window length.
    buffer_capacity: episodic replay size in transitions (FIFO by episode).
    warmup_episodes / warmup_wm_updates:
                    pre-loop coverage collection + WM-only pretrain steps.
    v_cap:          critic clamp bound — scalar or per-channel dict.
                    Should cover r_max/(1-gamma) of each channel.
    smooth_w:       action-smoothness regularizer weight inside the
                    imagined J (BPTT-side regularizer, NOT an experiment
                    reward channel): -smooth_w * dt * ||a_t - a_{t-1}||^2.
    step_dt:        control dt used by the smoothness term (50ms here).
    obs_noise:      uniform-noise scale on imagined actor inputs, as a
                    fraction of per-dim obs std (0 = faithful replay).
    real_critic_eps / real_critic_batches:
                    fix-A grounding — real-episode MC-return regression
                    per update so imagined-model errors cannot inflate V.
    critic_epochs / critic_minibatches:
                    imagined-GAE critic fit intensity per update.
    wm_lr:          world-model (dynamics + heads) learning rate.
    grad_elem_clip: per-element actor-grad clip (official recipe).
    ppo_blend_every: >0 = run one REAL PPO update on this update's
                    trajectories every N updates, in addition to the
                    normal BPTT step (accelerator fallback — pulls the
                    policy back onto the true objective).
    frontier_frac / frontier_oversample:
                    fraction of imagination seeds picked by top
                    combined-critic value from an oversampled uniform
                    pool (rest stay uniform); 0 = uniform starts.
    """
    horizon: int = 16
    starts: int = 256
    wm_batches: int = 6
    wm_batch: int = 256
    wm_window: int = 8
    buffer_capacity: int = 150_000
    warmup_episodes: int = 64
    warmup_wm_updates: int = 300
    v_cap: Union[float, Dict[str, float]] = 10.0
    smooth_w: float = 0.1
    step_dt: float = 0.05
    obs_noise: float = 0.0
    real_critic_eps: int = 8
    real_critic_batches: int = 8
    critic_epochs: int = 5
    critic_minibatches: int = 4
    wm_lr: float = 1e-3
    # Actor/critic LRs: None = reuse the experiment's CommonParams values.
    # BPTT takes ONE actor step per update (not epochs x minibatches), so
    # a different LR than PPO's is often right — override via
    # ``bptt_overrides``.
    actor_lr: Optional[float] = None
    critic_lr: Optional[float] = None
    grad_elem_clip: float = 0.1
    ppo_blend_every: int = 0
    # Frontier-biased imagination seeds (prioritized-sweeping analogue):
    # fraction of starts picked by top combined-critic value out of an
    # oversampled uniform pool; the rest stay uniform for coverage.
    # 0.0 = uniform starts (default; balance-like tasks don't need it).
    # For absorbing-state-dominated tasks (standup: ~90% of frames are
    # "lying flat"), uniform seeds waste nearly all imagined gradient.
    frontier_frac: float = 0.0
    frontier_oversample: int = 4
    # Stochastic imagination: sample actions via the policy's reparam
    # path (sample_action) instead of deterministic_action.  The same
    # exploration operator real rollouts use, inside imagination —
    # turns the WM into an exploration amplifier rather than a pure
    # refiner (needed for absorbing-state tasks where discovery is
    # the bottleneck).  Smoothness penalty stays on the deterministic
    # mean so σ is not taxed as "rough control".
    imag_sample: bool = False

    def cap_for(self, channel: str) -> float:
        if isinstance(self.v_cap, dict):
            return float(self.v_cap.get(channel, 10.0))
        return float(self.v_cap)
