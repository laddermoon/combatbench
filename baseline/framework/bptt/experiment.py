"""ExperimentDynaBPTT — mixin that declares the BPTT spec on a PPO
experiment.

A DynaBPTT experiment is a normal ``ExperimentPPO`` subclass (jobs,
trajectories-as-labels, eval, state — all inherited) plus this mixin's
spec slots.  The training backend swaps: ``--algo bptt`` collects
episodes through the unchanged rollout path, labels them via
``build_trajectories``, then trains world model + actor by
differentiable imagination instead of PPO updates.

Spec slots (class attributes; the defaults give zero-declaration
passthrough — every channel gets a learned reward head and a
termination head):

    wm_state:        state definition consumed by the world model.
                     v1 supports "obs" — the full ego-view trajectory
                     observation (opponent dims are latent-driven and
                     learned as part of the transition function).
    reward_fns:      {channel: (s, a, s') -> r} analytic reward
                     functions — differentiable callables evaluated
                     inside imagination instead of a learned head.
                     Channels absent here train a learned reward head
                     on real trajectory labels.
    weight_fns:      {channel: (s, a, s') -> w} per-step actor-weight
                     functions evaluated inside imagination (e.g. a
                     posture-gated channel can gate on the imagined
                     state).  Channels absent here use a static scalar:
                     the mean actor_weight observed in the update's
                     real trajectories.
    term_channels:   channels that get a termination head; ``None`` =
                     all channels, ``()`` = none.
    weight_heads:    channels that get a LEARNED per-step actor-weight
                     head trained on the real ``actor_weight`` labels —
                     for gating that is not analytically computable on
                     obs (state machines, curriculum schedules).  Its
                     output is detached inside imagination.  Disjoint
                     from ``weight_fns``.
    failure_terms:   optional ``state -> (…, F)`` feature map feeding
                     the termination heads (compact predictive features
                     like height/uprightness/velocities); ``None`` =
                     heads read the raw state.
    failure_term_dim: feature width F when ``failure_terms`` is set.
    imagine_scope:   "ego" — per-agent imagination from the ego view;
                     the opponent is a latent variable marginalized
                     into the learned dynamics.  "joint" →
                     NotImplementedError (v2).
    imagine_channels: channels that participate in the imagined J and
                     imagined-GAE critic fit; ``None`` = all.  Exclude
                     a channel whose reward head cannot be trusted
                     (reference-dependent, history-dependent rewards):
                     its head is exploitable fantasy in imagination and
                     its critic inflates.  Excluded channels still
                     learn from real data — real-MC critic fit and
                     ppo_blend.
    bptt_overrides:  BPTTParams field overrides merged into the default.
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Optional, Tuple

from .params import BPTTParams

RewardFn = Callable  # (state, action, next_state) -> (…,) reward
WeightFn = Callable  # (state, action, next_state) -> (…,) weight


@dataclass(frozen=True)
class BPTTSpec:
    """Resolved BPTT spec for one experiment (per run)."""
    wm_state: str = "obs"
    reward_fns: Mapping[str, RewardFn] = field(default_factory=dict)
    weight_fns: Mapping[str, WeightFn] = field(default_factory=dict)
    term_channels: Optional[Tuple[str, ...]] = None
    weight_heads: Tuple[str, ...] = ()
    imagine_channels: Optional[Tuple[str, ...]] = None
    failure_terms: Optional[Callable] = None
    failure_term_dim: int = 0
    imagine_scope: str = "ego"


class ExperimentDynaBPTT:
    """BPTT spec mixin for an ``ExperimentPPO`` subclass.

    Usage::

        class BasicBalanceBPTT(ExperimentDynaBPTT, BasicBalance):
            name = "basic_balance_bptt"
            reward_fns = {"r_fall": r_fall_fn}     # analytic
            weight_fns = {"r_cross": phi_sq_fn}    # gated weight
            failure_terms = balance_failure_terms
            failure_term_dim = 6
    """

    # --- Spec slots (override as class attributes) ---
    wm_state: str = "obs"
    reward_fns: Dict[str, RewardFn] = {}
    weight_fns: Dict[str, WeightFn] = {}
    term_channels: Optional[Tuple[str, ...]] = None
    weight_heads: Tuple[str, ...] = ()
    imagine_channels: Optional[Tuple[str, ...]] = None
    failure_terms: Optional[Callable] = None
    failure_term_dim: int = 0
    imagine_scope: str = "ego"
    bptt_overrides: Dict[str, object] = {}

    def bptt_params(self) -> BPTTParams:
        """BPTT hyperparameters; default + ``bptt_overrides`` patches."""
        return BPTTParams(**self.bptt_overrides)

    def bptt_spec(self) -> BPTTSpec:
        # Class-attribute callables bind as methods on attribute access —
        # fetch them without the descriptor so spec fns stay (s,a,s') -> x.
        ft = inspect.getattr_static(self, "failure_terms")
        if isinstance(ft, staticmethod):
            ft = ft.__func__
        spec = BPTTSpec(
            wm_state=self.wm_state,
            reward_fns=dict(self.reward_fns),
            weight_fns=dict(self.weight_fns),
            term_channels=self.term_channels,
            weight_heads=tuple(self.weight_heads),
            imagine_channels=(tuple(self.imagine_channels)
                              if self.imagine_channels is not None
                              else None),
            failure_terms=ft,
            failure_term_dim=int(self.failure_term_dim),
            imagine_scope=self.imagine_scope,
        )
        # --- Fail-loud validation of the spec against the channels ---
        channels = tuple(ch.name for ch in self.reward_channels())
        if spec.imagine_scope != "ego":
            raise NotImplementedError(
                f"bptt_spec.imagine_scope={spec.imagine_scope!r}: v1 "
                "supports 'ego' (single-agent tasks) only"
            )
        if spec.wm_state != "obs":
            raise NotImplementedError(
                f"bptt_spec.wm_state={spec.wm_state!r}: v1 supports "
                "'obs' (trajectory observation) only — the WMState "
                "observer channel path is not wired yet"
            )
        for mapping, label in (
                (spec.reward_fns, "reward_fns"),
                (spec.weight_fns, "weight_fns")):
            bad = sorted(set(mapping) - set(channels))
            if bad:
                raise ValueError(
                    f"bptt_spec.{label}: {bad} are not reward channels "
                    f"{channels}"
                )
        if spec.term_channels is not None:
            bad = sorted(set(spec.term_channels) - set(channels))
            if bad:
                raise ValueError(
                    f"bptt_spec.term_channels: {bad} are not reward "
                    f"channels {channels}"
                )
        bad = sorted(set(spec.weight_heads) - set(channels))
        if bad:
            raise ValueError(
                f"bptt_spec.weight_heads: {bad} are not reward "
                f"channels {channels}"
            )
        clash = sorted(set(spec.weight_heads) & set(spec.weight_fns))
        if clash:
            raise ValueError(
                f"bptt_spec: {clash} declared in BOTH weight_fns and "
                "weight_heads — pick one weight source per channel"
            )
        if spec.imagine_channels is not None:
            bad = sorted(set(spec.imagine_channels) - set(channels))
            if bad:
                raise ValueError(
                    f"bptt_spec.imagine_channels: {bad} are not "
                    f"reward channels {channels}"
                )
            if not spec.imagine_channels:
                raise ValueError(
                    "bptt_spec.imagine_channels: empty — imagination "
                    "needs at least one channel"
                )
        if spec.failure_terms is not None and spec.failure_term_dim <= 0:
            raise ValueError(
                "bptt_spec: failure_terms set but failure_term_dim <= 0"
            )
        return spec

    def run_name(self) -> str:
        suffix = "" if self.name.endswith("_bptt") else "_bptt"
        return (
            f"train_{self.name}{suffix}_{time.strftime('%Y%m%d_%H%M%S')}"
        )
