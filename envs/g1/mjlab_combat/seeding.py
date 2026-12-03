"""Seed derivation helpers for G1 evaluation runners."""

from __future__ import annotations

import secrets

import numpy as np


def resolve_seed(seed: int | None) -> int:
  """Resolve None to a concrete uint32 seed at the runner boundary."""
  return int(secrets.randbits(32)) if seed is None else int(seed)


def seedsequence_to_int(ss: np.random.SeedSequence) -> int:
  return int(ss.generate_state(1, dtype=np.uint32)[0])


def derive_round_seeds(round_seed: int) -> dict[str, int]:
  """Derive independent env/policy child seeds for one round.

  Child order is part of the runner contract: env, policy_a, policy_b.
  """
  env_ss, policy_a_ss, policy_b_ss = np.random.SeedSequence(int(round_seed)).spawn(3)
  return {
    "env": seedsequence_to_int(env_ss),
    "policy_a": seedsequence_to_int(policy_a_ss),
    "policy_b": seedsequence_to_int(policy_b_ss),
  }


def derive_match_seeds(match_seed: int, total_rounds: int) -> dict[str, object]:
  """Derive policy session seeds and independent per-round base seeds."""
  policy_a_ss, policy_b_ss, rounds_ss = np.random.SeedSequence(int(match_seed)).spawn(3)
  round_children = rounds_ss.spawn(int(total_rounds))
  return {
    "policy_a": seedsequence_to_int(policy_a_ss),
    "policy_b": seedsequence_to_int(policy_b_ss),
    "rounds": [seedsequence_to_int(child) for child in round_children],
  }
