"""Submission-contract wrapper around the migrated HoloBoxing chain."""

import numpy as np


class HoloboxingMigratedPolicy:
    """One fighter's policy: act(obs(152,)) -> action(29,)."""

    def __init__(self, chain):
        self.chain = chain

    def reset(self, seed=None):
        self.chain.reset()

    def act(self, observation):
        return self.chain.step(np.asarray(observation, dtype=np.float32))


def make_policy_pair(device_id=0):
    """Build the shared chain pair; returns (policy_a, policy_b)."""
    from .chain import HoloBoxingChainPair

    pair = HoloBoxingChainPair(device_id=device_id)
    return (
        HoloboxingMigratedPolicy(pair.fighters[0]),
        HoloboxingMigratedPolicy(pair.fighters[1]),
    )
