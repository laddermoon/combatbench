"""Actor and critic for the balance BPTT loop.

Actor: deterministic MLP on a 10-frame obs history (10 x 57 flattened),
tanh-bounded output — official-style deterministic imagination, action
noise lives only in real collection. History gives the policy the
temporal context mainstream pipelines use for implicit contact/state
inference.

Critic: V(s) on state-only features (encode_state + feet), matching the
decision that privileged/reference inputs are a task spec slot we leave
empty for the balance task.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from itertools import pairwise

from .world import ACT_DIM, CS_DIM, FEET, FEAT_DIM, encode_state

OBS_DIM = 57
HISTORY = 10


def _mlp(widths, act=nn.ELU) -> nn.Sequential:
    layers = []
    for i, (a, b) in enumerate(pairwise(widths)):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """pi(history) -> normalized action in [-1, 1]."""

    def __init__(self, hidden=(512, 512, 256)):
        super().__init__()
        self.net = _mlp((OBS_DIM * HISTORY, *hidden, ACT_DIM))

    def forward(self, history: Tensor) -> Tensor:
        """history (B, HISTORY, OBS_DIM) -> (B, ACT_DIM) in [-1,1]."""
        return torch.tanh(self.net(history.flatten(1)))


class Critic(nn.Module):
    """V(state): encode_state(cs) + feet -> scalar, V_cap applied outside."""

    def __init__(self, hidden=(512, 512, 256)):
        super().__init__()
        self.net = _mlp((FEAT_DIM, *hidden, 1))

    def features(self, state: Tensor) -> Tensor:
        return torch.cat((encode_state(state[..., :CS_DIM]),
                          state[..., FEET]), dim=-1)

    def forward(self, state: Tensor) -> Tensor:
        return self.net(self.features(state)).squeeze(-1)
