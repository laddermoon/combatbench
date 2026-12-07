from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class ControllerState:
  """Privileged simulator state exposed to controller adapters in the PoC.

  This is intentionally not a submission contract. Every tensor has batch size
  one (`[1, ...]`); units are SI, quaternions are wxyz unless explicitly named.
  """

  root_pos_w: torch.Tensor
  root_quat_w: torch.Tensor
  root_lin_vel_w: torch.Tensor
  root_ang_vel_w: torch.Tensor
  joint_pos: torch.Tensor
  joint_vel: torch.Tensor
  body_pos_w: torch.Tensor
  body_quat_w: torch.Tensor
  proprio97: torch.Tensor
  raw_action: torch.Tensor
  joint_names: tuple[str, ...]
  body_names: tuple[str, ...]


class TrackingController(Protocol):
  name: str

  def reset(self) -> None:
    ...

  def act(self, state: ControllerState, future_reference: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return one raw 29-dim JointPositionAction vector, shape `[1,29]`."""
    ...
