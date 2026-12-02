"""RoboStriker-specific reward terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def undesired_contacts(env: "ManagerBasedRlEnv", sensor_name: str, threshold: float) -> torch.Tensor:
  """Count undesired robot-ground contacts above a force threshold.

  This mirrors IsaacLab/RoboStriker's ``undesired_contacts`` reward. The sensor
  is expected to provide one net-force slot per tracked body, with end-effector
  bodies already excluded by the sensor pattern.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  force_mag = torch.norm(sensor.data.force, dim=-1)
  return torch.sum(force_mag > threshold, dim=1).float()
