"""Controller-independent scripted tactics over re-anchored reference clips."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .motion import PrimitiveLibrary, ReferenceClip


@dataclass(frozen=True)
class ScriptConfig:
  attack_range_m: float = 0.85
  far_range_m: float = 1.55
  punch_cooldown_steps: int = 8
  grounded_opponent_delta_m: float = 0.0
  guard_clip: str = "guard"
  advance_clip: str = "advance"
  retreat_clip: str = "retreat"
  jab_clip: str = "jab"
  cross_clip: str = "cross"


class ScriptedReferenceTactic:
  """A deterministic distance-only clip sequencer.

  State machine:
  far distance → advance; attack distance → alternating jab/cross; completed
  punch → retreat; otherwise guard. Every newly selected clip is re-anchored to
  the robot's current root XY and a yaw facing the opponent.
  """

  def __init__(self, library: PrimitiveLibrary, config: ScriptConfig, side: str):
    if side not in ("robot_a", "robot_b"):
      raise ValueError(side)
    self.library = library
    self.config = config
    self.side = side
    self.device = library.device
    self.active_name = ""
    self.active: ReferenceClip | None = None
    self.frame = 0
    self.step_count = 0
    self.last_punch_step = -10**9
    self.next_punch = "jab"
    self.transition_log: list[dict] = []

  def reset(self, self_state, opponent_state) -> None:
    self.active_name = ""
    self.active = None
    self.frame = 0
    self.step_count = 0
    self.last_punch_step = -10**9
    self.next_punch = "jab"
    self.transition_log.clear()
    self._select(self.config.guard_clip, self_state, opponent_state, reason="reset")

  @staticmethod
  def _distance(self_state, opponent_state) -> float:
    return float(torch.linalg.norm((opponent_state.root_pos_w[0, :2] - self_state.root_pos_w[0, :2])).item())

  def _select(self, name: str, self_state, opponent_state, *, reason: str) -> None:
    if name == self.active_name and self.active is not None and self.frame < self.active.frames - 1:
      return
    source = self.library.get(name)
    delta = opponent_state.root_pos_w[0, :2] - self_state.root_pos_w[0, :2]
    yaw = math.atan2(float(delta[1].item()), float(delta[0].item()))
    self.active = source.reanchored(self_state.root_pos_w[0, :2], yaw)
    self.active_name = name
    self.frame = 0
    self.transition_log.append(
      {
        "step": self.step_count,
        "side": self.side,
        "clip": name,
        "reason": reason,
        "distance_m": self._distance(self_state, opponent_state),
        "yaw_rad": yaw,
      }
    )

  def _desired_tactical_clip(self, distance: float, opponent_drop_m: float) -> tuple[str, str]:
    cfg = self.config
    if cfg.grounded_opponent_delta_m > 0 and opponent_drop_m > cfg.grounded_opponent_delta_m:
      return cfg.advance_clip, "opponent_grounded_press"
    if distance > cfg.attack_range_m:
      return cfg.advance_clip, "outside_attack_range"
    if self.step_count - self.last_punch_step >= cfg.punch_cooldown_steps:
      return cfg.jab_clip if self.next_punch == "jab" else cfg.cross_clip, "inside_attack_range"
    return cfg.guard_clip, "punch_cooldown_guard"

  def update_and_future(self, self_state, opponent_state, horizon: int = 10) -> dict[str, torch.Tensor]:
    if self.active is None:
      raise RuntimeError("tactic must be reset before use")
    distance = self._distance(self_state, opponent_state)
    kind = self.library.specs[self.active_name].kind
    completed = self.frame >= self.active.frames - 1
    if kind in ("jab", "cross") and not completed:
      pass
    elif kind in ("jab", "cross") and completed:
      self._select(self.config.retreat_clip, self_state, opponent_state, reason="post_punch_retreat")
    elif kind == "retreat" and not completed:
      pass
    else:
      opponent_drop = float((self_state.root_pos_w[0, 2] - opponent_state.root_pos_w[0, 2]).item())
      desired, reason = self._desired_tactical_clip(distance, opponent_drop)
      if desired != self.active_name or completed:
        self._select(desired, self_state, opponent_state, reason=reason)
        if self.library.specs[desired].kind in ("jab", "cross") and self.active_name == desired:
          self.last_punch_step = self.step_count
          self.next_punch = "cross" if self.next_punch == "jab" else "jab"
    return self.active.future(self.frame, horizon)

  def tick(self) -> None:
    if self.active is None:
      raise RuntimeError("tactic must be reset before use")
    self.frame = min(self.frame + 1, self.active.frames - 1)
    self.step_count += 1
