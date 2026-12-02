"""Combat termination and terminal-info helpers."""

from __future__ import annotations

import torch

# Public integer codes used in extras. String labels are provided alongside them.
FINISH_NONE = 0
FINISH_KO = 1
FINISH_TIMEOUT = 2
WINNER_ONGOING = -1
WINNER_DRAW = 0
WINNER_ROBOT_A = 1
WINNER_ROBOT_B = 2
HP_TOL = 1e-6


def update_combat_extras(env) -> tuple[torch.Tensor, torch.Tensor]:
  """Write current combat state/outcome tensors into ``env.extras``.

  This is called by termination terms before MJLab auto-reset, so terminal HP and
  winner information survives in the extras returned for the terminal transition.
  """
  damage = env.scene["combat_damage"]
  hp_a = damage.hp_a
  hp_b = damage.hp_b
  ko = (hp_a <= 0.0) | (hp_b <= 0.0)
  timeout = env.episode_length_buf >= env.max_episode_length
  done = ko | timeout

  finish = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
  finish = torch.where(timeout, torch.full_like(finish, FINISH_TIMEOUT), finish)
  # KO takes precedence if the final control step is simultaneously timeout.
  finish = torch.where(ko, torch.full_like(finish, FINISH_KO), finish)

  winner = torch.full((env.num_envs,), WINNER_ONGOING, dtype=torch.int64, device=env.device)
  a_wins = hp_a > hp_b + HP_TOL
  b_wins = hp_b > hp_a + HP_TOL
  winner = torch.where(done & a_wins, torch.full_like(winner, WINNER_ROBOT_A), winner)
  winner = torch.where(done & b_wins, torch.full_like(winner, WINNER_ROBOT_B), winner)
  winner = torch.where(done & ~(a_wins | b_wins), torch.full_like(winner, WINNER_DRAW), winner)

  combat = {
    "hp_a": hp_a.clone(),
    "hp_b": hp_b.clone(),
    "damage_taken_a": damage.damage_taken_a_total.clone(),
    "damage_taken_b": damage.damage_taken_b_total.clone(),
    "damage_taken_a_step": damage.damage_taken_a_step.clone(),
    "damage_taken_b_step": damage.damage_taken_b_step.clone(),
    "hit_count_taken_a": damage.hit_count_taken_a_total.clone(),
    "hit_count_taken_b": damage.hit_count_taken_b_total.clone(),
    "hit_count_taken_a_step": damage.hit_count_taken_a_step.clone(),
    "hit_count_taken_b_step": damage.hit_count_taken_b_step.clone(),
    "finish_reason_code": finish.clone(),
    "winner_code": winner.clone(),
  }
  env.extras["combat"] = combat
  return ko, timeout


def ko(env) -> torch.Tensor:
  """Terminate when either robot's HP reaches zero."""
  ko, _ = update_combat_extras(env)
  return ko


def round_timeout(env) -> torch.Tensor:
  """Time-limit truncation at the fixed round duration."""
  _, timeout = update_combat_extras(env)
  return timeout
