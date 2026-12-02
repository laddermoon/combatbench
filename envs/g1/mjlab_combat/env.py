"""Convenience constructors for the G1 combat environment."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv

from mjlab_combat.env_cfg import make_g1_combat_env_cfg


def make_g1_combat_env(
  num_envs: int = 1,
  device: str = "cuda:0",
  seed: int | None = None,
  render_mode: str | None = None,
  auto_reset: bool = True,
  viewer_width: int = 1280,
  viewer_height: int = 720,
) -> ManagerBasedRlEnv:
  cfg = make_g1_combat_env_cfg(
    num_envs=num_envs,
    seed=seed,
    auto_reset=auto_reset,
    viewer_width=viewer_width,
    viewer_height=viewer_height,
  )
  return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
