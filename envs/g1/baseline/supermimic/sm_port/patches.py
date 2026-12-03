"""Module-level injections into the vendored SuperMimic code.

Nothing here edits the submodule; each patch rebinds a name that upstream
code resolves at call time:

- ``env.observe`` / ``kinematics.observe`` → the 97-dim CombatBench
  proprioception. ``G1Kinematics.observation`` delegates to this function,
  so real and imagined observations share one implementation.
- ``env.make_env_cfg`` → the CombatBench G1 simulation environment
  (``unitree_g1_flat_tracking_env_cfg`` with task managers stripped).
- ``env.FOOT_COLLISION_EXPR`` → the asset-zoo G1 foot geoms (``foot[1-7]``;
  the vendored robot uses ``foot[1-4]``).
- ``RobotLayout.observation_dim`` → 97 so every obs-width derivation
  (env history, actor/critic nets, world-model data checks) agrees.
- ``online_training.MotionActor`` → a subclass rebuilding
  ``observation_scale`` for the 97-dim layout (the upstream buffer assumes
  the 93-dim positional layout).
"""

from __future__ import annotations

import torch


def apply_patches(proprio97: bool = True, env: str = "cb") -> None:
  import src.tasks.supermimic.env as sm_env
  import src.tasks.supermimic.rl.imagination as sm_imagination
  import src.tasks.supermimic.rl.online_training as sm_training
  from src.tasks.supermimic.config.morphology import RobotLayout

  if env == "cb":
    from .env_cfg import make_g1_env_cfg

    sm_env.make_env_cfg = make_g1_env_cfg
    sm_env.FOOT_COLLISION_EXPR = r"^(left|right)_foot[1-7]_collision$"
  elif env != "upstream":
    raise ValueError(f"unknown env variant: {env}")

  if not proprio97:
    return

  import os

  import src.tasks.supermimic.models.kinematics as sm_kinematics
  from src.tasks.supermimic.models.policy import MotionActor

  from .proprio import (
    PROPRIO_OBS_SCALE,
    add_proprio_noise,
    proprio_observation,
    proprio_observation_upstream_order,
  )

  probe = os.environ.get("SM_OBS_PROBE")
  if probe in ("upstream_order", "upstream_order_zeroed"):
    # A/B isolation probe: upstream order + CombatBench-only channels,
    # actions last — keeps every upstream positional convention intact.
    if probe == "upstream_order_zeroed":
      from . import proprio as _proprio_mod

      _proprio_mod._ZERO_ROOT_CHANNELS = True
    sm_env.observe = proprio_observation_upstream_order
    sm_kinematics.observe = proprio_observation_upstream_order
  else:
    if probe == "zeroed":
      from . import proprio as _proprio_mod

      _proprio_mod._ZERO_ROOT_CHANNELS = True
    elif probe == "clamped":
      from . import proprio as _proprio_mod

      _proprio_mod._CLAMP_ROOT_CHANNELS = True
    sm_env.observe = proprio_observation
    sm_kinematics.observe = proprio_observation
    sm_env.add_sensor_noise = add_proprio_noise
    sm_imagination.add_sensor_noise = add_proprio_noise
    # Upstream assumes actions are the last 29 obs dims; the frozen
    # CombatBench spec keeps them at [67:96]. Fix the slice sites.
    from .imagination_fix import apply_imagination_fix

    apply_imagination_fix()

  RobotLayout.observation_dim = property(lambda self: 97)

  class CbMotionActor(MotionActor):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      extra = self.observation_dim - len(PROPRIO_OBS_SCALE)
      self.observation_scale = torch.tensor(
        PROPRIO_OBS_SCALE + [1.0] * extra,
        device=self.observation_scale.device,
      )

  sm_training.MotionActor = CbMotionActor
  # The eval/play path builds actors via rl.inference.load_actor, which binds
  # MotionActor from models.policy directly — rebind it too so the loaded
  # observation_scale buffer has the 97-dim shape the checkpoints carry.
  import src.tasks.supermimic.rl.inference as sm_inference

  sm_inference.MotionActor = CbMotionActor
