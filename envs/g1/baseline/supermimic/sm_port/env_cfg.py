"""Environment config: the CombatBench G1 simulation environment.

Builds on mjlab's ``unitree_g1_flat_tracking_env_cfg`` — the same base used by
``mjlab_robostriker.env_cfg.robostriker_stage1_tracking_env_cfg`` — so the
physics stack (asset-zoo G1, actuation, domain randomization, sim parameters)
is exactly the CombatBench G1 environment.

Task-level managers are stripped: SuperMimic owns observation construction
(observation history buffers), rewards (motion tracking), terminations
(failure terms + reference progress), and the motion command (its own
MotionLibrary). Their terms would reference a ``motion`` command that does
not exist here.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import mjlab
from mjlab.envs import ManagerBasedRlEnvCfg


def _import_tracking_env_cfgs():
  """Import ``config/g1/env_cfgs.py`` without mjlab's task-registry walk.

  ``mjlab/tasks/__init__.py`` eagerly imports every task package, and the g1
  ``__init__`` pulls the RSL-RL runner — neither is needed for the env cfg
  and the latter is broken under this venv's torch/tensordict pair.
  Pre-registering stub package modules makes the submodule load resolve
  through the real directories while skipping those two ``__init__`` files.
  """
  tasks_dir = Path(mjlab.__file__).resolve().parent / "tasks"
  for name, path in (
    ("mjlab.tasks", tasks_dir),
    ("mjlab.tasks.tracking.config.g1", tasks_dir / "tracking" / "config" / "g1"),
  ):
    if name not in sys.modules:
      stub = types.ModuleType(name)
      stub.__path__ = [str(path)]
      sys.modules[name] = stub
  import importlib

  return importlib.import_module("mjlab.tasks.tracking.config.g1.env_cfgs")


unitree_g1_flat_tracking_env_cfg = (
  _import_tracking_env_cfgs().unitree_g1_flat_tracking_env_cfg
)


def make_g1_env_cfg(config) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_tracking_env_cfg(has_state_estimation=True, play=False)
  cfg.scene.num_envs = config.num_envs
  cfg.seed = config.seed
  cfg.episode_length_s = config.episode_length_s
  # Task-level managers are owned by SuperMimic.
  cfg.commands = {}
  cfg.observations = {}
  cfg.rewards = {}
  cfg.terminations = {}
  if hasattr(cfg, "curriculums"):
    cfg.curriculums = {}
  # The push_robot interval event is a task disturbance, not part of the
  # simulation environment; the reproduction runs without it.
  cfg.events.pop("push_robot", None)
  # Contact-heavy motions (AMASS crawl/lie/crouch, boxing clinches) exceed the
  # tracking template's nconmax=35; upstream SuperMimic allocates 128 for the
  # same reason. njmax gets matching headroom. Capacity only — physics unchanged.
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 600
  return cfg
