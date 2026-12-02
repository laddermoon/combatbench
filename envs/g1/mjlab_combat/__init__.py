"""G1 dual-robot combat environment built on MJLab."""

from mjlab_combat.env import make_g1_combat_env
from mjlab_combat.env_cfg import make_g1_combat_env_cfg
from mjlab_combat.evaluation import run_g1_combat_round

__all__ = ["make_g1_combat_env", "make_g1_combat_env_cfg", "run_g1_combat_round"]
