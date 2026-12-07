from __future__ import annotations

from pathlib import Path

from .controllers.degraded import DegradedController
from .controllers.holomotion import HoloMotionController
from .controllers.supermimic import SuperMimicController
from .motion import PrimitiveLibrary, load_primitive_specs
from .paths import ROBOSTRIKER_MOTIONS
from .scripted import ScriptConfig, ScriptedReferenceTactic

DEFAULT_C0_CKPT = Path("/data1/mono/things/combatbench/envs/g1/baseline/supermimic/runs/full86_warmstart/policy_best.pt")


def make_controller(kind: str, env, device: str, *, seed: int = 0):
  if kind == "c0":
    return SuperMimicController(DEFAULT_C0_CKPT, device=device, name="C0")
  if kind == "cweak":
    inner = SuperMimicController(DEFAULT_C0_CKPT, device=device, name="C0-inner")
    return DegradedController(inner, delay_steps=2, action_noise_sigma=0.01, seed=seed, name="C-weak")
  if kind in ("c1", "holomotion"):
    term = env.action_manager.get_term("robot_a_joint_pos")
    return HoloMotionController(
      device,
      tuple(env.scene["robot_a"].joint_names),
      term.offset.reshape(1, 29),
      term.scale.reshape(1, 29),
      name="C1",
    )
  raise ValueError(f"unknown controller kind {kind!r}")


def make_tactics(config_path: str | Path, device: str, script_config: ScriptConfig | None = None):
  specs = load_primitive_specs(config_path)
  library = PrimitiveLibrary(ROBOSTRIKER_MOTIONS, specs, device)
  cfg = script_config or ScriptConfig()
  return (
    ScriptedReferenceTactic(library, cfg, "robot_a"),
    ScriptedReferenceTactic(library, cfg, "robot_b"),
  )
