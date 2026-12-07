from __future__ import annotations

from pathlib import Path

LOCOMOTION_ROOT = Path(__file__).resolve().parents[1]
COMBATBENCH_ROOT = LOCOMOTION_ROOT.parent
G1_ROOT = COMBATBENCH_ROOT / "envs" / "g1"
SUPERMIMIC_ROOT = G1_ROOT / "baseline" / "supermimic"
SUPERMIMIC_VENDOR = SUPERMIMIC_ROOT / "vendor" / "supermimic_mjlab"
ROBOSTRIKER_MOTIONS = SUPERMIMIC_ROOT / "data" / "motions" / "boxing_20251226"  # data_prep copy of robostriker clips with explicit wxyz metadata
EXTERNAL_ROOT = LOCOMOTION_ROOT / "runs" / "external"
HOLO_ROOT = EXTERNAL_ROOT / "MotionChallenge-holomotion-v2-0-0"
HOLO_WEIGHTS = EXTERNAL_ROOT / "holomotion_weights" / "model_10500.onnx"
RUNS_ROOT = LOCOMOTION_ROOT / "runs"


def ensure_g1_importable() -> None:
  import sys

  for path in (str(G1_ROOT), str(COMBATBENCH_ROOT)):
    if path not in sys.path:
      sys.path.insert(0, path)
