"""Create grouped boxing train/expansion/test manifests for CPose expansion experiments."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/motions/boxing_20251226/manifest.json"
DENSE_EVAL = ROOT / "outputs/dense_exact_eval/evaluation_dense.json"
OUT_DIR = ROOT / "data/motions/boxing_20251226"
SPLIT_JSON = ROOT / "outputs/boxing_split_v1.json"

# These four low-speed clips formed the proven convergence seed in REPRO_SUMMARY.
# Keep them in D_A so the D_A dense tracker can be trained by the same easy->full
# curriculum without touching D_B or D_Test.
FORCED_A = {"kangning-015", "kangning-018", "kangning-019", "kangning-021"}
QUOTAS = {"A": 21, "B": 11, "test": 11}


def base_name(clip_file: str) -> str:
  return clip_file.removesuffix(".npz").removesuffix("_mirror")


def numeric_key(name: str) -> int:
  match = re.search(r"(\d+)", name)
  return int(match.group(1)) if match else 0


def main() -> None:
  manifest = json.loads(SOURCE.read_text())
  dense = json.loads(DENSE_EVAL.read_text())
  rows = {}
  for row in dense["motions"]:
    base = base_name(row["motion"] + ".npz")
    rows.setdefault(base, []).append(row["normalized_return"])
  bases = sorted({base_name(clip["file"]) for clip in manifest["clips"]}, key=numeric_key)
  if len(bases) != 43:
    raise ValueError(f"Expected 43 base clips, got {len(bases)}")

  # Stratify the non-forced clips from hardest to easiest using dense oracle return.
  # This is only split balancing metadata; no clip-level result is used in training.
  remaining = [name for name in bases if name not in FORCED_A]
  remaining.sort(key=lambda name: (sum(rows.get(name, [1.0])) / len(rows.get(name, [1.0])), numeric_key(name)))
  groups = {"A": sorted(FORCED_A, key=numeric_key), "B": [], "test": []}
  # Hardness snake. A receives about twice as many clips but not all easy/hard tails.
  cycle = ("A", "B", "C", "A")
  aliases = {"A": "A", "B": "B", "C": "test"}
  for index, name in enumerate(remaining):
    group = aliases[cycle[index % len(cycle)]]
    if len(groups[group]) >= QUOTAS[group]:
      candidates = [key for key in ("A", "B", "test") if len(groups[key]) < QUOTAS[key]]
      group = min(candidates, key=lambda key: len(groups[key]) / QUOTAS[key])
    groups[group].append(name)
  for key in groups:
    groups[key] = sorted(groups[key], key=numeric_key)
  counts = {key: len(value) for key, value in groups.items()}
  if counts != QUOTAS:
    raise AssertionError(f"Split quotas mismatch: {counts} != {QUOTAS}")

  split = {"version": 1, "forced_A": sorted(FORCED_A), "groups": groups}
  SPLIT_JSON.parent.mkdir(parents=True, exist_ok=True)
  SPLIT_JSON.write_text(json.dumps(split, indent=2) + "\n")


  easy = {key2: manifest[key2] for key2 in ("schema_version", "fps", "quaternion_order")}
  easy["clips"] = [clip for clip in manifest["clips"] if base_name(clip["file"]) in FORCED_A]
  (OUT_DIR / "manifest_splitA_easy8.json").write_text(json.dumps(easy, indent=2) + "\n")
  print("manifest_splitA_easy8.json", len(easy["clips"]), "clips")

  for key, out_name in (("A", "manifest_splitA.json"), ("B", "manifest_splitB.json"), ("test", "manifest_splitTest.json")):
    wanted = set(groups[key])
    clips = [clip for clip in manifest["clips"] if base_name(clip["file"]) in wanted]
    output = {key2: manifest[key2] for key2 in ("schema_version", "fps", "quaternion_order")}
    output["clips"] = clips
    path = OUT_DIR / out_name
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(out_name, len(clips), "clips", sum(clip["frames"] for clip in clips), "frames", groups[key])


if __name__ == "__main__":
  main()
