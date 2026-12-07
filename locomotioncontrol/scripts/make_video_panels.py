from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "video_panels"
OUT.mkdir(parents=True, exist_ok=True)


def hstack(inputs: list[Path], output: Path) -> bool:
  if not all(p.is_file() for p in inputs):
    print(f"skip {output}: missing input")
    return False
  n = len(inputs)
  cmd = ["ffmpeg", "-y", "-loglevel", "error"]
  for p in inputs:
    cmd += ["-i", str(p)]
  cmd += ["-filter_complex", f"hstack=inputs={n}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)]
  subprocess.run(cmd, check=True)
  print(output)
  return True


def main():
  # Combat comparison: C0 and C1 fighting the same degraded control in the same scripted setting.
  hstack(
    [
      RUNS / "league_main" / "pair_c0_vs_cweak" / "videos" / "round_000.mp4",
      RUNS / "league_main" / "pair_c1_vs_cweak" / "videos" / "round_000.mp4",
    ],
    OUT / "combat_c0_vs_c1_against_cweak_round000.mp4",
  )

  # Per-pair side-by-side panels: round 000 and round 001 are the same matchup
  # with swapped initial sides, satisfying the per-pair visualization gate.
  for pair in ("c0_vs_c1", "c0_vs_cweak", "c1_vs_cweak"):
    hstack(
      [
        RUNS / "league_main" / f"pair_{pair}" / "videos" / "round_000.mp4",
        RUNS / "league_main" / f"pair_{pair}" / "videos" / "round_001.mp4",
      ],
      OUT / f"combat_{pair}_sideswap_round000_001.mp4",
    )
  # Push-test comparison across all controllers at the canonical 20 N·s forward impulse.
  hstack(
    [
      RUNS / "robustness_c0" / "videos" / "t1_push_forward_20_trial0.mp4",
      RUNS / "robustness_c1" / "videos" / "t1_push_forward_20_trial0.mp4",
      RUNS / "robustness_cweak" / "videos" / "t1_push_forward_20_trial0.mp4",
    ],
    OUT / "push_test_c0_c1_cweak_20ns.mp4",
  )


if __name__ == "__main__":
  main()
