"""Acceptance validation for a G1 batch-policy submission."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mjlab_combat.submission import (
  ACTION_DIM,
  OBS_DIM,
  infer_validated,
  load_submission,
  validate_submission_tree,
)


def _sequence(seed: int, batch: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(seed)
  obs = rng.normal(size=(steps, batch, OBS_DIM)).astype(np.float32)
  reset = np.zeros((steps, batch), dtype=np.bool_)
  reset[0, :] = True
  return obs, reset


def _run_sequence(policy, obs_seq: np.ndarray, reset_seq: np.ndarray, seed: int) -> list[np.ndarray]:
  policy.reset_seed(seed)
  out = []
  for step in range(obs_seq.shape[0]):
    out.append(infer_validated(policy, obs_seq[step], reset_seq[step], side="submission").copy())
  return out


def _same_output_list(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
  return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def validate_policy_behavior(policy, batch_sizes: list[int], seed: int) -> dict[str, object]:
  report: dict[str, object] = {}

  # Basic interface/finite smoke for several batch sizes.
  batch_results = {}
  for batch in batch_sizes:
    obs_seq, reset_seq = _sequence(seed + batch, batch, 3)
    outputs = _run_sequence(policy, obs_seq, reset_seq, seed)
    batch_results[str(batch)] = {
      "pass": True,
      "max_abs_action": float(np.max(np.abs(outputs[-1]))),
    }
  report["batch_smoke"] = batch_results

  # Determinism: same seed and same input sequence must give bitwise-identical
  # outputs, including for stateful batch policies.
  obs_seq, reset_seq = _sequence(seed + 1000, 4, 8)
  first = _run_sequence(policy, obs_seq, reset_seq, seed + 2000)
  second = _run_sequence(policy, obs_seq, reset_seq, seed + 2000)
  report["determinism"] = {"pass": _same_output_list(first, second)}

  # Row independence: compare a target row run alone against the same target row
  # embedded in a larger batch with a distractor row and different distractor resets.
  target_obs, target_reset = _sequence(seed + 3000, 1, 8)
  solo = _run_sequence(policy, target_obs, target_reset, seed + 4000)

  rng = np.random.default_rng(seed + 5000)
  steps = target_obs.shape[0]
  batch_obs = np.concatenate(
    [target_obs, rng.normal(size=(steps, 1, OBS_DIM)).astype(np.float32)], axis=1
  )
  batch_reset = np.zeros((steps, 2), dtype=np.bool_)
  batch_reset[:, 0] = target_reset[:, 0]
  batch_reset[0, 1] = True
  if steps > 3:
    batch_reset[3, 1] = True
  batched = _run_sequence(policy, batch_obs, batch_reset, seed + 4000)
  row0 = [x[0:1].copy() for x in batched]
  report["row_independence"] = {"pass": _same_output_list(solo, row0)}

  # Basic permutation check at a synchronized all-reset point. This catches
  # batch-wide normalization/coupling without imposing ambiguous semantics on
  # mid-episode permutation of recurrent state.
  obs0 = rng.normal(size=(3, OBS_DIM)).astype(np.float32)
  reset0 = np.ones(3, dtype=np.bool_)
  policy.reset_seed(seed + 6000)
  base = infer_validated(policy, obs0, reset0, side="submission").copy()
  perm = np.array([2, 0, 1], dtype=np.int64)
  policy.reset_seed(seed + 6000)
  permuted = infer_validated(policy, obs0[perm], reset0[perm], side="submission").copy()
  report["row_permutation"] = {"pass": bool(np.array_equal(base[perm], permuted))}

  # Performance information only. The formal budget is still an open contract item.
  bench_batch = max(batch_sizes)
  obs_b = rng.normal(size=(bench_batch, OBS_DIM)).astype(np.float32)
  reset_b = np.zeros(bench_batch, dtype=np.bool_)
  policy.reset_seed(seed + 7000)
  infer_validated(policy, obs_b, reset_b, side="submission")
  start = time.perf_counter()
  reps = 20
  for _ in range(reps):
    infer_validated(policy, obs_b, reset_b, side="submission")
  elapsed = time.perf_counter() - start
  report["performance"] = {
    "batch": bench_batch,
    "mean_infer_ms": elapsed * 1000.0 / reps,
    "note": "informational; formal budget is not frozen yet",
  }

  report["pass"] = bool(
    all(v["pass"] for v in batch_results.values())
    and report["determinism"]["pass"]
    and report["row_independence"]["pass"]
    and report["row_permutation"]["pass"]
  )
  return report


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--submission", required=True, help="submission zip or extracted directory")
  parser.add_argument("--seed", type=int, default=123)
  parser.add_argument("--batch-sizes", default="1,7,256")
  parser.add_argument("--out", type=Path, default=None)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x]
  try:
    with load_submission(args.submission) as loaded:
      tree_report = validate_submission_tree(loaded.root)
      behavior = validate_policy_behavior(loaded.policy, batch_sizes, args.seed)
      report = {
        "submission": str(Path(args.submission).expanduser().resolve()),
        "root": str(loaded.root),
        "blueprint_cls": loaded.blueprint.cls,
        "tree": tree_report,
        **behavior,
      }
  except Exception as exc:
    report = {
      "submission": str(args.submission),
      "pass": False,
      "error": f"{type(exc).__name__}: {exc}",
    }

  text = json.dumps(report, indent=2, ensure_ascii=False)
  print(text)
  if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
  if not report.get("pass", False):
    raise SystemExit(1)


if __name__ == "__main__":
  main()
