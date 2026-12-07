"""Round-robin controller league execution."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import hashlib

from .combat_runner import make_env, run_controller_round
from .factory import make_controller, make_tactics
from .scripted import ScriptConfig
from .stats import bootstrap_bradley_terry, outcomes_to_scores


def pair_seed(entropy: int, pair_tag: str, round_index: int) -> int:
  stable = int.from_bytes(hashlib.sha256(pair_tag.encode()).digest()[:4], "little")
  ss = np.random.SeedSequence(entropy, spawn_key=(stable, round_index))
  return int(ss.generate_state(1, dtype=np.uint32)[0])


def run_pair_task(task: dict) -> str:
  """Run one unordered pair batch; implemented top-level for spawn workers."""
  os.environ.setdefault("MUJOCO_GL", "egl")
  out = Path(task["out"])
  out.mkdir(parents=True, exist_ok=True)
  kind_x, kind_y = task["kind_x"], task["kind_y"]
  device = task["device"]
  env = make_env(int(task["seed_entropy"]), device, video=True)
  controllers = [
    make_controller(kind_x, env, device, seed=int(task["seed_entropy"]) + 11),
    make_controller(kind_y, env, device, seed=int(task["seed_entropy"]) + 23),
  ]
  tactic_a, tactic_b = make_tactics(task["primitives"], device, ScriptConfig(**task.get("script", {})))
  rows = []
  try:
    round_offset = int(task.get("round_offset", 0))
    for round_index in range(round_offset, round_offset + int(task["rounds"])):
      x_is_a = round_index % 2 == 0
      controller_a = controllers[0] if x_is_a else controllers[1]
      controller_b = controllers[1] if x_is_a else controllers[0]
      seed = pair_seed(int(task["seed_entropy"]), f"{kind_x}:{kind_y}", round_index)
      video = out / "videos" / f"round_{round_index:03d}.mp4" if round_index < int(task.get("video_rounds", 2)) else None
      replay = out / "replays" / f"round_{round_index:03d}.npz" if round_index < int(task.get("replay_rounds", 2)) else None
      result = run_controller_round(
        controller_a,
        controller_b,
        tactic_a,
        tactic_b,
        seed=seed,
        device=device,
        max_steps=int(task.get("max_steps", 1500)),
        video_path=video,
        replay_path=replay,
        env=env,
      )
      row = asdict(result)
      row["kind_x"] = kind_x
      row["kind_y"] = kind_y
      row["x_is_a"] = x_is_a
      row["round_index"] = round_index
      rows.append(row)
      (out / "rounds" / f"round_{round_index:03d}.json").parent.mkdir(parents=True, exist_ok=True)
      (out / "rounds" / f"round_{round_index:03d}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n")
      print(json.dumps({"pair": f"{kind_x}:{kind_y}", "round": round_index, "winner": result.winner, "hp": [result.hp_a, result.hp_b]}), flush=True)
  finally:
    env.close()
  rounds_path = out / "rounds.json"
  if task.get("append", False) and rounds_path.exists():
    previous = json.loads(rounds_path.read_text())
    by_index = {int(row["round_index"]): row for row in previous}
    by_index.update({int(row["round_index"]): row for row in rows})
    rows = [by_index[k] for k in sorted(by_index)]
  rounds_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
  return str(out)


def unordered_pairs(kinds: list[str], include_self: bool = True) -> list[tuple[str, str]]:
  return [(a, b) for i, a in enumerate(kinds) for b in kinds[i:] if include_self or a != b]


def run_league(
  kinds: list[str],
  *,
  rounds: int,
  seed_entropy: int,
  out: str | Path,
  primitives: str | Path,
  devices: list[str],
  max_steps: int = 1500,
  parallel: bool = True,
  script: dict | None = None,
  round_offset: int = 0,
  append: bool = False,
  include_self: bool = True,
) -> dict:
  out = Path(out)
  out.mkdir(parents=True, exist_ok=True)
  pairs = unordered_pairs(list(kinds), include_self=include_self)
  tasks = []
  for k, (x, y) in enumerate(pairs):
    device = devices[k % len(devices)]
    tasks.append(
      {
        "kind_x": x,
        "kind_y": y,
        "rounds": rounds,
        "seed_entropy": seed_entropy,
        "out": str(out / f"pair_{x}_vs_{y}"),
        "primitives": str(primitives),
        "device": device,
        "max_steps": max_steps,
        "video_rounds": 2,
        "replay_rounds": 2,
        "script": script or {},
        "round_offset": round_offset,
        "append": append,
      }
    )
  if parallel and len(tasks) > 1:
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(len(tasks), len(devices))) as pool:
      pool.map(run_pair_task, tasks)
  else:
    for task in tasks:
      run_pair_task(task)
  rows = []
  for x, y in pairs:
    rows.extend(json.loads((out / f"pair_{x}_vs_{y}" / "rounds.json").read_text()))
  # Normalize controller identities to kind rather than instance display name.
  # Display names are stable aliases C0/C1/C-weak in factory output.
  canonical = {"c0": "C0", "c1": "C1", "cweak": "C-weak"}
  players = [canonical.get(k, k) for k in kinds]
  stats = bootstrap_bradley_terry(rows, players, bootstrap=1000, seed=seed_entropy)
  summary = {"kinds": kinds, "rounds_per_pair": round_offset + rounds, "seed_entropy": seed_entropy, "pairs": [list(x) for x in pairs], "round_count": len(rows), "stats": stats, "rounds": rows}
  (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
  return summary
