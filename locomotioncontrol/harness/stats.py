"""Bradley-Terry ranking with deterministic bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def bradley_terry(scores: dict[tuple[str, str], tuple[float, float]], players: list[str], iterations: int = 10000) -> dict[str, float]:
  """MM estimate for BT strengths.

  `scores[(i,j)] = (wins_i_over_j, wins_j_over_i)`; draws should already be
  encoded as half wins. Strengths are normalized to geometric mean one.
  """
  idx = {p: k for k, p in enumerate(players)}
  n = len(players)
  wins = np.zeros(n)
  games = np.zeros((n, n))
  cross = np.zeros((n, n))
  for (a, b), (wa, wb) in scores.items():
    ia, ib = idx[a], idx[b]
    wins[ia] += wa
    wins[ib] += wb
    total = wa + wb
    games[ia, ib] += total
    games[ib, ia] += total
    cross[ia, ib] += wa
    cross[ib, ia] += wb
  p = np.ones(n)
  for _ in range(iterations):
    denom = np.zeros(n)
    for i in range(n):
      for j in range(n):
        if i != j and games[i, j] > 0:
          denom[i] += games[i, j] / (p[i] + p[j])
    new = np.where(denom > 0, wins / np.maximum(denom, 1e-300), p)
    if not np.isfinite(new).all() or (new <= 0).any():
      raise FloatingPointError("Bradley-Terry estimate diverged")
    new /= np.exp(np.log(new).mean())
    if np.max(np.abs(np.log(new / p))) < 1e-12:
      p = new
      break
    p = new
  return {players[i]: float(p[i]) for i in range(n)}


def outcomes_to_scores(rows: list[dict], players: list[str]) -> dict[tuple[str, str], tuple[float, float]]:
  scores = {(a, b): (0.0, 0.0) for i, a in enumerate(players) for b in players[i:]}
  for row in rows:
    a, b = row["controller_a"], row["controller_b"]
    if a == b:
      # Self-play is retained as a symmetry sanity check but carries no
      # information about relative player strength.
      continue
    key = (a, b) if (a, b) in scores else (b, a)
    wa = wb = 0.0
    if row["winner"] == "robot_a":
      wa = 1.0
    elif row["winner"] == "robot_b":
      wb = 1.0
    elif row["winner"] == "draw":
      wa = wb = 0.5
    else:
      raise ValueError(f"round lacks terminal winner: {row}")
    if key == (a, b):
      scores[key] = (scores[key][0] + wa, scores[key][1] + wb)
    else:
      scores[key] = (scores[key][0] + wb, scores[key][1] + wa)
  return scores


def bootstrap_bradley_terry(rows: list[dict], players: list[str], bootstrap: int = 1000, seed: int = 0) -> dict:
  players = list(players)
  base_scores = outcomes_to_scores(rows, players)
  base = bradley_terry(base_scores, players)
  rng = np.random.default_rng(seed)
  samples = {p: [] for p in players}
  rank_orders = {}
  # Self-play rounds are symmetry diagnostics and carry no relative-strength
  # information, so exclude them from the resampling pool rather than letting
  # them dilute the effective bootstrap sample. League pair counts are fixed by
  # design; when pair metadata is available, resample within each pair stratum
  # to preserve that design instead of adding artificial pair-count noise.
  informative = [row for row in rows if row.get("controller_a") != row.get("controller_b")]
  groups = {}
  for row in informative:
    if "kind_x" in row and "kind_y" in row:
      groups.setdefault((row["kind_x"], row["kind_y"]), []).append(row)
  rows_arr = informative
  for _ in range(bootstrap):
    if groups and sum(len(x) for x in groups.values()) == len(informative):
      chosen = []
      for group in groups.values():
        chosen.extend(group[i] for i in rng.integers(0, len(group), size=len(group)))
    else:
      chosen = [rows_arr[i] for i in rng.integers(0, len(rows_arr), size=len(rows_arr))]
    try:
      est = bradley_terry(outcomes_to_scores(chosen, players), players, iterations=2000)
    except FloatingPointError:
      continue
    for p in players:
      samples[p].append(est[p])
    order = tuple(sorted(players, key=lambda p: est[p], reverse=True))
    rank_orders[order] = rank_orders.get(order, 0) + 1
  total = max(1, sum(rank_orders.values()))
  return {
    "strengths": base,
    "ci95": {
      p: [float(np.quantile(samples[p], 0.025)), float(np.quantile(samples[p], 0.975))] if samples[p] else [float("nan"), float("nan")]
      for p in players
    },
    "rank_order_probabilities": [
      {"order": list(order), "probability": count / total} for order, count in sorted(rank_orders.items(), key=lambda x: x[1], reverse=True)
    ],
    "bootstrap_samples": len(samples[players[0]]) if players else 0,
  }
