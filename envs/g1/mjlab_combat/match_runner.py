"""G1-native multi-round match runner with HP carry-over."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mjlab_combat.round_runner import G1RoundResult, G1RoundRunner
from mjlab_combat.seeding import derive_match_seeds, resolve_seed


@dataclass
class G1MatchResult:
  seed: int
  policy_seed_a: int
  policy_seed_b: int
  total_rounds: int
  rounds_completed: int
  round_results: list[dict[str, Any]] = field(default_factory=list)
  final_winner: str = "draw"
  total_score: dict[str, int] = field(default_factory=lambda: {"robot_a": 0, "robot_b": 0})
  ko_winner: str | None = None
  initial_health: float = 100.0

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  def save(self, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n")


class G1MatchRunner:
  """Run a multi-round G1 combat match between two submission policies.

  Match semantics intentionally follow the Humanoid21-era MatchRunner: HP
  carries over between rounds, robot positions reset each round, a zero-HP
  state ends the match immediately, otherwise round wins decide the match.
  """

  def __init__(
    self,
    *,
    total_rounds: int = 6,
    initial_health: float = 100.0,
    device: str = "cuda:0",
    viewer_width: int = 960,
    viewer_height: int = 540,
    verbose: bool = True,
  ) -> None:
    if total_rounds < 1:
      raise ValueError("total_rounds must be positive")
    self.total_rounds = int(total_rounds)
    self.initial_health = float(initial_health)
    self.verbose = verbose
    self.round_runner = G1RoundRunner(
      device=device,
      viewer_width=viewer_width,
      viewer_height=viewer_height,
    )

  def close(self) -> None:
    if self.round_runner is not None:
      self.round_runner.close()
      self.round_runner = None

  def __enter__(self) -> "G1MatchRunner":
    return self

  def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
    self.close()
    return False

  def run(
    self,
    policy_a: Any,
    policy_b: Any,
    *,
    seed: int | None = None,
    video_dir: str | Path | None = None,
    replay_dir: str | Path | None = None,
    max_steps_per_round: int = 1500,
  ) -> G1MatchResult:
    base_seed = resolve_seed(seed)
    seeds = derive_match_seeds(base_seed, self.total_rounds)
    round_seeds = list(seeds["rounds"])
    policy_seed_a = int(seeds["policy_a"])
    policy_seed_b = int(seeds["policy_b"])

    # One evaluation session seeds each policy once. Round boundaries clear
    # memory through reset flags, but RNG streams continue across the match.
    policy_a.reset_seed(policy_seed_a)
    policy_b.reset_seed(policy_seed_b)

    hp_a = self.initial_health
    hp_b = self.initial_health
    total_score = {"robot_a": 0, "robot_b": 0}
    round_results: list[dict[str, Any]] = []
    ko_winner: str | None = None

    if self.verbose:
      print("=" * 60)
      print(f"G1 CombatBench Match: rounds={self.total_rounds} initial_hp={self.initial_health}")
      print("=" * 60)

    for round_num in range(1, self.total_rounds + 1):
      if self.verbose:
        print(f"\n>>> Round {round_num}/{self.total_rounds} HP: A={hp_a:.2f} B={hp_b:.2f}")
      video_path = None
      if video_dir is not None:
        video_dir = Path(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"round_{round_num}.mp4"

      replay_path = None
      if replay_dir is not None:
        replay_dir = Path(replay_dir)
        replay_dir.mkdir(parents=True, exist_ok=True)
        replay_path = replay_dir / f"round_{round_num}.npz"

      result = self.round_runner.run(
        policy_a,
        policy_b,
        seed=int(round_seeds[round_num - 1]),
        initial_hp_a=hp_a,
        initial_hp_b=hp_b,
        max_steps=max_steps_per_round,
        video_path=video_path,
        replay_path=replay_path,
        record_trace=False,
        seed_policies=False,
        meta_policy_seed_a=policy_seed_a,
        meta_policy_seed_b=policy_seed_b,
      )
      hp_a = result.hp_a
      hp_b = result.hp_b
      winner = result.winner
      if winner == "robot_a":
        total_score["robot_a"] += 1
      elif winner == "robot_b":
        total_score["robot_b"] += 1

      entry = result.to_json_dict()
      entry.pop("trace", None)
      entry["round_num"] = round_num
      round_results.append(entry)

      if self.verbose:
        print(
          f"    winner={winner} finish={result.finish_reason} "
          f"HP: A={hp_a:.2f} B={hp_b:.2f} steps={result.steps}"
        )

      if hp_a <= 0.0 or hp_b <= 0.0:
        if hp_a <= 0.0 and hp_b > 0.0:
          ko_winner = "robot_b"
        elif hp_b <= 0.0 and hp_a > 0.0:
          ko_winner = "robot_a"
        break

    if ko_winner is not None:
      final_winner = ko_winner
    elif total_score["robot_a"] > total_score["robot_b"]:
      final_winner = "robot_a"
    elif total_score["robot_b"] > total_score["robot_a"]:
      final_winner = "robot_b"
    else:
      final_winner = "draw"

    match_result = G1MatchResult(
      seed=base_seed,
      policy_seed_a=policy_seed_a,
      policy_seed_b=policy_seed_b,
      total_rounds=self.total_rounds,
      rounds_completed=len(round_results),
      round_results=round_results,
      final_winner=final_winner,
      total_score=total_score,
      ko_winner=ko_winner,
      initial_health=self.initial_health,
    )

    if self.verbose:
      print("=" * 60)
      print(f"Rounds: {match_result.rounds_completed}/{match_result.total_rounds}")
      print(f"Winner: {match_result.final_winner}" + (" (KO)" if ko_winner else ""))
      print(f"Score: A={total_score['robot_a']} B={total_score['robot_b']}")
      print("=" * 60)
    return match_result
