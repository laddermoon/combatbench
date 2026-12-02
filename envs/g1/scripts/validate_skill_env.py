"""Fast contract validation for the single-robot MJLab G1 skill environment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mjlab_skill import make_g1_skill_env


def _zero_action(env) -> torch.Tensor:
  return torch.zeros((env.num_envs, 29), device=env.device)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=11)
  parser.add_argument("--out", type=Path, default=Path("runs/skill_contract_validation.json"))
  args = parser.parse_args()

  env = make_g1_skill_env(num_envs=1, device=args.device, seed=args.seed, auto_reset=False)
  checks: dict[str, object] = {}

  obs, _ = env.reset()
  checks["reset_obs_shapes"] = {k: list(v.shape) for k, v in obs.items()}
  assert list(obs.keys()) == ["actor"]
  assert obs["actor"].shape == (1, 97)
  assert bool(torch.isfinite(obs["actor"]).all().item())
  assert env.action_manager.total_action_dim == 29
  assert float(obs["actor"][0, 67:96].abs().max().item()) == 0.0
  assert abs(float(obs["actor"][0, 96].item()) - 0.76) < 1e-5
  checks["reset_contract"] = "pass"

  action = torch.full((1, 29), 0.37, device=env.device)
  obs, reward, terminated, time_out, extras = env.step(action)
  assert float((obs["actor"][:, 67:96] - 0.37).abs().max().item()) < 1e-5
  assert float(reward.abs().max().item()) == 0.0
  assert not bool(terminated[0].item())
  assert not bool(time_out[0].item())
  checks["action_echo_and_zero_reward"] = "pass"

  for _ in range(20):
    obs, reward, terminated, time_out, extras = env.step(_zero_action(env))
  assert bool(torch.isfinite(obs["actor"]).all().item())
  assert float(reward.abs().max().item()) == 0.0
  assert not bool(terminated[0].item())
  assert not bool(time_out[0].item())
  checks["zero_action_20_steps"] = "pass"

  # Negative contract: skill env must not expose combat entities/scoring state.
  scene_keys = set(env.scene.entities.keys()) | set(env.scene.sensors.keys())
  assert "robot" in scene_keys
  assert "robot_a" not in scene_keys
  assert "robot_b" not in scene_keys
  assert "arena" not in scene_keys
  assert "combat_damage" not in scene_keys
  assert "combat" not in extras
  checks["combat_negative"] = "pass"

  # Timeout truncation smoke without running all 1500 steps.
  env.reset()
  env.episode_length_buf[:] = env.max_episode_length - 1
  obs, reward, terminated, time_out, extras = env.step(_zero_action(env))
  assert bool(time_out[0].item())
  checks["timeout_truncation"] = "pass"
  env.close()

  parallel_env = make_g1_skill_env(num_envs=2, device=args.device, seed=args.seed + 1, auto_reset=False)
  parallel_obs, _ = parallel_env.reset()
  assert parallel_obs["actor"].shape == (2, 97)
  parallel_obs, parallel_reward, _, _, _ = parallel_env.step(torch.zeros((2, 29), device=args.device))
  assert bool(torch.isfinite(parallel_obs["actor"]).all().item())
  assert float(parallel_reward.abs().max().item()) == 0.0
  checks["parallel_num_envs_2"] = "pass"
  parallel_env.close()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
