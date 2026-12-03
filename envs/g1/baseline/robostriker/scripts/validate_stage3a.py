"""Validate the vectorized Stage3a latent-residual combat training interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from mjlab_combat import make_g1_combat_env
from mjlab_robostriker.stage3.hierarchy import extract_decoder_observation_batch
from mjlab_robostriker.stage3.runner import Stage3aCombatRunner


def _finite(x: torch.Tensor) -> bool:
  return bool(torch.isfinite(x).all().item())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--stage2-checkpoint", type=str, required=True)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--num-envs", type=int, default=4)
  parser.add_argument("--train-side", choices=("robot_a", "robot_b"), default="robot_a")
  parser.add_argument("--opponent", choices=("zero", "random", "autopilot"), default="autopilot")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()

  env = make_g1_combat_env(num_envs=args.num_envs, device=args.device, seed=args.seed, auto_reset=False)
  runner = Stage3aCombatRunner(
    env=env,
    stage2_checkpoint=args.stage2_checkpoint,
    log_dir=args.out,
    device=args.device,
    train_side=args.train_side,
    opponent_mode=args.opponent,
    seed=args.seed,
  )

  checks: dict[str, object] = {}
  obs, _ = env.reset()
  runner._reset_histories(obs)
  reset_frame = extract_decoder_observation_batch(obs[runner.actor_key].to(args.device))

  with torch.inference_mode():
    step_data = runner._rollout_action(obs)
    first_prior_history = runner.lowlevel.history.clone()
    obs2, env_reward, terminated, time_out, extras = env.step(step_data["env_action"])
    shaped_reward, components = runner.reward_shaper.compute(
      env_reward.to(args.device), extras, terminated.to(args.device), time_out.to(args.device), step_data["latent_action"]
    )
    step_data2 = runner._rollout_action(obs2)
    second_history = runner.lowlevel.history.clone()

  ego_slice = slice(0, 29) if args.train_side == "robot_a" else slice(29, 58)
  opp_slice = slice(29, 58) if args.train_side == "robot_a" else slice(0, 29)
  ego_echo = obs2[runner.actor_key][:, 67:96].to(args.device)
  opp_echo = obs2[runner.opponent_actor_key][:, 67:96].to(args.device)

  checks["obs_shapes"] = {k: list(v.shape) for k, v in obs.items()}
  checks["actor_dim_correct"] = obs[runner.actor_key].shape == (args.num_envs, 152)
  checks["critic_dim_correct"] = obs["critic"].shape == (args.num_envs, 339)
  checks["reset_obs_finite"] = all(_finite(v) for v in obs.values())
  checks["latent_action_shape"] = list(step_data["latent_action"].shape)
  checks["latent_action_finite"] = _finite(step_data["latent_action"])
  checks["zero_init_actor_mean"] = float(step_data["action_mean"].abs().max().item()) == 0.0
  checks["ego_joint_action_shape"] = list(step_data["ego_joint_action"].shape)
  checks["opponent_joint_action_shape"] = list(step_data["opponent_joint_action"].shape)
  checks["joint_actions_finite"] = _finite(step_data["ego_joint_action"]) and _finite(step_data["opponent_joint_action"])
  checks["env_action_shape"] = list(step_data["env_action"].shape)
  checks["env_action_finite"] = _finite(step_data["env_action"])
  checks["z_prior_finite"] = _finite(step_data["z_prior"])
  checks["z_input_finite"] = _finite(step_data["z_input"])
  checks["z_input_norm_mean"] = float(torch.linalg.norm(step_data["z_input"], dim=-1).mean().item())
  checks["env_action_side_slices_finite"] = _finite(step_data["env_action"][:, ego_slice]) and _finite(step_data["env_action"][:, opp_slice])
  checks["ego_action_echo_max_abs_error"] = float((ego_echo - step_data["ego_joint_action"]).abs().max().item())
  checks["opponent_action_echo_max_abs_error"] = float((opp_echo - step_data["opponent_joint_action"]).abs().max().item())
  checks["ego_action_echo_correct"] = checks["ego_action_echo_max_abs_error"] < 1e-5
  checks["opponent_action_echo_correct"] = checks["opponent_action_echo_max_abs_error"] < 1e-5
  checks["first_history_backfilled"] = bool(torch.allclose(first_prior_history, reset_frame.unsqueeze(1).expand_as(first_prior_history), atol=1e-6))
  checks["history_shape"] = list(second_history.shape)
  checks["history_newest_is_latest_frame"] = bool(
    torch.allclose(second_history[:, -1], extract_decoder_observation_batch(obs2[runner.actor_key].to(args.device)), atol=1e-6)
  )
  checks["history_oldest_remains_reset_frame_after_second_step"] = bool(torch.allclose(second_history[:, 0], reset_frame, atol=1e-6))
  checks["shaped_reward_shape"] = list(shaped_reward.shape)
  checks["shaped_reward_finite"] = _finite(shaped_reward)
  checks["reward_components"] = {
    key: {"shape": list(value.shape), "finite": _finite(value), "mean": float(value.mean().item())}
    for key, value in components.items()
  }
  checks["step2_latent_action_shape"] = list(step_data2["latent_action"].shape)
  checks["step2_joint_action_finite"] = _finite(step_data2["ego_joint_action"])

  # Force a KO in env 0 and verify the runner's manual partial-reset path. This
  # is important because training uses auto_reset=False to keep terminal-state
  # reward shaping aligned with the pre-reset simulator state.
  damage = env.scene["combat_damage"]
  if args.train_side == "robot_a":
    damage.hp_b[0] = 0.0
  else:
    damage.hp_a[0] = 0.0
  with torch.inference_mode():
    ko_step = runner._rollout_action(obs2)
    obs3, _, terminated3, time_out3, _ = env.step(ko_step["env_action"])
  checks["forced_ko_registered_env0"] = bool(terminated3[0].item())
  done_ids = (terminated3 | time_out3).nonzero(as_tuple=True)[0]
  checks["forced_done_ids"] = done_ids.cpu().tolist()
  obs_reset = runner._reset_done_envs(obs3, done_ids)
  reset_frame0 = extract_decoder_observation_batch(obs_reset[runner.actor_key].to(args.device))[0]
  checks["manual_reset_env0_hp_a"] = float(damage.hp_a[0].item())
  checks["manual_reset_env0_hp_b"] = float(damage.hp_b[0].item())
  checks["manual_reset_env0_episode_length_zero"] = int(env.episode_length_buf[0].item()) == 0
  checks["manual_reset_env0_history_backfilled"] = bool(
    torch.allclose(
      runner.lowlevel.history[0],
      reset_frame0.unsqueeze(0).expand_as(runner.lowlevel.history[0]),
      atol=1e-6,
    )
  )
  with torch.inference_mode():
    post_reset_step = runner._rollout_action(obs_reset)
  checks["post_reset_action_finite"] = _finite(post_reset_step["ego_joint_action"])
  checks["manual_reset_pending_cleared"] = not bool(env._manual_reset_pending[0].item())

  bool_checks = []
  def collect(x):
    if isinstance(x, bool):
      bool_checks.append(x)
    elif isinstance(x, dict):
      for v in x.values():
        collect(v)
  for value in checks.values():
    collect(value)
  checks["all_passed"] = bool(all(bool_checks))

  runner.writer.close()
  env.close()
  args.out.mkdir(parents=True, exist_ok=True)
  out_path = args.out / "stage3a_validation.json"
  out_path.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
