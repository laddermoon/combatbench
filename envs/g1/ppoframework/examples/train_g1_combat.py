"""Minimal G1 combat training entrypoint using the GPU-native MVP framework."""

from __future__ import annotations

import argparse
import json

import torch

from ppoframework.adapters.mjlab_combat import G1CombatRewardComposer, G1CombatVecEnv
from ppoframework.experiment import Experiment
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--num-steps", type=int, default=128)
  parser.add_argument("--num-updates", type=int, default=10)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  env = G1CombatVecEnv(num_envs=args.num_envs, device=args.device, seed=args.seed)
  composer = G1CombatRewardComposer()
  actor = GaussianActor(
    env.agent_spec.actor_obs_dim,
    env.agent_spec.action_dim,
    hidden_dims=(256, 256),
    init_log_std=-1.0,
  ).to(args.device)
  critics = {
    channel.name: CriticMLP(env.agent_spec.critic_obs_dim, hidden_dims=(256, 256)).to(args.device)
    for channel in composer.channels
  }
  experiment = Experiment(reward_composer=composer)
  runner = OnPolicyRunner(
    env=env,
    actor=actor,
    critics=critics,
    experiment=experiment,
    runner_cfg=RunnerConfig(
      num_steps_per_update=args.num_steps,
      num_updates=args.num_updates,
      seed=args.seed,
    ),
    ppo_cfg=PPOConfig(num_epochs=4, num_minibatches=4, entropy_coef=0.0),
  )
  history = runner.learn()
  print(json.dumps({"first": history[0], "last": history[-1]}, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
