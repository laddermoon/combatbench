"""Train the toy fixed-roster multi-agent environment with the MVP framework."""

from __future__ import annotations

import argparse
import json

import torch

from ppoframework.examples.toy_selfplay_env import ToyPointMassEnv, ToyRewardComposer
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.experiment import Experiment
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--num-envs", type=int, default=32)
  parser.add_argument("--num-steps", type=int, default=64)
  parser.add_argument("--num-updates", type=int, default=20)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  env = ToyPointMassEnv(num_envs=args.num_envs, device=args.device, seed=args.seed)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim).to(args.device)
  critics = {
    channel.name: CriticMLP(env.agent_spec.critic_obs_dim).to(args.device)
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
    ppo_cfg=PPOConfig(num_epochs=4, num_minibatches=4, entropy_coef=0.001, use_confidence_weighting=False),
  )
  history = runner.learn()
  print(json.dumps({"first": history[0], "last": history[-1]}, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
