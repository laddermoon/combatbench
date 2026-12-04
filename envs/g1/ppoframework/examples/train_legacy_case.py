"""Train one legacy-inspired validation case with the new PPO framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ppoframework.experiment import Experiment
from ppoframework.legacy_cases import (
  FrozenTagComposer,
  FrozenTagEnv,
  FrozenTagEvaluator,
  OutcomeReachComposer,
  OutcomeReachCurriculum,
  OutcomeReachEvaluator,
  PursuerEvaderPopulation,
  ScriptedFleePolicy,
  SparseOutcomeReachEnv,
  StepBudgetComposer,
  StepBudgetCurriculum,
  StepBudgetEnv,
  StepBudgetEvaluator,
)
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.population import PolicyPopulation
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig


def build_case(case: str, device: str, num_envs: int, seed: int):
  if case == "outcome_reach":
    env = SparseOutcomeReachEnv(num_envs=num_envs, device=device, seed=seed)
    composer = OutcomeReachComposer()
    experiment = Experiment(
      reward_composer=composer,
      curriculum=OutcomeReachCurriculum(),
      evaluators=[OutcomeReachEvaluator(interval=2)],
    )
    population = None
  elif case == "step_budget":
    env = StepBudgetEnv(num_envs=num_envs, device=device, seed=seed)
    composer = StepBudgetComposer()
    experiment = Experiment(
      reward_composer=composer,
      curriculum=StepBudgetCurriculum(),
      evaluators=[StepBudgetEvaluator(interval=2)],
    )
    population = None
  elif case == "frozen_tag":
    env = FrozenTagEnv(num_envs=num_envs, device=device, seed=seed)
    composer = FrozenTagComposer()
    trainable = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim).to(device)
    frozen = ScriptedFleePolicy(env.agent_spec.action_dim).to(device)
    population = PolicyPopulation((trainable, frozen), (True, False))
    experiment = Experiment(
      reward_composer=composer,
      population_controller=PursuerEvaderPopulation(),
      evaluators=[FrozenTagEvaluator(interval=2)],
    )
  else:
    raise ValueError(f"unknown case {case!r}")

  critics = {
    ch.name: CriticMLP(env.agent_spec.critic_obs_dim).to(device)
    for ch in composer.channels
  }
  actor = None if population is not None else GaussianActor(
    env.agent_spec.actor_obs_dim, env.agent_spec.action_dim
  ).to(device)
  return env, composer, experiment, population, actor, critics


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--case", choices=("outcome_reach", "step_budget", "frozen_tag"), required=True)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--num-steps", type=int, default=96)
  parser.add_argument("--num-updates", type=int, default=20)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--checkpoint", default="")
  parser.add_argument("--json-out", default="")
  parser.add_argument("--no-confidence", action="store_true")
  args = parser.parse_args()

  env, composer, experiment, population, actor, critics = build_case(
    args.case, args.device, args.num_envs, args.seed
  )
  runner = OnPolicyRunner(
    env=env,
    actor=actor,
    critics=critics,
    experiment=experiment,
    policy_population=population,
    runner_cfg=RunnerConfig(
      num_steps_per_update=args.num_steps,
      num_updates=args.num_updates,
      seed=args.seed,
      keep_last_storage=True,
    ),
    ppo_cfg=PPOConfig(num_epochs=4, num_minibatches=4, entropy_coef=0.001, target_kl=0.05, use_confidence_weighting=not args.no_confidence),
  )
  history = runner.learn()
  if args.checkpoint:
    path = Path(args.checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    runner.save_checkpoint(str(path))
  interesting = {}
  for key in sorted(history[-1]):
    if key.startswith(("eval/", "time/", "ev/")) or key in ("mean_reward", "actor_loss", "critic_loss"):
      interesting[key] = history[-1][key]
  payload = {"case": args.case, "confidence": not args.no_confidence, "history": history, "first": history[0], "last": history[-1], "interesting": interesting}
  text = json.dumps(payload, indent=2, sort_keys=True)
  if args.json_out:
    path = Path(args.json_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
  print(text)


if __name__ == "__main__":
  main()
