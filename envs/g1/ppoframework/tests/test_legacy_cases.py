import torch

from ppoframework.legacy_cases.frozen_tag import (
  FrozenTagComposer,
  FrozenTagEnv,
  PursuerEvaderPopulation,
  ScriptedFleePolicy,
)
from ppoframework.legacy_cases.outcome_reach import OutcomeReachComposer, SparseOutcomeReachEnv
from ppoframework.legacy_cases.step_budget import StepBudgetComposer, StepBudgetEnv
from ppoframework.population import PolicyPopulation
from ppoframework.types import ExperimentState


def test_outcome_reach_terminal_success_and_per_agent_timeout_masks():
  env = SparseOutcomeReachEnv(num_envs=2, horizon=4, device="cpu", seed=0)
  obs, _ = env.reset()
  composer = OutcomeReachComposer()

  env.pos.copy_(env.goal)
  env.vel.zero_()
  actions = torch.zeros(env.num_envs, 2, env.agent_spec.action_dim)
  step = env.step(actions)
  batch = composer.compose(step, actions, ExperimentState(update_index=0, params={}))
  assert torch.all(step.terminated)
  assert torch.all(batch.bootstrap_mask[0] == 0.0)

  env.vel.zero_()
  env.pos.add_(0.5)  # move away from the goal to avoid accidental success
  env.age[:, 0] = env.horizon - 1
  env.age[:, 1] = 0
  step = env.step(actions)
  batch = composer.compose(step, actions, ExperimentState(update_index=0, params={}))
  assert torch.all(step.truncated[:, 0])
  assert not torch.any(step.truncated[:, 1])
  assert not torch.any(step.env_done)
  assert torch.all(batch.bootstrap_mask[:, :, 0] == 1.0)
  assert torch.all(batch.bootstrap_mask[:, :, 1] == 1.0)


def test_step_budget_completion_cuts_only_outcome_channel_recurrence():
  env = StepBudgetEnv(num_envs=2, device="cpu", seed=0)
  env.reset()
  composer = StepBudgetComposer()
  actions = torch.zeros(env.num_envs, 2, env.agent_spec.action_dim)
  env.cur_budget_left.fill_(1.0)
  step = env.step(actions)
  batch = composer.compose(step, actions, ExperimentState(update_index=0, params={}))

  assert torch.all(step.evidence["event"] == 1.0)
  assert torch.all(batch.continue_mask[4] == 0.0)
  assert torch.all(batch.bootstrap_mask[4] == 0.0)
  for channel in range(4):
    assert torch.all(batch.continue_mask[channel] == 1.0)


def test_frozen_tag_population_assignment_and_zero_sum_reward():
  env = FrozenTagEnv(num_envs=3, device="cpu", seed=0)
  env.reset()
  controller = PursuerEvaderPopulation()
  assignments = controller.policy_assignments(0, env.num_envs, 2, torch.device("cpu"))
  assert torch.all(assignments[:, 0] == 0)
  assert torch.all(assignments[:, 1] == 1)

  trainable = torch.nn.Linear(1, 1)
  frozen = ScriptedFleePolicy()
  population = PolicyPopulation((trainable, frozen), (True, False))
  assert all(p.requires_grad for p in population.policies[0].parameters())
  assert all(not p.requires_grad for p in population.policies[1].parameters())

  actions = torch.zeros(env.num_envs, 2, env.agent_spec.action_dim)
  step = env.step(actions)
  batch = FrozenTagComposer().compose(step, actions, ExperimentState(update_index=0, params={}))
  assert torch.allclose(batch.rewards[0, :, 0], -batch.rewards[0, :, 1], atol=1e-7)


def test_step_budget_semantic_export_contains_logical_continuation_masks():
  from ppoframework.experiment import Experiment
  from ppoframework.models import CriticMLP, GaussianActor
  from ppoframework.ppo import PPOConfig
  from ppoframework.runner import OnPolicyRunner, RunnerConfig
  from ppoframework.semantic import export_episode_segments

  env = StepBudgetEnv(num_envs=2, device="cpu", seed=0)
  composer = StepBudgetComposer()
  runner = OnPolicyRunner(
    env=env,
    actor=GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim),
    critics={ch.name: CriticMLP(env.agent_spec.critic_obs_dim) for ch in composer.channels},
    experiment=Experiment(reward_composer=composer),
    runner_cfg=RunnerConfig(num_steps_per_update=24, num_updates=1, seed=0),
    ppo_cfg=PPOConfig(num_epochs=1, num_minibatches=1),
  )
  storage = runner.collect(0)
  segments = export_episode_segments(storage, [ch.name for ch in composer.channels])
  assert segments
  assert all("r_outcome" in seg.continue_mask for seg in segments)
  zeros = torch.cat([seg.continue_mask["r_outcome"] for seg in segments]) == 0.0
  dense_zeros = torch.cat([seg.continue_mask["r_progress"] for seg in segments]) == 0.0
  assert torch.any(zeros)
  # Logical command completion cuts the outcome channel far more often than the
  # dense physical-stream channels, which should only cut at row timeout.
  assert zeros.to(torch.float32).mean() > dense_zeros.to(torch.float32).mean()
