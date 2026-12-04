import torch

from ppoframework.examples.toy_selfplay_env import ToyPointMassEnv, ToyRewardComposer
from ppoframework.experiment import ExperimentController
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.population import PolicyPopulation
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig


def _make_runner(env, composer, actor, cfg=None):
  critics = {ch.name: CriticMLP(env.agent_spec.critic_obs_dim) for ch in composer.channels}
  return OnPolicyRunner(
    env=env,
    actor=actor,
    critics=critics,
    reward_composer=composer,
    runner_cfg=RunnerConfig(num_steps_per_update=8, num_updates=1, seed=0),
    ppo_cfg=cfg or PPOConfig(num_epochs=1, num_minibatches=2, use_confidence_weighting=False),
  )


def test_toy_runner_smoke_produces_finite_stats():
  env = ToyPointMassEnv(num_envs=4, horizon=8, device="cpu", seed=0)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  runner = _make_runner(env, composer, actor)
  history = runner.learn()
  assert len(history) == 1
  stats = history[0]
  for key in ("actor_loss", "critic_loss", "ev/r_track", "ev/r_smooth", "mean_reward"):
    assert key in stats
    assert torch.isfinite(torch.tensor(stats[key]))


class FrozenOpponentExperiment(ExperimentController):
  def policy_assignments(self, update_index, num_envs, num_agents, device):
    del update_index
    assert num_agents == 2
    assignment = torch.zeros(num_envs, num_agents, dtype=torch.int64, device=device)
    assignment[:, 1] = 1
    return assignment


def test_frozen_opponent_rows_are_masked_out_of_actor_loss():
  torch.manual_seed(0)
  env = ToyPointMassEnv(num_envs=3, horizon=8, device="cpu", seed=0)
  composer = ToyRewardComposer()
  trainable = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  frozen = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  frozen.load_state_dict(trainable.state_dict())
  population = PolicyPopulation((trainable, frozen), (True, False))
  critics = {ch.name: CriticMLP(env.agent_spec.critic_obs_dim) for ch in composer.channels}
  runner = OnPolicyRunner(
    env=env,
    critics=critics,
    reward_composer=composer,
    runner_cfg=RunnerConfig(num_steps_per_update=4, num_updates=1, seed=0),
    ppo_cfg=PPOConfig(num_epochs=1, num_minibatches=1, use_confidence_weighting=False),
    policy_population=population,
    experiment=FrozenOpponentExperiment(),
  )
  runner._current_obs = runner.env.reset()
  storage = runner.collect(0)
  mask = storage.trainable_mask.reshape(4, 3, 2)
  assert bool(mask[:, :, 0].all())
  assert not bool(mask[:, :, 1].any())
  stats = runner.learn()
  assert torch.isfinite(torch.tensor(stats[0]["actor_loss"]))


def test_semantic_export_reconstructs_chunk_local_segments():
  from ppoframework.semantic import export_episode_segments

  env = ToyPointMassEnv(num_envs=2, horizon=4, device="cpu", seed=0)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  runner = _make_runner(env, composer, actor)
  runner._current_obs = runner.env.reset()
  storage = runner.collect(0)
  segments = export_episode_segments(storage, [ch.name for ch in composer.channels])
  assert segments
  assert all(s.end_step > s.start_step for s in segments)
  assert {s.agent_id for s in segments} == {0, 1}
  first = segments[0]
  assert first.obs.shape[-1] == env.agent_spec.actor_obs_dim
  assert set(first.rewards) == {"r_track", "r_smooth"}
  assert "target" in first.sampling_context


def test_runner_checkpoint_roundtrip(tmp_path):
  env = ToyPointMassEnv(num_envs=2, horizon=8, device="cpu", seed=0)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  runner = _make_runner(env, composer, actor)
  runner.learn()
  path = tmp_path / "ckpt.pt"
  runner.save_checkpoint(str(path))

  env2 = ToyPointMassEnv(num_envs=2, horizon=8, device="cpu", seed=1)
  actor2 = GaussianActor(env2.agent_spec.actor_obs_dim, env2.agent_spec.action_dim)
  runner2 = _make_runner(env2, composer, actor2)
  runner2.load_checkpoint(str(path), map_location="cpu")
  for p1, p2 in zip(runner.actor.parameters(), runner2.actor.parameters()):
    assert torch.equal(p1, p2)
  assert len(runner2.history) == 1
