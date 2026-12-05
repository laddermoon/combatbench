import torch

from ppoframework.examples.toy_selfplay_env import ToyPointMassEnv, ToyRewardComposer
from ppoframework.experiment import (
  CallbackEvaluator,
  CallbackInstrumentation,
  Experiment,
  ExplorationSpec,
  StaticCurriculum,
  UpdateControl,
)
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.population import PolicyPopulation, PopulationController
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


def test_trainable_population_preserves_explicitly_frozen_parameters():
  actor = GaussianActor(4, 2)
  actor.log_std.requires_grad_(False)
  PolicyPopulation((actor,), (True,))
  assert not actor.log_std.requires_grad
  assert all(p.requires_grad for n, p in actor.named_parameters() if "log_std" not in n)


class FrozenOpponentPopulation(PopulationController):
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
    runner_cfg=RunnerConfig(num_steps_per_update=4, num_updates=1, seed=0),
    ppo_cfg=PPOConfig(num_epochs=1, num_minibatches=1, use_confidence_weighting=False),
    policy_population=population,
    experiment=Experiment(
      reward_composer=composer,
      population_controller=FrozenOpponentPopulation(),
    ),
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


def test_experiment_composition_structured_control_eval_and_instrumentation():
  env = ToyPointMassEnv(num_envs=2, horizon=8, device="cpu", seed=0)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  critics = {ch.name: CriticMLP(env.agent_spec.critic_obs_dim) for ch in composer.channels}
  instrumentation_calls = []

  experiment = Experiment(
    reward_composer=composer,
    curriculum=StaticCurriculum(UpdateControl(
      reward_params={"smooth_actor_weight": 0.0},
      ppo_overrides={"entropy_coef": 0.0},
      exploration=ExplorationSpec(entropy_coef=0.001, target_kl=0.5),
    )),
    evaluators=[CallbackEvaluator(lambda runner: {"constant": 2.0}, interval=1)],
    instrumentation=CallbackInstrumentation(
      lambda update, stats, runner: instrumentation_calls.append((update, dict(stats)))
    ),
  )
  runner = OnPolicyRunner(
    env=env,
    actor=actor,
    critics=critics,
    experiment=experiment,
    runner_cfg=RunnerConfig(num_steps_per_update=4, num_updates=1, seed=0),
    ppo_cfg=PPOConfig(num_epochs=1, num_minibatches=1, use_confidence_weighting=False),
  )
  runner._current_obs = runner.env.reset()
  storage = runner.collect(0)
  assert runner._rollout_params["smooth_actor_weight"] == 0.0
  assert runner._rollout_ppo_overrides["entropy_coef"] == 0.001
  assert runner._rollout_ppo_overrides["target_kl"] == 0.5
  assert bool((storage.actor_weight[1] == 0.0).all())

  stats = runner.learn()[0]
  assert stats["eval/constant"] == 2.0
  assert len(instrumentation_calls) == 1
  assert instrumentation_calls[0][0] == 0
  assert "eval/constant" in instrumentation_calls[0][1]


def test_carried_critic_values_match_storage_observations_and_stream_continuation():
  torch.manual_seed(0)
  env = ToyPointMassEnv(num_envs=4, horizon=8, device="cpu", seed=0)
  composer = ToyRewardComposer()
  actor = GaussianActor(env.agent_spec.actor_obs_dim, env.agent_spec.action_dim)
  runner = _make_runner(env, composer, actor)
  runner._current_obs = runner.env.reset()
  storage = runner.collect(0)

  for ch_idx, ch in enumerate(composer.channels):
    critic = runner.critics[ch.name]
    # The carried value at each frame must be the value of that frame's stored
    # critic observation, even though the hot path no longer recomputes it.
    for t in range(storage.schema.num_steps):
      expected = critic(storage.critic_obs[t])
      assert torch.allclose(storage.values[ch_idx, t], expected, atol=1e-6)

    # For physically continuing transitions, next_values[t] is exactly the next
    # frame's value.  Boundary frames are excluded because they must instead use
    # the pre-reset final observation for correct truncation semantics.
    continuing = storage.continue_mask[:-1]
    diff = (storage.next_values[ch_idx, :-1] - storage.values[ch_idx, 1:]).abs()
    assert torch.all(diff[continuing] < 1e-6)
