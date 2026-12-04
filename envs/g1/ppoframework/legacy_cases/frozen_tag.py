"""Frozen-opponent adversarial validation case.

A small zero-sum tag task used to exercise policy-population routing, trainable
masks and adversarial reward channels without requiring multi-learner self-play.
"""

from __future__ import annotations

import torch
from torch import nn

from ppoframework.envs import MultiAgentVecEnv, flatten_ba, unflatten_ba
from ppoframework.experiment import Evaluator
from ppoframework.models import GaussianActorOutput
from ppoframework.population import PopulationController
from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import AgentSpec, ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec


class FrozenTagEnv(MultiAgentVecEnv):
  """2D pursuit/evasion row: agent_a pursues, agent_b evades."""

  def __init__(self, num_envs=32, horizon=96, device="cpu", seed=0):
    self.num_envs = int(num_envs)
    self.horizon = int(horizon)
    self.device = torch.device(device)
    self.agent_spec = AgentSpec(("pursuer", "evader"), 9, 9, 2)
    self.g = torch.Generator(device=self.device)
    self.g.manual_seed(int(seed))
    self.pos = torch.zeros(self.num_envs, 2, 2, device=self.device)
    self.vel = torch.zeros_like(self.pos)
    self.age = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
    self.episode_counter = torch.full((self.num_envs,), -1, dtype=torch.int64, device=self.device)
    self.reset()

  def _rand(self, shape, low, high):
    return torch.rand(shape, generator=self.g, device=self.device) * (high - low) + low

  def _reset_rows(self, rows):
    if rows.numel() == 0:
      return
    self.pos[rows] = self._rand((rows.numel(), 2, 2), -0.5, 0.5)
    # Keep the pair separated at reset with a random unit direction.
    angle = self._rand((rows.numel(),), -3.141592653589793, 3.141592653589793)
    direction = torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
    distance = self._rand((rows.numel(), 1), 0.8, 1.3)
    self.pos[rows, 1] = self.pos[rows, 0] + direction * distance
    self.vel[rows] = self._rand((rows.numel(), 2, 2), -0.05, 0.05)
    self.age[rows] = 0
    self.episode_counter[rows] += 1

  def _obs(self):
    rel = self.pos[:, [1, 0]] - self.pos
    opp_vel = self.vel[:, [1, 0]]
    role = torch.tensor([1.0, -1.0], device=self.device).view(1, 2, 1).expand(self.num_envs, 2, 1)
    return torch.cat((self.pos, self.vel, rel, opp_vel, role), dim=-1)

  def reset(self):
    self._reset_rows(torch.arange(self.num_envs, device=self.device))
    obs = self._obs()
    return obs, obs.clone()

  def step(self, actions):
    expected = (self.num_envs, 2, 2)
    if tuple(actions.shape) != expected:
      raise ValueError(f"actions must be {expected}, got {tuple(actions.shape)}")
    act = actions.clamp(-1.0, 1.0)
    dt = 0.08
    self.vel = (self.vel + dt * act * 2.5) * 0.985
    self.vel = self.vel.clamp(-2.5, 2.5)
    self.pos = (self.pos + dt * self.vel).clamp(-2.0, 2.0)
    self.age += 1
    rel = self.pos[:, 1] - self.pos[:, 0]
    dist = rel.norm(dim=-1)
    capture = dist < 0.18
    timeout = self.age >= self.horizon
    done = capture | timeout
    terminated = done.unsqueeze(1).expand(self.num_envs, 2).clone()
    truncated = (timeout & ~capture).unsqueeze(1).expand(self.num_envs, 2).clone()
    terminated = terminated & ~truncated
    valid = torch.ones_like(terminated)
    episode_id = self.episode_counter.unsqueeze(1).expand(self.num_envs, 2).clone()
    final_obs = self._obs()
    distance_ba = torch.stack((dist, dist), dim=1)
    capture_ba = torch.stack((capture, capture), dim=1).to(torch.float32)
    evidence = {
      "distance": distance_ba,
      "capture": capture_ba,
      "action_sq": act.square().sum(dim=-1),
    }
    self._reset_rows(done.nonzero(as_tuple=False).squeeze(-1))
    next_obs = self._obs()
    return MultiAgentStep(
      next_obs=next_obs,
      next_critic_obs=next_obs.clone(),
      final_obs=final_obs,
      final_critic_obs=final_obs.clone(),
      transition_valid=valid,
      terminated=terminated,
      truncated=truncated,
      env_done=done.clone(),
      episode_id=episode_id,
      evidence=evidence,
    )


class FrozenTagComposer(RewardComposer):
  """Zero-sum pursuit signal plus ordinary action-energy constraint."""

  def __init__(self):
    self.channels = (
      RewardChannelSpec("r_zero_sum", gamma=0.99, gae_lambda=0.95),
      RewardChannelSpec("r_energy", gamma=0.99, gae_lambda=0.95),
    )

  def compose(self, step: MultiAgentStep, actions, state: ExperimentState):
    distance = step.evidence["distance"]
    capture = step.evidence["capture"]
    sign = torch.tensor([1.0, -1.0], device=distance.device).view(1, 2)
    zero_sum = sign * (2.0 * capture - 0.05 * distance)
    energy = -0.01 * step.evidence["action_sq"]
    rewards = torch.stack((zero_sum, energy), dim=0)
    active, bootstrap, aw = standard_channel_masks(step, len(self.channels))
    weights = torch.stack((
      aw[0] * float(state.params.get("zero_sum_actor_weight", 1.0)),
      aw[1] * float(state.params.get("energy_actor_weight", 0.1)),
    ), dim=0)
    out = MultiChannelRewardBatch(
      rewards=rewards,
      active_mask=active,
      bootstrap_mask=bootstrap,
      actor_weight=weights,
      context={"distance": distance.unsqueeze(-1), "capture": capture.unsqueeze(-1)},
    )
    out.validate(step.num_envs, step.num_agents)
    return out


class PursuerEvaderPopulation(PopulationController):
  """Trainable pursuer in slot 0, frozen scripted evader in slot 1."""

  def policy_assignments(self, update_index, num_envs, num_agents, device):
    del update_index
    if num_agents != 2:
      raise ValueError("FrozenTag expects exactly two agents")
    out = torch.zeros(num_envs, num_agents, dtype=torch.int64, device=device)
    out[:, 1] = 1
    return out


class ScriptedFleePolicy(nn.Module):
  """Frozen evader policy with the same output contract as GaussianActor."""

  def __init__(self, action_dim=2, log_std=-1.0):
    super().__init__()
    self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std)))

  def mean_action(self, obs):
    rel = obs[:, 4:6]
    direction = -rel / rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    tangent = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
    return (direction + 0.25 * tangent).clamp(-1.0, 1.0)

  def _out(self, obs, actions):
    mean = self.mean_action(obs)
    std = self.log_std.exp().expand_as(mean)
    dist = torch.distributions.Normal(mean, std)
    logp = dist.log_prob(actions).sum(dim=-1)
    entropy = dist.entropy().sum(dim=-1)
    uncertainty = torch.sigmoid(self.log_std).mean().expand_as(logp)
    return GaussianActorOutput(actions, logp, entropy, mean, uncertainty)

  def sample(self, obs):
    out = self._out(obs, torch.zeros(obs.shape[0], 2, device=obs.device))
    mean = out.mean
    std = self.log_std.exp().expand_as(mean)
    actions = torch.distributions.Normal(mean, std).rsample().clamp(-1.0, 1.0)
    return self._out(obs, actions)

  def evaluate(self, obs, actions):
    return self._out(obs, actions)


class FrozenTagEvaluator(Evaluator):
  """Deterministic pursuer vs deterministic scripted evader."""

  def __init__(self, interval=2, num_envs=32, seed=999):
    super().__init__(interval)
    self.num_envs = int(num_envs)
    self.seed = int(seed)

  def evaluate(self, runner):
    env = FrozenTagEnv(self.num_envs, device=runner.device, seed=self.seed)
    frozen = runner.population.policies[1]
    obs, _ = env.reset()
    captured = torch.zeros(env.num_envs, dtype=torch.bool, device=runner.device)
    min_dist = torch.full((env.num_envs,), 10.0, device=runner.device)
    with torch.no_grad():
      for _ in range(env.horizon):
        flat = flatten_ba(obs)
        actions_flat = torch.zeros(env.num_envs * 2, 2, device=runner.device)
        mean_all = runner.actor.mean_net(flat)
        flee_all = frozen.mean_action(flat)
        rows = torch.arange(env.num_envs * 2, device=runner.device)
        pursuer_rows = rows % 2 == 0
        actions_flat[pursuer_rows] = mean_all[pursuer_rows]
        actions_flat[~pursuer_rows] = flee_all[~pursuer_rows]
        step = env.step(unflatten_ba(actions_flat, env.num_envs, 2))
        captured |= step.evidence["capture"][:, 0] > 0.5
        min_dist = torch.minimum(min_dist, step.evidence["distance"][:, 0])
        obs = step.next_obs
    return {
      "capture_rate": captured.to(torch.float32).mean().item(),
      "min_distance": min_dist.mean().item(),
    }
