"""Adapter from the MJLab dual-G1 combat env to the framework tensor contract.

The underlying MJLab env is created with ``auto_reset=False``.  This adapter performs
row-wise reset itself so it can capture the pre-reset terminal observation required
for correct timeout bootstrapping, then returns post-reset observations for the
continuing fixed-step stream.
"""

from __future__ import annotations

import torch

from mjlab_combat import make_g1_combat_env

from ppoframework.envs import MultiAgentVecEnv
from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import (
  AgentSpec,
  ExperimentState,
  MultiAgentStep,
  MultiChannelRewardBatch,
  RewardChannelSpec,
)


class G1CombatVecEnv(MultiAgentVecEnv):
  """Fixed-roster two-agent wrapper for ``mjlab_combat``.

  Actor input is the frozen per-robot actor observation.  Critic input is the
  centralized/privileged critic observation plus a two-dimensional role one-hot,
  allowing one homogeneous critic network to represent agent-specific values even
  though both agents share the same global state.
  """

  def __init__(
    self,
    num_envs: int = 1,
    device: str = "cuda:0",
    seed: int | None = None,
    env=None,
  ) -> None:
    self.env = env if env is not None else make_g1_combat_env(
      num_envs=num_envs,
      device=device,
      seed=seed,
      auto_reset=False,
    )
    if self.env.cfg.auto_reset:
      raise ValueError("G1CombatVecEnv requires an underlying env with auto_reset=False")
    self.num_envs = int(self.env.num_envs)
    self.device = torch.device(self.env.device)
    self.episode_counter = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

    obs, _ = self.env.reset()
    actor_obs, critic_obs = self._pack_obs(obs)
    self.agent_spec = AgentSpec(
      agent_ids=("robot_a", "robot_b"),
      actor_obs_dim=int(actor_obs.shape[-1]),
      critic_obs_dim=int(critic_obs.shape[-1]),
      action_dim=29,
    )
    self._initial_obs = (actor_obs, critic_obs)

  def _pack_obs(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
    actor = torch.stack((obs["actor_a"], obs["actor_b"]), dim=1).to(torch.float32)
    global_critic = obs["critic"].to(torch.float32)
    b = actor.shape[0]
    role = torch.zeros(b, 2, 2, dtype=torch.float32, device=actor.device)
    role[:, 0, 0] = 1.0
    role[:, 1, 1] = 1.0
    critic = torch.cat((global_critic.unsqueeze(1).expand(b, 2, global_critic.shape[-1]), role), dim=-1)
    return actor, critic

  def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
    if self._initial_obs is not None:
      out = self._initial_obs
      self._initial_obs = None
      return out[0].clone(), out[1].clone()
    obs, _ = self.env.reset()
    self.episode_counter.zero_()
    actor, critic = self._pack_obs(obs)
    return actor.clone(), critic.clone()

  def step(self, actions: torch.Tensor) -> MultiAgentStep:
    expected = (self.num_envs, 2, self.agent_spec.action_dim)
    if tuple(actions.shape) != expected:
      raise ValueError(f"actions must have shape {expected}, got {tuple(actions.shape)}")
    joint_action = torch.cat((actions[:, 0], actions[:, 1]), dim=-1)
    raw_obs, reward, terminated_env, timeout_env, extras = self.env.step(joint_action)

    # raw_obs is terminal/pre-reset because the underlying env uses auto_reset=False.
    # Clone before any partial reset mutates observation-manager buffers.
    final_actor, final_critic = self._pack_obs(raw_obs)
    final_actor = final_actor.clone()
    final_critic = final_critic.clone()

    done_env = (terminated_env | timeout_env).to(torch.bool)
    transition_episode_id = self.episode_counter.unsqueeze(-1).expand(self.num_envs, 2).clone()
    reward_snapshot = reward.to(torch.float32).clone()
    combat = extras.get("combat", {}) if isinstance(extras, dict) else {}
    evidence: dict[str, torch.Tensor] = {"zero_sum_damage_a": reward_snapshot}
    for key in (
      "hp_a",
      "hp_b",
      "damage_taken_a_step",
      "damage_taken_b_step",
      "hit_count_taken_a_step",
      "hit_count_taken_b_step",
    ):
      value = combat.get(key)
      if torch.is_tensor(value):
        evidence[key] = value.to(torch.float32).clone()

    reset_rows = done_env.nonzero(as_tuple=False).squeeze(-1)
    if reset_rows.numel() > 0:
      post_obs, _ = self.env.reset(env_ids=reset_rows)
      self.episode_counter[reset_rows] += 1
    else:
      post_obs = raw_obs
    next_actor, next_critic = self._pack_obs(post_obs)

    terminated = terminated_env.to(torch.bool).unsqueeze(-1).expand(self.num_envs, 2).clone()
    truncated = timeout_env.to(torch.bool).unsqueeze(-1).expand(self.num_envs, 2).clone()
    valid = torch.ones(self.num_envs, 2, dtype=torch.bool, device=self.device)
    return MultiAgentStep(
      next_obs=next_actor.clone(),
      next_critic_obs=next_critic.clone(),
      final_obs=final_actor,
      final_critic_obs=final_critic,
      transition_valid=valid,
      terminated=terminated,
      truncated=truncated,
      env_done=done_env.clone(),
      episode_id=transition_episode_id,
      evidence=evidence,
      info={"mjlab_extras": extras},
    )


class G1CombatRewardComposer(RewardComposer):
  """Minimal combat reward composer using zero-sum HP damage.

  ``r_damage`` is positive for damage advantage.  Robot B receives the negated
  A-centric scalar.  More experiment channels should be added by consuming richer
  evidence tensors, not by scalarizing everything inside the environment.
  """

  def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
    self.channels = (RewardChannelSpec("r_damage", gamma=gamma, gae_lambda=gae_lambda),)

  def compose(
    self,
    step: MultiAgentStep,
    actions: torch.Tensor,
    state: ExperimentState,
  ) -> MultiChannelRewardBatch:
    del actions
    damage_a = step.evidence["zero_sum_damage_a"]
    rewards = torch.stack((damage_a, -damage_a), dim=1).unsqueeze(0)  # [1,B,A]
    active, bootstrap, actor_weight = standard_channel_masks(step, len(self.channels))
    weight_scale = float(state.params.get("r_damage_actor_weight", 1.0))
    out = MultiChannelRewardBatch(
      rewards=rewards,
      active_mask=active,
      bootstrap_mask=bootstrap,
      actor_weight=actor_weight * weight_scale,
      floor_weight=torch.ones_like(step.transition_valid, dtype=torch.float32),
      sample_weight=torch.ones_like(step.transition_valid, dtype=torch.float32),
    )
    out.validate(step.num_envs, step.num_agents)
    return out
