"""Stage3a warmup PPO runner for latent-residual combat training.

This runner intentionally trains one ego side against a frozen/simple opponent.
It is not yet full simultaneous self-play; alternating self-play can later freeze
and swap checkpoints produced by this runner.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from mjlab_robostriker.stage2.models import UpdatingEmpiricalNormalization
from mjlab_robostriker.stage3.amp import AMP_OBS_DIM, AMPCfg, AMPSystem
from mjlab_robostriker.stage3.hierarchy import (
  FrozenStage2LowLevel,
  extract_decoder_observation_batch,
  make_vector_opponent,
)
from mjlab_robostriker.stage3.models import LatentResidualActorCritic
from mjlab_robostriker.stage3.rewards import Stage3RewardCfg, Stage3RewardShaper
from mjlab_robostriker.stage3.storage import Stage3RolloutStorage


@dataclass
class Stage3PPOCfg:
  num_steps_per_env: int = 24
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 1.0e-3
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  clip_param: float = 0.2
  entropy_coef: float = 0.005
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0
  normalize_advantage: bool = True


class Stage3aCombatRunner:
  """Vectorized PPO runner for one latent-residual combat policy."""

  def __init__(
    self,
    *,
    env,
    stage2_checkpoint: str,
    log_dir: str | Path,
    device: str,
    train_side: str = "robot_a",
    opponent_mode: str = "zero",
    seed: int = 42,
    latent_dim: int = 32,
    normalize_z: bool = True,
    ppo_cfg: Stage3PPOCfg | None = None,
    reward_cfg: Stage3RewardCfg | None = None,
    amp_cfg: AMPCfg | None = None,
    amp_motion_dir: str | None = None,
    save_interval: int = 100,
    init_checkpoint: str | None = None,
    selfplay_sync_interval: int = 0,
    prior_base_mode: str = "raw",
    residual_scale: float = 1.0,
    init_noise_std: float = 1.0,
  ) -> None:
    if train_side not in {"robot_a", "robot_b"}:
      raise ValueError(f"invalid train_side {train_side!r}")
    self.env = env
    self.device = torch.device(device)
    self.log_dir = Path(log_dir)
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.stage2_checkpoint = str(Path(stage2_checkpoint).resolve())
    self.train_side = train_side
    self.opponent_side = "robot_b" if train_side == "robot_a" else "robot_a"
    self.actor_key = "actor_a" if train_side == "robot_a" else "actor_b"
    self.opponent_actor_key = "actor_b" if train_side == "robot_a" else "actor_a"
    self.opponent_mode = opponent_mode
    self.init_checkpoint = str(init_checkpoint) if init_checkpoint else None
    self.selfplay_sync_interval = int(selfplay_sync_interval)
    self.prior_base_mode = prior_base_mode
    self.residual_scale = float(residual_scale)
    self.init_noise_std = float(init_noise_std)
    if opponent_mode == "selfplay" and self.init_checkpoint is None:
      raise ValueError("init_checkpoint is required when opponent_mode='selfplay'")
    self.seed = seed
    self.latent_dim = latent_dim
    self.normalize_z = normalize_z
    self.ppo_cfg = ppo_cfg or Stage3PPOCfg()
    self.reward_cfg = reward_cfg or Stage3RewardCfg()
    self.amp_cfg = amp_cfg
    self.amp_motion_dir = amp_motion_dir
    self.save_interval = int(save_interval)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(seed)

    obs, _ = self.env.reset()
    self.num_envs = int(self.env.num_envs)
    self.num_actor_obs = int(obs[self.actor_key].shape[-1])
    self.num_critic_obs = int(obs["critic"].shape[-1])
    if self.num_actor_obs != 152:
      raise RuntimeError(f"expected frozen actor obs dim 152, got {self.num_actor_obs}")
    if self.num_critic_obs != 339:
      raise RuntimeError(f"expected v0 critic obs dim 339, got {self.num_critic_obs}")

    self.lowlevel = FrozenStage2LowLevel(stage2_checkpoint, num_envs=self.num_envs, device=device, prior_base_mode=prior_base_mode, residual_scale=residual_scale)
    if self.lowlevel.latent_dim != latent_dim:
      raise ValueError(f"latent_dim {latent_dim} does not match Stage2 checkpoint {self.lowlevel.latent_dim}")
    if self.lowlevel.model.normalize_z != normalize_z:
      raise ValueError("normalize_z mismatch between runner config and Stage2 checkpoint")
    self.opponent = make_vector_opponent(
      opponent_mode,
      num_envs=self.num_envs,
      device=device,
      stage2_checkpoint=stage2_checkpoint,
      seed=seed + 101,
      warmup_checkpoint=self.init_checkpoint,
      prior_base_mode=prior_base_mode,
      residual_scale=residual_scale,
    )

    self.model = LatentResidualActorCritic(
      num_actor_obs=self.num_actor_obs,
      num_critic_obs=self.num_critic_obs,
      latent_dim=latent_dim,
      init_noise_std=init_noise_std,
    ).to(self.device)
    self.actor_obs_normalizer = UpdatingEmpiricalNormalization(self.num_actor_obs).to(self.device)
    self.critic_obs_normalizer = UpdatingEmpiricalNormalization(self.num_critic_obs).to(self.device)
    self.actor_obs_normalizer.train()
    self.critic_obs_normalizer.train()

    self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.ppo_cfg.learning_rate)
    self.reward_shaper = Stage3RewardShaper(self.env, train_side, self.reward_cfg)
    self.amp_system: AMPSystem | None = None
    if self.amp_cfg is not None and self.amp_cfg.enable_amp:
      if not self.amp_motion_dir:
        raise ValueError("amp_motion_dir is required when AMP is enabled")
      ego_entity = self.env.scene[self.train_side]
      default_joint_pos = ego_entity.data.default_joint_pos
      if default_joint_pos.ndim == 2:
        default_joint_pos = default_joint_pos[0]
      self.amp_system = AMPSystem(
        self.amp_cfg,
        motion_dir=self.amp_motion_dir,
        default_joint_pos=default_joint_pos.detach().cpu().numpy(),
        num_envs=self.num_envs,
        device=device,
      )
    self.storage = Stage3RolloutStorage(
      self.ppo_cfg.num_steps_per_env,
      self.num_envs,
      self.num_actor_obs,
      self.num_critic_obs,
      latent_dim,
      device,
    )
    self.writer = SummaryWriter(log_dir=str(self.log_dir), flush_secs=10)
    self.current_learning_iteration = 0
    self.tot_timesteps = 0
    self.tot_time = 0.0
    if self.init_checkpoint is not None:
      self.load_initial_checkpoint(self.init_checkpoint)
    self._reset_histories(obs)

  def load_initial_checkpoint(self, checkpoint: str | Path) -> None:
    """Initialize trainable state from a Stage3 warmup/continuation checkpoint."""
    ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
    recorded_stage2 = str(ckpt.get("stage2_checkpoint", ""))
    if recorded_stage2 and Path(recorded_stage2).resolve() != Path(self.stage2_checkpoint).resolve():
      raise ValueError(f"Stage2 checkpoint mismatch: runner uses {self.stage2_checkpoint}, init uses {recorded_stage2}")
    dims = ckpt.get("dims", {})
    if dims.get("actor_obs") not in (None, self.num_actor_obs) or dims.get("latent") not in (None, self.latent_dim):
      raise ValueError(f"initial Stage3 checkpoint dims do not match runner: {dims}")
    self.model.load_state_dict(ckpt["model_state_dict"])
    if "optimizer_state_dict" in ckpt:
      self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    self.actor_obs_normalizer.load_state_dict(ckpt["actor_obs_normalizer_state_dict"])
    self.critic_obs_normalizer.load_state_dict(ckpt["critic_obs_normalizer_state_dict"])
    if self.amp_system is not None and ckpt.get("amp_state") is not None:
      self.amp_system.load_state_dict(ckpt["amp_state"])
    self.current_learning_iteration = int(ckpt.get("iter", -1)) + 1
    print(f"[INFO] Initialized Stage3 trainable state from {checkpoint} at iter {self.current_learning_iteration}")

  def _maybe_sync_selfplay_opponent(self, iteration: int) -> None:
    if self.selfplay_sync_interval <= 0 or not hasattr(self.opponent, "sync_from"):
      return
    if iteration % self.selfplay_sync_interval != 0:
      return
    self.opponent.sync_from(self.model, self.actor_obs_normalizer)
    self.writer.add_scalar("Selfplay/opponent_sync", 1.0, iteration)
    print(f"[SelfPlay] Synced ego actor to frozen opponent at iter {iteration}")

  def _reset_histories(self, obs: dict[str, torch.Tensor], env_ids: torch.Tensor | None = None) -> None:
    ego_frame = extract_decoder_observation_batch(obs[self.actor_key].to(self.device))
    opp_frame = extract_decoder_observation_batch(obs[self.opponent_actor_key].to(self.device))
    self.lowlevel.reset_history(ego_frame, env_ids)
    self.opponent.reset(opp_frame, env_ids)
    if self.amp_system is not None:
      self.amp_system.reset_history(obs[self.actor_key].to(self.device), env_ids)

  def _reset_done_envs(self, obs: dict[str, torch.Tensor], done_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reset completed envs when needed and re-backfill their low-level histories."""
    if not self.env.cfg.auto_reset:
      # Manual reset keeps reward shaping aligned with the terminal state:
      # env.step() returns terminal observations first, then we reset only
      # completed envs before the next policy invocation.
      obs, _ = self.env.reset(env_ids=done_ids)
    self._reset_histories(obs, done_ids)
    return obs

  def _assemble_env_action(self, ego_action: torch.Tensor, opponent_action: torch.Tensor) -> torch.Tensor:
    action = torch.zeros(self.num_envs, 58, device=self.device)
    if self.train_side == "robot_a":
      action[:, 0:29] = ego_action
      action[:, 29:58] = opponent_action
    else:
      action[:, 0:29] = opponent_action
      action[:, 29:58] = ego_action
    return action

  def _rollout_action(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    actor_raw = obs[self.actor_key].to(self.device)
    critic_raw = obs["critic"].to(self.device)
    actor_obs = self.actor_obs_normalizer(actor_raw)
    critic_obs = self.critic_obs_normalizer(critic_raw)

    latent_action = self.model.act(actor_obs)
    log_prob = self.model.get_actions_log_prob(latent_action).detach()
    value = self.model.evaluate(critic_obs).squeeze(-1).detach()
    ego_joint_action, lowlevel_info = self.lowlevel.compute_action(actor_raw, latent_action)
    opponent_action = self.opponent.act(obs[self.opponent_actor_key].to(self.device))
    env_action = self._assemble_env_action(ego_joint_action, opponent_action)
    return {
      "actor_obs": actor_obs.detach(),
      "critic_obs": critic_obs.detach(),
      "latent_action": latent_action.detach(),
      "log_prob": log_prob,
      "value": value,
      "action_mean": self.model.action_mean.detach(),
      "action_sigma": self.model.action_std.detach(),
      "ego_joint_action": ego_joint_action.detach(),
      "opponent_joint_action": opponent_action.detach(),
      "env_action": env_action.detach(),
      "z_prior": lowlevel_info["z_prior"].detach(),
      "z_input": lowlevel_info["z_input"].detach(),
    }

  def _update(self) -> dict[str, float]:
    cfg = self.ppo_cfg
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_kl = 0.0
    counts = 0

    generator = self.storage.mini_batch_generator(cfg.num_mini_batches, cfg.num_learning_epochs)
    for batch in generator:
      self.model.update_distribution(batch["actor_obs"])
      actions_log_prob = self.model.get_actions_log_prob(batch["actions"])
      entropy = self.model.entropy
      log_ratio = actions_log_prob - batch["old_log_prob"]
      ratio = torch.exp(log_ratio)

      surrogate1 = -ratio * batch["advantages"]
      surrogate2 = -torch.clamp(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * batch["advantages"]
      surrogate_loss = torch.max(surrogate1, surrogate2).mean()

      values = self.model.evaluate(batch["critic_obs"]).squeeze(-1)
      if cfg.use_clipped_value_loss:
        value_clipped = batch["values"] + torch.clamp(values - batch["values"], -cfg.clip_param, cfg.clip_param)
        value_losses = torch.square(values - batch["returns"])
        value_losses_clipped = torch.square(value_clipped - batch["returns"])
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = torch.mean(torch.square(values - batch["returns"]))

      entropy_mean = entropy.mean()
      loss = surrogate_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy_mean
      self.optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
      self.optimizer.step()

      # Non-negative approximate KL estimator, consistent with common PPO implementations.
      approx_kl = (torch.exp(log_ratio.detach()) - 1.0 - log_ratio.detach()).mean()
      mean_value_loss += float(value_loss.item())
      mean_surrogate_loss += float(surrogate_loss.item())
      mean_entropy += float(entropy_mean.item())
      mean_kl += float(approx_kl.item())
      counts += 1

    mean_value_loss /= max(counts, 1)
    mean_surrogate_loss /= max(counts, 1)
    mean_entropy /= max(counts, 1)
    mean_kl /= max(counts, 1)

    lr = float(self.optimizer.param_groups[0]["lr"])
    if cfg.schedule == "adaptive":
      if mean_kl > 2.0 * cfg.desired_kl:
        lr = max(1.0e-5, lr / 1.5)
      elif mean_kl < 0.5 * cfg.desired_kl:
        lr = min(1.0e-2, lr * 1.5)
      for group in self.optimizer.param_groups:
        group["lr"] = lr

    return {
      "value_loss": mean_value_loss,
      "surrogate_loss": mean_surrogate_loss,
      "entropy": mean_entropy,
      "approx_kl": mean_kl,
      "learning_rate": lr,
    }

  def learn(self, num_learning_iterations: int) -> None:
    obs, _ = self.env.reset()
    self._reset_histories(obs)
    self.storage.clear()
    self.model.train()
    self.actor_obs_normalizer.train()
    self.critic_obs_normalizer.train()

    ep_infos: list[dict] = []
    rewbuffer = deque(maxlen=100)
    lenbuffer = deque(maxlen=100)
    cur_reward_sum = torch.zeros(self.num_envs, device=self.device)
    cur_episode_length = torch.zeros(self.num_envs, device=self.device)
    start_iter = self.current_learning_iteration
    tot_iter = start_iter + num_learning_iterations

    for it in range(start_iter, tot_iter):
      start = time.time()
      self.storage.clear()
      reward_component_sums: dict[str, torch.Tensor] = {}
      reward_component_count = 0
      diag_sums = {
        "latent_l2": torch.zeros((), device=self.device),
        "z_prior_norm": torch.zeros((), device=self.device),
        "z_input_norm": torch.zeros((), device=self.device),
        "joint_action_abs_max": torch.zeros((), device=self.device),
        "joint_action_l2": torch.zeros((), device=self.device),
        "env_reward_a_centric": torch.zeros((), device=self.device),
        "shaped_reward": torch.zeros((), device=self.device),
        "disc_reward": torch.zeros((), device=self.device),
        "training_reward": torch.zeros((), device=self.device),
      }
      amp_rollout = (
        torch.zeros(self.ppo_cfg.num_steps_per_env, self.num_envs, AMP_OBS_DIM, device=self.device)
        if self.amp_system is not None
        else None
      )
      if self.amp_system is not None:
        self.amp_system.update_reward_schedule(it)
      self._maybe_sync_selfplay_opponent(it)

      with torch.inference_mode():
        for step_i in range(self.ppo_cfg.num_steps_per_env):
          step_data = self._rollout_action(obs)
          obs, env_reward, terminated, time_out, extras = self.env.step(step_data["env_action"])
          terminated = terminated.to(self.device)
          time_out = time_out.to(self.device)
          env_reward = env_reward.to(self.device)

          shaped_reward, components = self.reward_shaper.compute(
            env_reward,
            extras,
            terminated,
            time_out,
            step_data["latent_action"],
          )
          dones = terminated | time_out
          disc_reward = torch.zeros_like(shaped_reward)
          training_reward = shaped_reward
          if self.amp_system is not None and amp_rollout is not None:
            amp_obs = self.amp_system.append_history(obs[self.actor_key].to(self.device))
            amp_rollout[step_i].copy_(amp_obs)
            amp_obs_norm = self.amp_system.normalize_history(amp_obs)
            disc_reward = self.amp_system.compute_reward(amp_obs_norm)
            training_reward = self.amp_system.mix_reward(shaped_reward, disc_reward)
          # Timeout bootstrap: timeout is a truncation boundary, not a true terminal state.
          stored_reward = training_reward + self.ppo_cfg.gamma * step_data["value"] * time_out.to(torch.float32)
          self.storage.add(
            actor_obs=step_data["actor_obs"],
            critic_obs=step_data["critic_obs"],
            actions=step_data["latent_action"],
            rewards=stored_reward,
            dones=dones,
            time_outs=time_out,
            values=step_data["value"],
            actions_log_prob=step_data["log_prob"],
            action_mean=step_data["action_mean"],
            action_sigma=step_data["action_sigma"],
          )

          for key, value in components.items():
            mean_value = value.detach().mean()
            reward_component_sums[key] = reward_component_sums.get(key, torch.zeros((), device=self.device)) + mean_value
          reward_component_count += 1
          diag_sums["latent_l2"] += torch.sum(torch.square(step_data["latent_action"]), dim=-1).mean()
          diag_sums["z_prior_norm"] += torch.linalg.norm(step_data["z_prior"], dim=-1).mean()
          diag_sums["z_input_norm"] += torch.linalg.norm(step_data["z_input"], dim=-1).mean()
          diag_sums["joint_action_abs_max"] += step_data["ego_joint_action"].abs().max(dim=-1).values.mean()
          diag_sums["joint_action_l2"] += torch.linalg.norm(step_data["ego_joint_action"], dim=-1).mean()
          diag_sums["env_reward_a_centric"] += env_reward.mean()
          diag_sums["shaped_reward"] += shaped_reward.mean()
          diag_sums["disc_reward"] += disc_reward.mean()
          diag_sums["training_reward"] += training_reward.mean()

          cur_reward_sum += training_reward
          cur_episode_length += 1
          done_ids = dones.nonzero(as_tuple=True)[0]
          if done_ids.numel() > 0:
            rewbuffer.extend(cur_reward_sum[done_ids].cpu().numpy().tolist())
            lenbuffer.extend(cur_episode_length[done_ids].cpu().numpy().tolist())
            cur_reward_sum[done_ids] = 0.0
            cur_episode_length[done_ids] = 0.0
            obs = self._reset_done_envs(obs, done_ids)
          if "log" in extras and isinstance(extras["log"], dict):
            ep_infos.append(extras["log"])

      collection_time = time.time() - start
      learn_start = time.time()
      last_critic_raw = obs["critic"].to(self.device)
      with torch.no_grad():
        last_critic_obs = self.critic_obs_normalizer(last_critic_raw)
        last_values = self.model.evaluate(last_critic_obs).squeeze(-1)
      self.storage.compute_returns(
        last_values,
        self.ppo_cfg.gamma,
        self.ppo_cfg.lam,
        normalize_advantage=self.ppo_cfg.normalize_advantage,
      )
      loss_dict = self._update()
      amp_metrics: dict[str, float] = {}
      if self.amp_system is not None and amp_rollout is not None:
        amp_metrics = self.amp_system.train_discriminator(
          amp_rollout.reshape(-1, AMP_OBS_DIM),
          num_updates=self.ppo_cfg.num_learning_epochs * self.ppo_cfg.num_mini_batches,
        )
      learn_time = time.time() - learn_start

      iteration_time = collection_time + learn_time
      collection_size = self.ppo_cfg.num_steps_per_env * self.num_envs
      self.tot_timesteps += collection_size
      self.tot_time += iteration_time
      self.current_learning_iteration = it

      for key, value in loss_dict.items():
        self.writer.add_scalar(f"Loss/{key}", value, it)
      for key, value in amp_metrics.items():
        self.writer.add_scalar(f"AMP/{key}", value, it)
      if self.amp_system is not None:
        self.writer.add_scalar("AMP/task_reward_w", self.amp_system.task_reward_w, it)
        self.writer.add_scalar("AMP/disc_reward_w", self.amp_system.disc_reward_w, it)
        self.writer.add_scalar("AMP/replay_size", len(self.amp_system.replay_buffer), it)
      self.writer.add_scalar("Policy/mean_latent_std", float(self.model.action_std.mean().item()), it)
      self.writer.add_scalar("Perf/total_fps", int(collection_size / max(iteration_time, 1e-8)), it)
      self.writer.add_scalar("Perf/collection_time", collection_time, it)
      self.writer.add_scalar("Perf/learning_time", learn_time, it)
      for key, value in diag_sums.items():
        self.writer.add_scalar(f"Diagnostics/{key}", float((value / self.ppo_cfg.num_steps_per_env).item()), it)
      for key, value in reward_component_sums.items():
        self.writer.add_scalar(f"Reward/{key}", float((value / max(reward_component_count, 1)).item()), it)
      if rewbuffer:
        self.writer.add_scalar("Train/mean_episode_reward", statistics.mean(rewbuffer), it)
        self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
      if ep_infos:
        keys = set().union(*(x.keys() for x in ep_infos if isinstance(x, dict)))
        for key in keys:
          vals = []
          for ep_info in ep_infos:
            if key in ep_info:
              v = ep_info[key]
              vals.append(float(v.mean().item()) if torch.is_tensor(v) else float(v))
          if vals:
            self.writer.add_scalar(f"Episode/{key}", sum(vals) / len(vals), it)

      print(
        f"iter {it}/{tot_iter - 1} "
        f"value={loss_dict['value_loss']:.4f} surrogate={loss_dict['surrogate_loss']:.4f} "
        f"kl={loss_dict['approx_kl']:.5f} entropy={loss_dict['entropy']:.3f} "
        f"fps={int(collection_size / max(iteration_time, 1e-8))} "
        f"reward_step={float((diag_sums['training_reward'] / self.ppo_cfg.num_steps_per_env).item()):.4f} "
        f"task_step={float((diag_sums['shaped_reward'] / self.ppo_cfg.num_steps_per_env).item()):.4f} "
        f"disc_step={float((diag_sums['disc_reward'] / self.ppo_cfg.num_steps_per_env).item()):.4f} "
        f"damage_step={float((diag_sums['env_reward_a_centric'] / self.ppo_cfg.num_steps_per_env).item()):.5f}"
      )
      if it % self.save_interval == 0:
        self.save(self.log_dir / f"model_{it}.pt")
      ep_infos.clear()

    self.save(self.log_dir / f"model_{self.current_learning_iteration}.pt")

  def save(self, path: str | Path) -> None:
    payload = {
      "model_state_dict": self.model.state_dict(),
      "optimizer_state_dict": self.optimizer.state_dict(),
      "actor_obs_normalizer_state_dict": self.actor_obs_normalizer.state_dict(),
      "critic_obs_normalizer_state_dict": self.critic_obs_normalizer.state_dict(),
      "iter": self.current_learning_iteration,
      "stage2_checkpoint": self.stage2_checkpoint,
      "train_side": self.train_side,
      "opponent_mode": self.opponent_mode,
      "normalize_z": self.normalize_z,
      "init_checkpoint": self.init_checkpoint,
      "selfplay_sync_interval": self.selfplay_sync_interval,
      "ppo_cfg": asdict(self.ppo_cfg),
      "reward_cfg": asdict(self.reward_cfg),
      "amp_cfg": asdict(self.amp_cfg) if self.amp_cfg is not None else None,
      "amp_state": self.amp_system.state_dict() if self.amp_system is not None else None,
      "dims": {
        "actor_obs": self.num_actor_obs,
        "critic_obs": self.num_critic_obs,
        "latent": self.latent_dim,
        "actions": 29,
      },
    }
    torch.save(payload, path)

  def write_metadata(self, extra: dict | None = None) -> None:
    metadata = {
      "stage2_checkpoint": self.stage2_checkpoint,
      "train_side": self.train_side,
      "opponent_mode": self.opponent_mode,
      "seed": self.seed,
      "normalize_z": self.normalize_z,
      "init_checkpoint": self.init_checkpoint,
      "selfplay_sync_interval": self.selfplay_sync_interval,
      "num_envs": self.num_envs,
      "ppo_cfg": asdict(self.ppo_cfg),
      "reward_cfg": asdict(self.reward_cfg),
      "amp_cfg": asdict(self.amp_cfg) if self.amp_cfg is not None else None,
      "amp_motion_dir": self.amp_motion_dir,
      "dims": {
        "actor_obs": self.num_actor_obs,
        "critic_obs": self.num_critic_obs,
        "latent": self.latent_dim,
        "joint_action": 29,
        "prior_history_length": self.lowlevel.history_length,
      },
    }
    if extra:
      metadata.update(extra)
    (self.log_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")
