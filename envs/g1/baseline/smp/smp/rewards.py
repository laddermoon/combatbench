"""PPO-framework reward composer for frozen-prior SMP."""

from __future__ import annotations

import torch

from ppoframework.rewards import RewardComposer, standard_channel_masks
from ppoframework.types import ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec

from .features import FRAME_FEATURE_DIM
from .prior import DiffNormalizer
from .tinymdm.tinymdm_model import TinyMDMModel


class SMPRewardComposer(RewardComposer):
    """Compute ensemble SDS reward from post-transition SMP motion history."""

    def __init__(
        self,
        prior_model: TinyMDMModel,
        num_hist_steps: int = 10,
        diffusion_steps: tuple[int, ...] = (22, 15, 8),
        sds_loss_scale: float = 6.0,
        reward_scale: float = 1.0,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalizer_update_interval: int = 128,
        eval_batch_size: int = 4096,
    ):
        self.channels = (RewardChannelSpec("r_smp", gamma=gamma, gae_lambda=gae_lambda),)
        self.prior_model = prior_model
        self.num_hist_steps = num_hist_steps
        self.diffusion_steps = tuple(int(x) for x in diffusion_steps)
        self.sds_loss_scale = float(sds_loss_scale)
        self.reward_scale = float(reward_scale)
        self.normalizer_update_interval = int(normalizer_update_interval)
        self.eval_batch_size = int(eval_batch_size)
        device = next(prior_model.parameters()).device
        self.sds_normalizer = DiffNormalizer(len(self.diffusion_steps), device=device)
        self._compose_calls = 0
        self._last_info: dict[str, torch.Tensor] = {}

    def compose(self, step: MultiAgentStep, actions: torch.Tensor, state: ExperimentState) -> MultiChannelRewardBatch:
        del actions, state
        disc = step.evidence["disc_obs"][:, 0]
        b = disc.shape[0]
        with torch.no_grad():
            disc = disc.reshape(b, self.num_hist_steps, FRAME_FEATURE_DIM)
            norm_disc = self.prior_model.normalize(disc).reshape(b, -1)
            sds_parts = []
            for i in range(0, b, self.eval_batch_size):
                sds_parts.append(
                    self.prior_model.ESM_SDS_loss(
                        norm_x_obs=norm_disc[i : i + self.eval_batch_size],
                        t_lst=list(self.diffusion_steps),
                    )
                )
            sds = torch.cat(sds_parts, dim=0)
            self.sds_normalizer.record(sds)
            norm_sds = self.sds_normalizer.normalize(sds)
            mean_norm_sds = norm_sds.mean(dim=-1)
            reward = torch.exp(-mean_norm_sds * self.sds_loss_scale) * self.reward_scale
            mean_sds = sds.mean(dim=-1)

        rewards = reward.unsqueeze(0).unsqueeze(-1)  # [1,B,1]
        active, bootstrap, actor_weight = standard_channel_masks(step, len(self.channels))
        out = MultiChannelRewardBatch(
            rewards=rewards,
            active_mask=active,
            bootstrap_mask=bootstrap,
            actor_weight=actor_weight,
            floor_weight=torch.ones_like(step.transition_valid, dtype=torch.float32),
            sample_weight=torch.ones_like(step.transition_valid, dtype=torch.float32),
        )
        out.validate(step.num_envs, step.num_agents)

        self._compose_calls += 1
        if self._compose_calls % self.normalizer_update_interval == 0:
            self.sds_normalizer.update()
        self._last_info = {
            "smp_reward_mean": reward.mean().detach(),
            "smp_reward_std": reward.std().detach(),
            "sds_loss_mean": mean_sds.mean().detach(),
            "sds_loss_std": mean_sds.std().detach(),
            "sds_norm_mean": mean_norm_sds.mean().detach(),
            "sds_norm_t22": norm_sds[:, 0].mean().detach(),
            "sds_norm_t15": norm_sds[:, 1].mean().detach(),
            "sds_norm_t8": norm_sds[:, 2].mean().detach(),
        }
        return out

    def consume_last_info(self) -> dict[str, float]:
        return {k: float(v.detach().cpu().item()) for k, v in self._last_info.items()}
