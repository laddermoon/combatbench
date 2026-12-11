"""RepelPPO: rsl-rl PPO 子类,加种群互斥损失(diversity repulsion)。

loss += -λ · mean_s Σ_j JS( π_self(·|s) ‖ π_j(·|s) )

- π_j 为冻结快照(其他 agent 上代 actor),torch.no_grad 前向
- π_j 必须用快照自带的 obs_normalizer 处理输入(各 agent 归一化统计独立)
- JS 散度有界对称,梯度温和;不用 KL
- λ 由训练循环按时间表外部设置(u500 起 ramp 至 0.1)

实现方式:复制上游 update() 并插入互斥项(上游为单块函数无法注入,
venv 内版本固定,复制风险可控)。
"""
from __future__ import annotations

import torch
import torch.nn as nn
from itertools import chain

from rsl_rl.algorithms.ppo import PPO


def js_divergence_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """两批 categorical logits 的 Jensen-Shannon 散度,返回 [B]。

    JS = 0.5·KL(p‖m) + 0.5·KL(q‖m), m = (p+q)/2,自然对数,上界 ln2。
    """
    logp = torch.log_softmax(logits_p, dim=-1)
    logq = torch.log_softmax(logits_q, dim=-1)
    p = logp.exp()
    q = logq.exp()
    m = 0.5 * (p + q)
    logm = m.clamp_min(1e-12).log()
    kl_pm = (p * (logp - logm)).sum(-1)
    kl_qm = (q * (logq - logm)).sum(-1)
    return 0.5 * (kl_pm + kl_qm)


class RepelPPO(PPO):
    """PPO + 种群互斥损失。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.repel_targets: list = []  # list[MLPModel],冻结 eval,no grad
        self.repel_lambda: float = 0.0

    def set_repel_targets(self, models: list) -> None:
        for m in models:
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        self.repel_targets = list(models)

    def set_repel_lambda(self, lam: float) -> None:
        self.repel_lambda = float(lam)

    @torch.no_grad()
    def _target_logits(self, model, obs: torch.Tensor) -> torch.Tensor:
        return model.mlp(model.obs_normalizer(obs))

    def update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_repel = 0.0
        mean_rnd_loss = 0 if self.rnd else None
        mean_symmetry_loss = 0 if self.symmetry else None

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        n_batch = 0
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
            surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            # ---- 互斥损失:最大化与其他 agent 快照的 JS 距离 ----
            repel_val = 0.0
            if self.repel_lambda > 0.0 and self.repel_targets:
                self_logits = distribution_params[0]  # categorical: (logits,)
                obs_flat = batch.observations['policy'][:original_batch_size]
                js_sum = torch.zeros(self_logits.shape[0], device=self_logits.device)
                for tgt in self.repel_targets:
                    tgt_logits = self._target_logits(tgt, obs_flat)
                    js_sum = js_sum + js_divergence_logits(self_logits, tgt_logits)
                js_mean = js_sum.mean()
                loss = loss - self.repel_lambda * js_mean
                repel_val = js_mean.item()

            rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None  # type: ignore

            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd:
                self.rnd.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_repel += repel_val if isinstance(repel_val, float) else 0.0
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
            "repel_js": mean_repel / num_updates,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss / num_updates
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss / num_updates

        self.storage.clear()
        return loss_dict
