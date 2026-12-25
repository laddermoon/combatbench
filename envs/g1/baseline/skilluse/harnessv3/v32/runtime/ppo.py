"""最小实现 PPO(离散动作,无掩码——动作空间即合法集本身)。

刻意自写而非引 rsl_rl:v32 的 PPO 需求极简(单层离散 categorical),
自写 200 行免除整个外部适配层的概念重量。实现为标准 PPO+GAE:

  - timeout(固定回合长截断)不按终止处理:继续 bootstrap
    (时限是记账 artifact 而非 MDP 动力学;auto-reset 后 obs 为新回合
    初始观测,存在近似偏差,v1 如实记账,后续可改 terminal-obs 修正)
  - terminated(摔倒)为真终止:不 bootstrap(无 getup,倒地即吸收态)
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(in_dim, hidden, out_dim):
    layers = []
    cur = in_dim
    for h in hidden:
        layers += [nn.Linear(cur, h), nn.ELU()]
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, num_obs: int, n_actions: int, hidden=(512, 512)):
        super().__init__()
        self.actor = mlp(num_obs, hidden, n_actions)
        self.critic = mlp(num_obs, hidden, 1)

    def forward(self):
        raise NotImplementedError

    def act_distribution(self, obs):
        return torch.distributions.Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


class PPO:
    def __init__(self, model: ActorCritic, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=5, minibatches=4, ent_coef=0.005, vf_coef=1.0,
                 max_grad_norm=1.0, device='cuda:0'):
        self.model = model
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatches = epochs, minibatches
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.device = device

    def update(self, batch):
        """batch: dict of flattened tensors(obs, actions, logp, ret, adv, val)。"""
        n = batch['obs'].shape[0]
        idx = torch.arange(n, device=self.device)
        stats = {'pi_loss': 0.0, 'v_loss': 0.0, 'entropy': 0.0, 'frac': 0}
        for _ in range(self.epochs):
            perm = idx[torch.randperm(n, device=self.device)]
            for mb in perm.chunk(self.minibatches):
                dist = self.model.act_distribution(batch['obs'][mb])
                logp = dist.log_prob(batch['actions'][mb])
                ratio = torch.exp(logp - batch['logp'][mb])
                adv = batch['adv'][mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
                pi_loss = -torch.min(s1, s2).mean()
                v = self.model.value(batch['obs'][mb])
                v_loss = (v - batch['ret'][mb]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.opt.step()
                stats['pi_loss'] += float(pi_loss); stats['v_loss'] += float(v_loss)
                stats['entropy'] += float(ent); stats['frac'] += 1
        for k in ('pi_loss', 'v_loss', 'entropy'):
            stats[k] /= max(stats['frac'], 1)
        return stats


def compute_gae(rewards, values, terminated, last_value, gamma, lam):
    """rewards/values/terminated: (T, n)。terminated 为真终止(摔);
    timeout 不在此截断(见模块 docstring)。返回 (adv, ret) 同形。"""
    T, n = rewards.shape
    adv = torch.zeros_like(rewards)
    lastgaelam = torch.zeros(n, device=rewards.device)
    for t in reversed(range(T)):
        if t == T - 1:
            nextval = last_value
        else:
            nextval = values[t + 1]
        nonterminal = (~terminated[t]).float()
        delta = rewards[t] + gamma * nextval * nonterminal - values[t]
        lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        adv[t] = lastgaelam
    return adv, adv + values
