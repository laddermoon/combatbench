"""episodic PPO:逐窗口 episodic MDP 的小型正确实现(V32DefenderSpec §2)。

为何自写(协议级裁决):窗口跨 env 异步开闭,rsl_rl 的锁步向量化
无法表示"只有窗口内才是决策"的 MDP;null 填充/快进方案或污染或
不可能。逐窗口结构使正确实现意外地简单:
  - 奖励仅终局(命中结算+击倒零和的取反),真终止无 bootstrap
  - 回报解析式精确:G_t = γ^(T-t) · R_T
  - episode 变长(5-25 macros),按 env 独立组装,padding+mask 批化

正确性锚点(不可简化):
  1. advantage 计算严格限于 episode 内部,跨 episode 无 value 泄漏
  2. 终态无 bootstrap(done 即吸收)
  3. mask 精确覆盖 padding,loss 只对真实步生效
"""
from __future__ import annotations

import torch


def build_mlp(num_obs: int, n_out: int, device: str) -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(num_obs, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 512), torch.nn.ELU(),
        torch.nn.Linear(512, n_out)).to(device)


class EpisodeBatch:
    """变长 episode 集合的 padding 批化。"""

    def __init__(self, episodes: list[dict], device: str):
        """
        episodes: [{obs: (T,obs_dim), actions: (T,), logprobs: (T,), ret: float}]
        ret = 该幕终局奖励(贴现前的 R_T);returns 在内部按 γ 回推。
        """
        self.device = device
        self.n_ep = len(episodes)
        self.maxlen = max(len(ep['obs']) for ep in episodes)
        obs_dim = episodes[0]['obs'].shape[-1]
        self.obs = torch.zeros(self.n_ep, self.maxlen, obs_dim, device=device)
        self.actions = torch.zeros(self.n_ep, self.maxlen, dtype=torch.long, device=device)
        self.old_logprobs = torch.zeros(self.n_ep, self.maxlen, device=device)
        self.mask = torch.zeros(self.n_ep, self.maxlen, device=device)
        self.lengths = torch.zeros(self.n_ep, dtype=torch.long, device=device)
        self.term_ret = torch.zeros(self.n_ep, device=device)
        for i, ep in enumerate(episodes):
            T = len(ep['obs'])
            self.obs[i, :T] = ep['obs']
            self.actions[i, :T] = ep['actions']
            self.old_logprobs[i, :T] = ep['logprobs']
            self.mask[i, :T] = 1.0
            self.lengths[i] = T
            self.term_ret[i] = ep['ret']

    def discounted_returns(self, gamma: float) -> torch.Tensor:
        """(n_ep, maxlen):G_t = γ^(T-t) · R_T,padding 处为 0。"""
        t = torch.arange(self.maxlen, device=self.device).float()
        T = (self.lengths - 1).float()[:, None]
        expo = torch.clamp(T - t[None, :], min=0.0)
        return (gamma ** expo) * self.term_ret[:, None] * self.mask


class EpisodicPPO:
    """actor-critic + clipped surrogate;超参与全流水线同族。"""

    def __init__(self, num_obs: int, n_actions: int, device: str,
                 lr: float = 3e-4, gamma: float = 0.995, clip: float = 0.2,
                 ent_coef: float = 0.03, vf_coef: float = 1.0,
                 epochs: int = 5, minibatches: int = 4):
        self.actor = build_mlp(num_obs, n_actions, device)
        self.critic = build_mlp(num_obs, 1, device)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self.gamma = gamma
        self.clip = clip
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.epochs = epochs
        self.minibatches = minibatches
        self.device = device
        self.n_actions = n_actions

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).argmax(dim=-1)

    def update(self, batch: EpisodeBatch) -> dict:
        returns = batch.discounted_returns(self.gamma)  # (n_ep, maxlen)
        n_steps = int(batch.mask.sum().item())
        # critic 预测与 advantage(无 bootstrap——终态吸收)
        stats = {'loss_pi': 0.0, 'loss_vf': 0.0, 'entropy': 0.0, 'approx_kl': 0.0,
                 'clipfrac': 0.0, 'n_steps': n_steps, 'n_episodes': batch.n_ep}
        n_iter = 0
        for _ in range(self.epochs):
            # 全批摊平(简单实现:episode 数通常数千,minibatch 按 episode 切)
            idx = torch.randperm(batch.n_ep, device=self.device)
            for mb in range(self.minibatches):
                sel = idx[mb::self.minibatches]
                if len(sel) == 0:
                    continue
                obs = batch.obs[sel]
                actions = batch.actions[sel]
                old_lp = batch.old_logprobs[sel]
                mask = batch.mask[sel]
                ret = returns[sel]
                v = self.critic(obs).squeeze(-1)
                adv = (ret - v) * mask
                # advantage 归一化(全局有效步)
                valid = adv[mask > 0]
                if len(valid) > 1:
                    adv = (adv - valid.mean()) / (valid.std() + 1e-8)
                    adv = adv * mask
                logits = self.actor(obs)
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(actions)
                ratio = torch.exp(lp - old_lp)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv
                pi_loss = -torch.sum(torch.min(surr1, surr2) * mask) / mask.sum()
                vf_loss = torch.sum(((v - ret) ** 2) * mask) / mask.sum()
                ent = torch.sum(dist.entropy() * mask) / mask.sum()
                loss = pi_loss + self.vf_coef * vf_loss - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
                self.opt.step()
                with torch.no_grad():
                    kl = torch.sum((old_lp - lp) * mask) / mask.sum()
                    clipfrac = torch.sum(((torch.abs(ratio - 1) > self.clip).float()) * mask) / mask.sum()
                stats['loss_pi'] = float(pi_loss)
                stats['loss_vf'] = float(vf_loss)
                stats['entropy'] = float(ent)
                stats['approx_kl'] = float(kl)
                stats['clipfrac'] = float(clipfrac)
                n_iter += 1
        return stats

    def state_dict(self) -> dict:
        return {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict()}

    def load_state_dict(self, sd: dict):
        self.actor.load_state_dict(sd['actor'])
        self.critic.load_state_dict(sd['critic'])
