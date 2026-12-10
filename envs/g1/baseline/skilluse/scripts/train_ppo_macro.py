"""P3b-macro: PPO 训练 macro 高层策略(stride-5 锚点,10Hz 决策)vs 木桩。

设计(与用户商定):
- 动作 2048 接入点;融合 P = normalize(prior_row + pi_theta),训练采样/部署 argmax
- prior = 实测转移成本核矩阵(行归一化),prior_scale 可调
- 观测 = combat actor_a(152) + 当前帧类别 onehot
- 木桩 robot_b = 永远顺播 idle 的 tracker(能被打倒,计伤害)
- 奖励 = env 自带 zero_sum_damage_a(HP 伤害差)
- episode 初始化 = spawn 站姿(不瞬移)
- 更新时用缓存的 entry 索引重建融合分布(精确 importance ratio)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')


class HighPolicy(nn.Module):
    def __init__(self, obs_dim, n_entries=2048, hidden=512):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, n_entries),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, 1),
        )
        for m in list(self.actor) + list(self.critic):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nenv', type=int, default=512)
    p.add_argument('--horizon', type=int, default=64)
    p.add_argument('--iters', type=int, default=2000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--prior-scale', type=float, default=1.0)
    p.add_argument('--ent-coef', type=float, default=0.0)
    p.add_argument('--shape-w', type=float, default=0.05, help='距离接近 shaping 权重(每 macro 步 × 距离缩短量)')
    p.add_argument('--cont-bonus', type=float, default=1.0,
                   help='顺播加成初始值(训练轮),随 decay-iters 线性衰减到 0')
    p.add_argument('--cont-decay-iters', type=int, default=300)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--run-dir', type=Path, default=None)
    p.add_argument('--log-every', type=int, default=5)
    p.add_argument('--save-every', type=int, default=50)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    run_dir = args.run_dir or (HERE / 'runs' / f'ppo_{time.strftime("%m%d_%H%M%S")}')
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'args.json').write_text(json.dumps(vars(args), default=str, indent=1))

    from graph_harness import GraphHarness
    h = GraphHarness(num_envs=args.nenv, device=dev, seed=args.seed, auto_reset=True)
    h.reset()
    h.reset_macro()

    prior = torch.as_tensor(np.load(LIB / 'prior_macro_norm.npy'), dtype=torch.float32, device=dev)
    zero_rows = prior.sum(dim=1) <= 0
    prior = prior / prior.sum(dim=1, keepdim=True).clamp(min=1e-9)
    prior = prior * args.prior_scale
    print(f'[ppo] prior {tuple(prior.shape)} scale={args.prior_scale} zero_rows={int(zero_rows.sum())}', flush=True)

    n_entries = h.n_anchors
    obs_dim = 152 + h.n_cats
    net = HighPolicy(obs_dim, n_entries).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    print(f'[ppo] obs_dim={obs_dim} nenv={args.nenv} run_dir={run_dir}', flush=True)

    T, N = args.horizon, args.nenv
    gamma, lam, clip, epochs = 0.99, 0.95, 0.2, 3
    vf_coef = 0.5

    def get_obs():
        return torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)

    def dummy_entries():
        cur_b = h.current_anchors(1)
        cont = h.a_cont_of[cur_b]
        stay = torch.full_like(cur_b, h.a_idle)
        return torch.where(cont >= 0, cont.clamp(min=0), stay)

    obs_buf = torch.zeros(T, N, obs_dim, device=dev)
    act_buf = torch.zeros(T, N, dtype=torch.long, device=dev)
    ent_buf = torch.zeros(T, N, dtype=torch.long, device=dev)  # 采样时的当前 entry(重建融合分布)
    cb_buf = torch.zeros(T, device=dev)  # 每步采样时的顺播加成
    logp_buf = torch.zeros(T, N, device=dev)
    rew_buf = torch.zeros(T, N, device=dev)
    val_buf = torch.zeros(T, N, device=dev)
    done_buf = torch.zeros(T, N, device=dev)

    ep_rew = torch.zeros(N, device=dev)
    ep_dmg_dealt = torch.zeros(N, device=dev)
    ep_dmg_taken = torch.zeros(N, device=dev)
    ep_len = torch.zeros(N, device=dev)
    stat_eps = []
    tstart = time.time()
    cont_ratio_acc = []
    jump_cnt = torch.zeros(N, device=dev)
    step_cnt = torch.zeros(N, device=dev)

    for it in range(1, args.iters + 1):
        with torch.no_grad():
            for t in range(T):
                obs = get_obs()
                logits, val = net(obs)
                pi = torch.softmax(logits, dim=-1)
                cur = h.current_anchors(0)
                cont = h.a_cont_of[cur]
                fused = prior[cur] + pi
                cb = max(0.0, args.cont_bonus * (1.0 - it / max(1, args.cont_decay_iters)))
                if cb > 0:
                    valid = cont >= 0
                    fused.scatter_add_(1, cont.clamp(min=0)[:, None],
                                       torch.where(valid, torch.full_like(cont, cb, dtype=torch.float32), torch.zeros_like(cont, dtype=torch.float32))[:, None])
                probs = fused / fused.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                dist = torch.distributions.Categorical(probs)
                act = dist.sample()
                logp = dist.log_prob(act)

                obs_buf[t] = obs
                act_buf[t] = act
                ent_buf[t] = cur
                cb_buf[t] = cb
                logp_buf[t] = logp
                val_buf[t] = val

                # 顺播率统计
                cont = h.a_cont_of[cur]
                is_cont = (cont >= 0) & (act == cont.clamp(min=0))
                jump_cnt += (~is_cont).float()
                step_cnt += 1

                d0 = h.pair_distance()
                env_obs, rew, done_b, extras = h.macro_step(act, dummy_entries())
                d1 = h.pair_distance()
                rew = rew + args.shape_w * (d0 - d1)  # 接近对手 shaping(克制量级)
                done = done_b.float()
                rew_buf[t] = rew
                done_buf[t] = done

                damage = h.env.scene['combat_damage']
                ep_rew += rew
                ep_dmg_dealt += damage.damage_taken_b_step
                ep_dmg_taken += damage.damage_taken_a_step
                ep_len += 1
                if done.any():
                    did = done.bool().nonzero(as_tuple=False).flatten()
                    for i in did.tolist():
                        stat_eps.append((ep_rew[i].item(), ep_dmg_dealt[i].item(), ep_dmg_taken[i].item(), int(ep_len[i].item())))
                    ep_rew[did] = 0
                    ep_dmg_dealt[did] = 0
                    ep_dmg_taken[did] = 0
                    ep_len[did] = 0
                    h.reset_envs_macro(did)

            obs = get_obs()
            _, next_val = net(obs)

        adv = torch.zeros_like(rew_buf)
        lastgae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nonterm = 1.0 - done_buf[t]
            nextv = next_val if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nextv * nonterm - val_buf[t]
            lastgae = delta + gamma * lam * nonterm * lastgae
            adv[t] = lastgae
        ret = adv + val_buf

        b_obs = obs_buf.reshape(T * N, -1)
        b_act = act_buf.reshape(-1)
        b_ent = ent_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        idx = torch.arange(T * N, device=dev)
        mb = max(1, T * N // 4)
        clipfracs, approx_kls, pg_losses, v_losses = [], [], [], []
        for ep in range(epochs):
            perm = idx[torch.randperm(T * N, device=dev)]
            for start in range(0, T * N, mb):
                ids = perm[start:start + mb]
                logits, val = net(b_obs[ids])
                pi = torch.softmax(logits, dim=-1)
                fused = prior[b_ent[ids]] + pi
                # 重建采样时的顺播加成(按样本的时间步索引)
                t_idx = ids // N
                cb_s = cb_buf[t_idx]
                cont_s = h.a_cont_of[b_ent[ids]]
                valid_s = cont_s >= 0
                add = torch.where(valid_s, cb_s, torch.zeros_like(cb_s))
                fused.scatter_add_(1, cont_s.clamp(min=0)[:, None], add[:, None])
                probs = fused / fused.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                dist = torch.distributions.Categorical(probs)
                logp = dist.log_prob(b_act[ids])
                ratio = (logp - b_logp[ids]).exp()
                pg1 = -b_adv[ids] * ratio
                pg2 = -b_adv[ids] * ratio.clamp(1 - clip, 1 + clip)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = ((val - b_ret[ids]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg_loss + vf_coef * v_loss - args.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    approx_kls.append(((ratio - 1) - ratio.log()).mean().item())
                    clipfracs.append(((ratio - 1).abs() > clip).float().mean().item())
                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())

        if it % args.log_every == 0:
            recent = stat_eps[-200:]
            if recent:
                mr = np.mean([e[0] for e in recent])
                md = np.mean([e[1] for e in recent])
                mt = np.mean([e[2] for e in recent])
                ml = np.mean([e[3] for e in recent])
            else:
                mr = md = mt = ml = 0.0
            jr = (jump_cnt / step_cnt.clamp(min=1)).mean().item()
            jump_cnt[:] = 0
            step_cnt[:] = 0
            sps = (it * T * N) / (time.time() - tstart)
            print(f'[ppo] it{it} eps={len(stat_eps)} rew={mr:.2f} dmg+={md:.2f} dmg-={mt:.2f} len={ml:.0f} '
                  f'jumprate={jr:.3f} kl={np.mean(approx_kls):.4f} clip={np.mean(clipfracs):.3f} '
                  f'vl={np.mean(v_losses):.3f} sps={sps:.0f}', flush=True)
        if it % args.save_every == 0:
            torch.save({'model': net.state_dict(), 'args': vars(args), 'iter': it,
                        'obs_dim': obs_dim, 'n_entries': n_entries}, run_dir / f'policy_u{it}.pt')

    torch.save({'model': net.state_dict(), 'args': vars(args), 'iter': args.iters,
                'obs_dim': obs_dim, 'n_entries': n_entries}, run_dir / 'policy_final.pt')
    print(f'[ppo] done in {time.time()-tstart:.0f}s -> {run_dir}', flush=True)

if __name__ == '__main__':
    main()
