"""v32 阶段 1:靶子单元训练(v32 原生实现,零 legacy 栈依赖)。

语义契约(PIPELINE_PLAN §6.1):
  奖励 = -w_face·theta - r_down·fell_self(仅两项,无任何 shaping)
  对手 = 同剪辑表均匀随机 actor(模拟同类靶子行为多样性)
  单元 = 有序剪辑表(本架 movement+defense)+ supermimic tracker + 调度策略
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runtime.cliplib import stance_clip_names  # noqa: E402
from runtime.ppo import PPO, ActorCritic, compute_gae  # noqa: E402
from runtime.world import TargetWorld  # noqa: E402

DATA = HERE / 'data'


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stance', required=True, choices=['rs', 'ls'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--num-steps', type=int, default=32, help='每 update 的 macro 步数')
    ap.add_argument('--num-updates', type=int, default=100)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--ent-coef', type=float, default=0.005)
    ap.add_argument('--episode-length-s', type=float, default=4.0)
    ap.add_argument('--w-face', type=float, default=0.5)
    ap.add_argument('--r-down', type=float, default=20.0)
    ap.add_argument('--tracker-ckpt', default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    libdir = DATA / 'base_library'
    world = TargetWorld(
        num_envs=args.num_envs, device=args.device, seed=args.seed,
        libdir=libdir, stance=args.stance,
        episode_length_s=args.episode_length_s,
        tracker_ckpt=args.tracker_ckpt, w_face=args.w_face, r_down=args.r_down)

    obs = world.reset()
    num_obs = obs.shape[-1]
    n_act = world.n_actions
    print(f'[target-v32] stance={args.stance} clips={len(world.clip_names)} '
          f'anchors={n_act} obs={num_obs} envs={args.num_envs}', flush=True)

    model = ActorCritic(num_obs, n_act).to(args.device)
    ppo = PPO(model, lr=args.lr, ent_coef=args.ent_coef, device=args.device)

    T, nenv = args.num_steps, args.num_envs
    t0 = time.time()
    for update in range(1, args.num_updates + 1):
        b_obs = torch.zeros(T, nenv, num_obs, device=args.device)
        b_act = torch.zeros(T, nenv, dtype=torch.long, device=args.device)
        b_logp = torch.zeros(T, nenv, device=args.device)
        b_rew = torch.zeros(T, nenv, device=args.device)
        b_val = torch.zeros(T, nenv, device=args.device)
        b_term = torch.zeros(T, nenv, dtype=torch.bool, device=args.device)
        ep_rew = torch.zeros(nenv, device=args.device)
        ep_rew_acc, ep_cnt = 0.0, 0
        fell_cnt = 0

        with torch.no_grad():
            for t in range(T):
                dist = model.act_distribution(obs)
                act = dist.sample()
                logp = dist.log_prob(act)
                val = model.value(obs)
                act_b = torch.randint(0, n_act, (nenv,), device=args.device)  # 随机对手
                nobs, rew, done, term, tout, info = world.step_macro(act, act_b)
                b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, act, logp, val
                b_rew[t], b_term[t] = rew, term
                ep_rew += rew
                if bool(done.any()):
                    ids = done.nonzero(as_tuple=False).squeeze(-1)
                    ep_rew_acc += float(ep_rew[ids].sum()); ep_cnt += len(ids)
                    fell_cnt += int(info['fell_a'][ids].sum())
                    ep_rew[ids] = 0.0
                obs = nobs
            last_val = model.value(obs)

        adv, ret = compute_gae(b_rew, b_val, b_term, last_val, ppo.gamma, ppo.lam)
        batch = {
            'obs': b_obs.reshape(T * nenv, num_obs),
            'actions': b_act.reshape(T * nenv),
            'logp': b_logp.reshape(T * nenv),
            'adv': adv.reshape(T * nenv),
            'ret': ret.reshape(T * nenv),
        }
        stats = ppo.update(batch)
        fps = int(T * nenv * update / max(time.time() - t0, 1e-9))
        if update % 5 == 0 or update == 1:
            print(f'[target-v32] upd {update}/{args.num_updates} '
                  f'ep_rew={ep_rew_acc / max(ep_cnt, 1):.2f} eps={ep_cnt} '
                  f'fell_rate={fell_cnt / max(ep_cnt, 1):.2f} '
                  f'pi={stats["pi_loss"]:.3f} v={stats["v_loss"]:.3f} ent={stats["entropy"]:.2f} '
                  f'macros/s={fps}', flush=True)

    # ---- 自描述单元产物(v32.unit/v1) ----
    clip_list = []
    clips_meta = {m['name']: m for m in json.loads((libdir / 'clips_meta.json').read_text())}
    for i, name in enumerate(world.clip_names):
        clip_list.append({
            'order': i, 'name': name,
            'npz_sha256': file_sha256(libdir / 'padded_clips' / f'{name}.npz'),
            'n_anchor': clips_meta[name]['n_anchor'], 'cat': clips_meta[name]['cat'],
        })
    meta = {
        'schema': 'v32.unit/v1', 'unit_type': 'target', 'stance': args.stance,
        'clip_list': clip_list,
        'tracker': {'name': 'supermimic',
                    'checkpoint_sha256': file_sha256(Path(world.tracker.checkpoint))},
        'reward': f'rew = -w_face*theta - r_down*fell_self (w_face={args.w_face}, r_down={args.r_down})',
        'training': {
            'seed': args.seed, 'updates': args.num_updates, 'num_envs': args.num_envs,
            'num_steps': args.num_steps, 'episode_length_s': args.episode_length_s,
            'lr': args.lr, 'ent_coef': args.ent_coef,
            'runtime': 'v32-native(零 legacy 依赖)',
        },
        'interface': {'num_obs': num_obs, 'n_actions': n_act,
                      'action_semantics': '单元剪辑表平铺锚点索引(压缩空间,无掩码)'},
    }
    torch.save({'actor': model.actor.state_dict(), 'critic': model.critic.state_dict(),
                'num_obs': num_obs, 'n_actions': n_act}, out / 'policy.pt')
    (out / 'unit_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f'[target-v32] DONE -> {out}/policy.pt + unit_meta.json', flush=True)


if __name__ == '__main__':
    main()
