"""打击力度与摩擦/法向比例分析。

猴子补丁 CombatDamageSensor.update:原逻辑照跑,额外复制接触分析,
记录每次有效命中(攻击geom vs 头/躯干)的:
  normal = 法向力分量, tangential = 切向(摩擦)分量模长, total = 合力模长
回答: 1) 打击力度分布(相对100N阈值) 2) 摩擦/法向比 3) 合力口径的伤害虚增倍数

用法: python force_analysis.py --ckpt <path> [--opp <path>] --out <npz>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp
import mujoco_warp as mjwarp
from tensordict import TensorDict

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

ROLE_A_ATTACK = 1 << 0
ROLE_A_HEAD = 1 << 1
ROLE_A_TORSO = 1 << 2
ROLE_B_ATTACK = 1 << 3
ROLE_B_HEAD = 1 << 4
ROLE_B_TORSO = 1 << 5


def make_recorder(sensor, records):
    """包裹 update:复用同一 contact_force 数据,记录 hit 接触的力分解。"""
    orig = sensor.update

    def wrapped(dt):
        orig(dt)
        s = sensor
        with wp.ScopedDevice(s._device_wp):
            mjwarp.contact_force(s._model, s._data, s._contact_ids_wp, False, s._contact_forces_wp)
        forces = wp.to_torch(s._contact_forces_wp)[:, :3]  # contact frame [normal, tang1, tang2]
        geom = wp.to_torch(s._data.contact.geom).long()
        worldid = wp.to_torch(s._data.contact.worldid).long()
        nacon = wp.to_torch(s._data.nacon).reshape(-1)[0]
        valid = s._contact_ids_torch < nacon
        g0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
        g1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))
        r0 = s._roles[g0]
        r1 = s._roles[g1]
        a0 = (r0 & ROLE_A_ATTACK) != 0; a1 = (r1 & ROLE_A_ATTACK) != 0
        b0 = (r0 & ROLE_B_ATTACK) != 0; b1 = (r1 & ROLE_B_ATTACK) != 0
        ah0 = (r0 & ROLE_A_HEAD) != 0; ah1 = (r1 & ROLE_A_HEAD) != 0
        at0 = (r0 & ROLE_A_TORSO) != 0; at1 = (r1 & ROLE_A_TORSO) != 0
        bh0 = (r0 & ROLE_B_HEAD) != 0; bh1 = (r1 & ROLE_B_HEAD) != 0
        bt0 = (r0 & ROLE_B_TORSO) != 0; bt1 = (r1 & ROLE_B_TORSO) != 0
        hit_b = valid & ((a0 & (bh1 | bt1)) | (a1 & (bh0 | bt0)))  # A打B
        hit_a = valid & ((b0 & (ah1 | at1)) | (b1 & (ah0 | at0)))  # B打A
        head_b = valid & ((a0 & bh1) | (a1 & bh0))
        head_a = valid & ((b0 & ah1) | (b1 & ah0))
        for mask, headmask, attacker in ((hit_b, head_b, 0), (hit_a, head_a, 1)):
            idx = mask.nonzero(as_tuple=False).squeeze(-1)
            if len(idx) == 0:
                continue
            f = forces[idx].float()
            normal = f[:, 0].abs()
            tang = f[:, 1:3].norm(dim=-1)
            total = f.norm(dim=-1)
            records.append(torch.stack([
                normal, tang, total,
                worldid[idx].float(),
                torch.full_like(normal, float(attacker)),
                headmask[idx].float(),
            ], dim=-1).cpu())

    return wrapped


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--opp', default=None, help='缺省=镜像')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--nenv', type=int, default=16)
    args = p.parse_args()

    from graph_harness import GraphHarness
    from rslrl_adapter import MacroCombatVecEnv

    dev = 'cuda:0'
    h = GraphHarness(num_envs=args.nenv, device=dev, seed=0, auto_reset=True)
    h.reset()
    h.reset_macro()

    shell = MacroCombatVecEnv.__new__(MacroCombatVecEnv)
    shell.num_obs = h._last_obs['actor_a'].shape[-1] + h.cat_onehot_macro(0).shape[-1]
    shell.num_actions = 1
    shell.n_choices = 1024
    shell.device = dev
    actor_a = shell._make_actor().to(dev)
    sd = torch.load(args.ckpt, map_location=dev, weights_only=False)
    actor_a.load_state_dict(sd.get('actor', sd.get('actor_state_dict', sd)))
    actor_a.eval()
    actor_b = shell._make_actor().to(dev)
    sd_b = torch.load(args.opp or args.ckpt, map_location=dev, weights_only=False)
    actor_b.load_state_dict(sd_b.get('actor', sd_b.get('actor_state_dict', sd_b)))
    actor_b.eval()

    sensor = h.env.scene['combat_damage']
    records = []
    sensor.update = make_recorder(sensor, records)
    print(f'[force] {Path(args.ckpt).name} vs {Path(args.opp).name if args.opp else "self"}, {args.steps} macro x {args.nenv} envs')

    nenv = args.nenv
    with torch.no_grad():
        for _ in range(args.steps):
            obs_a = torch.cat((h._last_obs['actor_a'], h.cat_onehot_macro(0)), dim=-1)
            obs_b = torch.cat((h._last_obs['actor_b'], h.cat_onehot_macro(1)), dim=-1)
            a = actor_a(TensorDict({'policy': obs_a}, batch_size=[nenv])).squeeze(-1).long()
            b = actor_b(TensorDict({'policy': obs_b}, batch_size=[nenv])).squeeze(-1).long()
            _, _, done, _ = h.macro_step(a, b)
            did = done.nonzero(as_tuple=False).squeeze(-1)
            if len(did):
                h.reset_envs_macro(did)

    if records:
        R = torch.cat(records).numpy()
    else:
        R = np.zeros((0, 6), dtype=np.float32)
    np.savez(args.out, R=R)
    n = len(R)
    print(f'hit 接触子步样本: {n}')
    if n:
        normal, tang, total = R[:, 0], R[:, 1], R[:, 2]
        print(f'法向力: p10 {np.percentile(normal,10):.0f} p50 {np.percentile(normal,50):.0f} p90 {np.percentile(normal,90):.0f} max {normal.max():.0f} N')
        print(f'合力:   p50 {np.percentile(total,50):.0f} p90 {np.percentile(total,90):.0f} N')
        ratio = tang / np.maximum(normal, 1e-6)
        print(f'摩擦/法向比: p50 {np.percentile(ratio,50):.2f} p90 {np.percentile(ratio,90):.2f} mean {ratio.mean():.2f}')
        # 伤害虚增倍数: sum(total^2)/sum(normal^2)
        infl = (total ** 2).sum() / max((normal ** 2).sum(), 1e-9)
        print(f'伤害虚增倍数(合力²/法向² 总量比): {infl:.2f}x')
        print(f'法向<100N(阈值下)占比: {(normal<100).mean():.1%}   <50N: {(normal<50).mean():.1%}')
        print(f'头部命中占比: {R[:,5].mean():.1%}')


if __name__ == '__main__':
    main()
