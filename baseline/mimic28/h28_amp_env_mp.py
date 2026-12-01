"""H28AmpEnv 多进程分片并行版——与 h28_vec_env_mp 同构。

协议差异：AMP step 需回传 info['disc_obs']（post-step 1420 维），
worker 拼接后随 step 响应一并上行。
"""
import os
os.environ['DM_RAW_OBS'] = '1'

import numpy as np
import torch
import torch.multiprocessing as mp

import envs.base_env as base_env
from h28_amp_env import H28AmpEnv, MOTION


def _worker(remote, n_envs, device, seed, motion):
    env = H28AmpEnv(num_envs=n_envs, device='cpu', motion=motion, seed=seed)
    obs, _ = env.reset()
    while True:
        cmd, data = remote.recv()
        if cmd == 'step':
            o, r, d, info = env.step(data)
            remote.send((o, r, d, info['disc_obs']))
        elif cmd == 'reset':
            o, _ = env.reset(data)
            remote.send(o)
        elif cmd == 'demo':
            remote.send(env.fetch_disc_obs_demo(data))
        elif cmd == 'close':
            remote.close()
            break


class H28AmpEnvMP(base_env.BaseEnv):
    def __init__(self, num_envs, device, num_workers=48, motion=MOTION, visualize=False, seed=0):
        super().__init__(visualize)
        self._num_envs = int(num_envs)
        self._num_workers = int(num_workers)
        self._device = device
        self._motion = motion
        assert self._num_envs % self._num_workers == 0
        self._shard = self._num_envs // self._num_workers

        import gymnasium.spaces as spaces
        self._action_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)
        # obs/disc_obs 空间从单实例取（形状元数据，worker 各持真实环境）
        probe = H28AmpEnv(num_envs=1, device='cpu', motion=motion, seed=seed + 777)
        self._obs_space = probe.get_obs_space()
        self._disc_obs_space = probe.get_disc_obs_space()
        del probe

        ctx = mp.get_context('spawn')
        self._remotes, self._procs = [], []
        for w in range(self._num_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, self._shard, 'cpu', seed * 100003 + w, motion), daemon=True)
            p.start()
            self._remotes.append(parent)
            self._procs.append(p)
        for r in self._remotes:
            r.send(('reset', None))
        obs0 = torch.cat([r.recv() for r in self._remotes], dim=0)
        self._obs0 = obs0
        return

    def get_num_envs(self):
        return self._num_envs

    def get_obs_space(self):
        return self._obs_space

    def get_action_space(self):
        return self._action_space

    def get_disc_obs_space(self):
        return self._disc_obs_space

    def reset(self, env_ids=None):
        if env_ids is None:
            for r in self._remotes:
                r.send(('reset', None))
            obs = torch.cat([r.recv() for r in self._remotes], dim=0)
        else:
            ids = torch.flatten(env_ids).cpu()
            for w, r in enumerate(self._remotes):
                lo, hi = w * self._shard, (w + 1) * self._shard
                mask = (ids >= lo) & (ids < hi)
                local = ids[mask] - lo
                r.send(('reset', local if len(local) > 0 else torch.empty(0, dtype=torch.long)))
            obs = torch.cat([r.recv() for r in self._remotes], dim=0)
        return obs.to(self._device), dict()

    def step(self, action):
        a = action.detach().cpu()  # 必须 cpu——CUDA 张量过 pipe 会让 worker 建 CUDA 上下文→OOM
        chunks = torch.chunk(a, self._num_workers, dim=0)
        for r, c in zip(self._remotes, chunks):
            r.send(('step', c))
        obs_l, r_l, d_l, disc_l = [], [], [], []
        for r in self._remotes:
            o, rw, d, disc = r.recv()
            obs_l.append(o); r_l.append(rw); d_l.append(d); disc_l.append(disc)
        obs = torch.cat(obs_l, dim=0).to(self._device)
        rew = torch.cat(r_l, dim=0).to(self._device)
        done = torch.cat(d_l, dim=0).to(self._device)
        disc_obs = torch.cat(disc_l, dim=0).to(self._device)
        return obs, rew, done, {'disc_obs': disc_obs}

    def fetch_disc_obs_demo(self, num_samples):
        """按 worker 数分摊采样再拼接——demo 分布与单进程一致（均匀独立）。"""
        n = int(num_samples)
        per = n // self._num_workers
        rem = n - per * self._num_workers
        for j, r in enumerate(self._remotes):
            r.send(('demo', per + (rem if j == 0 else 0)))
        return torch.cat([r.recv() for r in self._remotes], dim=0).to(self._device)

    def record_diagnostics(self):
        return dict()
