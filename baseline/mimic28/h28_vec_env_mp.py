"""Humanoid28 多进程向量化环境——192 核机器的吞吐解法。

profile 实测：physical_step 90μs 但 compute_obs 705μs——单进程 python 注定
~50 samples/s（13M bootstrap 需 70 小时不可用）。W 个 worker 进程各持
num_envs/W 个 sim 分片，主进程 torch 接口不变（MimicKit agent 无感）。

协议：step 按连续分片拆分动作行下发，拼接回 [N,*]；reset(env_ids) 语义与
上游 isaac 向量化环境一致——永远返回全部 env 的完整 obs。
"""
import os
os.environ['DM_RAW_OBS'] = '1'

import numpy as np
import torch
import torch.multiprocessing as mp

import envs.base_env as base_env
from h28_vec_env import H28VecEnv, MOTION


def _worker(remote, n_envs, device, seed, motion):
    env = H28VecEnv(num_envs=n_envs, device='cpu', motion=motion, seed=seed)
    obs, _ = env.reset()
    while True:
        cmd, data = remote.recv()
        if cmd == 'step':
            o, r, d, _ = env.step(data)
            remote.send((o, r, d))
        elif cmd == 'reset':
            o, _ = env.reset(data)
            remote.send(o)
        elif cmd == 'close':
            remote.close()
            break


class H28VecEnvMP(base_env.BaseEnv):
    def __init__(self, num_envs, device, num_workers=48, motion=MOTION, visualize=False, seed=0):
        super().__init__(visualize)
        self._num_envs = int(num_envs)
        self._num_workers = int(num_workers)
        self._device = device
        assert self._num_envs % self._num_workers == 0
        self._shard = self._num_envs // self._num_workers

        # 与单进程版保持一致的 action space 声明
        import gymnasium.spaces as spaces
        self._action_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)

        ctx = mp.get_context('spawn')
        self._remotes, self._procs = [], []
        for w in range(self._num_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, self._shard, 'cpu', seed * 100003 + w, motion), daemon=True)
            p.start()
            self._remotes.append(parent)
            self._procs.append(p)
        # 初始全量 reset 建立 obs 形状
        for r in self._remotes:
            r.send(('reset', None))
        obs0 = torch.cat([r.recv() for r in self._remotes], dim=0)
        self._obs0 = obs0
        return

    def get_num_envs(self):
        return self._num_envs

    def reset(self, env_ids=None):
        if env_ids is None:
            for r in self._remotes:
                r.send(('reset', None))
            obs = torch.cat([r.recv() for r in self._remotes], dim=0)
        else:
            ids = torch.flatten(env_ids).cpu()
            # 按 shard 归属路由：worker w 持有 [w*shard, (w+1)*shard)
            for w, r in enumerate(self._remotes):
                lo, hi = w * self._shard, (w + 1) * self._shard
                mask = (ids >= lo) & (ids < hi)
                local = ids[mask] - lo
                r.send(('reset', local if len(local) > 0 else torch.empty(0, dtype=torch.long)))
            parts = [r.recv() for r in self._remotes]
            # 各 worker 返回其分片全量 obs——拼接即全量
            obs = torch.cat(parts, dim=0)
        return obs.to(self._device), dict()

    def step(self, action):
        a = action.detach().cpu()
        chunks = torch.chunk(a, self._num_workers, dim=0)
        for r, c in zip(self._remotes, chunks):
            r.send(('step', c))
        obs_l, rew_l, done_l = [], [], []
        for r in self._remotes:
            o, rw, d = r.recv()
            obs_l.append(o)
            rew_l.append(rw)
            done_l.append(d)
        obs = torch.cat(obs_l, dim=0).to(self._device)
        rew = torch.cat(rew_l, dim=0).to(self._device)
        done = torch.cat(done_l, dim=0).to(self._device)
        return obs, rew, done, dict()

    def record_diagnostics(self):
        return dict()

    # ---- worker 侧 reset 语义适配 ----
    # H28VecEnv.reset(env_ids) 只重置指定 idx 但 _collect_obs 返回全部——
    # 与上方拼接逻辑兼容（worker 返回分片全量 obs）
