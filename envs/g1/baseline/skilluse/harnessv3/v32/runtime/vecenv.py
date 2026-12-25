"""TargetWorld → rsl_rl VecEnv 适配层(v32 自写,非 legacy 适配器)。

职责刻意收窄到四件事:
  1. 动作格式转换:rsl_rl 的 (n,1) float → learner 锚点索引 long;
     robot_b(对手)在内部均匀随机采样——同剪辑表,模拟同类靶子行为多样性
  2. obs 包装成 TensorDict({'policy': ...})
  3. extras['time_outs'] 正确暴露(rsl_rl 据此做截断 bootstrap——正确性
     关键路径,terminated(摔倒)绝不进 time_outs)
  4. episode 记账(macro 单位)+ 训练统计日志
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

from .world import TargetWorld


class TargetVecEnv:
    """rsl_rl VecEnv 鸭子接口。MDP 步 = macro(0.1s)。"""

    def __init__(self, world: TargetWorld):
        self.world = world
        self.num_envs = world.num_envs
        self.num_actions = 1  # 离散标量(锚点索引)
        self.device = world.device
        self.cfg: dict = {}
        n = self.num_envs
        dev = self.device
        self.max_episode_length = int(round(world.env.cfg.episode_length_s * 10))  # macro 单位
        self.episode_length_buf = torch.zeros(n, device=dev, dtype=torch.long)
        self._ep_rew = torch.zeros(n, device=dev)
        self._ep_cnt = 0
        self._ep_rew_sum = 0.0
        self._fell_cnt = 0
        self.num_obs = world.reset().shape[-1]

    def get_observations(self) -> TensorDict:
        return TensorDict({'policy': self.world.obs(0)}, batch_size=[self.num_envs])

    def reset(self) -> TensorDict:
        self.world.reset()
        self.episode_length_buf.zero_()
        return self.get_observations()

    def step(self, actions: torch.Tensor):
        act_a = actions.squeeze(-1).long()
        act_b = torch.randint(0, self.world.n_actions, (self.num_envs,), device=self.device)
        obs, rew, done, term, tout, info = self.world.step_macro(act_a, act_b)

        self.episode_length_buf += 1
        self._ep_rew += rew
        time_outs = (tout & ~term)  # 截断且非真终止——bootstrap 唯一合法情形
        log = {}
        if bool(done.any()):
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self._ep_rew_sum += float(self._ep_rew[ids].sum())
            self._ep_cnt += len(ids)
            self._fell_cnt += int(info['fell_a'][ids].sum())
            log['/target/ep_rew'] = self._ep_rew_sum / max(self._ep_cnt, 1)
            log['/target/fell_rate'] = self._fell_cnt / max(self._ep_cnt, 1)
            log['/target/theta_end'] = float(info['theta_end'][ids].mean())
            self._ep_rew[ids] = 0.0
            self.episode_length_buf[ids] = 0

        extras = {'time_outs': time_outs, 'log': log}
        return TensorDict({'policy': obs}, batch_size=[self.num_envs]), rew, done, extras
