"""Humanoid28 向量化环境——MimicKit BaseEnv 接口适配器。

设计（2026-12-04 用户决策）：算法侧逐字用 MimicKit 原版（agent/model/
normalizer/optimizer），env 侧复用已逐位验证的 DeepMimic28Simulator
（RSI/reward/tar_obs/termination 语义与上游一致）。单进程顺序步进 N 个
CPU MuJoCo 实例，对外暴露 torch 批量张量接口。

保真注记：
- 动作空间声明 Box(-1,1)：上游归一化语义等价（a_norm.unnormalize 恒等），
  humanoid28 normalize_actions=True 按 [-1,1] 消费——链条与上游一致
- 终止简化：deviation(key+root>1m) + root height<0.4 摔倒代理 + clip_end=SUCC；
  上游非脚接触判负暂未实现（documented compromise）
- DM_RAW_OBS=1：sim 内固定归一化关闭，归一化全部由上游 running normalizer 负责
"""
import os
os.environ['DM_RAW_OBS'] = '1'

import sys
import numpy as np
import torch
import gymnasium.spaces as spaces

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, '..', '..'))
# envs 命名空间正确性关键：mimic28 必须先于 repo——envs 包命中 mimickit 拷贝件，
# 其 __init__ 的 __path__ 合并才生效（repo envs 无 base_env；若 repo 命中优先则合并逻辑永不执行）
for _p in (_HERE, _REPO):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import envs.base_env as base_env  # noqa: E402  (mimickit 拷贝件, flat import)
from baseline.deepmimic28.sim import DeepMimic28Simulator  # noqa: E402
from baseline.deepmimic28.plugins import compute_reward_components  # noqa: E402
from baseline.deepmimic28.plugins import W_POSE, W_VEL, W_ROOT_POSE, W_ROOT_VEL, W_KEY  # noqa: E402

MOTION = 'mocap/humanoid28/data/core/accad_m2ma_kicks_g13_cresent_right.npz'
CONTROL_FREQ = 30.0
PHYS_SUBSTEPS = 20
RSI_LO, RSI_HI = 2, 75          # rsi_bad_frames=[0,1,76,77] 屏蔽后的可落位区间
POSE_TERMINATION_DIST = 1.0
FALL_ROOT_H = 0.4               # 摔倒代理阈值（上游用非脚接触，此处简化）


class H28VecEnv(base_env.BaseEnv):
    def __init__(self, num_envs, device, motion=MOTION, visualize=False, seed=0):
        super().__init__(visualize)
        self._num_envs = int(num_envs)
        self._device = device
        self._sims = [
            DeepMimic28Simulator(motion=motion, control_freq=CONTROL_FREQ,
                                 episode_steps=300, normalize_actions=True)
            for _ in range(self._num_envs)
        ]
        self._rngs = [np.random.RandomState(seed * 100003 + i) for i in range(self._num_envs)]
        self._action_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)
        static0 = self._sims[0].get_static_data()
        self._dof_err_w = static0['dm_dof_err_w']
        self._duration = static0['dm_duration']
        self._foot_ids = set(int(x) for x in static0['dm_foot_body_ids'])
        self._ep_len = np.zeros(self._num_envs, dtype=np.int64)
        self._diagnostics = dict()
        for sim in self._sims:
            self._reset_one(sim, self._rngs[0])
        return

    # ---- BaseEnv 接口 ----
    def get_num_envs(self):
        return self._num_envs

    def reset(self, env_ids=None):
        if env_ids is None:
            ids = range(self._num_envs)
        else:
            ids = [int(i) for i in torch.flatten(env_ids).cpu().numpy()]
        for i in ids:
            self._reset_one(self._sims[i], self._rngs[i])
            self._ep_len[i] = 0
        obs = self._collect_obs()
        return obs, dict()

    def step(self, action):
        a_np = action.detach().cpu().numpy().astype(np.float32)
        N = self._num_envs
        rewards = np.zeros(N, dtype=np.float32)
        dones = np.zeros(N, dtype=np.int64)
        for i in range(N):
            sim = self._sims[i]
            sim.set_action({'robot_a': a_np[i], 'robot_b': None})
            for _ in range(PHYS_SUBSTEPS):
                sim.physical_step()
            self._ep_len[i] += 1
            r, d = self._eval_step(sim)
            rewards[i] = r
            dones[i] = d
        obs = self._collect_obs()
        r_t = torch.tensor(rewards, device=self._device, dtype=torch.float32)
        d_t = torch.tensor(dones, device=self._device, dtype=torch.int64)
        return obs, r_t, d_t, dict()

    def record_diagnostics(self):
        return self._diagnostics

    # ---- 内部 ----
    def _reset_one(self, sim, rng):
        f = rng.randint(RSI_LO, RSI_HI + 1)
        sim.reset(seed=int(rng.randint(0, 2**31 - 1)), options={'start_time': f / CONTROL_FREQ})

    def _collect_obs(self):
        arr = np.stack([sim.compute_obs_a() for sim in self._sims]).astype(np.float32)
        return torch.tensor(arr, device=self._device, dtype=torch.float32)

    def _eval_step(self, sim):
        track = sim.track_data()
        comp = compute_reward_components(track, self._dof_err_w)
        reward = (W_POSE * comp['pose'] + W_VEL * comp['vel'] +
                  W_ROOT_POSE * comp['root_pose'] + W_ROOT_VEL * comp['root_vel'] +
                  W_KEY * comp['key_pos'])
        ch = track['char']
        ref = track['ref']
        # deviation（上游 global_obs 语义）：全部身体世界系位置误差 max > 1m
        kd = float(np.linalg.norm(ch['body_pos'] - ref['body_pos'], axis=-1).max())
        rd = float(np.linalg.norm(ch['root_pos'] - ref['root_pos']))
        done = base_env.DoneFlags.NULL.value
        if track['time'] >= self._duration:  # clip 播完=成功终止（绝对时间语义，对齐框架版 dm_duration 逻辑）
            done = base_env.DoneFlags.SUCC.value
        elif kd > POSE_TERMINATION_DIST or rd > POSE_TERMINATION_DIST:
            done = base_env.DoneFlags.FAIL.value
        elif self._contact_fall(sim):
            done = base_env.DoneFlags.FAIL.value
        return float(reward), int(done)

    def _contact_fall(self, sim):
        """上游 contact 判负：robot_a 非脚身体受力接触（≥0.1N）即 FAIL。"""
        c = sim.get_derived_state(fields=['contacts'])['contacts']
        ncon = int(c.get('ncon', 0))
        if ncon == 0:
            return False
        body1 = np.asarray(c['body1']); body2 = np.asarray(c['body2'])
        aff1 = np.asarray(c['aff1']); aff2 = np.asarray(c['aff2'])
        fmag = np.asarray(c['force_mag'])
        for i in range(ncon):
            if fmag[i] < 0.1:
                continue
            a1, a2 = int(aff1[i]), int(aff2[i])
            if a1 == 1 and a2 == 1:
                continue  # 自碰撞不计（Isaac 语义）
            if a1 == 1 and int(body1[i]) not in self._foot_ids:
                return True
            if a2 == 1 and int(body2[i]) not in self._foot_ids:
                return True
        return False
