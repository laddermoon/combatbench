"""Humanoid28 AMP 向量化环境——MimicKit AMPEnv 语义的 numpy/CPU 复刻。

与 DeepMimic 版的本质差异（全部对齐上游 amp_env.py + amp_humanoid_env.yaml）：
- 策略 obs = 纯本体感觉 140 维：[root_h(1), root_rot_tn(6), root_vel(3),
  root_ang_vel(3), joint_rot_tn(84), dof_vel(28), key_rel(15)]——无 tar_obs、无相位
- disc_obs = 10 步历史窗口×142 维=1420，窗口排序 oldest→newest；
  每步 = [root_xy 相对窗口末帧+z 绝对(3), root_rot_tn(6), joint_rot_tn(84),
         key_rel(15), root_vel(3), root_ang_vel(3), dof_vel(28)]
  关键语义：enable_tar_obs=False → _track_global_root()=False → 位置参考系是
  角色自己最新帧的 root（不是世界原点）——上游 amp_env.py 逐行核对
- 任务奖励恒 0（agent 侧 task_reward_weight=0，奖励全部来自判别器）
- 终止：episode 10s TIME + 非脚接触 FAIL——无 deviation、无 clip 终止、
  无 root height 判负（上游 compute_done 逐行核对）
- reset：RSI 均匀落位（rsi_bad_frames 从 npz meta 读取）+ disc 历史用参考
  动作回填（落位状态与历史自洽——上游 _reset_disc_hist 语义）

保真注记：
- demo 采样用帧对齐窗口（上游连续时间插值）——30fps 平滑动作下分布差异
  可忽略，换来零 FK 成本的查表采样（documented simplification）
"""
import os
os.environ['DM_RAW_OBS'] = '1'

import sys
import numpy as np
import torch
import gymnasium.spaces as spaces

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, '..', '..'))
for _p in (_HERE, _REPO):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, _REPO)
sys.path.insert(0, _HERE)

import envs.base_env as base_env  # noqa: E402
from baseline.deepmimic28.sim import DeepMimic28Simulator  # noqa: E402
from baseline.deepmimic28.mathutil import quat_to_tan_norm  # noqa: E402

MOTION = 'mocap/humanoid28/data/core/accad_m2ma_kicks_g13_cresent_right.npz'
CONTROL_FREQ = 30.0
CONTROL_DT = 1.0 / CONTROL_FREQ
PHYS_SUBSTEPS = 20
DISC_OBS_STEPS = 10
EPISODE_SECONDS = 10.0
EPISODE_STEPS = int(EPISODE_SECONDS * CONTROL_FREQ)   # 300

# 每步原始特征布局（组装窗口时 relpos 依赖末帧，故存原始件）：
# [root_pos(3) | root_rot_tn(6) | jrot_tn(84) | key_rel(15) | rvel(3) | rangvel(3) | dofvel(28)] = 142
RAW_STEP_DIM = 3 + 6 + 84 + 15 + 3 + 3 + 28
assert RAW_STEP_DIM == 142
DISC_OBS_DIM = DISC_OBS_STEPS * RAW_STEP_DIM          # 1420
POLICY_OBS_DIM = 1 + 6 + 3 + 3 + 84 + 28 + 15         # 140

# 参考特征缓存（同进程多 env 共享——reference 固定，FK 只做一次）
_REF_CACHE = {}


def _state_to_raw(st):
    """char_state/ref_state 字典 → 142 维原始特征行。"""
    root_pos = st['root_pos'].astype(np.float64)                      # 3
    rot_tn = quat_to_tan_norm(st['root_quat'][None, :])[0]            # 6
    jrot_tn = quat_to_tan_norm(st['joint_quat']).reshape(-1)          # 84
    key_rel = (st['key_pos'] - st['root_pos'][None, :]).reshape(-1)   # 15
    rvel = st['root_vel']                                             # 3
    rangvel = st['root_ang_vel']                                      # 3
    dofvel = st['dof_vel']                                            # 28
    return np.concatenate([root_pos, rot_tn, jrot_tn, key_rel, rvel, rangvel, dofvel]).astype(np.float64)


def _assemble_window(raw_rows):
    """[10,142] 原始行（oldest→newest）→ 1420 维 disc obs。

    relpos 语义：xy 相对窗口末帧 root，z 绝对（上游 compute_tar_obs 逐行核对：
    root_pos - ref_root_pos 后 z 被绝对值覆写）。
    """
    out = raw_rows.copy()
    final_pos = raw_rows[-1, :3]
    for i in range(raw_rows.shape[0]):
        z = raw_rows[i, 2]
        out[i, :3] = raw_rows[i, :3] - final_pos
        out[i, 2] = z
    return out.reshape(-1).astype(np.float32)


class H28AmpEnv(base_env.BaseEnv):
    def __init__(self, num_envs, device, motion=MOTION, visualize=False, seed=0):
        super().__init__(visualize)
        self._num_envs = int(num_envs)
        self._device = device
        self._motion = motion
        self._sims = [
            DeepMimic28Simulator(motion=motion, control_freq=CONTROL_FREQ,
                                 episode_steps=EPISODE_STEPS, normalize_actions=True)
            for _ in range(self._num_envs)
        ]
        self._rngs = [np.random.RandomState(seed * 100003 + i) for i in range(self._num_envs)]
        self._action_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)
        self._obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(POLICY_OBS_DIM,), dtype=np.float32)
        self._disc_obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(DISC_OBS_DIM,), dtype=np.float32)

        static0 = self._sims[0].get_static_data()
        self._foot_ids = set(int(x) for x in static0['dm_foot_body_ids'])
        self._ep_len = np.zeros(self._num_envs, dtype=np.int64)
        self._diagnostics = dict()

        # RSI 可落位帧（meta 驱动，屏蔽坏帧）
        ref = self._sims[0].ref
        n_frames = ref.n_frames
        bad = set(int(x) for x in getattr(ref, 'meta', {}).get('rsi_bad_frames', []))
        if not bad:
            bad = {0, 1, n_frames - 2, n_frames - 1}
        self._rsi_frames = np.array([k for k in range(n_frames) if k not in bad], dtype=np.int64)
        self._n_frames = n_frames

        # 参考动作每帧原始特征预计算（demo 采样 + reset 回填共用，FK 一次）
        self._ref_raw = self._precompute_ref_frames()   # [T,142]

        # 每 env disc 历史 [10,142]，oldest→newest
        self._hist = np.zeros((self._num_envs, DISC_OBS_STEPS, RAW_STEP_DIM), dtype=np.float64)
        for i in range(self._num_envs):
            self._reset_one(i)
        return

    # ---- BaseEnv 接口 ----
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
            ids = range(self._num_envs)
        else:
            ids = [int(i) for i in torch.flatten(env_ids).cpu().numpy()]
        for i in ids:
            self._reset_one(i)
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
            # 推 disc 历史（post-step 状态）
            raw = _state_to_raw(sim.char_state())
            self._hist[i] = np.roll(self._hist[i], -1, axis=0)
            self._hist[i, -1] = raw
            rewards[i] = 0.0   # 任务奖励恒 0——奖励全部来自判别器（agent 侧组合）
            dones[i] = self._eval_done(sim, i)
        obs = self._collect_obs()
        r_t = torch.tensor(rewards, device=self._device, dtype=torch.float32)
        d_t = torch.tensor(dones, device=self._device, dtype=torch.int64)
        info = {'disc_obs': self._collect_disc_obs()}
        return obs, r_t, d_t, info

    def fetch_disc_obs_demo(self, num_samples):
        """从参考动作采样 n 个 10 步窗口（帧对齐查表，oldest→newest）。"""
        n = int(num_samples)
        ends = np.random.randint(0, self._n_frames, size=n)
        out = np.zeros((n, DISC_OBS_DIM), dtype=np.float32)
        for j in range(n):
            idx = np.maximum(0, ends[j] - (DISC_OBS_STEPS - 1) + np.arange(DISC_OBS_STEPS))
            idx = np.minimum(idx, ends[j])   # 上界不越末帧（无作用，防御性）
            out[j] = _assemble_window(self._ref_raw[idx])
        return torch.tensor(out, device=self._device, dtype=torch.float32)

    def record_diagnostics(self):
        return self._diagnostics

    # ---- 内部 ----
    def _precompute_ref_frames(self):
        if self._motion in _REF_CACHE:
            return _REF_CACHE[self._motion]
        sim = self._sims[0]
        rows = np.zeros((self._n_frames, RAW_STEP_DIM), dtype=np.float64)
        for k in range(self._n_frames):
            st = sim.ref_state(k * CONTROL_DT)
            rows[k] = _state_to_raw(st)
        _REF_CACHE[self._motion] = rows
        return rows

    def _reset_one(self, i):
        rng = self._rngs[i]
        f = int(self._rsi_frames[rng.randint(0, len(self._rsi_frames))])
        sim = self._sims[i]
        sim.reset(seed=int(rng.randint(0, 2**31 - 1)), options={'start_time': f * CONTROL_DT})
        self._ep_len[i] = 0
        # disc 历史回填：窗口末帧=落位帧，向前取 10 帧（负向钳到 0——上游 clamp 语义）
        idx = np.maximum(0, f - (DISC_OBS_STEPS - 1) + np.arange(DISC_OBS_STEPS))
        self._hist[i] = self._ref_raw[idx]
        return

    def _collect_obs(self):
        arr = np.stack([self._policy_obs(sim) for sim in self._sims]).astype(np.float32)
        return torch.tensor(arr, device=self._device, dtype=torch.float32)

    def _policy_obs(self, sim):
        """上游 compute_char_obs（global_obs=True, root_height_obs=True）：
        [root_h(1), root_rot_tn(6), root_vel(3), root_ang_vel(3), jrot_tn(84), dofvel(28), key_rel(15)]"""
        ch = sim.char_state()
        root_h = ch['root_pos'][2:3]
        rot_tn = quat_to_tan_norm(ch['root_quat'][None, :])[0]
        jrot_tn = quat_to_tan_norm(ch['joint_quat']).reshape(-1)
        key_rel = (ch['key_pos'] - ch['root_pos'][None, :]).reshape(-1)
        return np.concatenate([root_h, rot_tn, ch['root_vel'], ch['root_ang_vel'],
                               jrot_tn, ch['dof_vel'], key_rel])

    def _collect_disc_obs(self):
        out = np.stack([_assemble_window(self._hist[i]) for i in range(self._num_envs)])
        return torch.tensor(out, device=self._device, dtype=torch.float32)

    def _eval_done(self, sim, i):
        done = base_env.DoneFlags.NULL.value
        if self._ep_len[i] * CONTROL_DT >= EPISODE_SECONDS:
            done = base_env.DoneFlags.TIME.value
        elif self._contact_fall(sim):
            done = base_env.DoneFlags.FAIL.value
        return int(done)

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
                continue  # 自碰撞不计
            if a1 == 1 and int(body1[i]) not in self._foot_ids:
                return True
            if a2 == 1 and int(body2[i]) not in self._foot_ids:
                return True
        return False
