"""v32 原生靶子世界:Anchor Scheduling 最小实现。

概念清单(刻意穷举——除此之外的概念一律不存在):
  剪辑表 / 锚点 / 播放指针 / 低层 tracker(adapter 标准接口)/ 物理环境 /
  中立观测 / 两项奖励

接口边界(用户裁决):v32 面向 tracker adapter 标准接口
(skilluse/trackers/tracker_base.py,共享基础设施,非 harnessv1/2/3),
不面向任何具体 tracker。因此参考窗走 RawRefWindow 契约(世界系原料+
锚定参数),锚定状态机(yaw/xy per env per robot)是接口契约的一部分——
世界系 tracker 物理上需要它;某具体 tracker 用不用是它的内部事。

世界语义:
  - 双机器人同剪辑表(靶子对靶子),learner 约定为 robot_a;
  - macro(0.1s)= 5 控制步(50Hz);macro 边界选锚点:选 continuation=顺播,
    否则跳转+重锚定(无锁定——底座 clip 全非原子,任何锚点任何时刻可达);
  - 摔倒(root z < fall_height)= 真终止,不 bootstrap(无 getup clip,
    倒地即吸收态);回合固定长 episode_length_s,timeout bootstrap;
  - 奖励(仅 learner):rew = -w_face·theta - r_down·fell,theta 为面向
    对手失配角(弧度,逐控制步 dense),fell 为本 macro 内摔倒边沿事件。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .cliplib import ClipLibrary, stance_clip_names
from .quatmath import quat_mul, yaw_of_quat

# ---- 两个合法外部依赖 ----
# 1. mjlab_combat:上游物理世界(非 harnessv1/2/3)
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1')
# 2. tracker adapter 标准接口(共享基础设施,非 harnessv1/2/3)
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/trackers')
from mjlab_combat import make_g1_combat_env_cfg  # noqa: E402
from tracker_base import (  # noqa: E402
    HarnessActionSpec, RawRefWindow, make_tracker, scan_tracker_adapters,
    rot_z, yaw_quat_torch, validate_body_requirements,
)

MACRO_LEN = 5  # 控制步/macro(50Hz 控制,10Hz 决策)


def make_fall_termination(fall_height: float):
    """摔倒终止项闭包(mjlab manager 签名:func(env) -> (n,) bool)。"""
    def pelvis_fallen(env) -> torch.Tensor:
        za = env.scene['robot_a'].data.root_link_pos_w[:, 2]
        zb = env.scene['robot_b'].data.root_link_pos_w[:, 2]
        return (za < fall_height) | (zb < fall_height)
    return pelvis_fallen


class TargetWorld:
    def __init__(self, num_envs: int, device: str = 'cuda:0', seed: int = 0,
                 libdir: str | Path = None, stance: str = 'rs',
                 episode_length_s: float = 4.0, fall_height: float = 0.45,
                 tracker: str = 'supermimic', tracker_ckpt: str | None = None,
                 w_face: float = 0.5, r_down: float = 20.0,
                 trunc_min: int = 150, trunc_max: int = 250, seed_offset: int = 0):
        self.num_envs = num_envs
        self.device = device
        self.w_face = float(w_face)
        self.r_down = float(r_down)
        self.fall_height = float(fall_height)

        clip_names = stance_clip_names(libdir, stance)
        self.lib = ClipLibrary(libdir, clip_names, device)
        self.clip_names = clip_names
        self.stance = stance
        self.n_actions = self.lib.n_anchors  # 动作空间 = 合法集本身(压缩,无掩码)

        # idle 锚点 = stance 子类 clip 的 0 号锚点
        import json
        meta = {m['name']: m for m in json.loads((Path(libdir) / 'clips_meta.json').read_text())}
        stance_clip = next(i for i, n in enumerate(clip_names)
                           if meta[n].get('subtype') == 'stance')
        self.idle_anchor = int(self.lib.clip_anchor_offset[stance_clip].item())

        # ---- mjlab 物理世界(cfg 定制:删 ko、加摔倒终止、回合长) ----
        cfg = make_g1_combat_env_cfg(num_envs=num_envs, seed=seed, auto_reset=True)
        cfg.episode_length_s = episode_length_s  # 仅作 obs time_norm 分母;截断不由它管
        if 'ko' in cfg.terminations:
            del cfg.terminations['ko']  # HP 制与靶子训练无关,删除避免噪声终止
        if 'round_timeout' in cfg.terminations:
            del cfg.terminations['round_timeout']  # 固定超时由 per-env 随机截断取代
        from mjlab.managers.termination_manager import TerminationTermCfg
        cfg.terminations['fall'] = TerminationTermCfg(
            func=make_fall_termination(fall_height), time_out=False)
        # ---- per-env 随机截断(控制步单位):每回合独立抽 T ~ U{trunc_min, trunc_max},
        # time_out=True(bootstrap 正确性);回合结束时在控制循环内重抽 ----
        self.trunc_T = torch.randint(trunc_min, trunc_max + 1, (num_envs,), device=device)
        self._trunc_min, self._trunc_max = trunc_min, trunc_max

        def random_truncation(env, _self=self) -> torch.Tensor:
            return env.episode_length_buf >= _self.trunc_T
        cfg.terminations['random_trunc'] = TerminationTermCfg(
            func=random_truncation, time_out=True)
        from mjlab.envs import ManagerBasedRlEnv
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)

        # ---- tracker adapter(标准接口装载) ----
        # HarnessActionSpec 从 env 实证提取(动作项 target 顺序 + scale +
        # default_joint_pos;库关节顺序来自 npz)——接口要求的构造原料。
        ent = self.env.scene['robot_a']
        term = self.env.action_manager.get_term('robot_a_joint_pos')
        target_names = tuple(term.target_names)
        sc = term.scale
        scale = (sc[0] if torch.is_tensor(sc) and sc.dim() > 0
                 else torch.full((len(target_names),), float(sc))).to(device).float()
        ent_djp = ent.data.default_joint_pos[0].to(device).float()
        ent_idx = [list(ent.joint_names).index(j) for j in target_names]
        djp = ent_djp[torch.as_tensor(ent_idx, device=device)]
        assert tuple(ent.joint_names) == target_names, \
            'entity joint order != action target order:接口语义需拆分'
        z0 = __import__('numpy').load(Path(libdir) / 'padded_clips' / f'{clip_names[0]}.npz')
        lib_joint_names = tuple(str(j) for j in z0['joint_names'])
        action_spec = HarnessActionSpec(
            joint_names_entity=target_names,
            joint_names_library=lib_joint_names,
            default_joint_pos=djp,
            action_scale=scale)
        scan_tracker_adapters()  # 标准注册扫描
        self.tracker = make_tracker(tracker, tracker_ckpt, device, num_envs, action_spec)
        self.tracker_name = tracker
        validate_body_requirements(self.tracker, self.lib.body_names)

        # ---- 锚定状态:per env per robot 的 yaw/xy(RawRefWindow 契约) ----
        n = num_envs
        self.anchor_yaw = torch.zeros(n, 2, device=device)
        self.anchor_xy = torch.zeros(n, 2, 2, device=device)
        self.motion_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self._last_obs = None

    # ---------- 机器人状态 ----------
    def _root_xy_yaw(self, rb: int) -> tuple[torch.Tensor, torch.Tensor]:
        ent = self.env.scene['robot_a' if rb == 0 else 'robot_b']
        return ent.data.root_link_pos_w[:, :2], yaw_of_quat(ent.data.root_link_quat_w)

    # ---------- 锚定 ----------
    def _reanchor(self, env_ids: torch.Tensor, rb: int):
        """跳转/重置时重锚定:参考帧 pelvis 对齐到机器人当前 xy/yaw。

        数学:锚系 = 机器人当前位置为原点、当前朝向为 x 正方向的局部系;
        参考帧经 yaw 旋转+xy 平移后,pelvis 恰好落在机器人当前位姿上。
        """
        xy, yaw = self._root_xy_yaw(rb)
        ref_p = self.lib.body_pos_w[self.motion_id[env_ids, rb], self.frame_id[env_ids, rb], 0]  # (k,3)
        ref_q = self.lib.body_quat_w[self.motion_id[env_ids, rb], self.frame_id[env_ids, rb], 0]  # (k,4)
        ref_yaw = yaw_of_quat(ref_q)
        yaw_new = yaw[env_ids] - ref_yaw
        xy_rot = rot_z(ref_p[:, :2], yaw_new)
        self.anchor_yaw[env_ids, rb] = yaw_new
        self.anchor_xy[env_ids, rb] = xy[env_ids] - xy_rot

    # ---------- 播放 ----------
    def reset_playback(self, env_ids: torch.Tensor):
        for rb in (0, 1):
            self.motion_id[env_ids, rb] = self.lib.anchor_clip[self.idle_anchor]
            self.frame_id[env_ids, rb] = self.lib.anchor_frame[self.idle_anchor]
            self._reanchor(env_ids, rb)
        self.tracker.reset(env_ids)

    def reset(self):
        obs, _ = self.env.reset()
        self._last_obs = obs
        self.reset_playback(torch.arange(self.num_envs, device=self.device))
        return self.obs(0)

    def _jump_decisions(self, rb: int, actions: torch.Tensor):
        """macro 边界:continuation=顺播,其余=跳转+重锚定。无锁定,动作空间即合法集。"""
        cur_anchor = self.lib.anchor_index(self.motion_id[:, rb], self.frame_id[:, rb])
        cont = self.lib.anchor_cont[cur_anchor]
        jump = actions != cont
        if bool(jump.any()):
            ids = jump.nonzero(as_tuple=False).squeeze(-1)
            self.motion_id[ids, rb] = self.lib.anchor_clip[actions[ids]]
            self.frame_id[ids, rb] = self.lib.anchor_frame[actions[ids]]
            self._reanchor(ids, rb)

    def _ref_window(self, rb: int) -> RawRefWindow:
        frames = self.lib.ref_window(
            self.motion_id[:, rb], self.frame_id[:, rb],
            self.tracker.ref_spec.offsets,
            self.anchor_yaw[:, rb], self.anchor_xy[:, rb])
        return RawRefWindow(frames=frames, anchor_yaw=self.anchor_yaw[:, rb],
                            anchor_xy=self.anchor_xy[:, rb], body_names=self.lib.body_names)

    # ---------- 观测(中立纪律:感知+控制状态物理量,无动作空间词汇) ----------
    def obs(self, rb: int) -> torch.Tensor:
        """actor 原生感知(152)+ 当前参考帧关节位形(29,正在牵引身体的控制输入)。

        散点模型(用户裁决):决策 = 从一堆无先验关系的散点中选一个;
        "播放进度"是伪概念——不存在相位,也不做历史堆叠。
        """
        key = 'actor_a' if rb == 0 else 'actor_b'
        base = self._last_obs[key]
        ref_jpos = self.lib.joint_pos[self.motion_id[:, rb], self.frame_id[:, rb]]  # (n,29)
        return torch.cat((base, ref_jpos), dim=-1)

    # ---------- 奖励 ----------
    def _face_theta(self) -> torch.Tensor:
        """learner(robot_a)面向 robot_b 的失配角 |rad|,(n,)。"""
        ea, eb = self.env.scene['robot_a'], self.env.scene['robot_b']
        xy_a = ea.data.root_link_pos_w[:, :2]
        xy_b = eb.data.root_link_pos_w[:, :2]
        yaw_a = yaw_of_quat(ea.data.root_link_quat_w)
        d = xy_b - xy_a
        yaw_to = torch.atan2(d[:, 1], d[:, 0])
        diff = yaw_to - yaw_a
        return torch.abs(torch.atan2(torch.sin(diff), torch.cos(diff)))

    def _pelvis_z(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.env.scene['robot_a'].data.root_link_pos_w[:, 2],
                self.env.scene['robot_b'].data.root_link_pos_w[:, 2])

    # ---------- macro 步 ----------
    def step_macro(self, act_a: torch.Tensor, act_b: torch.Tensor):
        """执行一个 macro。返回 (obs_a, rew_a, done, terminated, time_out, info)。"""
        self._jump_decisions(0, act_a)
        self._jump_decisions(1, act_b)

        n = self.num_envs
        rew_sum = torch.zeros(n, device=self.device)
        fell_a = torch.zeros(n, dtype=torch.bool, device=self.device)
        done_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        term_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        tout_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        za, zb = self._pelvis_z()
        was_down_a = za < self.fall_height
        theta = torch.zeros(n, device=self.device)

        for _ in range(MACRO_LEN):
            actions = []
            for rb, which in ((0, 'robot_a'), (1, 'robot_b')):
                window = self._ref_window(rb)
                actions.append(self.tracker.act(self.env.scene[which], window, rb))
            joint_action = torch.cat(actions, dim=-1)
            obs, _rew, terminated, time_out, _extras = self.env.step(joint_action)
            self._last_obs = obs
            active = (~done_any).float()  # 本 macro 内已终止 env 的后续控制步不计入

            theta = self._face_theta()
            rew_sum += -self.w_face * theta * active
            za, zb = self._pelvis_z()
            down_a = za < self.fall_height
            fell_a |= (down_a & ~was_down_a) & (active > 0)
            was_down_a = down_a

            term_any |= terminated.bool()
            tout_any |= time_out.bool()
            done_any |= terminated.bool() | time_out.bool()

            # 帧推进:钳到末锚点帧(锚点网格上界,padding 帧仅供 window 前瞻)
            for rb in (0, 1):
                maxframe = (self.lib.clip_n_anchor[self.motion_id[:, rb]] - 1) * 5
                self.frame_id[:, rb] = torch.minimum(self.frame_id[:, rb] + 1, maxframe)
            # 本控制步内回合结束的 env:重抽下回合截断步数
            step_done = terminated.bool() | time_out.bool()
            if bool(step_done.any()):
                ids = step_done.nonzero(as_tuple=False).squeeze(-1)
                self.trunc_T[ids] = torch.randint(self._trunc_min, self._trunc_max + 1,
                                                  (len(ids),), device=self.device)

        # 摔倒一次性重罚(边沿,发生在本 macro 内)
        rew_sum += -self.r_down * fell_a.float()

        # 回合结束的 env:播放指针归位 idle + tracker 历史失效
        if bool(done_any.any()):
            self.reset_playback(done_any.nonzero(as_tuple=False).squeeze(-1))

        info = {'fell_a': fell_a, 'theta_end': theta}
        return self.obs(0), rew_sum, done_any, term_any, tout_any, info
