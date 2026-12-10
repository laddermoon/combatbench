"""GraphHarness:motion graph 高层控制接入 mjlab_combat 环境。

每机器人独立:高层动作(2048 接入点)-> graph 指针(顺播/跳转+重锚定)
-> 10 帧参考窗(锚定变换)+ 历史本体观测(103d)-> dense tracker -> 29d 动作

锚定存储为 [nenv, 2](robot a/b),所有参考查询按 per-env 批处理。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "supermimic"
VENDOR = SM / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SM))
sys.path.insert(0, str(ROOT.parent))  # envs/g1
sys.path.insert(0, str(Path(__file__).parent))

LIB = ROOT / "skilluse/data/frame_library_v4"


def _shim_mjlab_compat():
    """mjlab 1.6 缺失 vendor supermimic 需要的 1.2 符号——仅推理路径用不到的补桩。"""
    import mjlab.utils.os as _os_utils
    if not hasattr(_os_utils, 'update_assets'):
        def update_assets(*a, **k):
            raise RuntimeError('update_assets shim: supermimic env construction not supported under mjlab 1.6')
        _os_utils.update_assets = update_assets


_shim_mjlab_compat()
TRACKED_BODIES = ('pelvis', 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
                  'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link',
                  'torso_link', 'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
                  'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link')
ANCHOR_IDX = 7  # torso_link
FUTURE = 10
HIST = 10
OBS_DIM = 103  # 97 proprio + 6 anchor ori

def yaw_quat_torch(yaw):
    half = yaw * 0.5
    q = torch.zeros(*yaw.shape, 4, device=yaw.device, dtype=yaw.dtype)
    q[..., 0] = torch.cos(half); q[..., 3] = torch.sin(half)
    return q

def quat_mul_torch(q1, q2):
    w1, x1, y1, z1 = q1.unbind(-1); w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2), dim=-1)

def quat_conj(q):
    out = q.clone(); out[..., 1:] = -out[..., 1:]
    return out

def quat_apply_torch(q, v):
    qv = q[..., 1:]
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (q[..., :1] * uv + uuv)

def yaw_of_quat_torch(q):
    return torch.atan2(2.0 * (q[..., 0]*q[..., 3] + q[..., 1]*q[..., 2]),
                       1.0 - 2.0 * (q[..., 2]**2 + q[..., 3]**2))

def rot_z(xy, yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((xy[..., 0]*c - xy[..., 1]*s, xy[..., 0]*s + xy[..., 1]*c), dim=-1)

def damage_step(dmg, rb):
    for attr in (f'damage_taken_{rb}_step',):
        v = getattr(dmg, attr, None)
        if v is not None:
            return v.squeeze(-1) if v.dim() > 1 else v
    return 0.0


def anchor_ori_feature(robot_quat, motion_quat):
    rotation = quat_mul_torch(quat_conj(robot_quat), motion_quat)
    rotation = rotation / rotation.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    ex = torch.tensor([1., 0., 0.], device=rotation.device).expand_as(rotation[..., :3])
    ey = torch.tensor([0., 1., 0.], device=rotation.device).expand_as(rotation[..., :3])
    x = quat_apply_torch(rotation, ex)
    y = quat_apply_torch(rotation, ey)
    # 上游为 stack((x,y),dim=-1).flatten(-2) -> 交错 [x0,y0,x1,y1,x2,y2]
    return torch.stack((x, y), dim=-1).flatten(-2)


class MotionGraphLibrary:
    """帧库(padded)+ [nenv,2] 锚定变换。查询按 (nenv, rb) 批处理。"""

    def __init__(self, manifest, num_envs, device):
        from src.tasks.supermimic.data.motion_library import MotionLibrary
        d0 = np.load(Path(manifest).parent / json.load(open(manifest))['clips'][0]['file'])
        joint_names = tuple(d0['joint_names'].tolist())
        self.lib = MotionLibrary(Path(manifest), joint_names, TRACKED_BODIES, device)
        self.num_envs = num_envs
        self.device = device
        self.xy_offset = torch.zeros(num_envs, 2, 2, device=device)  # [nenv, robot, xy]
        self.yaw = torch.zeros(num_envs, 2, device=device)           # [nenv, robot]

    def lengths(self):
        return self.lib.lengths

    def _transform(self, ref, rb):
        yaw, off = self.yaw[:, rb], self.xy_offset[:, rb]  # [B],[B,2]
        out = dict(ref)
        pos = ref['body_pos_w']
        shp = pos.shape
        flat = pos.reshape(shp[0], -1, 3)
        xy = rot_z(flat[..., :2], yaw[:, None]) + off[:, None, :]
        out['body_pos_w'] = torch.cat((xy, flat[..., 2:]), dim=-1).reshape(shp)
        quat = ref['body_quat_w']
        yq = yaw_quat_torch(yaw).view(-1, *([1] * (quat.dim() - 2)), 4).expand_as(quat)
        out['body_quat_w'] = quat_mul_torch(yq, quat)
        for key in ('body_lin_vel_w', 'body_ang_vel_w'):
            if key in ref:
                vel = ref[key]
                vshp = vel.shape
                vf = vel.reshape(vshp[0], -1, 3)
                vxy = rot_z(vf[..., :2], yaw[:, None])
                out[key] = torch.cat((vxy, vf[..., 2:]), dim=-1).reshape(vshp)
        return out

    def get_frame(self, motion_id, frame_id, rb):
        return self._transform(self.lib.get_frame(motion_id, frame_id), rb)

    def get_future(self, motion_id, frame_id, rb, horizon=FUTURE):
        return self._transform(self.lib.get_future(motion_id, frame_id, horizon), rb)

    def anchor_at_jump(self, env_ids, rb, motion_ids, frame_ids, robot_xy, robot_yaw):
        ref = self.lib.get_frame(motion_ids, frame_ids)
        fpos = ref['body_pos_w'][:, 0, :]
        fyaw = yaw_of_quat_torch(ref['body_quat_w'][:, 0, :])
        yaw_new = robot_yaw - fyaw
        xy_rot = rot_z(fpos[:, :2], yaw_new)
        self.yaw[env_ids, rb] = yaw_new
        self.xy_offset[env_ids, rb] = robot_xy - xy_rot


class GraphHarness:
    def __init__(self, num_envs, device='cuda:0', checkpoint=None,
                 padded_manifest=None, seed=0, auto_reset=False, lib=None,
                 render_mode=None):
        from mjlab_combat import make_g1_combat_env
        sys.path.insert(0, str(SM / 'scripts'))
        from eval_cpose import load_actor, make_policy
        from sm_port.metadata import robot_metadata
        from sm_port.patches import apply_patches
        import src.tasks.supermimic.models.kinematics as sm_kinematics
        apply_patches(proprio97=True, env='cb')
        sm_kinematics.robot_metadata = robot_metadata

        self.device = device
        self.num_envs = num_envs
        checkpoint = checkpoint or SM / 'runs/full86_warmstart/policy_best.pt'
        self.actor, saved = load_actor(checkpoint, device)
        self.policy = make_policy(self.actor, 'dense')

        libdir = Path(lib) if lib else LIB
        self.libdir = libdir
        padded_manifest = padded_manifest or (libdir / 'padded_clips/manifest.json')
        if not Path(padded_manifest).exists():
            from measure_transition_costs import build_padded_manifest
            build_padded_manifest(LIB / 'padded_clips')
        self.graph_lib = MotionGraphLibrary(padded_manifest, num_envs, device)
        self.env = make_g1_combat_env(num_envs=num_envs, device=device, seed=seed, auto_reset=auto_reset,
                                      render_mode=render_mode)
        self.render_hook = None

        n = num_envs
        self.motion_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(n, 2, dtype=torch.long, device=device)

        owners = json.load(open(libdir / 'frame_owners.json'))
        self.entry_fids = np.load(libdir / 'entry_frames.npy')
        self.e_motion = torch.as_tensor([owners[int(f)]['clip_idx'] for f in self.entry_fids], dtype=torch.long, device=device)
        self.e_frame = torch.as_tensor([owners[int(f)]['t'] for f in self.entry_fids], dtype=torch.long, device=device)
        self.entry_cats = [owners[int(f)]['cat'] for f in self.entry_fids]
        cats_sorted = sorted(set(self.entry_cats))
        self.cat_index = {c: i for i, c in enumerate(cats_sorted)}
        self.n_cats = len(cats_sorted)
        e_cat_idx = [self.cat_index[c] for c in self.entry_cats]
        self.e_cat = torch.as_tensor(e_cat_idx, dtype=torch.long, device=device)

        # fid -> entry 映射(顺播判定)
        fid_to_eidx = {int(f): k for k, f in enumerate(self.entry_fids)}
        cont = np.full(len(self.entry_fids), -1, dtype=np.int64)
        for k, f in enumerate(self.entry_fids):
            nxt = fid_to_eidx.get(int(f) + 1, -1)
            if nxt >= 0 and owners[int(self.entry_fids[nxt])]['clip_idx'] == owners[int(f)]['clip_idx']:
                cont[k] = nxt
        self.cont_of = torch.as_tensor(cont, dtype=torch.long, device=device)
        # (motion,frame) -> entry idx 哈希 + 向量化 lookup 表
        self._mf_to_entry = {(int(self.e_motion[k]), int(self.e_frame[k])): k for k in range(len(self.entry_fids))}
        n_motions = int(self.e_motion.max().item()) + 1
        maxlen = int(max(self.graph_lib.lengths()).item()) + 1
        lut = torch.full((n_motions, maxlen + 1), -1, dtype=torch.long, device=device)
        lut[self.e_motion, self.e_frame] = torch.arange(len(self.entry_fids), device=device)
        self.mf_lut = lut

        self.history = torch.zeros(n, 2, HIST, OBS_DIM, device=device)
        self._torso_idx = {}

        # ---- macro 锚点表(stride-5 时间抽象) ----
        ainfo_path = libdir / 'anchor_info.json'
        if ainfo_path.exists():
            ainfo = json.load(open(ainfo_path))
            self.macro_len = ainfo['stride']
            self.a_motion = torch.as_tensor([a['clip'] for a in ainfo['anchors']], dtype=torch.long, device=device)
            self.a_frame = torch.as_tensor([a['t'] for a in ainfo['anchors']], dtype=torch.long, device=device)
            self.a_cont_of = torch.as_tensor(ainfo['continuation'], dtype=torch.long, device=device)
            self.a_cats = [a['cat'] for a in ainfo['anchors']]
            self.a_cat = torch.as_tensor([self.cat_index[c] for c in self.a_cats], dtype=torch.long, device=device)
            self.n_anchors = len(self.a_cats)
            # (motion,frame) -> anchor idx lookup
            alut = torch.full_like(self.mf_lut, -1)
            alut[self.a_motion, self.a_frame] = torch.arange(self.n_anchors, device=device)
            self.a_lut = alut
            idles = [k for k, c in enumerate(self.a_cats) if c == 'idle']
            if idles:
                self.a_idle = idles[0]
            else:
                nonmirror = [k for k, c in enumerate(self.a_cats) if 'mirror' not in c]
                self.a_idle = nonmirror[0] if nonmirror else 0
        else:
            self.n_anchors = 0

    def _robot_state(self, which):
        ent = self.env.scene[which]
        pos = ent.data.body_link_pos_w[:, 0, :]
        quat = ent.data.body_link_quat_w[:, 0, :]
        if which not in self._torso_idx:
            self._torso_idx[which] = ent.body_names.index('torso_link')
        torso_quat = ent.data.body_link_quat_w[:, self._torso_idx[which], :]
        return pos[:, :2], yaw_of_quat_torch(quat), torso_quat

    def _jump(self, env_ids, rb, entries):
        m = self.e_motion[entries]
        f = self.e_frame[entries]
        which = 'robot_a' if rb == 0 else 'robot_b'
        xy, yaw, _ = self._robot_state(which)
        self.graph_lib.anchor_at_jump(env_ids, rb, m, f, xy[env_ids], yaw[env_ids])
        self.motion_id[env_ids, rb] = m
        self.frame_id[env_ids, rb] = f

    def reset(self):
        obs, _ = self.env.reset()
        self._last_obs = obs
        n = self.num_envs
        idle_entries = [k for k, c in enumerate(self.entry_cats) if c == 'idle']
        if idle_entries:
            self.idle_entry = idle_entries[0]
        else:
            nm = [k for k, c in enumerate(self.entry_cats) if 'mirror' not in c]
            self.idle_entry = nm[0] if nm else 0
        e0 = torch.full((n,), self.idle_entry, dtype=torch.long, device=self.device)
        allids = torch.arange(n, device=self.device)
        for rb in (0, 1):
            self._jump(allids, rb, e0)
        cur = self._make_obs()
        self.history[:] = cur[:, :, None, :].expand(-1, -1, HIST, -1).clone()
        return obs

    def reset_envs(self, env_ids):
        """auto_reset 后修复指定 env 的图状态:重锚定到 idle + 重置历史。"""
        n = len(env_ids)
        if n == 0:
            return
        e0 = torch.full((n,), self.idle_entry, dtype=torch.long, device=self.device)
        for rb in (0, 1):
            self._jump(env_ids, rb, e0)
        cur = self._make_obs()
        self.history[env_ids] = cur[env_ids][:, :, None, :].expand(-1, -1, HIST, -1).clone()

    def _make_obs(self):
        obs_a = self._last_obs['actor_a'][:, :97]
        obs_b = self._last_obs['actor_b'][:, :97]
        outs = []
        for rb, (which, obsx) in enumerate((('robot_a', obs_a), ('robot_b', obs_b))):
            ref = self.graph_lib.get_frame(self.motion_id[:, rb], self.frame_id[:, rb], rb)
            _, _, torso_q = self._robot_state(which)
            ori6 = anchor_ori_feature(torso_q, ref['body_quat_w'][:, ANCHOR_IDX, :])
            outs.append(torch.cat((obsx, ori6), dim=-1))
        return torch.stack(outs, dim=1)

    def current_entries(self, rb):
        idx = self.mf_lut[self.motion_id[:, rb], self.frame_id[:, rb]]
        return idx.clamp(min=0)

    def step(self, entries_a, entries_b):
        """高层动作语义:选择下一步参考窗的起点 entry。

        时序对齐(与 supermimic 训练一致):本步参考窗从当前指针开始(机器人
        当前帧),物理步进后指针才推进——顺播 = 指针 +1(自然对齐),
        跳转 = 重锚定并覆写指针。
        """
        n = self.num_envs
        dev = self.device
        allids = torch.arange(n, device=dev)
        # 1) 用当前指针对齐的参考窗计算动作
        actions = torch.zeros(n, 2, 29, device=dev)
        for rb in (0, 1):
            ref = self.graph_lib.get_future(self.motion_id[:, rb], self.frame_id[:, rb], rb)
            actions[:, rb] = self.policy(self.history[:, rb], ref)
        # 2) 物理步进
        joint_action = torch.cat((actions[:, 0], actions[:, 1]), dim=-1)
        obs, reward, terminated, time_out, extras = self.env.step(joint_action)
        self._last_obs = obs
        # 3) 应用高层决策:顺播推进 / 跳转重锚定
        for rb, entries in ((0, entries_a), (1, entries_b)):
            cur = self.current_entries(rb)
            cont = self.cont_of[cur]
            is_cont = (cont >= 0) & (entries == cont.clamp(min=0))
            jump_ids = allids[~is_cont]
            if len(jump_ids):
                self._jump(jump_ids, rb, entries[~is_cont])
            adv = allids[is_cont]
            if len(adv):
                self.frame_id[adv, rb] += 1
        # 4) 更新观测历史
        cur = self._make_obs()
        self.history = torch.roll(self.history, -1, dims=2)
        self.history[:, :, -1] = cur
        return obs, reward, terminated, time_out, extras

    def cat_onehot(self, rb):
        """当前帧类别 onehot [nenv, n_cats]"""
        cur = self.current_entries(rb)
        cats = self.e_cat[cur]
        return torch.nn.functional.one_hot(cats, self.n_cats).float()

    # ================= macro(stride-5)高层接口 =================

    def reset_macro(self):
        """初始化 macro 状态:全部锚定到 idle 锚点。"""
        n = self.num_envs
        allids = torch.arange(n, device=self.device)
        e0 = torch.full((n,), self.a_idle, dtype=torch.long, device=self.device)
        for rb in (0, 1):
            self._jump_anchor(allids, rb, e0)
        cur = self._make_obs()
        self.history[:] = cur[:, :, None, :].expand(-1, -1, HIST, -1).clone()

    def _jump_anchor(self, env_ids, rb, anchors):
        m = self.a_motion[anchors]
        f = self.a_frame[anchors]
        which = 'robot_a' if rb == 0 else 'robot_b'
        xy, yaw, _ = self._robot_state(which)
        self.graph_lib.anchor_at_jump(env_ids, rb, m, f, xy[env_ids], yaw[env_ids])
        self.motion_id[env_ids, rb] = m
        self.frame_id[env_ids, rb] = f

    def current_anchors(self, rb):
        return self.a_lut[self.motion_id[:, rb], self.frame_id[:, rb]].clamp(min=0)

    def reset_envs_macro(self, env_ids):
        if len(env_ids) == 0:
            return
        e0 = torch.full((len(env_ids),), self.a_idle, dtype=torch.long, device=self.device)
        for rb in (0, 1):
            self._jump_anchor(env_ids, rb, e0)
        cur = self._make_obs()
        self.history[env_ids] = cur[env_ids][:, :, None, :].expand(-1, -1, HIST, -1).clone()

    def pair_distance(self):
        """双机器人 torso xy 距离 [nenv]"""
        xa, _, _ = self._robot_state('robot_a')
        xb, _, _ = self._robot_state('robot_b')
        return (xa - xb).norm(dim=-1)

    def cat_onehot_macro(self, rb):
        cur = self.current_anchors(rb)
        return torch.nn.functional.one_hot(self.a_cat[cur], self.n_cats).float()

    def macro_step(self, anchors_a, anchors_b):
        """执行一个 macro 决策(macro_len 个控制步)。

        边界处:选中 continuation 锚点=无缝顺播;其他=跳转+重锚定。
        返回 (obs, reward_sum, done, infos):reward 按控制步求和,done 为 macro 内是否终止。
        """
        n = self.num_envs
        dev = self.device
        allids = torch.arange(n, device=dev)
        # 1) macro 边界决策
        for rb, anchors in ((0, anchors_a), (1, anchors_b)):
            cur = self.current_anchors(rb)
            cont = self.a_cont_of[cur]
            is_cont = (cont >= 0) & (anchors == cont.clamp(min=0))
            jump_ids = allids[~is_cont]
            if len(jump_ids):
                self._jump_anchor(jump_ids, rb, anchors[~is_cont])
            # 顺播的指针不动——macro 内逐帧推进天然经过;但注意顺播语义:
            # continuation 锚点 = +5 帧处,而当前指针在上一 macro 末帧(= 该锚点帧)
            # 无需额外操作——指针已在正确位置
        # 2) macro_len 控制步
        rew_sum = torch.zeros(n, device=dev)
        done_any = torch.zeros(n, dtype=torch.bool, device=dev)
        dmg = self.env.scene['combat_damage']
        dmg_a_sum = torch.zeros(n, device=dev)  # robot_a 受到的伤害
        dmg_b_sum = torch.zeros(n, device=dev)  # robot_b 受到的伤害(a 输出)
        for _ in range(self.macro_len):
            actions = torch.zeros(n, 2, 29, device=dev)
            for rb in (0, 1):
                ref = self.graph_lib.get_future(self.motion_id[:, rb], self.frame_id[:, rb], rb)
                actions[:, rb] = self.policy(self.history[:, rb], ref)
            joint_action = torch.cat((actions[:, 0], actions[:, 1]), dim=-1)
            obs, reward, terminated, time_out, extras = self.env.step(joint_action)
            self._last_obs = obs
            if self.render_hook is not None:
                self.render_hook()
            rew_sum += reward
            dmg_a_sum += damage_step(dmg, 'a')
            dmg_b_sum += damage_step(dmg, 'b')
            done_any |= (terminated | time_out).bool()
            # 指针逐帧推进(不超过 clip 末——padding 物理上可播,且 clip 末锚点跳走是高层职责)
            lengths = self.graph_lib.lengths()
            for rb in (0, 1):
                nf = self.frame_id[:, rb] + 1
                maxlen = lengths[self.motion_id[:, rb]] - 1
                self.frame_id[:, rb] = torch.minimum(nf, maxlen)
            cur = self._make_obs()
            self.history = torch.roll(self.history, -1, dims=2)
            self.history[:, :, -1] = cur
        done = done_any
        return self._last_obs, rew_sum, done, {'dmg_dealt': dmg_b_sum, 'dmg_taken': dmg_a_sum}

