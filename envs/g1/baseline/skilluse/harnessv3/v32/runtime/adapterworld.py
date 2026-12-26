"""v32 SkillAdapter 世界:攻击原子单元的训练环境(V32AdapterSpec 实现)。

相对靶子世界的协议增量(全部来自 spec,无自由发挥):
  - 剪辑表 = rs movement(8)+ 单个攻击 clip;动作 = 移动锚点 ∪ 攻击 entry 锚点
  - atom 状态机:进入 [s,e] 锁定(忽略策略输出),帧 e 所在 macro 结算峰值
  - 连续回合制:倒地不终止,原地站立重置+1m 分离;截断 U{150,300} macro
    延迟到 atom 外
  - 命中计分:窗口内 strike 组 × 目标层接触(>10N)定价取单次峰值
  - 对手 = 冻结靶子池(16 单元混合池,每 env 每回合均匀指派),
    低层恒 supermimic(参照系独立性)
  - shaping:±90° 豁免带面向 + 距离 + P_idle + 自身倒地;挥空不罚
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from .cliplib import ClipLibrary, ANCHOR_STRIDE
from .contacts import StrikeContacts
from .quatmath import yaw_of_quat
from .strike import ATTACK_CLIPS, GROUP_NAMES, group_tier_values

sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1')
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/trackers')
from mjlab_combat import make_g1_combat_env_cfg  # noqa: E402
from tracker_base import (  # noqa: E402
    HarnessActionSpec, RawRefWindow, make_tracker, scan_tracker_adapters,
    rot_z, validate_body_requirements,
)
from .world import MACRO_LEN  # noqa: E402

# 协议固定量(V32AdapterSpec §5/§7,入指纹)
W_FACE = 0.05
W_DIST = 0.02
D_FREE = 0.85
W_FS = 0.5
R_DOWN = 20.0
P_IDLE = 0.02
P_IDLE_DIST = 1.0
SEP_MIN = 1.0
EXEMPT_HALF = 1.5707963267948966  # ±90° 豁免带(弧度)
TRUNC_MIN_MACRO = 150
TRUNC_MAX_MACRO = 300

MOVE_SUBTYPES = ('stance', 'sidestep', 'turn', 'advance', 'retreat', 'bounce')


def movement_clip_names(libdir: str | Path, stance: str) -> list[str]:
    """adapter 剪辑表的移动部分:本架移动 clip(不含防守——防守垄断于 Defender)。"""
    meta = json.loads((Path(libdir) / 'clips_meta.json').read_text())
    return [m['name'] for m in meta
            if m['stance'] == stance and m['subtype'] in MOVE_SUBTYPES]


def load_library_multi(entries: list[dict], device: str) -> ClipLibrary:
    """多源剪辑表装载:entries = [{name, npz, n_anchor}],绕过单库目录约束。

    ClipLibrary 的单 libdir 假设服务靶子场景;adapter 剪辑表跨库
    (移动 clip 在 base_library,攻击 clip 在 attack_clips),此处显式组装。
    """
    import numpy as np
    lib = ClipLibrary.__new__(ClipLibrary)
    lib.device = device
    lib.clip_names = [e['name'] for e in entries]
    lib.n_clips = len(entries)
    jp_list, jv_list, bp_list, bq_list, blv_list, bav_list, lengths = [], [], [], [], [], [], []
    body_names = None
    for e in entries:
        z = np.load(e['npz'])
        jp_list.append(torch.as_tensor(np.array(z['joint_pos']), dtype=torch.float32))
        jv_list.append(torch.as_tensor(np.array(z['joint_vel']), dtype=torch.float32))
        bp_list.append(torch.as_tensor(np.array(z['body_pos_w']), dtype=torch.float32))
        bq_list.append(torch.as_tensor(np.array(z['body_quat_w']), dtype=torch.float32))
        blv_list.append(torch.as_tensor(np.array(z['body_lin_vel_w']), dtype=torch.float32))
        bav_list.append(torch.as_tensor(np.array(z['body_ang_vel_w']), dtype=torch.float32))
        if body_names is None:
            body_names = tuple(str(b) for b in z['body_names'])
        lengths.append(int(z['joint_pos'].shape[0]))
    lib.body_names = body_names
    lib.lengths = torch.as_tensor(lengths, dtype=torch.long, device=device)
    max_t = max(lengths)
    nb = bp_list[0].shape[1]
    lib.joint_pos = torch.zeros(lib.n_clips, max_t, 29, device=device)
    lib.joint_vel = torch.zeros(lib.n_clips, max_t, 29, device=device)
    lib.body_pos_w = torch.zeros(lib.n_clips, max_t, nb, 3, device=device)
    lib.body_quat_w = torch.zeros(lib.n_clips, max_t, nb, 4, device=device)
    lib.body_quat_w[:, :, :, 0] = 1.0
    lib.body_lin_vel_w = torch.zeros(lib.n_clips, max_t, nb, 3, device=device)
    lib.body_ang_vel_w = torch.zeros(lib.n_clips, max_t, nb, 3, device=device)
    for i in range(lib.n_clips):
        t = lengths[i]
        lib.joint_pos[i, :t] = jp_list[i].to(device)
        lib.joint_vel[i, :t] = jv_list[i].to(device)
        lib.body_pos_w[i, :t] = bp_list[i].to(device)
        lib.body_quat_w[i, :t] = bq_list[i].to(device)
        lib.body_lin_vel_w[i, :t] = blv_list[i].to(device)
        lib.body_ang_vel_w[i, :t] = bav_list[i].to(device)
    lib.clip_n_anchor = torch.as_tensor([e['n_anchor'] for e in entries],
                                        dtype=torch.long, device=device)
    offsets = [0]
    for n in lib.clip_n_anchor.tolist()[:-1]:
        offsets.append(offsets[-1] + n)
    lib.clip_anchor_offset = torch.as_tensor(offsets, dtype=torch.long, device=device)
    lib.n_anchors = int(lib.clip_n_anchor.sum().item())
    a_clip, a_frame, a_cont = [], [], []
    for ci in range(lib.n_clips):
        na = int(lib.clip_n_anchor[ci])
        base = int(lib.clip_anchor_offset[ci])
        for ai in range(na):
            a_clip.append(ci)
            a_frame.append(ai * ANCHOR_STRIDE)
            a_cont.append(base + ai + 1 if ai + 1 < na else -1)
    lib.anchor_clip = torch.as_tensor(a_clip, dtype=torch.long, device=device)
    lib.anchor_frame = torch.as_tensor(a_frame, dtype=torch.long, device=device)
    lib.anchor_cont = torch.as_tensor(a_cont, dtype=torch.long, device=device)
    return lib


class AdapterWorld:
    """SkillAdapter 训练世界。learner = robot_a(攻击方),对手 = robot_b(冻结靶子)。"""

    def __init__(self, num_envs: int, device: str = 'cuda:0', seed: int = 0,
                 base_libdir: str | Path = None, attack_dir: str | Path = None,
                 attack_clip: str = 'accad_m2ma_punches_e2_jab_right',
                 stance: str = 'rs',
                 tracker: str = 'supermimic', tracker_ckpt: str | None = None,
                 target_pool: list[dict] | None = None,
                 fall_height: float = 0.45, episode_length_s: float = 32.0,
                 render_mode: str | None = None):
        assert attack_clip in ATTACK_CLIPS, f'未知攻击 clip: {attack_clip}'
        assert stance == 'rs', 'phase 1 攻击技能右架专属(协议)'
        self.num_envs = num_envs
        self.device = device
        self.fall_height = float(fall_height)
        n = num_envs

        # ---------- learner 剪辑表:rs movement(8)+ 攻击 clip ----------
        base_libdir = Path(base_libdir)
        attack_dir = Path(attack_dir)
        meta = {m['name']: m for m in json.loads((base_libdir / 'clips_meta.json').read_text())}
        move_names = movement_clip_names(base_libdir, stance)
        entries = [{'name': nm, 'npz': base_libdir / 'padded_clips' / f'{nm}.npz',
                    'n_anchor': int(meta[nm]['n_anchor'])} for nm in move_names]
        aspec = ATTACK_CLIPS[attack_clip]
        ann = json.loads((attack_dir / 'atom_annotations_excerpt.json').read_text())
        a = ann[attack_clip]
        L = a['skill_end'] - a['skill_start'] + 1
        entries.append({'name': attack_clip,
                        'npz': attack_dir / 'padded_clips' / f'{attack_clip}.npz',
                        'n_anchor': (L - 1) // ANCHOR_STRIDE + 1})
        self.lib = load_library_multi(entries, device)
        self.attack_clip_id = self.lib.n_clips - 1
        self.atom_s, self.atom_e = aspec['atom_window']

        # ---------- 合法动作集:移动锚点 ∪ 攻击 entry 锚点(压缩索引) ----------
        # entry 锚点 = 帧 ≤ s 的攻击锚点(spec §3:interior/post 不作为动作暴露)
        legal = []
        for ci in range(self.lib.n_clips):
            base = int(self.lib.clip_anchor_offset[ci])
            na = int(self.lib.clip_n_anchor[ci])
            if ci != self.attack_clip_id:
                legal.extend(range(base, base + na))
            else:
                legal.extend(base + k for k in range(na) if k * ANCHOR_STRIDE <= self.atom_s)
        self.legal_anchors = torch.as_tensor(legal, dtype=torch.long, device=device)
        self.n_actions = len(legal)

        # 攻击组定价向量:(6 组 × 4 层)已乘部位权重;非本 clip 组的价值置零
        gtv = group_tier_values()
        val = torch.zeros(6, 4, device=device)
        for gi, g in enumerate(GROUP_NAMES):
            if g in aspec['strike_groups']:
                val[gi] = torch.as_tensor(gtv[g], device=device)
        self.hit_values = val  # (6,4)

        # ---------- 对手库:rs/ls 全半库堆叠 [2, n_clips_opp, ...](位置对齐已验证) ----------
        from .cliplib import stance_clip_names
        opp_libs = []
        for st in ('rs', 'ls'):
            names = stance_clip_names(base_libdir, st)
            opp_libs.append(ClipLibrary(base_libdir, names, device))
        self.opp_n_clips = opp_libs[0].n_clips
        assert opp_libs[0].n_anchors == opp_libs[1].n_anchors, 'rs/ls 锚点表须位置对齐'
        max_t_opp = max(int(opp_libs[0].joint_pos.shape[1]), int(opp_libs[1].joint_pos.shape[1]))
        if int(opp_libs[0].joint_pos.shape[1]) != int(opp_libs[1].joint_pos.shape[1]):
            raise RuntimeError('rs/ls padded 帧长不一致——镜像假设破裂')
        self.opp_joint_pos = torch.stack([opp_libs[0].joint_pos, opp_libs[1].joint_pos])
        self.opp_ref = opp_libs  # 保留引用(ref_window 用)
        self.opp_anchor_clip = opp_libs[0].anchor_clip
        self.opp_anchor_frame = opp_libs[0].anchor_frame
        self.opp_anchor_cont = opp_libs[0].anchor_cont
        self.opp_clip_anchor_offset = opp_libs[0].clip_anchor_offset
        self.opp_clip_n_anchor = opp_libs[0].clip_n_anchor
        opp_meta = meta
        self.opp_idle_anchor = int(opp_libs[0].clip_anchor_offset[
            next(i for i, nm in enumerate(opp_libs[0].clip_names)
                 if opp_meta[nm].get('subtype') == 'stance')].item())
        # learner idle 锚点
        self.idle_anchor = int(self.lib.clip_anchor_offset[
            next(i for i, nm in enumerate(self.lib.clip_names)
                 if meta.get(nm, {}).get('subtype') == 'stance')].item())

        # ---------- mjlab 物理世界:无 fall 终止(连续回合),ko/timeout 全删 ----------
        cfg = make_g1_combat_env_cfg(num_envs=num_envs, seed=seed, auto_reset=True)
        cfg.episode_length_s = episode_length_s  # 仅 obs time_norm 分母
        for k in ('ko', 'round_timeout'):
            if k in cfg.terminations:
                del cfg.terminations[k]
        from mjlab.managers.termination_manager import TerminationTermCfg
        # per-env 随机截断(控制步)= U{150,300}macro × 5;锁定时顺延
        self.trunc_T = torch.randint(TRUNC_MIN_MACRO * MACRO_LEN, TRUNC_MAX_MACRO * MACRO_LEN + 1,
                                     (num_envs,), device=device)
        self.atom_locked = torch.zeros(num_envs, dtype=torch.bool, device=device)

        def random_truncation(env, _self=self) -> torch.Tensor:
            over = env.episode_length_buf >= _self.trunc_T
            return over & ~_self.atom_locked
        cfg.terminations['random_trunc'] = TerminationTermCfg(func=random_truncation, time_out=True)
        from mjlab.envs import ManagerBasedRlEnv
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
        self.contacts = StrikeContacts(self.env, device)

        # ---------- tracker:learner 被测 T,对手恒 supermimic ----------
        scan_tracker_adapters()
        ent = self.env.scene['robot_a']
        term = self.env.action_manager.get_term('robot_a_joint_pos')
        target_names = tuple(term.target_names)
        sc = term.scale
        scale = (sc[0] if torch.is_tensor(sc) and sc.dim() > 0
                 else torch.full((len(target_names),), float(sc))).to(device).float()
        ent_djp = ent.data.default_joint_pos[0].to(device).float()
        ent_idx = [list(ent.joint_names).index(j) for j in target_names]
        djp = ent_djp[torch.as_tensor(ent_idx, device=device)]
        assert tuple(ent.joint_names) == target_names
        import numpy as np
        z0 = np.load(entries[0]['npz'])
        lib_joint_names = tuple(str(j) for j in z0['joint_names'])
        action_spec = HarnessActionSpec(
            joint_names_entity=target_names, joint_names_library=lib_joint_names,
            default_joint_pos=djp, action_scale=scale)
        self.tracker = make_tracker(tracker, tracker_ckpt, device, num_envs, action_spec)
        self.tracker_opp = make_tracker('supermimic', None, device, num_envs, action_spec)
        validate_body_requirements(self.tracker, self.lib.body_names)
        # 库关节序→实体关节序排列(站立重置写回用;名字集必须一致)
        assert set(lib_joint_names) == set(target_names), '库与实体关节名集不一致'
        self._lib_to_ent = torch.as_tensor(
            [list(target_names).index(j) for j in lib_joint_names], device=device)

        # ---------- 播放/锚定状态 ----------
        self.anchor_yaw = torch.zeros(n, 2, device=device)
        self.anchor_xy = torch.zeros(n, 2, 2, device=device)
        self.motion_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        # 对手 stance per env(0=rs,1=ls),回合开始重抽
        self.opp_stance = torch.zeros(n, dtype=torch.long, device=device)

        # ---------- atom 记账 ----------
        self.peak_value = torch.zeros(n, device=device)  # 本次执行峰值(未结算)

        # ---------- 对手(冻结靶子池):target_pool = [{name, actor_sd, stance}] ----------
        self.target_pool = target_pool or []
        self.opp_target_idx = torch.zeros(n, dtype=torch.long, device=device)

        self._last_obs = None
        self.diag_hook = None  # 诊断钩子(world)->None,每控制步触发(默认关)

    # ---------- 基础量 ----------
    def _root_xy_yaw(self, rb: int):
        ent = self.env.scene['robot_a' if rb == 0 else 'robot_b']
        return ent.data.root_link_pos_w[:, :2], yaw_of_quat(ent.data.root_link_quat_w)

    # ---------- 锚定 ----------
    def _reanchor(self, env_ids: torch.Tensor, rb: int):
        xy, yaw = self._root_xy_yaw(rb)
        if rb == 0:
            mid = self.motion_id[env_ids, rb]
            fid = self.frame_id[env_ids, rb]
            ref_p = self.lib.body_pos_w[mid, fid, 0]
            ref_q = self.lib.body_quat_w[mid, fid, 0]
        else:
            st = self.opp_stance[env_ids]
            mid = self.motion_id[env_ids, rb]
            fid = self.frame_id[env_ids, rb]
            lib = self.opp_ref[0]
            ref_p = torch.zeros(len(env_ids), 3, device=self.device)
            ref_q = torch.zeros(len(env_ids), 4, device=self.device)
            for svi in (0, 1):
                m = st == svi
                if bool(m.any()):
                    ref_p[m] = self.opp_ref[svi].body_pos_w[mid[m], fid[m], 0]
                    ref_q[m] = self.opp_ref[svi].body_quat_w[mid[m], fid[m], 0]
        from .quatmath import yaw_of_quat as yoq
        ref_yaw = yoq(ref_q)
        yaw_new = yaw[env_ids] - ref_yaw
        xy_rot = rot_z(ref_p[:, :2], yaw_new)
        self.anchor_yaw[env_ids, rb] = yaw_new
        self.anchor_xy[env_ids, rb] = xy[env_ids] - xy_rot

    # ---------- 播放 ----------
    def reset_playback(self, env_ids: torch.Tensor):
        self.motion_id[env_ids, 0] = self.lib.anchor_clip[self.idle_anchor]
        self.frame_id[env_ids, 0] = self.lib.anchor_frame[self.idle_anchor]
        self._reanchor(env_ids, 0)
        self.motion_id[env_ids, 1] = self.opp_anchor_clip[self.opp_idle_anchor]
        self.frame_id[env_ids, 1] = self.opp_anchor_frame[self.opp_idle_anchor]
        self._reanchor(env_ids, 1)
        self.tracker.reset(env_ids)
        self.tracker_opp.reset(env_ids)
        self.peak_value[env_ids] = 0.0
        self.atom_locked[env_ids] = False

    def resample_opponents(self, env_ids: torch.Tensor):
        """回合开始:均匀指派靶子并确定其 stance 库。"""
        if self.target_pool:
            self.opp_target_idx[env_ids] = torch.randint(
                0, len(self.target_pool), (len(env_ids),), device=self.device)
            st = torch.as_tensor([t['stance_id'] for t in self.target_pool],
                                 dtype=torch.long, device=self.device)
            self.opp_stance[env_ids] = st[self.opp_target_idx[env_ids]]

    def reset(self):
        obs, _ = self.env.reset()
        self._last_obs = obs
        ids = torch.arange(self.num_envs, device=self.device)
        self.resample_opponents(ids)
        self.reset_playback(ids)
        return self.obs(0)

    # ---------- 决策 ----------
    def _jump_decisions_learner(self, actions: torch.Tensor):
        """learner macro 边界:锁定 env 忽略输出(强制顺播);动作是压缩索引,
        经 legal_anchors 映射到平铺锚点。跳入攻击 entry = 新执行开始(峰值清零)。"""
        flat = self.legal_anchors[actions]
        cur_anchor = self.lib.anchor_index(self.motion_id[:, 0], self.frame_id[:, 0])
        cont = self.lib.anchor_cont[cur_anchor]
        jump = (flat != cont) & ~self.atom_locked
        if bool(jump.any()):
            ids = jump.nonzero(as_tuple=False).squeeze(-1)
            tgt_clip = self.lib.anchor_clip[flat[ids]]
            self.motion_id[ids, 0] = tgt_clip
            self.frame_id[ids, 0] = self.lib.anchor_frame[flat[ids]]
            self._reanchor(ids, 0)
            # 跳入攻击 clip entry → 执行开始,峰值清零(中断的前次执行作废,无结算)
            started = ids[tgt_clip == self.attack_clip_id]
            if len(started):
                self.peak_value[started] = 0.0

    def _jump_decisions_opponent(self, actions: torch.Tensor):
        cur_anchor = (self.opp_clip_anchor_offset[self.motion_id[:, 1]]
                      + self.frame_id[:, 1] // ANCHOR_STRIDE)
        cont = self.opp_anchor_cont[cur_anchor]
        jump = actions != cont
        if bool(jump.any()):
            ids = jump.nonzero(as_tuple=False).squeeze(-1)
            self.motion_id[ids, 1] = self.opp_anchor_clip[actions[ids]]
            self.frame_id[ids, 1] = self.opp_anchor_frame[actions[ids]]
            self._reanchor(ids, 1)

    def _ref_window(self, rb: int) -> RawRefWindow:
        if rb == 0:
            frames = self.lib.ref_window(self.motion_id[:, 0], self.frame_id[:, 0],
                                         self.tracker.ref_spec.offsets,
                                         self.anchor_yaw[:, 0], self.anchor_xy[:, 0])
        else:
            # 对手:per-env stance 库 gather。两库结构对齐,逐库掩码合成。
            mid = self.motion_id[:, 1]
            fid = self.frame_id[:, 1]
            st = self.opp_stance
            frames = None
            for svi in (0, 1):
                m = st == svi
                if not bool(m.any()):
                    continue
                part = self.opp_ref[svi].ref_window(mid[m], fid[m],
                                                    self.tracker_opp.ref_spec.offsets,
                                                    self.anchor_yaw[m, 1], self.anchor_xy[m, 1])
                if frames is None:
                    frames = {k: torch.zeros((len(mid),) + tuple(v.shape[1:]),
                                             device=self.device) for k, v in part.items()}
                for k in frames:
                    frames[k][m] = part[k]
        return RawRefWindow(frames=frames, anchor_yaw=self.anchor_yaw[:, rb],
                            anchor_xy=self.anchor_xy[:, rb], body_names=self.lib.body_names)

    # ---------- 观测 ----------
    def obs(self, rb: int) -> torch.Tensor:
        key = 'actor_a' if rb == 0 else 'actor_b'
        base = self._last_obs[key]
        if rb == 0:
            ref_jpos = self.lib.joint_pos[self.motion_id[:, 0], self.frame_id[:, 0]]
        else:
            st = self.opp_stance
            mid = self.motion_id[:, 1]
            fid = self.frame_id[:, 1]
            ref_jpos = self.opp_joint_pos[st, mid, fid]
        return torch.cat((base, ref_jpos), dim=-1)

    # ----------  shaping 量 ----------
    def _face_theta_exempt(self) -> torch.Tensor:
        """±90° 豁免带偏离量:带内为零(站位几何不由 shaping 预设)。"""
        ea, eb = self.env.scene['robot_a'], self.env.scene['robot_b']
        xy_a = ea.data.root_link_pos_w[:, :2]
        xy_b = eb.data.root_link_pos_w[:, :2]
        yaw_a = yaw_of_quat(ea.data.root_link_quat_w)
        d = xy_b - xy_a
        yaw_to = torch.atan2(d[:, 1], d[:, 0])
        diff = yaw_to - yaw_a
        raw = torch.abs(torch.atan2(torch.sin(diff), torch.cos(diff)))
        return torch.clamp(raw - EXEMPT_HALF, min=0.0)

    def _dist(self) -> torch.Tensor:
        ea, eb = self.env.scene['robot_a'], self.env.scene['robot_b']
        return torch.linalg.norm(
            ea.data.root_link_pos_w[:, :2] - eb.data.root_link_pos_w[:, :2], dim=-1)

    # ---------- 站立重置(spec §7:倒地不终止,原地站立+1m 分离) ----------
    def _standing_reset(self, env_ids: torch.Tensor, rb: int):
        """倒地者:于倒地点恢复站立、面向对手、idle 零速度、播放归 idle。"""
        if len(env_ids) == 0:
            return
        ent = self.env.scene['robot_a' if rb == 0 else 'robot_b']
        opp = self.env.scene['robot_b' if rb == 0 else 'robot_a']
        k = len(env_ids)
        xy_self = ent.data.root_link_pos_w[env_ids, :2].clone()
        xy_opp = opp.data.root_link_pos_w[env_ids, :2].clone()
        # 面向对手的 yaw
        d = xy_opp - xy_self
        yaw_face = torch.atan2(d[:, 1], d[:, 0])
        # 站立 root z:idle 参考帧 pelvis 高度
        idle_clip = int(self.lib.anchor_clip[self.idle_anchor]) if rb == 0 else None
        if rb == 0:
            z_stand = float(self.lib.body_pos_w[idle_clip, 0, 0, 2].item())
        else:
            z_stand = float(self.opp_ref[0].body_pos_w[0, 0, 0, 2].item())
        # 1m 分离:沿连线把倒地者推离(未倒地方不动)
        dist = torch.linalg.norm(d, dim=-1).clamp(min=1e-6)
        need = SEP_MIN - dist
        push = torch.clamp(need, min=0.0)
        direction = -d / dist[:, None]  # 远离对手
        xy_new = xy_self + direction * push[:, None]
        # 写回 root pose/vel + 关节
        pose = torch.zeros(k, 7, device=self.device)
        pose[:, 0] = xy_new[:, 0]
        pose[:, 1] = xy_new[:, 1]
        pose[:, 2] = z_stand
        pose[:, 3] = torch.cos(yaw_face / 2)  # wxyz 绕 z
        pose[:, 6] = torch.sin(yaw_face / 2)
        ent.write_root_link_pose_to_sim(pose, env_ids)
        ent.write_root_link_velocity_to_sim(torch.zeros(k, 6, device=self.device), env_ids)
        idle_jpos = self.lib.joint_pos[int(self.lib.anchor_clip[self.idle_anchor]), 0] if rb == 0 \
            else self.opp_ref[0].joint_pos[int(self.opp_anchor_clip[self.opp_idle_anchor]), 0]
        idle_jpos_ent = idle_jpos[self._lib_to_ent]  # 库序→实体序
        ent.write_joint_position_to_sim(idle_jpos_ent.unsqueeze(0).expand(k, -1).contiguous(),
                                        env_ids=env_ids)
        ent.write_joint_velocity_to_sim(torch.zeros(k, 29, device=self.device), env_ids=env_ids)
        self.env.sim.forward()
        self.env.sim.sense()
        # 播放归位 + tracker 历史失效 + 执行中断(峰值作废,无结算)
        self.motion_id[env_ids, rb] = int(self.lib.anchor_clip[self.idle_anchor]) if rb == 0 \
            else int(self.opp_anchor_clip[self.opp_idle_anchor])
        self.frame_id[env_ids, rb] = 0
        self._reanchor(env_ids, rb)
        if rb == 0:
            self.tracker.reset(env_ids, 0)
            self.peak_value[env_ids] = 0.0
        else:
            self.tracker_opp.reset(env_ids, 1)

    # ---------- macro 步 ----------
    def step_macro(self, act_a: torch.Tensor, act_b: torch.Tensor):
        self._jump_decisions_learner(act_a)
        self._jump_decisions_opponent(act_b)

        n = self.num_envs
        rew_sum = torch.zeros(n, device=self.device)
        ch_face = torch.zeros(n, device=self.device)
        ch_dist = torch.zeros(n, device=self.device)
        fell_self = torch.zeros(n, dtype=torch.bool, device=self.device)
        fell_opp = torch.zeros(n, dtype=torch.bool, device=self.device)
        settle_val = torch.zeros(n, device=self.device)  # 本 macro 结算的峰值
        done_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        term_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        tout_any = torch.zeros(n, dtype=torch.bool, device=self.device)
        za = self.env.scene['robot_a'].data.root_link_pos_w[:, 2]
        zb = self.env.scene['robot_b'].data.root_link_pos_w[:, 2]
        was_down_a = za < self.fall_height
        was_down_b = zb < self.fall_height

        for _ in range(MACRO_LEN):
            wa = self._ref_window(0)
            aa = self.tracker.act(self.env.scene['robot_a'], wa, 0)
            wb = self._ref_window(1)
            ab = self.tracker_opp.act(self.env.scene['robot_b'], wb, 1)
            obs, _rew, terminated, time_out, _x = self.env.step(torch.cat((aa, ab), dim=-1))
            self._last_obs = obs

            # ---- 接触提取 + 执行窗口内峰值累计(仅 attacker=robot_a,idx 0) ----
            hit = self.contacts.extract()  # (n,2,6,4)
            if self.diag_hook is not None:
                self.diag_hook(self)
            in_window = (self.motion_id[:, 0] == self.attack_clip_id) & \
                        (self.frame_id[:, 0] >= self.atom_s) & (self.frame_id[:, 0] <= self.atom_e)
            step_val = (hit[:, 0].float() * self.hit_values).amax(dim=(1, 2))  # (n,)
            self.peak_value = torch.where(in_window,
                                          torch.maximum(self.peak_value, step_val),
                                          self.peak_value)
            # 帧推进(先记结算边沿:帧到达 e 的本控制步)
            reach_e = in_window & (self.frame_id[:, 0] == self.atom_e)
            if bool(reach_e.any()):
                ids = reach_e.nonzero(as_tuple=False).squeeze(-1)
                settle_val[ids] = self.peak_value[ids]
                self.peak_value[ids] = 0.0
            # shaping(dense,逐控制步)
            active = (~done_any).float()
            theta = self._face_theta_exempt()
            dist = self._dist()
            r_face = -W_FACE * theta * active
            r_dist = -W_DIST * torch.clamp(dist - D_FREE, min=0.0) * active
            ch_face += r_face
            ch_dist += r_dist
            rew_sum += r_face + r_dist

            # 摔倒边沿 + 站立重置
            za = self.env.scene['robot_a'].data.root_link_pos_w[:, 2]
            zb = self.env.scene['robot_b'].data.root_link_pos_w[:, 2]
            down_a = za < self.fall_height
            down_b = zb < self.fall_height
            fe_a = (down_a & ~was_down_a) & (active > 0)
            fe_b = (down_b & ~was_down_b) & (active > 0)
            fell_self |= fe_a
            fell_opp |= fe_b
            was_down_a, was_down_b = down_a, down_b
            for rb, fe in ((0, fe_a), (1, fe_b)):
                if bool(fe.any()):
                    self._standing_reset(fe.nonzero(as_tuple=False).squeeze(-1), rb)

            term_any |= terminated.bool()
            tout_any |= time_out.bool()
            done_any |= terminated.bool() | time_out.bool()

            # 帧推进 + 锁态更新
            for rb in (0, 1):
                na = (self.lib.clip_n_anchor if rb == 0 else self.opp_clip_n_anchor)[self.motion_id[:, rb]]
                maxframe = (na - 1) * ANCHOR_STRIDE
                self.frame_id[:, rb] = torch.minimum(self.frame_id[:, rb] + 1, maxframe)
            self.atom_locked = (self.motion_id[:, 0] == self.attack_clip_id) & \
                               (self.frame_id[:, 0] >= self.atom_s) & \
                               (self.frame_id[:, 0] <= self.atom_e)
            step_done = terminated.bool() | time_out.bool()
            if bool(step_done.any()):
                ids = step_done.nonzero(as_tuple=False).squeeze(-1)
                self.trunc_T[ids] = torch.randint(TRUNC_MIN_MACRO * MACRO_LEN,
                                                  TRUNC_MAX_MACRO * MACRO_LEN + 1,
                                                  (len(ids),), device=self.device)

        # ---- macro 级奖励装配 ----
        dist_end = self._dist()
        rew_sum += settle_val
        rew_sum += R_DOWN * fell_opp.float()
        rew_sum += -W_FS * fell_self.float()
        r_idle = -P_IDLE * ((~self.atom_locked) & (dist_end < P_IDLE_DIST)).float()
        rew_sum += r_idle

        if bool(done_any.any()):
            ids = done_any.nonzero(as_tuple=False).squeeze(-1)
            self.resample_opponents(ids)
            self.reset_playback(ids)

        info = {'fell_self': fell_self, 'fell_opp': fell_opp, 'settle': settle_val,
                'locked_frac': self.atom_locked.float().mean(),
                'ch_face': ch_face, 'ch_dist': ch_dist, 'ch_idle': r_idle}
        return self.obs(0), rew_sum, done_any, term_any, tout_any, info
