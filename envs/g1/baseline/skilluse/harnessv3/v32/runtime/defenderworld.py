"""v32 Defender 世界:防守原子单元的训练环境(V32DefenderSpec 实现)。

相对 adapter 世界的结构性差异(全部来自 spec):
  - robot_a = defender:托管期 tgt 策略+supermimic,窗口期 defender 策略+被测 T
    ——双层同步切换,冷启动契约(tracker 历史自己管,harness 只发 reset)
  - robot_b = 冻结 adapter 全量池:异构技能(13)×异构 tracker(18),
    并集库(rs movement 8 + 13 攻击 clip = 21 clips),per-env atom 参数张量化
  - defender 无原子:全部锚点普通散点;攻击原子性属于 attacker
  - 奖励只在窗口内:纯零和取反,零 shaping——由收集器按 episode 组装,
    世界本体只负责事件与结算簿记
  - 两相步进接口(resolve_boundary / step_control):支持收集器在窗口
    开启 macro 即注入 defender 动作——异步窗口不产生任何对齐问题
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
from .adapterworld import (load_library_multi, movement_clip_names,
                           MACRO_LEN, SEP_MIN)

sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1')
sys.path.insert(0, '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/trackers')
from mjlab_combat import make_g1_combat_env_cfg  # noqa: E402
from tracker_base import (  # noqa: E402
    HarnessActionSpec, RawRefWindow, make_tracker, scan_tracker_adapters,
    rot_z, validate_body_requirements,
)

# 协议固定量(入指纹)
R_DOWN = 20.0
TRUNC_MIN_MACRO = 150
TRUNC_MAX_MACRO = 300
# 窗口关闭原因
CLOSE_NONE, CLOSE_SETTLE, CLOSE_INTERRUPT, CLOSE_DEF_FELL, CLOSE_CENSOR = 0, 1, 2, 3, 4


def load_defender_library(base_libdir: str | Path, device: str) -> ClipLibrary:
    """defender 剪辑表:双架全量 28 clips(rs14 + ls14,canonical 顺序)。
    rs 半边与靶子库位置对齐(同一 stance_clip_names 顺序)——托管靶子策略的
    动作索引恒等映射。"""
    from .cliplib import stance_clip_names
    names = stance_clip_names(base_libdir, 'rs') + stance_clip_names(base_libdir, 'ls')
    return ClipLibrary(base_libdir, names, device)


def load_attacker_union_library(base_libdir: str | Path, attack_dir: str | Path,
                                device: str) -> tuple[ClipLibrary, dict]:
    """attacker 并集库:rs movement(8)+ 13 攻击 clip(按 ATTACK_CLIPS 声明序)。
    返回 (lib, skill_to_clip: {attack_clip_name: union_clip_id})。"""
    base_libdir = Path(base_libdir)
    attack_dir = Path(attack_dir)
    meta = {m['name']: m for m in json.loads((base_libdir / 'clips_meta.json').read_text())}
    move_names = movement_clip_names(base_libdir, 'rs')
    entries = [{'name': nm, 'npz': base_libdir / 'padded_clips' / f'{nm}.npz',
                'n_anchor': int(meta[nm]['n_anchor'])} for nm in move_names]
    ann = json.loads((attack_dir / 'atom_annotations_excerpt.json').read_text())
    skill_to_clip = {}
    for skill, aspec in ATTACK_CLIPS.items():
        a = ann[skill]
        L = a['skill_end'] - a['skill_start'] + 1
        entries.append({'name': skill, 'npz': attack_dir / 'padded_clips' / f'{skill}.npz',
                        'n_anchor': (L - 1) // ANCHOR_STRIDE + 1})
    lib = load_library_multi(entries, device)
    for ci, nm in enumerate(lib.clip_names):
        if nm in ATTACK_CLIPS:
            skill_to_clip[nm] = ci
    return lib, skill_to_clip


class DefenderWorld:
    """Defender 训练世界。robot_a = defender(托管/接管),robot_b = attacker(冻结池)。"""

    def __init__(self, num_envs: int, device: str = 'cuda:0', seed: int = 0,
                 base_libdir: str | Path = None, attack_dir: str | Path = None,
                 tracker: str = 'supermimic', tracker_ckpt: str | None = None,
                 adapter_units: list[dict] | None = None,
                 custody_actor: torch.nn.Module | None = None,
                 fall_height: float = 0.45, episode_length_s: float = 32.0,
                 render_mode: str | None = None):
        """
        adapter_units: [{name, skill, tracker, actor, n_actions}] —— 冻结攻击单元,
          actor 为已加载权重的 MLP;动作 = 其本地压缩索引(移动锚点 ∪ entry)。
        custody_actor: 冻结 tgt_r00 策略(动作 = 靶子库 rs 平铺锚点,与 defender
          库 rs 半边恒等映射)。
        """
        self.num_envs = num_envs
        self.device = device
        self.fall_height = float(fall_height)
        n = num_envs

        # ---------- 剪辑表 ----------
        self.lib = load_defender_library(base_libdir, device)          # robot_a(28)
        self.alib, self.skill_to_clip = load_attacker_union_library(   # robot_b(21)
            base_libdir, attack_dir, device)
        meta = {m['name']: m for m in json.loads(
            (Path(base_libdir) / 'clips_meta.json').read_text())}
        self.idle_anchor = int(self.lib.clip_anchor_offset[
            next(i for i, nm in enumerate(self.lib.clip_names)
                 if nm == 'rs_idle_stand')].item())
        # attacker 移动锚点总数(unit 本地表与并集库前 8 clips 位置对齐)
        self.a_move_clips = len(movement_clip_names(base_libdir, 'rs'))
        a_move_anchor_total = int(self.alib.clip_anchor_offset[self.a_move_clips].item())

        # ---------- per-skill atom 参数与计分 ----------
        skills = sorted(ATTACK_CLIPS.keys())
        self.skill_index = {s: i for i, s in enumerate(skills)}
        n_skills = len(skills)
        atom_s = torch.zeros(n_skills, dtype=torch.long, device=device)
        atom_e = torch.zeros(n_skills, dtype=torch.long, device=device)
        hitv = torch.zeros(n_skills, 6, 4, device=device)
        gtv = group_tier_values()
        for s, i in self.skill_index.items():
            aspec = ATTACK_CLIPS[s]
            atom_s[i], atom_e[i] = aspec['atom_window']
            for gi, g in enumerate(GROUP_NAMES):
                if g in aspec['strike_groups']:
                    hitv[i, gi] = torch.as_tensor(gtv[g], device=device)
        self.skill_atom_s = atom_s
        self.skill_atom_e = atom_e
        self.skill_hitv = hitv  # (n_skills,6,4)

        # per-skill entry 锚点(并集索引)清单:触发判定用
        # entry 锚点 = 帧 k*STRIDE <= atom_s 的攻击 clip 锚点
        self.skill_entry = {}
        for s, i in self.skill_index.items():
            ci = self.skill_to_clip[s]
            base = int(self.alib.clip_anchor_offset[ci])
            na = int(self.alib.clip_n_anchor[ci])
            entry = [base + k for k in range(na) if k * ANCHOR_STRIDE <= int(atom_s[i])]
            self.skill_entry[s] = torch.as_tensor(entry, dtype=torch.long, device=device)

        # ---------- 对手单元(adapter_units)动作映射 ----------
        # unit 本地表 = movement(8,同一顺序)+ 1 攻击 clip;移动锚点部分与并集库
        # 前 8 clips 位置对齐(恒等映射);entry 锚点局部索引 a_move_total+k
        # 映射到该 unit 技能并集 entry 锚点。
        self.units = adapter_units or []
        n_units = len(self.units)
        max_local = max(u['n_actions'] for u in self.units) if self.units else 1
        local2union = torch.zeros(n_units, max_local, dtype=torch.long, device=device)
        unit_skill = torch.zeros(n_units, dtype=torch.long, device=device)
        for ui, u in enumerate(self.units):
            sk = u['skill']
            unit_skill[ui] = self.skill_index[sk]
            entry_union = self.skill_entry[sk]
            for a in range(u['n_actions']):
                if a < a_move_anchor_total:
                    local2union[ui, a] = a  # 移动锚点恒等
                else:
                    k = a - a_move_anchor_total
                    local2union[ui, a] = entry_union[min(k, len(entry_union) - 1)]
        self.local2union = local2union
        self.unit_skill = unit_skill
        self.a_move_anchor_total = a_move_anchor_total

        # ---------- mjlab 物理世界:无 fall/ko 终止(连续回合) ----------
        cfg = make_g1_combat_env_cfg(num_envs=num_envs, seed=seed, auto_reset=True)
        cfg.episode_length_s = episode_length_s
        for k in ('ko', 'round_timeout'):
            if k in cfg.terminations:
                del cfg.terminations[k]
        from mjlab.managers.termination_manager import TerminationTermCfg
        self.trunc_T = torch.randint(TRUNC_MIN_MACRO * MACRO_LEN, TRUNC_MAX_MACRO * MACRO_LEN + 1,
                                     (num_envs,), device=device)
        self.in_window = torch.zeros(num_envs, dtype=torch.bool, device=device)

        def random_truncation(env, _self=self) -> torch.Tensor:
            over = env.episode_length_buf >= _self.trunc_T
            return over & ~_self.in_window  # 窗口内顺延(spec:减少审查)
        cfg.terminations['random_trunc'] = TerminationTermCfg(func=random_truncation, time_out=True)
        from mjlab.envs import ManagerBasedRlEnv
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
        self.contacts = StrikeContacts(self.env, device)

        # ---------- tracker 群 ----------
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
        z0 = np.load(Path(base_libdir) / 'padded_clips' / f'{self.lib.clip_names[0]}.npz')
        lib_joint_names = tuple(str(j) for j in z0['joint_names'])
        action_spec = HarnessActionSpec(
            joint_names_entity=target_names, joint_names_library=lib_joint_names,
            default_joint_pos=djp, action_scale=scale)
        self.action_spec = action_spec
        # robot_a:托管 supermimic + 被测 T(切换冷启动)
        self.tracker_custody = make_tracker('supermimic', None, device, num_envs, action_spec)
        self.tracker_tested = make_tracker(tracker, tracker_ckpt, device, num_envs, action_spec)
        validate_body_requirements(self.tracker_tested, self.lib.body_names)
        # robot_b:每 tracker 名一个实例(rb=1 槽共享)
        opp_tracker_names = sorted(set(u['tracker'] for u in self.units)) if self.units else []
        self.opp_trackers = {}
        for tn in opp_tracker_names:
            if tn == 'supermimic':
                self.opp_trackers[tn] = self.tracker_custody  # rb 槽位独立,复用实例
            else:
                self.opp_trackers[tn] = make_tracker(tn, None, device, num_envs, action_spec)
        assert set(lib_joint_names) == set(target_names)
        self._lib_to_ent = torch.as_tensor(
            [list(target_names).index(j) for j in lib_joint_names], device=device)

        # ---------- 播放/锚定状态 ----------
        self.anchor_yaw = torch.zeros(n, 2, device=device)
        self.anchor_xy = torch.zeros(n, 2, 2, device=device)
        self.motion_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(n, 2, dtype=torch.long, device=device)

        # ---------- 窗口/原子记账 ----------
        self.att_locked = torch.zeros(n, dtype=torch.bool, device=device)   # attacker atom 锁
        self.peak_value = torch.zeros(n, device=device)  # attacker 本次执行峰值(未结算)
        self.opp_unit_idx = torch.zeros(n, dtype=torch.long, device=device)
        self.custody_actor = custody_actor
        self.tracker_name = tracker

        self._last_obs = None
        self.diag_hook = None

    # ---------- 基础量 ----------
    def _root_xy_yaw(self, rb: int):
        ent = self.env.scene['robot_a' if rb == 0 else 'robot_b']
        return ent.data.root_link_pos_w[:, :2], yaw_of_quat(ent.data.root_link_quat_w)

    def _opp_skill(self) -> torch.Tensor:
        """(n,) 每 env 当前对手的技能索引。"""
        return self.unit_skill[self.opp_unit_idx]

    # ---------- 锚定 ----------
    def _reanchor(self, env_ids: torch.Tensor, rb: int):
        xy, yaw = self._root_xy_yaw(rb)
        lib = self.lib if rb == 0 else self.alib
        mid = self.motion_id[env_ids, rb]
        fid = self.frame_id[env_ids, rb]
        ref_p = lib.body_pos_w[mid, fid, 0]
        ref_q = lib.body_quat_w[mid, fid, 0]
        ref_yaw = yaw_of_quat(ref_q)
        yaw_new = yaw[env_ids] - ref_yaw
        xy_rot = rot_z(ref_p[:, :2], yaw_new)
        self.anchor_yaw[env_ids, rb] = yaw_new
        self.anchor_xy[env_ids, rb] = xy[env_ids] - xy_rot

    # ---------- 播放 ----------
    def reset_playback(self, env_ids: torch.Tensor):
        self.motion_id[env_ids, 0] = self.lib.anchor_clip[self.idle_anchor]
        self.frame_id[env_ids, 0] = self.lib.anchor_frame[self.idle_anchor]
        self._reanchor(env_ids, 0)
        self.motion_id[env_ids, 1] = self.alib.anchor_clip[0]  # attacker idle = clip0 首锚点
        self.frame_id[env_ids, 1] = 0
        # attacker idle:移动 clip 中 subtype=stance 的锚点
        self._reanchor(env_ids, 1)
        self.tracker_custody.reset(env_ids)
        self.tracker_tested.reset(env_ids)
        for t in self.opp_trackers.values():
            t.reset(env_ids, 1)
        self.peak_value[env_ids] = 0.0
        self.att_locked[env_ids] = False
        self.in_window[env_ids] = False

    def resample_opponents(self, env_ids: torch.Tensor):
        if self.units:
            self.opp_unit_idx[env_ids] = torch.randint(
                0, len(self.units), (len(env_ids),), device=self.device)

    def reset(self):
        obs, _ = self.env.reset()
        self._last_obs = obs
        ids = torch.arange(self.num_envs, device=self.device)
        self.resample_opponents(ids)
        self.reset_playback(ids)
        return self.obs(0)

    # ---------- 观测 ----------
    def obs(self, rb: int) -> torch.Tensor:
        key = 'actor_a' if rb == 0 else 'actor_b'
        base = self._last_obs[key]
        lib = self.lib if rb == 0 else self.alib
        ref_jpos = lib.joint_pos[self.motion_id[:, rb], self.frame_id[:, rb]]
        return torch.cat((base, ref_jpos), dim=-1)

    # ---------- 参考窗(per-tracker ref_spec——异构 tracker 硬约束) ----------
    def _ref_window(self, rb: int, offsets, env_ids: torch.Tensor | None = None) -> RawRefWindow:
        lib = self.lib if rb == 0 else self.alib
        mid = self.motion_id[:, rb]
        fid = self.frame_id[:, rb]
        if env_ids is not None:
            frames = lib.ref_window(mid[env_ids], fid[env_ids], offsets,
                                    self.anchor_yaw[env_ids, rb], self.anchor_xy[env_ids, rb])
            return RawRefWindow(frames=frames, anchor_yaw=self.anchor_yaw[env_ids, rb],
                                anchor_xy=self.anchor_xy[env_ids, rb], body_names=lib.body_names)
        frames = lib.ref_window(mid, fid, offsets, self.anchor_yaw[:, rb], self.anchor_xy[:, rb])
        return RawRefWindow(frames=frames, anchor_yaw=self.anchor_yaw[:, rb],
                            anchor_xy=self.anchor_xy[:, rb], body_names=lib.body_names)

    # ---------- 跳转决议 ----------
    def _jump_defender(self, actions: torch.Tensor, mask: torch.Tensor):
        """defender(robot_a)macro 边界跳转:全部锚点普通散点,无原子。
        actions = defender 库平铺锚点索引;mask = 生效 env(in-window)。"""
        cur = self.lib.anchor_index(self.motion_id[:, 0], self.frame_id[:, 0])
        cont = self.lib.anchor_cont[cur]
        jump = (actions != cont) & mask
        if bool(jump.any()):
            ids = jump.nonzero(as_tuple=False).squeeze(-1)
            self.motion_id[ids, 0] = self.lib.anchor_clip[actions[ids]]
            self.frame_id[ids, 0] = self.lib.anchor_frame[actions[ids]]
            self._reanchor(ids, 0)

    def _jump_attacker(self, union_actions: torch.Tensor):
        """attacker(robot_b)跳转:atom 锁定期强制顺播;返回 entry 跳入的 env。
        union_actions = 并集库平铺锚点索引。"""
        cur = self.alib.anchor_index(self.motion_id[:, 1], self.frame_id[:, 1])
        cont = self.alib.anchor_cont[cur]
        jump = (union_actions != cont) & ~self.att_locked
        entries = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if bool(jump.any()):
            ids = jump.nonzero(as_tuple=False).squeeze(-1)
            tgt_clip = self.alib.anchor_clip[union_actions[ids]]
            tgt_frame = self.alib.anchor_frame[union_actions[ids]]
            self.motion_id[ids, 1] = tgt_clip
            self.frame_id[ids, 1] = tgt_frame
            self._reanchor(ids, 1)
            # entry 跳入判定:目标 clip 是该 unit 技能的攻击 clip 且帧 ≤ atom_s
            sk = self._opp_skill()
            atk_clip_of_skill = torch.as_tensor(
                [self.skill_to_clip[s] for s in sorted(ATTACK_CLIPS.keys())],
                dtype=torch.long, device=self.device)
            unit_atk_clip = atk_clip_of_skill[sk]
            is_entry = (tgt_clip == unit_atk_clip[ids] if len(ids) else torch.zeros(0, dtype=torch.bool, device=self.device))
            if len(ids):
                sk_ids = sk[ids]
                s_lim = self.skill_atom_s[sk_ids]
                is_entry = (tgt_clip == unit_atk_clip[ids]) & (tgt_frame <= s_lim)
                ent_ids = ids[is_entry]
                if len(ent_ids):
                    entries[ent_ids] = True
                    self.peak_value[ent_ids] = 0.0  # 新执行开始,前次作废
        return entries

    # ---------- 两相步进接口 ----------
    def resolve_boundary(self):
        """macro 边界(物理推进前):attacker/custody 推理与跳转、窗口开关、
        高低层切换。返回 (opened, in_window)——collector 据此注入 defender 动作。
        此后须调 apply_defender + step_control。"""
        n = self.num_envs
        dev = self.device
        # ---- 1. attacker 推理(分 unit 组)+ 跳转 ----
        obs_b = self.obs(1)
        union_act = torch.zeros(n, dtype=torch.long, device=dev)
        for ui, u in enumerate(self.units):
            mask = self.opp_unit_idx == ui
            if not bool(mask.any()):
                continue
            with torch.no_grad():
                logits = u['actor'](obs_b[mask])
                act = torch.distributions.Categorical(logits=logits).sample()
            union_act[mask] = self.local2union[ui, act]
        entries = self._jump_attacker(union_act)

        # ---- 2. 窗口开启:entry 跳入且当前不在窗口 ----
        opened = entries & ~self.in_window
        if bool(opened.any()):
            ids = opened.nonzero(as_tuple=False).squeeze(-1)
            self.in_window[ids] = True
            # 接管:defender 播放归 idle + 被测 tracker 冷启动
            self.motion_id[ids, 0] = self.lib.anchor_clip[self.idle_anchor]
            self.frame_id[ids, 0] = self.lib.anchor_frame[self.idle_anchor]
            self._reanchor(ids, 0)
            self.tracker_tested.reset(ids, 0)

        # ---- 3. 托管归还:上一 macro 关闭的窗口 ----
        returned = self._pending_return if hasattr(self, '_pending_return') else \
            torch.zeros(n, dtype=torch.bool, device=dev)
        if bool(returned.any()):
            ids = returned.nonzero(as_tuple=False).squeeze(-1)
            self.in_window[ids] = False
            self.motion_id[ids, 0] = self.lib.anchor_clip[self.idle_anchor]
            self.frame_id[ids, 0] = self.lib.anchor_frame[self.idle_anchor]
            self._reanchor(ids, 0)
            self.tracker_custody.reset(ids, 0)
        self._pending_return = torch.zeros(n, dtype=torch.bool, device=dev)

        # ---- 4. custody 推理(托管 env)----
        custody = ~self.in_window
        if bool(custody.any()) and self.custody_actor is not None:
            obs_a = self.obs(0)
            with torch.no_grad():
                logits = self.custody_actor(obs_a[custody])
                act = torch.distributions.Categorical(logits=logits).sample()
            full = torch.zeros(n, dtype=torch.long, device=dev)
            full[custody] = act
            # 注意:未覆盖 env 的动作值无害——_jump_defender 受 mask 限制
            cur = self.lib.anchor_index(self.motion_id[:, 0], self.frame_id[:, 0])
            cont = self.lib.anchor_cont[cur]
            jump = (full != cont) & custody
            if bool(jump.any()):
                ids = jump.nonzero(as_tuple=False).squeeze(-1)
                self.motion_id[ids, 0] = self.lib.anchor_clip[full[ids]]
                self.frame_id[ids, 0] = self.lib.anchor_frame[full[ids]]
                self._reanchor(ids, 0)
        return opened, self.in_window.clone()

    def apply_defender(self, def_actions: torch.Tensor):
        """注入 defender 动作(in-window env,含本 macro 新开启者)。
        def_actions = defender 库平铺锚点索引(收集器负责映射)。"""
        self._jump_defender(def_actions, self.in_window)

    def step_control(self):
        """物理 macro 推进 + 全部簿记。返回 events dict。"""
        n = self.num_envs
        dev = self.device
        settle = torch.zeros(n, device=dev)
        closed = torch.zeros(n, dtype=torch.bool, device=dev)
        close_reason = torch.zeros(n, dtype=torch.long, device=dev)
        fell_def = torch.zeros(n, dtype=torch.bool, device=dev)
        fell_att = torch.zeros(n, dtype=torch.bool, device=dev)
        done_any = torch.zeros(n, dtype=torch.bool, device=dev)
        term_any = torch.zeros(n, dtype=torch.bool, device=dev)
        tout_any = torch.zeros(n, dtype=torch.bool, device=dev)
        ent_a = self.env.scene['robot_a']
        ent_b = self.env.scene['robot_b']
        za = ent_a.data.root_link_pos_w[:, 2]
        zb = ent_b.data.root_link_pos_w[:, 2]
        was_down_a = za < self.fall_height
        was_down_b = zb < self.fall_height
        # 低层路由快照:macro 开始时在窗口的 env 全程用被测 tracker
        use_tested = self.in_window.clone()
        # per-env atom 参数
        sk = self._opp_skill()
        atom_s = self.skill_atom_s[sk]
        atom_e = self.skill_atom_e[sk]
        hitv = self.skill_hitv[sk]  # (n,6,4)
        atk_clip_ids = torch.as_tensor(
            [self.skill_to_clip[s] for s in sorted(ATTACK_CLIPS.keys())],
            dtype=torch.long, device=dev)[sk]

        for _ in range(MACRO_LEN):
            # ---- robot_a 低层:双 tracker 全批推理按模式选行 ----
            wa_c = self._ref_window(0, self.tracker_custody.ref_spec.offsets)
            aa_c = self.tracker_custody.act(ent_a, wa_c, 0)
            if self.tracker_tested is self.tracker_custody or \
               type(self.tracker_tested) is type(self.tracker_custody) and \
               self.tracker_name == 'supermimic':
                aa = aa_c
            else:
                wa_t = self._ref_window(0, self.tracker_tested.ref_spec.offsets)
                aa_t = self.tracker_tested.act(ent_a, wa_t, 0)
                aa = torch.where(use_tested[:, None], aa_t, aa_c)
            # ---- robot_b 低层:分 tracker 组(各按其 ref_spec 建窗) ----
            ab = torch.zeros_like(aa_c)
            for tn, trk in self.opp_trackers.items():
                env_mask = torch.zeros(n, dtype=torch.bool, device=dev)
                for ui, u in enumerate(self.units):
                    if u['tracker'] == tn:
                        env_mask |= self.opp_unit_idx == ui
                if not bool(env_mask.any()):
                    continue
                wb = self._ref_window(1, trk.ref_spec.offsets)
                ab_full = trk.act(ent_b, wb, 1)
                ab[env_mask] = ab_full[env_mask]
            obs, _rew, terminated, time_out, _x = self.env.step(torch.cat((aa, ab), dim=-1))
            self._last_obs = obs

            # ---- 接触提取 + attacker 峰值累计(hit[:,1]:robot_b 为攻击方) ----
            hit = self.contacts.extract()
            if self.diag_hook is not None:
                self.diag_hook(self)
            in_atom = (self.motion_id[:, 1] == atk_clip_ids) & \
                      (self.frame_id[:, 1] >= atom_s) & (self.frame_id[:, 1] <= atom_e)
            step_val = (hit[:, 1].float() * hitv).amax(dim=(1, 2))
            self.peak_value = torch.where(in_atom, torch.maximum(self.peak_value, step_val),
                                          self.peak_value)
            reach_e = in_atom & (self.frame_id[:, 1] == atom_e)
            if bool(reach_e.any()):
                ids = reach_e.nonzero(as_tuple=False).squeeze(-1)
                settle[ids] += self.peak_value[ids]
                self.peak_value[ids] = 0.0
                newly = ids[self.in_window[ids]]
                if len(newly):
                    closed[newly] = True
                    close_reason[newly] = CLOSE_SETTLE

            # ---- 摔倒边沿 + 站立重置 ----
            za = ent_a.data.root_link_pos_w[:, 2]
            zb = ent_b.data.root_link_pos_w[:, 2]
            down_a = za < self.fall_height
            down_b = zb < self.fall_height
            active = (~done_any).float()
            fe_a = (down_a & ~was_down_a) & (active > 0)
            fe_b = (down_b & ~was_down_b) & (active > 0)
            fell_def |= fe_a
            fell_att |= fe_b
            was_down_a, was_down_b = down_a, down_b
            # defender 窗口内倒地:关窗 + 击倒定价入账
            def_fell_in_win = fe_a & self.in_window & ~closed
            if bool(def_fell_in_win.any()):
                ids = def_fell_in_win.nonzero(as_tuple=False).squeeze(-1)
                settle[ids] += R_DOWN
                closed[ids] = True
                close_reason[ids] = CLOSE_DEF_FELL
            # attacker 窗口内倒地:执行中断,峰值作废,关窗
            att_fell_in_win = fe_b & self.in_window & ~closed
            if bool(att_fell_in_win.any()):
                ids = att_fell_in_win.nonzero(as_tuple=False).squeeze(-1)
                self.peak_value[ids] = 0.0
                closed[ids] = True
                close_reason[ids] = CLOSE_INTERRUPT
            for rb, fe in ((0, fe_a), (1, fe_b)):
                if bool(fe.any()):
                    self._standing_reset(fe.nonzero(as_tuple=False).squeeze(-1), rb)

            term_any |= terminated.bool()
            tout_any |= time_out.bool()
            done_any |= terminated.bool() | time_out.bool()

            # ---- 帧推进 + attacker 锁态 ----
            for rb in (0, 1):
                lib = self.lib if rb == 0 else self.alib
                na = lib.clip_n_anchor[self.motion_id[:, rb]]
                maxframe = (na - 1) * ANCHOR_STRIDE
                self.frame_id[:, rb] = torch.minimum(self.frame_id[:, rb] + 1, maxframe)
            self.att_locked = (self.motion_id[:, 1] == atk_clip_ids) & \
                              (self.frame_id[:, 1] >= atom_s) & (self.frame_id[:, 1] <= atom_e)
            step_done = terminated.bool() | time_out.bool()
            if bool(step_done.any()):
                ids = step_done.nonzero(as_tuple=False).squeeze(-1)
                self.trunc_T[ids] = torch.randint(TRUNC_MIN_MACRO * MACRO_LEN,
                                                  TRUNC_MAX_MACRO * MACRO_LEN + 1,
                                                  (len(ids),), device=dev)

        # ---- macro 末:截断/终止 env 的收尾 ----
        if bool(done_any.any()):
            ids = done_any.nonzero(as_tuple=False).squeeze(-1)
            # 窗口审查关闭(episode 作废,收集器丢弃)
            censor = ids[self.in_window[ids] & ~closed[ids]]
            if len(censor):
                closed[censor] = True
                close_reason[censor] = CLOSE_CENSOR
            self.resample_opponents(ids)
            self.reset_playback(ids)

        # 关闭窗口的托管归还挂起到下一 boundary
        self._pending_return = closed.clone()

        events = {
            'settle': settle, 'closed': closed, 'close_reason': close_reason,
            'fell_def': fell_def, 'fell_att': fell_att,
            'done': done_any, 'term': term_any, 'tout': tout_any,
            'in_window': self.in_window.clone(),
            'att_locked_frac': self.att_locked.float().mean(),
        }
        return events

    # ---------- 站立重置(语义同 adapter 世界) ----------
    def _standing_reset(self, env_ids: torch.Tensor, rb: int):
        if len(env_ids) == 0:
            return
        ent = self.env.scene['robot_a' if rb == 0 else 'robot_b']
        opp = self.env.scene['robot_b' if rb == 0 else 'robot_a']
        lib = self.lib if rb == 0 else self.alib
        idle_anchor = self.idle_anchor if rb == 0 else 0
        k = len(env_ids)
        xy_self = ent.data.root_link_pos_w[env_ids, :2].clone()
        xy_opp = opp.data.root_link_pos_w[env_ids, :2].clone()
        d = xy_opp - xy_self
        yaw_face = torch.atan2(d[:, 1], d[:, 0])
        idle_clip = int(lib.anchor_clip[idle_anchor])
        z_stand = float(lib.body_pos_w[idle_clip, 0, 0, 2].item())
        dist = torch.linalg.norm(d, dim=-1).clamp(min=1e-6)
        need = SEP_MIN - dist
        push = torch.clamp(need, min=0.0)
        direction = -d / dist[:, None]
        xy_new = xy_self + direction * push[:, None]
        pose = torch.zeros(k, 7, device=self.device)
        pose[:, 0] = xy_new[:, 0]
        pose[:, 1] = xy_new[:, 1]
        pose[:, 2] = z_stand
        pose[:, 3] = torch.cos(yaw_face / 2)
        pose[:, 6] = torch.sin(yaw_face / 2)
        ent.write_root_link_pose_to_sim(pose, env_ids)
        ent.write_root_link_velocity_to_sim(torch.zeros(k, 6, device=self.device), env_ids)
        idle_jpos = lib.joint_pos[idle_clip, 0]
        idle_jpos_ent = idle_jpos[self._lib_to_ent]
        ent.write_joint_position_to_sim(idle_jpos_ent.unsqueeze(0).expand(k, -1).contiguous(),
                                        env_ids=env_ids)
        ent.write_joint_velocity_to_sim(torch.zeros(k, 29, device=self.device), env_ids=env_ids)
        self.env.sim.forward()
        self.env.sim.sense()
        self.motion_id[env_ids, rb] = idle_clip
        self.frame_id[env_ids, rb] = 0
        self._reanchor(env_ids, rb)
        if rb == 0:
            self.tracker_custody.reset(env_ids, 0)
            self.tracker_tested.reset(env_ids, 0)
        else:
            for t in self.opp_trackers.values():
                t.reset(env_ids, 1)
