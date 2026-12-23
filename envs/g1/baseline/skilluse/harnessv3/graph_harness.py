"""GraphHarness:motion graph 高层控制接入 mjlab_combat 环境。

每机器人独立:高层动作(2048 接入点)-> graph 指针(顺播/跳转+重锚定)
-> 10 帧参考窗(锚定变换)+ 历史本体观测(103d)-> dense tracker -> 29d 动作

锚定存储为 [nenv, 2](robot a/b),所有参考查询按 per-env 批处理。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z
import torch


ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "supermimic"
VENDOR = SM / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SM))
sys.path.insert(0, str(ROOT.parent))  # envs/g1
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'trackers'))  # tracker_base/mc_tensor_adapter 已迁入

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
OBS_DIM = 103  # 97 proprio + 6 anchor ori;tracker history 契约,勿加锁特征(P0 评审)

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


def damage_step_pre_reset(env_extras, rb):
    """本控制步伤害(auto-reset 前的 termination extras 快照)。

    combat_damage 传感器在 auto-reset 的 _reset_idx 中会被清零;若直接读传感器,
    终止控制步的伤害会丢。termination term 在 reset 前已把同一步快照写入
    env.extras['combat'],这里必须使用该快照。该快照在非终止步与传感器读数一致。
    """
    if not isinstance(env_extras, dict) or 'combat' not in env_extras:
        raise RuntimeError("mjlab combat env extras 缺少 'combat' 快照,无法可靠结算终止步伤害")
    key = f'damage_taken_{rb}_step'
    if key not in env_extras['combat']:
        raise RuntimeError(f"mjlab combat extras 缺少 {key}")
    v = env_extras['combat'][key]
    return v.squeeze(-1) if v.dim() > 1 else v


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
        manifest_json = json.load(open(manifest))
        from motion_npz_contract import validate_mjlab_motion_npz
        clip_paths = [Path(manifest).parent / c['file'] for c in manifest_json['clips']]
        for clip_path in clip_paths:
            with _load_npz_validated(clip_path) as zcheck:
                validate_mjlab_motion_npz(zcheck, str(clip_path))
        d0 = _load_npz_validated(clip_paths[0])
        joint_names = tuple(d0['joint_names'].tolist())
        self.lib_joint_names = joint_names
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

    def build_raw_ref_window(self, motion_id, frame_id, rb, spec):
        # 按 ReferenceSpec gather 原始世界系帧 + 锚定参数(不做锚定变换)。
        # 与 get_future_strided 同成本:一次索引。越界钳位语义相同。
        from tracker_base import RawRefWindow
        offs = torch.as_tensor(spec.offsets, device=self.device)
        frames = frame_id[..., None] + offs[None, :]
        maxlen = self.lib.lengths[motion_id][..., None] - 1
        frames = frames.minimum(maxlen).clamp(min=0)
        indices = self.lib.offsets[motion_id][..., None] + frames
        return RawRefWindow(frames=self.lib._frames(indices),
                            anchor_yaw=self.yaw[:, rb],
                            anchor_xy=self.xy_offset[:, rb],
                            body_names=TRACKED_BODIES)

    def get_future(self, motion_id, frame_id, rb, horizon=FUTURE):
        return self._transform(self.lib.get_future(motion_id, frame_id, horizon), rb)

    def get_future_strided(self, motion_id, frame_id, rb, horizon=10,
                           stride=5, lead=0):  # 注:10/5 是 gencoord 时代遗留默认值,仅测试兼容用
        """Anchored future window at frame+lead+k*stride (GenCoord goal spec)."""
        frames = frame_id[..., None] + lead + torch.arange(horizon, device=self.device) * stride
        frames = frames.minimum(self.lib.lengths[motion_id][..., None] - 1)
        indices = self.lib.offsets[motion_id][..., None] + frames
        return self._transform(self.lib._frames(indices), rb)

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
                 render_mode=None, fall_height=0.45, tracker='supermimic',
                 defender_rb=None, tracker_pair=None):
        from mjlab_combat import make_g1_combat_env_cfg
        sys.path.insert(0, str(SM / 'scripts'))
        from sm_port.metadata import robot_metadata
        from sm_port.patches import apply_patches
        import src.tasks.supermimic.models.kinematics as sm_kinematics
        apply_patches(proprio97=True, env='cb')
        sm_kinematics.robot_metadata = robot_metadata

        self.device = device
        self.num_envs = num_envs
        self.fall_height = fall_height
        self.tracker_type = tracker if tracker_pair is None else tuple(x[0] for x in tracker_pair)
        self.down_a = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.down_b = torch.zeros(num_envs, dtype=torch.bool, device=device)
        if tracker == 'vendor':
            # legacy 名折价为适配器别名:vendor 推理已封装进 trackers/cordev/(宽契约适配器)
            print("[harness] DEPRECATED tracker='vendor' -> 'cordev'", flush=True)
            tracker = 'cordev'
        # 统一适配器路径:按名注册装载;checkpoint 默认值由各 adapter 自声明
        self._pending_tracker = (tracker, checkpoint)
        self.actor = None
        self.policy = None

        libdir = Path(lib) if lib else LIB
        self.libdir = libdir
        padded_manifest = padded_manifest or (libdir / 'padded_clips/manifest.json')
        if not Path(padded_manifest).exists():
            raise FileNotFoundError(
                f'padded manifest 不存在: {padded_manifest}; '
                '锚点库需先由 data/build_library_*.py 构建')
        self.graph_lib = MotionGraphLibrary(padded_manifest, num_envs, device)
        # ---- V2.1 env 定制(SPEC_V2_1 §5,不碰共享 mjlab_combat 代码) ----
        # 1. 删 ko 终止项:HP 流制退场,防守者倒地即 KO(vecenv 层裁决);
        # 2. 追加 strike_contact sensor:打击接触的物理事实记录(seat 无关)。
        cfg = make_g1_combat_env_cfg(num_envs=num_envs, seed=seed, auto_reset=auto_reset)
        if 'ko' not in cfg.terminations:
            raise RuntimeError('mjlab_combat env cfg 缺少 ko 终止项——上游结构变化,需重审 V2.1 注入')
        del cfg.terminations['ko']
        from strike_sensor import StrikeContactSensorCfg
        cfg.scene.sensors = tuple(cfg.scene.sensors) + (StrikeContactSensorCfg(decimation=4),)
        from mjlab.envs import ManagerBasedRlEnv
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
        self._strike_sensor = self.env.scene['strike_contact']
        self.defender_rb = defender_rb  # 防守者 robot 索引(None=双机器人全池,旧行为)
        self.render_hook = None

        if True:
            # HarnessActionSpec:从 env 实证提取(entity 顺序 + default + scale + 库顺序)
            from tracker_base import HarnessActionSpec, make_tracker as _mt
            # 权威来源 = env 动作项本身:target 顺序(env.step 输入顺序)+ 已解析 scale。
            # canonical 输出顺序即动作项 target 顺序;default_joint_pos 按名字重排到同序。
            ent = self.env.scene['robot_a']
            term = self.env.action_manager.get_term('robot_a_joint_pos')
            target_names = tuple(term.target_names)
            sc = term.scale
            scale = (sc[0] if torch.is_tensor(sc) and sc.dim() > 0
                     else torch.full((len(target_names),), float(sc))).to(device).float()
            ent_djp = ent.data.default_joint_pos[0].to(device).float()
            ent_idx = [list(ent.joint_names).index(j) for j in target_names]
            djp = ent_djp[torch.as_tensor(ent_idx, device=device)]
            # 概念上 action target 顺序与 entity data 顺序是两回事;
            # 当前 G1 相同,构造时显式断言而非隐含假设(P1-6)
            assert tuple(ent.joint_names) == target_names, \
                'entity joint order != action target order:接口语义需拆分,见 REVIEW_V02 §6'
            self.action_spec = HarnessActionSpec(
                joint_names_entity=target_names,
                joint_names_library=self.graph_lib.lib_joint_names,
                default_joint_pos=djp,
                action_scale=scale)
            from tracker_base import validate_body_requirements
            if tracker_pair is None:
                tname, tckpt = self._pending_tracker
                self.tracker = _mt(tname, tckpt, device, num_envs, self.action_spec)
                validate_body_requirements(self.tracker, TRACKED_BODIES)
                trackers_to_bind = [self.tracker]
            else:
                if len(tracker_pair) != 2:
                    raise ValueError('tracker_pair 必须是 ((rb0_name,rb0_ckpt),(rb1_name,rb1_ckpt))')
                if tracker_pair[0] == tracker_pair[1]:
                    # 同 tracker+同 checkpoint:adapter 内部状态本来按 rb 分槽,复用实例与单 tracker 语义一致
                    tname,tckpt=tracker_pair[0]
                    if tname == 'vendor': tname='cordev'
                    self.tracker=_mt(tname,tckpt,device,num_envs,self.action_spec)
                    validate_body_requirements(self.tracker,TRACKED_BODIES)
                    trackers_to_bind=[self.tracker]
                else:
                    made=[]
                    for tname,tckpt in tracker_pair:
                        if tname == 'vendor': tname='cordev'
                        tr=_mt(tname,tckpt,device,num_envs,self.action_spec)
                        validate_body_requirements(tr,TRACKED_BODIES)
                        made.append(tr)
                    from dual_tracker import RoleDualTracker
                    self.tracker=RoleDualTracker(self,made[0],made[1])
                    trackers_to_bind=list(dict.fromkeys(made))
            # 宽契约适配器(如 cordev)可选钩子:注入 harness 句柄以访问 env 级观测/历史
            for _tr in trackers_to_bind:
                if hasattr(_tr, 'bind_harness'):
                    _tr.bind_harness(self)

        n = num_envs
        self.motion_id = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(n, 2, dtype=torch.long, device=device)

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
            cats_sorted = sorted(set(self.a_cats))
            self.cat_index = {c: i for i, c in enumerate(cats_sorted)}
            self.n_cats = len(cats_sorted)
            self.a_cat = torch.as_tensor([self.cat_index[c] for c in self.a_cats], dtype=torch.long, device=device)
            self.n_anchors = len(self.a_cats)
            # (motion,frame) -> anchor idx lookup
            n_motions = int(self.a_motion.max().item()) + 1
            maxlen = int(max(self.graph_lib.lengths()).item()) + 2
            alut = torch.full((n_motions, maxlen), -1, dtype=torch.long, device=device)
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

        # ---- V2: per-clip n_anchor 表 + 原子段表(锁定语义数学核心) ----
        clips_meta = json.load(open(self.libdir / 'clips_meta.json'))
        self.c_n_anchor = torch.as_tensor([int(m['n_anchor']) for m in clips_meta],
                                          dtype=torch.long, device=device)
        from atom_table import load_atom_table
        v3info_path = self.libdir / 'v3_library.json'
        if v3info_path.exists():
            v3info = json.load(open(v3info_path))
            attack_ids = {int(v3info['attack_clip_id'])}
            atom_manifest = self.libdir / 'atom_manifest.json'
        else:
            from specialist_common import attack_clip_ids as _attack_clip_ids
            attack_ids = set(_attack_clip_ids(self.libdir))
            atom_manifest = None
        kwargs = {'manifest_path': atom_manifest} if atom_manifest is not None else {}
        self.atom_tab = load_atom_table(clips_meta, ainfo['anchors'], device,
                                        attack_clips=attack_ids, **kwargs)

        # ---- 随机 reset 状态池(移动+起身 clip 标注段帧) ----
        self.reset_pool = None
        self.arena_radius = 2.5   # 无物理围墙,战斗有效半径假设(可调)
        self.reset_edge_margin = 0.8
        self.reset_pair_dist = 1.0
        if self.n_anchors:
            self._build_reset_pool()

    def _build_reset_pool(self):
        """从移动+起身 clip 的标注段提取动力学状态帧池,yaw 规范化后缓存。"""
        import numpy as np
        POOL_CATS = ('advance', 'retreat', 'sidestep', 'turn', 'bounce', 'idle', 'getup')
        meta = json.load(open(self.libdir / 'clips_meta.json'))
        jp_l, jv_l, quat_l, z_l, lv_l, av_l = [], [], [], [], [], []
        getup_l = []
        idle_l = []
        n_frames = 0
        d = None
        for m in meta:
            cat = 'idle' if m['subtype'] == 'stance' else m['subtype']
            if cat not in POOL_CATS:
                continue
            d = _load_npz_validated(self.libdir / 'padded_clips' / f"{m['name']}.npz", allow_pickle=True)
            validate_mjlab_motion_npz(d, str(self.libdir / 'padded_clips' / f"{m['name']}.npz"))
            L = m.get('L_annotated', m['nframes'])
            jp = torch.as_tensor(np.array(d['joint_pos'][:L]), dtype=torch.float32)
            jv = torch.as_tensor(np.array(d['joint_vel'][:L]), dtype=torch.float32)
            rq = torch.as_tensor(np.array(d['body_quat_w'][:L, 0, :]), dtype=torch.float32)
            rz = torch.as_tensor(np.array(d['body_pos_w'][:L, 0, 2]), dtype=torch.float32)
            lv = torch.as_tensor(np.array(d['body_lin_vel_w'][:L, 0, :]), dtype=torch.float32)
            av = torch.as_tensor(np.array(d['body_ang_vel_w'][:L, 0, :]), dtype=torch.float32)
            yaw = torch.atan2(2.0 * (rq[:, 0] * rq[:, 3] + rq[:, 1] * rq[:, 2]),
                              1.0 - 2.0 * (rq[:, 2] ** 2 + rq[:, 3] ** 2))
            nq = quat_mul_torch(yaw_quat_torch(-yaw), rq)
            lv_xy = rot_z(lv[:, :2], -yaw)
            av_xy = rot_z(av[:, :2], -yaw)
            lv = torch.cat([lv_xy, lv[:, 2:]], dim=-1)
            av = torch.cat([av_xy, av[:, 2:]], dim=-1)
            jp_l.append(jp); jv_l.append(jv); quat_l.append(nq)
            z_l.append(rz); lv_l.append(lv); av_l.append(av)
            getup_l.append(torch.full((L,), cat == 'getup', dtype=torch.bool))
            idle_l.append(torch.full((L,), cat == 'idle', dtype=torch.bool))
            n_frames += L
        dev = self.device
        self.reset_pool = {
            'joint_pos': torch.cat(jp_l).to(dev), 'joint_vel': torch.cat(jv_l).to(dev),
            'root_quat': torch.cat(quat_l).to(dev), 'root_z': torch.cat(z_l).to(dev),
            'lin_vel': torch.cat(lv_l).to(dev), 'ang_vel': torch.cat(av_l).to(dev),
            'joint_names': tuple(d['joint_names'].tolist()),
        }
        # V2.1(SPEC_V2_1 §5.3):防守者初始姿态不得取自起身 clip
        # (倒地即终止,起身帧开场就是倒地姿态 ⇒ 开场第一控制步即终止,退化)。
        is_getup = torch.cat(getup_l).to(dev)
        nogetup = torch.nonzero(~is_getup, as_tuple=False).squeeze(-1)
        if len(nogetup) < int(0.5 * n_frames):
            raise RuntimeError(f'reset pool nogetup 帧数异常: {len(nogetup)}/{n_frames}(起身 clip 占比不应过半)')
        self.reset_pool['nogetup_idx'] = nogetup
        self.reset_pool['idle_idx'] = torch.nonzero(torch.cat(idle_l).to(dev), as_tuple=False).squeeze(-1)  # eval 严格站立开局
        print(f'[harness] reset pool: {n_frames} frames(nogetup {len(nogetup)})')

    def apply_random_init(self, env_ids):
        """随机状态初始化: 池帧 + 随机位置(距边>=0.8m,间距>=1m) + 随机朝向。"""
        if self.reset_pool is None or len(env_ids) == 0:
            return
        dev = self.device
        n = len(env_ids)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=dev)
        P = self.reset_pool['joint_pos'].shape[0]
        R = self.arena_radius - self.reset_edge_margin
        pos = torch.zeros(n, 2, 2, device=dev)
        for rb in (0, 1):
            r = R * torch.sqrt(torch.rand(n, device=dev))
            th = 2 * torch.pi * torch.rand(n, device=dev)
            pos[:, rb, 0] = r * torch.cos(th)
            pos[:, rb, 1] = r * torch.sin(th)
        for _ in range(20):
            dd = (pos[:, 0] - pos[:, 1]).norm(dim=-1)
            bad = dd < self.reset_pair_dist
            if not bad.any():
                break
            k = int(bad.sum().item())
            r = R * torch.sqrt(torch.rand(k, device=dev))
            th = 2 * torch.pi * torch.rand(k, device=dev)
            pos[bad, 1, 0] = r * torch.cos(th)
            pos[bad, 1, 1] = r * torch.sin(th)
        yaw = 2 * torch.pi * torch.rand(n, 2, device=dev)

        for rb, which in ((0, 'robot_a'), (1, 'robot_b')):
            # V2.2.2 C1:双方 reset 池都剔 getup(攻击者倒地原地重置,起身帧无训练价值)
            idx_pool = self.reset_pool['nogetup_idx']
            sel = idx_pool[torch.randint(len(idx_pool), (n,), device=dev)]
            yq = yaw_quat_torch(yaw[:, rb])
            quat = quat_mul_torch(yq, self.reset_pool['root_quat'][sel])
            lv0 = self.reset_pool['lin_vel'][sel]
            av0 = self.reset_pool['ang_vel'][sel]
            lv_xy = rot_z(lv0[:, :2], yaw[:, rb])
            av_xy = rot_z(av0[:, :2], yaw[:, rb])
            lv = torch.cat([lv_xy, lv0[:, 2:]], dim=-1)
            av = torch.cat([av_xy, av0[:, 2:]], dim=-1)
            root_state = torch.cat([
                torch.cat([pos[:, rb], self.reset_pool['root_z'][sel, None]], dim=-1),
                quat, lv, av], dim=-1)
            ent = self.env.scene[which]
            ent.write_root_state_to_sim(root_state, env_ids)
            if not hasattr(self, '_jmap'):
                ent_names = list(ent.joint_names)
                npz_names = list(self.reset_pool['joint_names'])
                self._jmap = torch.as_tensor([npz_names.index(j) for j in ent_names],
                                             dtype=torch.long, device=dev)
            jp = self.reset_pool['joint_pos'][sel][:, self._jmap]
            jv = self.reset_pool['joint_vel'][sel][:, self._jmap]
            ent.write_joint_state_to_sim(jp, jv, env_ids=env_ids)
        # 写入后刷新派生运动学,否则下一步观测是 reset 前的陈旧状态
        self.env.sim.forward()

    def _robot_state(self, which):
        ent = self.env.scene[which]
        pos = ent.data.body_link_pos_w[:, 0, :]
        quat = ent.data.body_link_quat_w[:, 0, :]
        if which not in self._torso_idx:
            self._torso_idx[which] = ent.body_names.index('torso_link')
        torso_quat = ent.data.body_link_quat_w[:, self._torso_idx[which], :]
        return pos[:, :2], yaw_of_quat_torch(quat), torso_quat

    def reset(self):
        obs, _ = self.env.reset()
        allids = torch.arange(self.num_envs, device=self.device)
        self.apply_random_init(allids)
        self.tracker.reset(allids)
        self._last_obs = obs
        return obs

    def _lock_obs_features(self, rb):
        """V2 规格 §3:self 视角锁定特征 3 维。

        lock_flag     = 1[locked]
        lock_remain   = (e − f)/5/R_max 归一化(R_max=20),clip 到 [0,1];未锁 = 0
        atom_phase    = clip((f − s)/(e − s), −1, 1)(起手段为负,原子段内 0→1);未锁 = 0
        """
        m = self.motion_id[:, rb]
        f = self.frame_id[:, rb]
        locked = self.atom_tab.locked(m, f)
        s = self.atom_tab.c_atom_s[m].float()
        e = self.atom_tab.c_atom_e[m].float()
        ff = f.float()
        denom = (e - s).clamp(min=1.0)  # 无原子段 clip e=s=0,防除零(输出随后被 lock_flag 归零)
        lock_flag = locked.float()
        lock_remain = (((e - ff) / 5.0 / 20.0).clamp(0.0, 1.0)) * lock_flag
        atom_phase = (((ff - s) / denom).clamp(-1.0, 1.0)) * lock_flag
        return torch.stack((lock_flag, lock_remain, atom_phase), dim=-1)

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

    def reset_macro(self):
        """初始化 macro 状态:全部锚定到 idle 锚点。"""
        n = self.num_envs
        allids = torch.arange(n, device=self.device)
        self.apply_random_init(allids)
        self.tracker.reset(allids)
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
        # V2-MOD(与 V1 有意偏差,已拍板): 非锚点帧/padding 尾部帧不再因 lut miss
        # clamp 成全表 anchor 0(V1 latent bug:tail 里 cur 退化,cont 误判不锚定)。
        # 改为帧号向下取到 5 的倍数并钳到该 clip 末锚点帧——尾部 cur=末锚点,
        # cont=-1 ⇒ 所有动作都是跳转,语义干净("clip 播完必须走")。
        m = self.motion_id[:, rb]
        f = self.frame_id[:, rb]
        f_last = 5 * (self.c_n_anchor[m] - 1)
        f_floor = torch.minimum((f // 5) * 5, f_last)
        return self.a_lut[m, f_floor].clamp(min=0)

    def lock_state(self, rb):
        """V2 核心:返回 (locked[nenv] bool, cont_anchor[nenv] long)。

        locked(m,f) ⇔ clip 有原子段 ∧ f < e(规格 §1.2 无状态判定);
        cont 为锁定期唯一合法动作。数学上 locked ⇒ cont != -1 恒成立
        (e <= f_last 且 f < e ⇒ f < f_last),但调用方应 assert 防数据错误。
        """
        locked = self.atom_tab.locked(self.motion_id[:, rb], self.frame_id[:, rb])
        cur = self.current_anchors(rb)
        return locked, self.a_cont_of[cur]

    def reset_envs_macro(self, env_ids):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.apply_random_init(env_ids)
        self.tracker.reset(env_ids)
        e0 = torch.full((len(env_ids),), self.a_idle, dtype=torch.long, device=self.device)
        for rb in (0, 1):
            self._jump_anchor(env_ids, rb, e0)
        # 倒地状态必须与 reset 后的新骨盆高度一致;否则下一 macro 会把
        # "旧回合倒地 -> 新回合站立" 或反向边沿误记成一次摔倒事件。
        za = self.env.scene['robot_a'].data.body_link_pos_w[:, 0, 2]
        zb = self.env.scene['robot_b'].data.body_link_pos_w[:, 0, 2]
        self.down_a[env_ids] = za[env_ids] < self.fall_height
        self.down_b[env_ids] = zb[env_ids] < self.fall_height
        cur = self._make_obs()
        self.history[env_ids] = cur[env_ids][:, :, None, :].expand(-1, -1, HIST, -1).clone()


    def reset_fallen_in_place(self, env_ids_a, env_ids_b):
        """V2.2.2 C3:倒地者原地站立重置(不终结回合)。仅重置倒地者,另一方状态完全不动。

        姿态:倒地点原地 + 正对对手 + idle 帧关节姿态零速度 + 运动跟踪回 idle 锚点;
        间距 <1m 时沿垂直连线方向平移到 1m(优先场地中心侧)。obs 历史只重建倒地者槽位,
        down 边沿态同步。
        """
        dev = self.device
        rb_envs = {}
        for rb, env_ids in ((0, env_ids_a), (1, env_ids_b)):
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=dev)
            if len(env_ids) == 0:
                continue
            rb_envs[rb] = env_ids
            k = len(env_ids)
            which = 'robot_a' if rb == 0 else 'robot_b'
            opp = 'robot_b' if rb == 0 else 'robot_a'
            ent = self.env.scene[which]
            ent_opp = self.env.scene[opp]
            pos_self = ent.data.body_link_pos_w[env_ids, 0, :2]   # 倒地者当前 xy(重置前读取,语义正确)
            pos_opp = ent_opp.data.body_link_pos_w[env_ids, 0, :2]
            # 1) 间距约束:不足 1m 沿垂直方向(优先靠场地中心侧)平移
            diff = pos_self - pos_opp
            dist = diff.norm(dim=-1)
            # 侧移 L 与 diff 垂直 ⇒ 新距离² = dist² + L²;要 ≥1 需 L = sqrt(max(0, 1−dist²))
            need = (1.0 - dist * dist).clamp(min=0).sqrt()
            if bool((need > 0).any()):
                # dist≈0 完全重叠时 d_hat 退化——回退到 +x 基准再取垂直(F9)
                safe_diff = torch.where((dist < 1e-6)[:, None], torch.ones_like(diff), diff)
                d_hat = safe_diff / dist.clamp(min=1e-6)[:, None]
                perp = torch.stack([-d_hat[:, 1], d_hat[:, 0]], dim=-1)
                center_dir = -pos_self / pos_self.norm(dim=-1).clamp(min=1e-6)[:, None]
                sgn = torch.sign((perp * center_dir).sum(dim=-1))
                sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
                pos_self = pos_self + perp * (need * sgn)[:, None]
            # 2) 朝向对手 yaw
            to_opp = pos_opp - pos_self
            yaw = torch.atan2(to_opp[:, 1], to_opp[:, 0])
            # 3) idle 帧姿态(从 reset 池 idle 帧取;无 idle_idx 时退 nogetup 首帧)
            idx_pool = self.reset_pool.get('idle_idx', self.reset_pool['nogetup_idx'])
            sel = idx_pool[torch.randint(len(idx_pool), (k,), device=dev)]
            yq = yaw_quat_torch(yaw)
            quat = quat_mul_torch(yq, self.reset_pool['root_quat'][sel])
            zero3 = torch.zeros(k, 3, device=dev)
            root_state = torch.cat([
                torch.cat([pos_self, self.reset_pool['root_z'][sel, None]], dim=-1),
                quat, zero3, zero3], dim=-1)
            ent.write_root_state_to_sim(root_state, env_ids)
            jp = self.reset_pool['joint_pos'][sel][:, self._jmap]
            jv = torch.zeros_like(jp)
            ent.write_joint_state_to_sim(jp, jv, env_ids=env_ids)
            # F1 修复:写入后必须先 forward 刷新派生运动学(xpos/xquat 是派生量),
            # 否则 _jump_anchor 读到重置前躺地朝向,idle 参考锚定在错误方向上(REVIEW_V2_2_2 F1)。
            self.env.sim.forward()
            # 4) 倒地者的运动跟踪回 idle 锚点 + tracker 内部历史只清倒地者(F5b)
            e0 = torch.full((k,), self.a_idle, dtype=torch.long, device=dev)
            self._jump_anchor(env_ids, rb, e0)
            self.tracker.reset(env_ids, rb)
        # 5) down 边沿态同步为站立;obs 历史按槽位只重建倒地者(F5a:未倒地方完全不动)
        za = self.env.scene['robot_a'].data.body_link_pos_w[:, 0, 2]
        zb = self.env.scene['robot_b'].data.body_link_pos_w[:, 0, 2]
        # F6 修复:重算倒地 env 的 mjlab 观测再重建历史——否则 proprio97 是重置前躺地观测,
        # 倒地者起身后第一个 macro 决策与 critic bootstrap 都基于「我躺着」的错误输入。
        # 用 mjlab reset 路径 API(env_ids 部分回填:只补倒地行的 delay/history 缓冲,
        # 不推进其他 env 的观测时间线);成本 = 每 macro 边界一次观测前向,可忽略。
        # 重绑定式更新(clone+替换)避免对 inference tensor 原地写(REVIEW_V2_1 P10 类崩溃)。
        all_fallen = torch.cat(list(rb_envs.values()))
        fresh = self.env.observation_manager.compute(update_history=True, env_ids=all_fallen)
        last = dict(self._last_obs)
        for key in ('actor_a', 'actor_b'):
            v = last[key].clone()
            v[all_fallen] = fresh[key][all_fallen].to(v.dtype)
            last[key] = v
        self._last_obs = last
        cur = self._make_obs()
        for rb, env_ids in rb_envs.items():
            which_z = za if rb == 0 else zb
            down = self.down_a if rb == 0 else self.down_b
            down[env_ids] = which_z[env_ids] < self.fall_height
            self.history[env_ids, rb] = cur[env_ids, rb][:, None, :].expand(-1, HIST, -1).clone()
        # 已知近似(备案):reset_envs_macro 的回合边界路径同款陈旧 obs 未修——
        # 那是 V2 既有行为且牵扯截断 bootstrap 语义,超出 F6 范围。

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
        locked_at_bnd = [None, None]   # V2: 本边界两机器人锁态(extras/统计用)
        jump_entry = torch.zeros(n, dtype=torch.bool, device=dev)  # robot_a 本边界跳入 entry(=起手)
        jump_post = torch.zeros(n, dtype=torch.bool, device=dev)   # robot_a 跳入 post
        jump_target_a = torch.full((n,), -1, dtype=torch.long, device=dev)  # robot_a 跳转目标锚点(-1=续播)
        for rb, anchors in ((0, anchors_a), (1, anchors_b)):
            cur = self.current_anchors(rb)
            cont = self.a_cont_of[cur]
            is_cont = (cont >= 0) & (anchors == cont.clamp(min=0))
            # ---- V2 不变量 assert(规格 §8,正确性红线,开销可忽略) ----
            locked_rb = self.atom_tab.locked(self.motion_id[:, rb], self.frame_id[:, rb])
            locked_at_bnd[rb] = locked_rb
            if bool(locked_rb.any()):
                if bool((locked_rb & (cont < 0)).any()):
                    bad = (locked_rb & (cont < 0)).nonzero(as_tuple=False).squeeze(-1)[0]
                    raise RuntimeError(
                        f'V2 不变量违反: locked 但 cont=-1 env={int(bad)} rb={rb} '
                        f'motion={int(self.motion_id[bad, rb])} frame={int(self.frame_id[bad, rb])}')
                viol = locked_rb & ~is_cont
                if bool(viol.any()):
                    bad = viol.nonzero(as_tuple=False).squeeze(-1)[0]
                    raise RuntimeError(
                        f'V2 不变量违反: 锁定期执行动作 != cont(cur) env={int(bad)} rb={rb} '
                        f'action={int(anchors[bad])} cont={int(cont[bad])} '
                        f'motion={int(self.motion_id[bad, rb])} frame={int(self.frame_id[bad, rb])} '
                        f'——学习者/对手推理路径存在掩码泄漏')
            jump_mask = ~is_cont
            if bool(jump_mask.any()):
                jt = anchors[jump_mask]
                if bool(self.atom_tab.a_is_interior[jt].any()):
                    badk = jump_mask.nonzero(as_tuple=False).squeeze(-1)[0]
                    raise RuntimeError(
                        f'V2 不变量违反: interior 锚点成为跳转目标 env={int(badk)} rb={rb} '
                        f'anchor={int(anchors[badk])}——掩码构造错误')
            jump_ids = allids[jump_mask]
            if len(jump_ids):
                self._jump_anchor(jump_ids, rb, anchors[jump_mask])
                if rb == 0:
                    jt_a = anchors[jump_mask]
                    jump_entry[jump_mask] = self.atom_tab.a_is_entry[jt_a]
                    jump_post[jump_mask] = self.atom_tab.a_is_post[jt_a]
                    jump_target_a[jump_mask] = jt_a
            # 顺播的指针不动——macro 内逐帧推进天然经过;但注意顺播语义:
            # continuation 锚点 = +5 帧处,而当前指针在上一 macro 末帧(= 该锚点帧)
            # 无需额外操作——指针已在正确位置
        # 2) macro_len 控制步
        rew_sum = torch.zeros(n, device=dev)
        done_any = torch.zeros(n, dtype=torch.bool, device=dev)
        terminated_any = torch.zeros(n, dtype=torch.bool, device=dev)  # 真终止(当前仅 KO)
        timeout_any = torch.zeros(n, dtype=torch.bool, device=dev)     # 环境固定超时(truncation)
        env_term = torch.zeros(n, dtype=torch.bool, device=dev)  # env 层终止(自动物理重置),兼容旧字段
        fall_evt_a = torch.zeros(n, dtype=torch.bool, device=dev)  # 本 macro 内 a 摔倒事件(站→倒边沿)
        fall_evt_b = torch.zeros(n, dtype=torch.bool, device=dev)
        dmg_a_sum = torch.zeros(n, device=dev)  # robot_a 受到的伤害
        dmg_b_sum = torch.zeros(n, device=dev)  # robot_b 受到的伤害(a 输出)
        # V2: 逐控制步记录(规格 §4 奖励门控 + §8 统计)
        L = self.macro_len
        dmg_a_steps = torch.zeros(L, n, device=dev)
        dmg_b_steps = torch.zeros(L, n, device=dev)
        atom_a_steps = torch.zeros(L, n, dtype=torch.bool, device=dev)   # robot_a 播放帧 ∈ [s,e]
        atom_b_steps = torch.zeros(L, n, dtype=torch.bool, device=dev)
        motion_a_steps = torch.zeros(L, n, dtype=torch.long, device=dev)
        motion_b_steps = torch.zeros(L, n, dtype=torch.long, device=dev)   # V2.1: 计分需双边
        frame_a_steps = torch.zeros(L, n, dtype=torch.long, device=dev)    # V2.1: 打击窗口半开判定
        frame_b_steps = torch.zeros(L, n, dtype=torch.long, device=dev)
        locked_a_steps = torch.zeros(L, n, dtype=torch.bool, device=dev)  # 逐控制步锁态(摔倒率/locked_frac)
        fall_a_steps = torch.zeros(L, n, dtype=torch.bool, device=dev)    # 逐控制步摔倒边沿(atom_fall_rate 归因)
        strike_steps = torch.zeros(L, n, 2, 6, 4, dtype=torch.bool, device=dev)  # V2.2.2 打击接触矩阵(碰到,不滤力;四维目标层)
        strike_force_steps = torch.zeros(L, n, 2, 6, 4, dtype=torch.bool, device=dev)  # 力>阈值的命中矩阵(计分用)
        active_steps = torch.zeros(L, n, dtype=torch.bool, device=dev)   # 逐控制步回合内有效行
        for step_i in range(self.macro_len):
            active = ~done_any  # auto-reset 后同一 macro 的剩余控制步属于下一回合,不计入本 macro
            actions = torch.zeros(n, 2, 29, device=dev)
            for rb in (0, 1):
                which = 'robot_a' if rb == 0 else 'robot_b'
                if getattr(self.tracker, 'needs_raw_window', True):
                    window = self.graph_lib.build_raw_ref_window(
                        self.motion_id[:, rb], self.frame_id[:, rb], rb, self.tracker.ref_spec)
                else:
                    window = None  # 宽契约适配器(cordev)自取参考,跳过无用 gather
                actions[:, rb] = self.tracker.act(self.env.scene[which], window, rb)
            joint_action = torch.cat((actions[:, 0], actions[:, 1]), dim=-1)
            obs, reward, terminated, time_out, env_extras = self.env.step(joint_action)
            self._last_obs = obs
            if self.render_hook is not None:
                self.render_hook()
            active_f = active.float()
            rew_sum += reward * active_f
            da = damage_step_pre_reset(env_extras, 'a') * active_f
            db = damage_step_pre_reset(env_extras, 'b') * active_f
            dmg_a_sum += da
            dmg_b_sum += db
            # V2 逐控制步记录:帧指针推进前的 (motion, frame) 即本控制步正在播放的参考帧
            dmg_a_steps[step_i] = da
            dmg_b_steps[step_i] = db
            atom_a_steps[step_i] = self.atom_tab.in_atom_frames(self.motion_id[:, 0], self.frame_id[:, 0]) & active
            atom_b_steps[step_i] = self.atom_tab.in_atom_frames(self.motion_id[:, 1], self.frame_id[:, 1]) & active
            motion_a_steps[step_i] = self.motion_id[:, 0]
            motion_b_steps[step_i] = self.motion_id[:, 1]
            frame_a_steps[step_i] = self.frame_id[:, 0]
            frame_b_steps[step_i] = self.frame_id[:, 1]
            locked_a_steps[step_i] = self.atom_tab.locked(self.motion_id[:, 0], self.frame_id[:, 0]) & active
            # V2.1 打击接触:终止行实时缓冲已被 auto-reset 清零,读 prereset 快照;其余行读实时值
            reset_rows = (terminated | time_out).bool()
            hits_now = torch.where(reset_rows[:, None, None, None],
                                   self._strike_sensor.step_hits_prereset,
                                   self._strike_sensor.step_hits)
            strike_steps[step_i] = hits_now & active[:, None, None, None]
            fhits_now = torch.where(reset_rows[:, None, None, None],
                                    self._strike_sensor.step_force_hits_prereset,
                                    self._strike_sensor.step_force_hits)
            strike_force_steps[step_i] = fhits_now & active[:, None, None, None]
            active_steps[step_i] = active
            terminated_any |= terminated.bool()
            timeout_any |= time_out.bool()
            env_term |= (terminated | time_out).bool()
            done_any |= (terminated | time_out).bool()
            # 倒地状态跟踪(不终止):骨盆高度低于阈值记为 down,站→倒边沿记摔倒事件
            # (倒地后一般 <0.3,duck 类最低 ~0.55;倒地后仍可攻击,跟踪器有机会自行站起)
            za = self.env.scene['robot_a'].data.body_link_pos_w[:, 0, 2]
            zb = self.env.scene['robot_b'].data.body_link_pos_w[:, 0, 2]
            down_a = za < self.fall_height
            down_b = zb < self.fall_height
            fall_a_steps[step_i] = (down_a & ~self.down_a) & active
            fall_evt_a |= down_a & ~self.down_a
            fall_evt_b |= down_b & ~self.down_b
            self.down_a = down_a
            self.down_b = down_b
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
        return self._last_obs, rew_sum, done, {'dmg_dealt': dmg_b_sum, 'dmg_taken': dmg_a_sum,
                                               'fell_a': fall_evt_a, 'fell_b': fall_evt_b,
                                               'env_term': env_term,
                                               'terminated_any': terminated_any,
                                               'timeout_any': timeout_any,
                                               # ---- V2 增量(规格 §4/§8) ----
                                               'dmg_dealt_steps': dmg_b_steps,      # [L,n] robot_a 逐控制步输出伤害
                                               'atom_a_steps': atom_a_steps,        # [L,n] 播放帧∈[s,e](任意原子段clip)
                                               'motion_a_steps': motion_a_steps,    # [L,n] 逐控制步 motion id
                                               'locked_a_steps': locked_a_steps,    # [L,n] 逐控制步锁态
                                               'locked_bnd_a': locked_at_bnd[0],    # [n] macro 边界锁态
                                               'locked_bnd_b': locked_at_bnd[1],
                                               'jump_entry_a': jump_entry,          # [n] 本边界跳入 entry(起手)
                                               'jump_post_a': jump_post,            # [n] 跳入 post
                                               'jump_target_a': jump_target_a,      # [n] 跳转目标锚点(-1=续播)
                                               'fall_a_steps': fall_a_steps,        # [L,n] 逐控制步摔倒边沿
                                               # ---- V2.1 打击计分输入 ----
                                               'motion_b_steps': motion_b_steps,    # [L,n]
                                               'frame_a_steps': frame_a_steps,      # [L,n] 逐控制步帧号
                                               'frame_b_steps': frame_b_steps,      # [L,n]
                                               'strike_steps': strike_steps,        # [L,n,2,6,4] 打击接触矩阵
                                               'strike_force_steps': strike_force_steps,  # [L,n,2,6,4] 力>阈值命中矩阵
                                               'active_steps': active_steps,        # [L,n] 逐控制步有效行
                                               }

