"""CoreClip npz 参考后端——与 refmotion.RefMotion 同接口。

数据流差异（vs 上游 expmap pkl 后端）：
- 关节量直接就是 humanoid28 原生 hinge 弧度/速度（CONTROLLED_JOINTS 序），
  零转换、零语义错位——速度由 mocap 管线在 30Hz 网格有限差分得出。
- root_rot 直接是 wxyz 四元数；root 速度 npz 存机体系，此处转世界系
  对齐 MimicKit 奖励语义（char 侧 sim.char_state 也是世界系）。
- loop_mode=0（CLAMP）：clip 非循环，播完即终止 episode（DeepMimic
  2018 原版对非循环动作的惯例——不由本类处理，由 sim/termination 层判）。
"""
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .refmotion import KIN_JOINTS, hinge_layout
from .mathutil import compose_group_quat

# sim.py 中的常量在此复制避免循环依赖（值稳定）
HINGE_AXIS = {'right_elbow': 2, 'left_elbow': 2, 'right_knee': 1, 'left_knee': 1}
SPH_GROUPS = ['abdomen', 'neck', 'right_shoulder', 'left_shoulder',
              'right_hip', 'right_ankle', 'left_hip', 'left_ankle']


class CoreClipMotion:
    """单条 CoreClip npz 的参考库（接口对齐 RefMotion）。"""

    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        meta = json.loads(str(d['meta_json']))
        self.path = npz_path
        self.meta = meta
        dt = float(meta.get('control_dt', 1.0 / 30.0))
        self.fps = 1.0 / dt                       # 30
        self.loop_mode = 0                        # CLAMP（非循环 clip）
        T = d['joint_pos'].shape[0]
        self.n_frames = T
        self.duration = (T - 1) / self.fps

        # ---- 根 ----
        self.root_pos = np.asarray(d['root_pos'], dtype=np.float64)          # (T,3)
        rot_wxyz = np.asarray(d['root_rot'], dtype=np.float64)               # (T,4) wxyz
        self.root_quat = np.concatenate(
            [rot_wxyz[:, 1:4], rot_wxyz[:, 0:1]], axis=1)                    # xyzw
        # 机体系速度 → 世界系（逐帧旋转）
        rv_local = np.asarray(d['root_vel_local'], dtype=np.float64)
        rav_local = np.asarray(d['root_angular_vel_local'], dtype=np.float64)
        rots = R.from_quat(self.root_quat)   # scipy 用 xyzw
        self.root_vel = rots.apply(rv_local)         # (T,3) 世界系
        self.root_ang_vel = rots.apply(rav_local)    # (T,3) 世界系

        # ---- 关节（原生 hinge，CONTROLLED_JOINTS 序）----
        self.hinge_pos = np.asarray(d['joint_pos'], dtype=np.float64)        # (T,28)
        self.dof_vel = np.asarray(d['joint_vel'], dtype=np.float64)          # (T,28)

        # 组 quat（pose 奖励在 14 组四元数空间比较——保持上游语义）
        hl = hinge_layout()
        self.joint_quat = np.zeros((T, 14, 4), dtype=np.float64)
        self.joint_quat[:, :, 3] = 1.0
        for t in range(T):
            hp = self.hinge_pos[t]
            for g in SPH_GROUPS:
                angs = {}
                for i, (hinge, group, aidx, sph) in enumerate(hl):
                    if group == g:
                        angs[aidx] = hp[i]
                jidx = KIN_JOINTS.index(g)
                self.joint_quat[t, jidx] = compose_group_quat(
                    (angs.get(0, 0.0), angs.get(1, 0.0), angs.get(2, 0.0)), 'sph')
            for g, axis in HINGE_AXIS.items():
                jidx = KIN_JOINTS.index(g)
                for i, (hinge, group, aidx, sph) in enumerate(hl):
                    if group == g:
                        self.joint_quat[t, jidx] = compose_group_quat(hp[i], ('hinge', axis))

        # ---- 关键点 sidecar（世界系，管线 FK——用于交叉验证，奖励仍走 sim FK）----
        self.keypoint_pos = (np.asarray(d['keypoint_pos'], dtype=np.float64)
                             if 'keypoint_pos' in d else None)
        self.keypoint_names = meta.get('keypoint_names', [])

        # ---- RSI ----
        bad = set(int(x) for x in meta.get('rsi_bad_frames', []))
        self.rsi_ok_frames = [k for k in range(T) if k not in bad]

        # 原始帧留存（RSI 完整物理状态直写用）
        self._raw = {k: d[k] for k in
                     ('root_pos', 'root_rot', 'root_vel_local',
                      'root_angular_vel_local', 'joint_pos', 'joint_vel')}

    # ---------------------------------------------------------
    # RSI 完整物理状态（set_core_state 契约原样字段）
    # ---------------------------------------------------------
    def physical_state(self, k: int) -> Dict[str, np.ndarray]:
        return {key: np.asarray(self._raw[key][k]).copy() for key in self._raw}

    # ---------------------------------------------------------
    # RefMotion 接口
    # ---------------------------------------------------------
    def clamp_time(self, t: float) -> float:
        return float(np.clip(t, 0.0, self.duration))

    def _blend(self, t: float):
        t = self.clamp_time(t)
        x = t * self.fps
        i0 = int(np.floor(x))
        i1 = min(i0 + 1, self.n_frames - 1)
        a = x - i0
        return i0, i1, a

    def state_at(self, t: float) -> Dict[str, np.ndarray]:
        i0, i1, a = self._blend(t)
        out = {}
        out['root_pos'] = (1 - a) * self.root_pos[i0] + a * self.root_pos[i1]
        if i0 == i1 or a == 0.0:
            out['root_quat'] = self.root_quat[i0].copy()
        else:
            sl = Slerp([0, 1], R.from_quat([self.root_quat[i0], self.root_quat[i1]]))
            out['root_quat'] = sl([a])[0].as_quat()
        out['root_vel'] = (1 - a) * self.root_vel[i0] + a * self.root_vel[i1]
        out['root_ang_vel'] = (1 - a) * self.root_ang_vel[i0] + a * self.root_ang_vel[i1]

        jq = np.zeros((14, 4))
        for j in range(14):
            qa, qb = self.joint_quat[i0, j], self.joint_quat[i1, j]
            if i0 == i1 or a == 0.0:
                jq[j] = qa
            else:
                sl = Slerp([0, 1], R.from_quat([qa, qb]))
                jq[j] = sl([a])[0].as_quat()
        out['joint_quat'] = jq

        # hinge_pos：原生数据直接插值（不再走 quat 往返分解——同一表示）
        out['hinge_pos'] = (1 - a) * self.hinge_pos[i0] + a * self.hinge_pos[i1]
        out['dof_vel'] = (1 - a) * self.dof_vel[i0] + a * self.dof_vel[i1]
        return out


_cache: Dict[str, CoreClipMotion] = {}


def load_coreclip_motion(path: str) -> CoreClipMotion:
    key = str(Path(path).resolve())
    if key not in _cache:
        _cache[key] = CoreClipMotion(key)
    return _cache[key]
