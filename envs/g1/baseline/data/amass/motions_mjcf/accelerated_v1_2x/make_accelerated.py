#!/usr/bin/env python3
"""时间加速管线: 隔帧抽样(stride=2)+速度场×2,保持物理一致性。
位置/姿态量按 stride-2 抽样; 速度量(joint_vel/body_lin_vel_w/body_ang_vel_w)同步 ×2。
fps 仍为 50 —— 数据仍是 50fps,动作本身快一倍。
用于: getup_candidates_v1_2x(起身), 本目录(转身等加速clip)。
"""
import numpy as np, sys, os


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


SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'amass_core_v1')
VEL_KEYS = {'joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'}

def accelerate(src_npz, f0, f1, out_npz, stride=2):
    d = _load_npz_validated(src_npz, allow_pickle=True)
    out = {}
    for k in d.keys():
        arr = d[k]
        if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] > 100 and arr.dtype != object:
            seg = arr[f0:f1:stride].copy()
            if k in VEL_KEYS:
                seg = seg * stride
            out[k] = seg
        else:
            try:
                out[k] = arr.item() if arr.shape == () else arr
            except Exception:
                out[k] = arr
    np.savez(out_npz, **out)
    nf = out['joint_pos'].shape[0]
    print(f'{os.path.basename(out_npz)}: {f1-f0}帧 -> {nf}帧 ({nf/50:.2f}s)')

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ['accad_mawt_e1_turn_around_right', 'accad_mawt_e2_turn_around_left']:
        accelerate(os.path.join(SRC_DIR, name + '.npz'), 0, 125,
                   os.path.join(here, name + '.npz'))
