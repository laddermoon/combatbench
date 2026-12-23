#!/usr/bin/env python3
"""v2_base 动作基础库构建脚本 —— 自包含,可完整复现。

溯源原则: 全部帧数据直接从原始源 data/amass/motions_mjcf/amass_core_v1 提取,
不经过 v1 frame_library 的中间加工。标注帧号通过已验证的换算链映射回源帧:

  普通 clip:   标注帧 = v1库帧;  v1帧f ↔ 源帧 f0+f        (零误差验证)
  转身×2:      标注帧 = 加速帧;  加速帧a ↔ 源帧 2a         (f0=0, 窗口0-125, stride2)
  起身×2:      标注帧 = 加速帧;  加速帧a ↔ 源帧 W0+2a      (prone W0=75, supine W0=50)

加速链的速度场(joint_vel/body_lin_vel_w/body_ang_vel_w)×2 保持物理一致性。
标注区间 [skill_start, skill_end] 为闭区间(含端点)。

复现: 在 combatbench 根目录外无依赖,直接 python3 build_v2_base.py
产物: npz/*.npz + videos/*.mp4 + MANIFEST.json
"""
import json, os, subprocess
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

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = '/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1'
LIB_VIDEOS = '/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf/videos'
ANNOTATOR_VIDEOS = os.path.join(HERE, '..', 'annotator', 'videos')
ANNOT = os.path.join(HERE, '..', 'atom_annotations.json')
FPS = 50

TS_KEYS = ['joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']
VEL_KEYS = {'joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'}

EXCLUDE = {'accad_mawt_e21_duck_left', 'accad_mawt_e22_duck_right'}  # v2 移除蹲闪

# ---- 换算链定义 ----
# v1 库帧f ↔ 源帧 f0+f;仅 quick_retreat f0 非零(源自 clips_meta.json,已零误差验证)
F0 = {'accad_mawt_e6_quick_retreat': 50}

# v1 各 clip 真实帧数(尾部之外的 padding 是冻结重复帧,标注落进去 = 语义"到结尾",钳到最后的真实帧)
import json as _json
_meta = _json.load(open('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf/clips_meta.json'))
_meta_entries = list(_meta.values()) if isinstance(_meta, dict) else _meta
N_REAL = {m['name']: m['n_real'] for m in _meta_entries}
TURNS = {'accad_mawt_e1_turn_around_right', 'accad_mawt_e2_turn_around_left'}
GETUPS = {'getup_prone_cmu_140_01': ('cmu_140_01', 75), 'getup_supine_cmu_140_08': ('cmu_140_08', 50)}

def chain_for(name):
    """返回 (src_name, 换算函数annot_frame->source_frame, stride, vel_scale, 视频路径)"""
    if name in TURNS:
        return (name, lambda a: 2 * a, 2, 2.0, os.path.join(ANNOTATOR_VIDEOS, f'{name}_ref.mp4'))
    if name in GETUPS:
        src_base, w0 = GETUPS[name]
        return (src_base, lambda a: w0 + 2 * a, 2, 2.0, os.path.join(ANNOTATOR_VIDEOS, f'{name}_ref.mp4'))
    f0 = F0.get(name, 0)
    return (name, lambda f: f0 + f, 1, 1.0, os.path.join(LIB_VIDEOS, f'{name}_ref.mp4'))

def extract(npz_path, frame_indices, vel_scale, out_path):
    d = _load_npz_validated(npz_path, allow_pickle=True)
    out = {}
    idx = np.array(frame_indices)
    for k in d.keys():
        arr = d[k]
        if k in TS_KEYS:
            seg = arr[idx].copy()
            if k in VEL_KEYS and vel_scale != 1.0:
                seg = seg * vel_scale
            out[k] = seg
        else:
            out[k] = arr
    np.savez(out_path, **out)
    return len(idx)

def cut_video(src_vid, f_start, f_end, out_path):
    """帧精确截取 [f_start, f_end] 闭区间,重编码保证帧级精确。"""
    subprocess.run([
        'ffmpeg', '-y', '-v', 'error', '-i', src_vid,
        '-vf', f"select='between(n,{f_start},{f_end})',setpts=N/{FPS}/TB",
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out_path,
    ], check=True)

def main():
    annots = json.load(open(ANNOT))['clips']
    manifest = {}
    os.makedirs(f'{HERE}/npz', exist_ok=True)
    os.makedirs(f'{HERE}/videos', exist_ok=True)
    for name in sorted(annots):
        if name in EXCLUDE:
            continue
        a = annots[name]
        ss, se = a['skill_start'], a['skill_end']
        src_name, to_src, stride, vscale, vid_path = chain_for(name)
        # 未标起止 = 全 clip(本版实际全部标了,保留语义兜底)
        if ss is None: ss = 0
        src_npz = os.path.join(SRC, src_name + '.npz')
        total_src = _load_npz_validated(src_npz)['joint_pos'].shape[0]
        if se is None:
            # 找到不越界的最大标注帧
            se = ss
            while to_src(se + stride) < total_src:
                se += stride
        clamped = False
        if stride == 1 and name in N_REAL and se > N_REAL[name] - 1:
            se = N_REAL[name] - 1  # 标注落入 padding 冻结区,钳到最后真实帧
            clamped = True
        frames = list(range(ss, se + 1))
        src_frames = [to_src(f) for f in frames]
        assert src_frames[-1] < total_src, f'{name}: 源帧越界 {src_frames[-1]} >= {total_src}'
        nf = extract(src_npz, src_frames, vscale, f'{HERE}/npz/{name}.npz')
        cut_video(vid_path, ss, se, f'{HERE}/videos/{name}.mp4')
        manifest[name] = {
            'source_npz': f'amass_core_v1/{src_name}.npz',
            'annotation_window': [a['skill_start'], a['skill_end']],
            'atom_window': [a['atom_start'], a['atom_end']],
            'source_frame_of_annot_start': src_frames[0],
            'source_frame_of_annot_end': src_frames[-1],
            'stride': stride, 'velocity_scale': vscale,
            'output_frames': nf, 'duration_s': round(nf / FPS, 2),
            'chain': 'accel2x' if stride == 2 else 'direct',
        }
        if clamped:
            manifest[name]['end_clamped_to_last_real_frame'] = True
        print(f'{name:48s} annot[{ss},{se}] -> 源帧[{src_frames[0]}..{src_frames[-1]}] stride{stride} -> {nf}帧/{nf/FPS:.2f}s')
    json.dump(manifest, open(f'{HERE}/MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
    print(f'\n共 {len(manifest)} clips,MANIFEST.json 已写入')

if __name__ == '__main__':
    main()
