#!/usr/bin/env python3
"""v2 动作库数据管线 —— 从原始源数据到 padded clip,自包含可复现。

输入:
  源数据:  data/amass/motions_mjcf/amass_core_v1/*.npz + videos/amass_core_v1/*.mp4(逐帧对齐)
  标注:    ../atom_annotations.json(skill_start/skill_end/atom_start/atom_end,标注帧号)

Padding 规则(用户定义):
  有效长度 T = n_anchor*5 + 9,其中 n_anchor = ceil(L/5),L = 标注窗长度(帧)
  - 标注帧必须落在前 n_anchor*5 帧内(由 n_anchor 取 ceil 保证)
  - n_anchor*5 内的空缺帧(最多4帧): 用源数据后续帧补齐(加速链同步加速)
  - +9 区域: 优先源数据后续帧,源耗尽则重复最后一帧
  (实现上两段统一: 链延续有效则用真帧,否则重复最后有效帧)

产物:
  out/npz/<name>.npz              T 帧,padded
  out/videos_raw/<name>.mp4       L 帧,pre-padding(纯标注段)
  out/videos_padded/<name>.mp4    T 帧,post-padding(与 npz 逐帧一致,含重复尾帧)
  out/MANIFEST.json               逐 clip 链/帧数/填充明细

复现: python3 build_clips.py  (依赖 cv2/numpy/ffmpeg 仅 cv2/numpy)
"""
import json, math, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
AMASS = '/data1/mono/things/combatbench/envs/g1/baseline/data/amass'
SRC_NPZ = os.path.join(AMASS, 'motions_mjcf', 'amass_core_v1')
SRC_VID = os.path.join(AMASS, 'videos', 'amass_core_v1')
ANNOT = os.path.join(HERE, '..', 'atom_annotations.json')
OUT = os.path.join(HERE, 'out')
FPS = 50

TS_KEYS = ['joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w']
VEL_KEYS = {'joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'}
EXCLUDE = {'accad_mawt_e21_duck_left', 'accad_mawt_e22_duck_right', 'accad_mawt_e19_dodge_left'}  # v2: 蹲闪×2 + dodge_left原版(保留_t2)

# 换算链(已零误差验证,见 SKILL_LIB.md):
F0 = {'accad_mawt_e6_quick_retreat': 50}
TURNS = {'accad_mawt_e1_turn_around_right', 'accad_mawt_e2_turn_around_left'}
GETUPS = {'getup_prone_cmu_140_01': ('cmu_140_01', 75), 'getup_supine_cmu_140_08': ('cmu_140_08', 50)}
# v1 n_real 表(用于把落入 padding 冻结区的标注 end 钳到最后真实帧)
_meta = json.load(open('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_amass_rf/clips_meta.json'))
N_REAL = {m['name']: m['n_real'] for m in (list(_meta.values()) if isinstance(_meta, dict) else _meta)}

def chain_for(name):
    """-> (src_name, annot_frame->source_frame, vel_scale)"""
    if name in TURNS:
        return name, lambda a: 2 * a, 2.0
    if name in GETUPS:
        src_base, w0 = GETUPS[name]
        return src_base, lambda a: w0 + 2 * a, 2.0
    f0 = F0.get(name, 0)
    return name, lambda f: f0 + f, 1.0

def build(name, annot):
    ss, se = annot['skill_start'], annot['skill_end']
    if ss is None: ss = 0
    src_name, to_src, vscale = chain_for(name)
    src_npz_path = os.path.join(SRC_NPZ, src_name + '.npz')
    src_vid_path = os.path.join(SRC_VID, src_name + '.mp4')
    src_len = int(np.load(src_npz_path)['joint_pos'].shape[0])

    clamped = False
    if name in N_REAL and se is not None and se > N_REAL[name] - 1 and name not in TURNS and name not in GETUPS:
        se = N_REAL[name] - 1
        clamped = True
    if se is None:  # 兜底: 未标end=用到最后可行帧
        se = ss
        while to_src(se + 1) < src_len:
            se += 1

    L = se - ss + 1
    n_anchor = math.ceil(L / 5)
    T = n_anchor * 5 + 9

    # 输出帧 i → 源帧索引;源耗尽则重复最后有效帧
    out_src_idx, repeated = [], 0
    last_valid = None
    for i in range(T):
        sf = to_src(ss + i)
        if sf < src_len:
            out_src_idx.append(sf)
            last_valid = sf
        else:
            out_src_idx.append(last_valid if last_valid is not None else 0)
            repeated += 1
    real_fill = (T - L) - repeated

    # ---- npz ----
    d = np.load(src_npz_path, allow_pickle=True)
    idx = np.array(out_src_idx)
    out = {}
    for k in d.keys():
        arr = d[k]
        if k in TS_KEYS:
            seg = arr[idx].copy()
            if k in VEL_KEYS and vscale != 1.0:
                seg = seg * vscale
            out[k] = seg
        else:
            out[k] = arr
    np.savez(os.path.join(OUT, 'npz', name + '.npz'), **out)

    # ---- 视频: 源视频逐帧对齐源 npz,按相同索引取帧;重复帧重复画面 ----
    cap = cv2.VideoCapture(src_vid_path)
    need_min, need_max = min(out_src_idx), max(out_src_idx)
    frames_memo = {}
    pos = 0
    while pos <= need_max:
        ok, frame = cap.read()
        if not ok:
            break
        if pos >= need_min:
            frames_memo[pos] = frame
        pos += 1
    cap.release()
    # 索引落在视频外的(理论上视频=npz等长,兜底): 用最接近的已有帧
    def vframe(sf):
        if sf in frames_memo:
            return frames_memo[sf]
        cands = [k for k in frames_memo if k <= sf]
        return frames_memo[max(cands)] if cands else frames_memo[min(frames_memo)]

    sample = vframe(out_src_idx[0])
    h, w = sample.shape[:2]
    import subprocess as _sp
    for subdir, nfr, tag in [('videos_raw', L, 'raw'), ('videos_padded', T, 'padded')]:
        # ffmpeg libx264 编码(rawvideo 管道喂帧),兼容性优先于体积
        out_path = os.path.join(OUT, subdir, name + '.mp4')
        proc = _sp.Popen([
            'ffmpeg', '-y', '-v', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(FPS), '-i', '-',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
            '-movflags', '+faststart', out_path,
        ], stdin=_sp.PIPE)
        for i in range(nfr):
            proc.stdin.write(vframe(out_src_idx[i]).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        assert rc == 0, f'{name} {tag} ffmpeg 编码失败 rc={rc}'

    return {
        'source_npz': f'amass_core_v1/{src_name}.npz',
        'annotation_window': [annot['skill_start'], annot['skill_end']],
        'atom_window': [annot['atom_start'], annot['atom_end']],
        'L_annotated': L, 'n_anchor': n_anchor, 'T_total': T,
        'fill_real': real_fill, 'fill_repeated': repeated,
        'source_frame_range': [out_src_idx[0], int(idx[L-1])],
        'velocity_scale': vscale,
        'end_clamped': clamped or None,
    }

def main():
    for sd in ['npz', 'videos_raw', 'videos_padded']:
        os.makedirs(os.path.join(OUT, sd), exist_ok=True)
    annots = json.load(open(ANNOT))['clips']
    manifest = {}
    for name in sorted(annots):
        if name in EXCLUDE:
            continue
        m = build(name, annots[name])
        manifest[name] = m
        print(f"{name:48s} L={m['L_annotated']:3d} anchor={m['n_anchor']:2d} T={m['T_total']:3d} "
              f"fill(real={m['fill_real']:2d},rep={m['fill_repeated']:2d})")
    json.dump(manifest, open(os.path.join(OUT, 'MANIFEST.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'\n共 {len(manifest)} clips → {OUT}')

if __name__ == '__main__':
    main()
