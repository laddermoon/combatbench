"""帧库构建:按 2000 帧预算从 86 clips 中选材。

流程:
1. 用户语义窗口(XBOX spec)内做速度峰值原子切分
2. 按类别预算分配帧数,优先质量高的原子段
3. 输出 npz 片段(mjlab_motion_npz_v1 兼容)+ 元数据(语义/来源/帧索引)
"""
import numpy as np, json, os, sys
from pathlib import Path

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')
FPS = 50.0
BUDGET = 2000

# 用户标注窗口(秒)-> 帧; 格式 clip:(t0,t1)
WINDOWS = {
  'lead_straight':  [('kangning-001', 6, 20), ('kangning-002', 2, 10)],
  'rear_straight':  [('kangning-003', 2, 10)],
  'lead_hook':      [('kangning-004', 2, 12)],
  'rear_hook':      [('kangning-005', 2, 12)],
  'lead_uppercut':  [('kangning-006', 2, 12)],
  'rear_uppercut':  [('kangning-007', 2, 12)],
  'step_forward':   [('kangning-010', 2, 4)],
  'step_back':      [('kangning-010', 6, 8)],
  'step_left':      [('kangning-011', 2, 3)],
  'turn':           [('kangning-012', 13, 15)],
  'slip':           [('kangning-013', 2, 12)],
  'duck':           [('kangning-017', 2, 12)],
  'pull':           [('kangning-016', 2, 12)],
  'roll':           [('kangning-014', 2, 12)],
  'idle':           [('kangning-001', 2, 4)],
}
# 类别预算分配(帧)
CAT_BUDGET = {
  'lead_straight': 200, 'rear_straight': 200, 'lead_hook': 180, 'rear_hook': 180,
  'lead_uppercut': 160, 'rear_uppercut': 160,
  'step_forward': 110, 'step_back': 110, 'step_left': 90,
  'turn': 90,
  'slip': 130, 'duck': 130, 'pull': 110, 'roll': 110,
  'idle': 150,
}
# 镜像补齐:拳类/闪避类需要另一侧——mirror 版本窗口时间相同
MIRROR_CATS = {'lead_straight','rear_straight','lead_hook','rear_hook','lead_uppercut','rear_uppercut',
               'slip','duck','pull','roll','step_left','turn'}

man = json.load(open(SRC.parent / 'boxing_20251226_manifest.json'))
bo = man['body_order']
LW, RW = bo.index('left_wrist_yaw_link'), bo.index('right_wrist_yaw_link')
TORSO = bo.index('torso_link')

def load(clip):
    return np.load(SRC / f'{clip}.npz')

def hand_speed(d):
    pos = d['body_pos_w']
    v = np.maximum(
        np.linalg.norm(np.diff(pos[:, LW], axis=0), axis=-1),
        np.linalg.norm(np.diff(pos[:, RW], axis=0), axis=-1)) * FPS
    return np.concatenate([v, v[-1:]])

def segment_window(d, cat):
    """峰值中心原子切分:局部最大值->向两侧谷扩展。返回 [(f0,f1,peak)]。"""
    hv = hand_speed(d)
    T = len(hv)
    pos = d['body_pos_w']
    tv = np.linalg.norm(np.diff(pos[:, TORSO], axis=0), axis=-1) * FPS
    tv = np.concatenate([tv, tv[-1:]])
    is_punch = cat.split('_')[0] in ('lead', 'rear')
    sig = hv if is_punch else np.maximum(hv, tv * 1.5)

    # 特殊类别:整窗为一段
    if cat in ('idle', 'step_forward', 'step_back', 'step_left', 'turn'):
        return [(0, T - 1, float(sig.max()))]

    # 峰值检测:阈值+最小间距
    th = 0.9 if is_punch else 0.6
    min_sep = 15
    peaks = []
    for t in range(2, T - 2):
        if sig[t] > th and sig[t] == max(sig[max(0,t-4):t+5]):
            if not peaks or t - peaks[-1] >= min_sep:
                peaks.append(t)
            elif sig[t] > sig[peaks[-1]]:
                peaks[-1] = t
    # 每个峰值向两侧扩展到谷(sig < 0.45 或半宽 20 帧)
    segs = []
    for i, pk in enumerate(peaks):
        lo, hi = pk, pk
        while lo > 0 and sig[lo] > 0.45 and pk - lo < 25: lo -= 1
        while hi < T - 1 and sig[hi] > 0.45 and hi - pk < 30: hi += 1
        # 相邻峰之间中点为界
        if i + 1 < len(peaks):
            hi = min(hi, (pk + peaks[i+1]) // 2)
        if i > 0:
            lo = max(lo, (peaks[i-1] + pk) // 2)
        segs.append((lo, hi, float(sig[pk])))
    return segs

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lib = []  # {cat, clip, mirror, f0, f1, nframes, peak}
    for cat, wins in WINDOWS.items():
        for clip, t0, t1 in wins:
            for mirror in ([False, True] if cat in MIRROR_CATS else [False]):
                cname = clip + ('_mirror' if mirror else '')
                f = SRC / f'{cname}.npz'
                if not f.exists(): continue
                d = np.load(f)
                f0, f1 = int(t0 * FPS), int(t1 * FPS)
                sub = {k: d[k][f0:f1] if d[k].ndim > 0 and d[k].shape[0] == d['joint_pos'].shape[0] else d[k] for k in d.files}
                segs = segment_window(sub, cat)
                for s0, s1, pk in segs:
                    nf = s1 - s0
                    if nf >= 12:
                        lib.append({'cat': cat, 'clip': cname, 'f0': f0 + s0, 'f1': f0 + s1,
                                    'nframes': nf, 'peak': pk})
    # 预算分配:每类按 peak 质量优先选,直到用完类别预算
    selected = []
    for cat, budget in CAT_BUDGET.items():
        cands = sorted([s for s in lib if s['cat'] == cat], key=lambda x: -x['peak'])
        used = 0
        for s in cands:
            if used + s['nframes'] > budget: 
                # 截断最后一个以填满预算(从动作峰值向两侧保留)
                remain = budget - used
                if remain >= 20:
                    s = dict(s); s['f1'] = s['f0'] + remain; s['nframes'] = remain
                    selected.append(s); used += remain
                break
            selected.append(s); used += s['nframes']
    total = sum(s['nframes'] for s in selected)
    print(f"[select] {len(selected)} segments, total {total} frames (budget {BUDGET})")
    for cat in CAT_BUDGET:
        ss = [s for s in selected if s['cat'] == cat]
        print(f"  {cat:<16} {len(ss):>2} segs {sum(s['nframes'] for ss in ss):>4} frames")
    json.dump(selected, open(OUT / 'selection.json', 'w'), indent=1)
    print(f"[out] {OUT}/selection.json")

if __name__ == '__main__':
    main()

def export_clips():
    """把 selection 导出为 npz 片段库。"""
    sel = json.load(open(OUT / 'selection.json'))
    clip_dir = OUT / 'clips'
    clip_dir.mkdir(exist_ok=True)
    keys_copy = ['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w']
    meta = []
    for i, s in enumerate(sel):
        d = np.load(SRC / f"{s['clip']}.npz")
        out = {}
        for k in keys_copy:
            out[k] = d[k][s['f0']:s['f1']]
        for k in d.files:
            if k not in keys_copy:
                out[k] = d[k]
        name = f"{s['cat']}_{i:03d}"
        np.savez_compressed(clip_dir / f'{name}.npz', **out)
        meta.append({**s, 'name': name, 'file': f'clips/{name}.npz'})
    json.dump(meta, open(OUT / 'library_meta.json', 'w'), indent=1)
    print(f"[export] {len(meta)} clips -> {clip_dir}")

