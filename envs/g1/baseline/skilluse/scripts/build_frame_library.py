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

def segment_window(d, cat, guard_jp):
    """站姿回归切割:速度峰值定位动作,guard 距离最小值定边界。
    段=相邻最小值之间,含完整动作+收势回防。"""
    hv = hand_speed(d)
    T = len(hv)
    pos = d['body_pos_w']
    tv = np.linalg.norm(np.diff(pos[:, TORSO], axis=0), axis=-1) * FPS
    tv = np.concatenate([tv, tv[-1:]])
    is_punch = cat.split('_')[0] in ('lead', 'rear')
    sig = hv if is_punch else np.maximum(hv, tv * 1.5)

    if cat in ('idle', 'step_forward', 'step_back', 'step_left', 'turn'):
        return [(0, T - 1, float(sig.max()))]

    # guard 距离曲线
    gd = np.linalg.norm(d['joint_pos'] - guard_jp[None, :], axis=1)

    # 速度峰值检测
    th = 0.9 if is_punch else 0.6
    min_sep = 20
    peaks = []
    for t in range(2, T - 2):
        if sig[t] > th and sig[t] == max(sig[max(0,t-4):t+5]):
            if not peaks or t - peaks[-1] >= min_sep:
                peaks.append(t)
            elif sig[t] > sig[peaks[-1]]:
                peaks[-1] = t
    if not peaks:
        return []
    # 切点:相邻峰之间 guard 距离的最小值位置
    cuts = [0]
    for i in range(len(peaks) - 1):
        a, b = peaks[i], peaks[i+1]
        lo = a + (b - a) // 4   # 峰后 1/4 处开始找(避开动作本身)
        hi = b - (b - a) // 4
        if hi <= lo: lo, hi = a, b
        cuts.append(int(lo + np.argmin(gd[lo:hi])))
    cuts.append(T - 1)
    # 段:每段恰好包含一个峰
    segs = []
    for i, pk in enumerate(peaks):
        # 找 pk 所属的 cut 区间
        s0 = max(c for c in cuts if c <= pk)
        s1 = min(c for c in cuts if c > pk)
        segs.append((s0, s1, float(sig[pk])))
    # 去重合并
    uniq = []
    for s in segs:
        if not uniq or (s[0], s[1]) != (uniq[-1][0], uniq[-1][1]):
            uniq.append(s)
    return uniq

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # guard 参考姿态:idle 窗均值
    d_idle = np.load(SRC / 'kangning-001.npz')
    guard_jp = d_idle['joint_pos'][int(2*FPS):int(4*FPS)].mean(0)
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
                segs = segment_window(sub, cat, guard_jp)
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

