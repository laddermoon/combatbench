"""帧库构建 v3:2048 个有效接入点(entry points)预算。

语义修正(v2 -> v3):
- 预算是"接入点"数——可被跳转/初始化定位的帧,不是总帧数
- tracker future_length=10,接入需要 10 帧稠密参考窗口,故每 clip 末 9 帧
  不能作为接入点,只作 padding 存在
- 镜像不再免费,与正片共享 2048 预算(它们是独立的可接入状态)

预算分配(entry points,合计 2048):
  拳类 x6 各 176(1056,51.6%)  闪避 x4 各 124(496,24.2%)
  步法: 前进 100/后退 100/左移 96(296,14.4%)
  转身 120(5.9%)  idle 80(3.9%)
镜像类别预算均分 src/mirror 两 clip。clip 实际长度 = 接入点数 + 9。
"""
import numpy as np, json
from pathlib import Path

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')
FPS = 50.0
PAD = 9  # 末 9 帧不作接入点

WINDOWS = {
  'lead_straight':  ('kangning-001', 6, 20),
  'rear_straight':  ('kangning-003', 2, 10),
  'lead_hook':      ('kangning-004', 2, 12),
  'rear_hook':      ('kangning-005', 2, 12),
  'lead_uppercut':  ('kangning-006', 2, 12),
  'rear_uppercut':  ('kangning-007', 2, 12),
  'step_forward':   ('kangning-010', 2, 4),
  'step_back':      ('kangning-010', 6, 8),
  'step_left':      ('kangning-011', 2, 3),
  'turn':           ('kangning-012', 13, 15),
  'slip':           ('kangning-013', 2, 12),
  'duck':           ('kangning-017', 2, 12),
  'pull':           ('kangning-016', 2, 12),
  'roll':           ('kangning-014', 2, 12),
  'idle':           ('kangning-001', 2, 4),
}
# 接入点预算
EP_BUDGET = {
  'lead_straight': 176, 'rear_straight': 176, 'lead_hook': 176, 'rear_hook': 176,
  'lead_uppercut': 176, 'rear_uppercut': 176,
  'slip': 124, 'duck': 124, 'pull': 124, 'roll': 124,
  'step_forward': 100, 'step_back': 100, 'step_left': 96,
  'turn': 120, 'idle': 80,
}
MIRROR_CATS = {'lead_straight','rear_straight','lead_hook','rear_hook','lead_uppercut','rear_uppercut',
               'slip','duck','pull','roll','step_left','turn'}

man = json.load(open(SRC.parent / 'boxing_20251226_manifest.json'))
bo = man['body_order']
LW, RW = bo.index('left_wrist_yaw_link'), bo.index('right_wrist_yaw_link')
TORSO = bo.index('torso_link')

def load(clip): return np.load(SRC / f'{clip}.npz')

def activity(d):
    pos = d['body_pos_w']
    hv = np.maximum(np.linalg.norm(np.diff(pos[:, LW], axis=0), axis=-1),
                    np.linalg.norm(np.diff(pos[:, RW], axis=0), axis=-1)) * FPS
    tv = np.linalg.norm(np.diff(pos[:, TORSO], axis=0), axis=-1) * FPS
    hv = np.concatenate([hv, hv[-1:]]); tv = np.concatenate([tv, tv[-1:]])
    return np.maximum(hv, tv)

def slice_npz(d, a, b):
    return {k: (arr[a:b] if arr.ndim >= 1 and len(arr) >= b else arr) for k, arr in
            ((k, d[k]) for k in (d.files if hasattr(d, 'files') else d.keys()))}

def expand_window(clip_len, f0, f1, need):
    """以标注窗口为中心向两侧扩展至 need 帧(受 clip 边界约束)。"""
    if f1 - f0 >= need: return f0, f1
    total_extra = need - (f1 - f0)
    lo = max(0, f0 - total_extra // 2)
    hi = min(clip_len, lo + need)
    lo = max(0, hi - need)
    return lo, hi

def cut(d, n, cat):
    """在窗口内截 n 帧连续段,活性质量最大(idle 反向)。"""
    T = len(d['joint_pos'])
    if T <= n: return 0, T
    act = activity(d)
    cs = np.concatenate([[0], np.cumsum(act)])
    scores = cs[n:] - cs[:-n]
    start = int(np.argmin(scores)) if cat == 'idle' else int(np.argmax(scores))
    return start, start + n

def main():
    assert sum(EP_BUDGET.values()) == 2048, sum(EP_BUDGET.values())
    sel = []
    clipdir = OUT / 'clips'
    clipdir.mkdir(parents=True, exist_ok=True)
    for f in clipdir.glob('*.npz'): f.unlink()
    total_ep = 0
    for cat, (clip, t0, t1) in WINDOWS.items():
        ep = EP_BUDGET[cat]
        sides = [('src', clip), ('mirror', clip + '_mirror')] if cat in MIRROR_CATS else [('src', clip)]
        ep_per = ep // len(sides) if cat in MIRROR_CATS else ep
        for variant, srcclip in sides:
            d = load(srcclip)
            T = len(d['joint_pos'])
            need = ep_per + PAD
            f0, f1 = int(t0 * FPS), min(int(t1 * FPS), T)
            f0, f1 = expand_window(T, f0, f1, need)
            win = slice_npz(d, f0, f1)
            n = min(need, len(win['joint_pos']))
            a, b = cut(win, n, cat)
            seg = slice_npz(win, a, b)
            real_n = len(seg['joint_pos'])
            name = f'{cat}_{len(sel):03d}'
            np.savez(clipdir / f'{name}.npz', **seg)
            sel.append({'name': name, 'cat': cat, 'src': srcclip,
                        'src_frames': [int(f0 + a), int(f0 + b)], 'nframes': int(real_n),
                        'entry_points': int(max(0, real_n - PAD)), 'mirror': variant == 'mirror'})
            total_ep += max(0, real_n - PAD)
    json.dump(sel, open(OUT / 'selection.json', 'w'), indent=1)
    total_frames = sum(s['nframes'] for s in sel)
    print(f'[v3] {len(sel)} clips, total frames {total_frames}, entry points {total_ep}/2048')
    for s in sel:
        print(f"  {s['name']:<24} {s['cat']:<15} {s['nframes']:>4}f ep={s['entry_points']:>4} {'mir' if s['mirror'] else 'src'}")
    if total_ep != 2048:
        print(f'!! entry point deficit: {2048 - total_ep}')

if __name__ == '__main__':
    main()
