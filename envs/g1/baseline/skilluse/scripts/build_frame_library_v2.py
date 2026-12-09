"""帧库构建 v2:一技能一片段,直接截连续窗口,不要求首尾姿态对齐。

预算 2000 帧分配逻辑:
- 拳类(进攻核心)48%: 6 种 x 160 帧
- 闪避(防御)24%: 4 种 x 120 帧
- 步法(移动)18%: 3 种 x 120 帧
- 转身 6% + idle 4%
截取策略:在用户标注窗口内,以运动活性(手速/躯干速度)峰值为中心截取定长窗口。
mirror 版本同步生成(帧数翻倍但不占预算——它们是免费变换)。
"""
import numpy as np, json
from pathlib import Path

SRC = Path('/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')
FPS = 50.0

# 用户标注窗口(秒)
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
CAT_BUDGET = {
  'lead_straight': 160, 'rear_straight': 160, 'lead_hook': 160, 'rear_hook': 160,
  'lead_uppercut': 160, 'rear_uppercut': 160,
  'slip': 120, 'duck': 120, 'pull': 120, 'roll': 120,
  'step_forward': 120, 'step_back': 120, 'step_left': 120,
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

def cut(d, n, cat):
    """截 n 帧连续窗口,活性质量最大。"""
    T = len(d['fps']) if 'fps' in d else len(d['joint_pos'])
    T = len(d['joint_pos'])
    if T <= n: return 0, T
    act = activity(d)
    # 滑动窗口活性总和
    cs = np.concatenate([[0], np.cumsum(act)])
    scores = cs[n:] - cs[:-n]
    # idle 反向:选活性最低的
    start = int(np.argmin(scores)) if cat == 'idle' else int(np.argmax(scores))
    return start, start + n

def slice_npz(d, a, b):
    out = {}
    for k in (d.files if hasattr(d, "files") else d.keys()):
        arr = d[k]
        out[k] = arr[a:b] if arr.ndim >= 1 and len(arr) >= b else arr
    return out

def main():
    sel = []
    clipdir = OUT / 'clips'
    clipdir.mkdir(parents=True, exist_ok=True)
    for f in clipdir.glob('*.npz'): f.unlink()
    total = 0
    for cat, (clip, t0, t1) in WINDOWS.items():
        budget = CAT_BUDGET[cat]
        results = []
        for variant, srcclip in [('src', clip), ('mirror', clip + '_mirror')]:
            try: d = load(srcclip)
            except FileNotFoundError:
                if variant == 'mirror': continue
                raise
            f0, f1 = int(t0 * FPS), int(min(t1 * FPS, len(d['joint_pos'])))
            win = slice_npz(d, f0, f1)
            n = min(budget, len(win['joint_pos']))
            a, b = cut(win, n, cat)
            seg = slice_npz(win, a, b)
            results.append((variant, srcclip, seg, f0 + a, f0 + b))
        # mirror 只在名单里导出,且步法等单窗口可能不足
        for variant, srcclip, seg, fa, fb in results:
            if variant == 'mirror' and cat not in MIRROR_CATS: continue
            name = f'{cat}_{len(sel):03d}'
            np.savez(clipdir / f'{name}.npz', **{k: seg[k] for k in seg})
            sel.append({'name': name, 'cat': cat, 'src': srcclip,
                        'src_frames': [int(fa), int(fb)], 'nframes': int(len(seg['joint_pos'])),
                        'mirror': variant == 'mirror'})
            if variant == 'src': total += len(seg['joint_pos'])
    json.dump(sel, open(OUT / 'selection.json', 'w'), indent=1)
    nsrc = sum(s['nframes'] for s in sel if not s['mirror'])
    print(f'[v2] {len(sel)} clips ({len(sel)-sum(1 for s in sel if s["mirror"])} src + mirrors), budget used {nsrc}/2000')
    for s in sel:
        if not s['mirror']:
            print(f"  {s['name']:<24} {s['cat']:<16} {s['nframes']:>4}f  {s['src']}:{s['src_frames'][0]/50:.1f}-{s['src_frames'][1]/50:.1f}s")

if __name__ == '__main__':
    main()
