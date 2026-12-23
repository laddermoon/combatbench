"""Bulk-encode the AMASS npz library into self-anchored 50-frame CPose segments.

Each segment: frames s+1..s+50 encoded with cpose_encode_clip, anchor = frame s
(follows the codec convention: anchor frame itself is not part of the window).
Output: (N, 50, 22) fp16 tensor + per-channel mean/std + clip index.

Reuses the frozen codec (single source of truth); no simulator needed since
npz files already carry FK body_pos_w/body_quat_w.
"""
import importlib.util, multiprocessing as mp, sys, time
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

_spec = importlib.util.spec_from_file_location(
    "cpose_v2", "/data1/mono/things/combatbench/envs/g1/baseline/cpose/cpose_v2.py")
_cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = _cpose
_spec.loader.exec_module(_cpose)

NPZ_DIR = Path('/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/amass_full_v1')
OUT = Path('/data1/dev/shot_ws/segments_v1.pt')
SEG, STRIDE = 50, 25


def encode_clip(path):
    try:
        d = _load_npz_validated(path)
        body_names = [str(x) for x in d['body_names']]
        pos = torch.from_numpy(d['body_pos_w'].astype(np.float32))   # (T,30,3)
        quat = torch.from_numpy(d['body_quat_w'].astype(np.float32))  # (T,30,4)
        T = pos.shape[0]
        if T < SEG + 2:
            return path.stem, None
        pelvis = body_names.index('pelvis')
        segs = []
        for s in range(0, T - SEG - 1, STRIDE):
            frames = pos[s + 1: s + 1 + SEG]          # (SEG,30,3)
            fquat = quat[s + 1: s + 1 + SEG]
            a_pos = pos[s, pelvis, :2]                # anchor xy
            a_quat = quat[s, pelvis]
            a_yaw = _cpose.yaw_of_quat(a_quat)
            ref = {'body_pos_w': frames.unsqueeze(0), 'body_quat_w': fquat.unsqueeze(0)}
            clip = _cpose.cpose_encode_clip(
                ref, a_pos.unsqueeze(0), a_yaw.unsqueeze(0), body_names=body_names)
            segs.append(clip.squeeze(0))              # (SEG,22)
        if not segs:
            return path.stem, None
        out = torch.stack(segs)                       # (n,SEG,22)
        # unwrap yaw channel (index 6) along time for continuity
        out[..., 6] = _cpose.unwrap_angle_time(out[..., 6])
        return path.stem, out.half()
    except Exception as e:
        return path.stem, f'ERROR {e}'


def main():
    files = sorted(NPZ_DIR.glob('*.npz'))
    print(f'{len(files)} clips')
    t0 = time.time()
    results, errors = [], 0
    with mp.Pool(96) as pool:
        for i, (stem, out) in enumerate(pool.imap_unordered(encode_clip, files, chunksize=8)):
            if out is None or isinstance(out, str):
                errors += 1
                if isinstance(out, str) and errors < 5:
                    print(stem, out)
            else:
                results.append((stem, out))
            if (i + 1) % 4000 == 0:
                print(f'{i+1}/{len(files)} in {time.time()-t0:.0f}s', flush=True)
    n_seg = sum(r[1].shape[0] for r in results)
    print(f'encoded {len(results)} clips, {n_seg} segments, {errors} skipped/errors, {time.time()-t0:.0f}s')

    names, starts, lens = [], [0], []
    chunks = []
    for stem, out in results:
        names.append(stem)
        chunks.append(out)
        lens.append(out.shape[0])
        starts.append(starts[-1] + out.shape[0])
    data = torch.cat(chunks)                          # (N,50,22) fp16
    x = data.float()
    mean = x.mean(dim=(0, 1))
    std = x.std(dim=(0, 1)).clamp_min(1e-3)
    torch.save({
        'segments': data, 'mean': mean, 'std': std,
        'clip_names': names, 'clip_starts': torch.tensor(starts[:-1]), 'clip_nseg': torch.tensor(lens),
        'seg_len': SEG, 'stride': STRIDE, 'format': 'cpose_v2_selfanchored_v1',
    }, OUT)
    print(f'saved {OUT} shape {tuple(data.shape)}')


if __name__ == '__main__':
    main()
