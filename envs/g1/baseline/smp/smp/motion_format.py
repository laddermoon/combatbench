"""RoboStriker MJCF-order npz loading and MimicKit frame conversion."""

from __future__ import annotations

import pickle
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

from .kinematics import quat_to_exp_map, wxyz_to_xyzw

FRAME_DIM = 35  # root_pos(3) + root_expmap(3) + joint_pos(29)


def load_robostriker_npz(path: str | Path) -> dict[str, np.ndarray]:
    data = _load_npz_validated(Path(path), allow_pickle=False)
    required = [
        "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w", "joint_names", "body_names",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"{path}: missing arrays {missing}")
    out = {k: data[k] for k in data.files}
    assert out["joint_pos"].shape[-1] == 29
    assert out["body_pos_w"].shape[-2:] == (30, 3)
    assert out["body_quat_w"].shape[-2:] == (30, 4)
    return out


def clip_fps(data: dict[str, np.ndarray], default: float = 50.0) -> float:
    if "fps" in data:
        return float(np.asarray(data["fps"]).reshape(-1)[0])
    return float(default)


def npz_to_mimickit_frames(data: dict[str, np.ndarray]) -> torch.Tensor:
    """Convert one clip to [T,35] MimicKit frames."""
    joint_pos = torch.as_tensor(data["joint_pos"], dtype=torch.float32)
    root_pos = torch.as_tensor(data["body_pos_w"][:, 0, :], dtype=torch.float32)
    root_quat_wxyz = torch.as_tensor(data["body_quat_w"][:, 0, :], dtype=torch.float32)
    root_quat_xyzw = wxyz_to_xyzw(root_quat_wxyz)
    root_expmap = quat_to_exp_map(root_quat_xyzw)
    frames = torch.cat([root_pos, root_expmap, joint_pos], dim=-1)
    assert frames.shape[-1] == FRAME_DIM
    return frames


def convert_npz_to_mimickit_pkl(npz_path: str | Path, out_path: str | Path) -> dict:
    data = load_robostriker_npz(npz_path)
    frames_t = npz_to_mimickit_frames(data)
    # MimicKit motion pickles use float64 frames in most released data, but its
    # loader casts through torch tensors. Keep float32 to avoid doubling disk use.
    payload = {
        "loop_mode": "CLAMP",
        "fps": clip_fps(data),
        "frames": frames_t.numpy().astype(np.float32),
        "source_npz": str(npz_path),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return {
        "path": str(out_path),
        "frames": int(frames_t.shape[0]),
        "fps": payload["fps"],
        "frame_dim": int(frames_t.shape[1]),
    }


def iter_robostriker_npz(data_dir: str | Path) -> list[Path]:
    base = Path(data_dir) / "motions_mjcf" / "boxing_20251226"
    files = sorted(base.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no npz clips found under {base}")
    return files
