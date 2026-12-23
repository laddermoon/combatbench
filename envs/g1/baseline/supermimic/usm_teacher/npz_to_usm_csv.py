"""Convert mjlab_motion_npz_v1 clips to UniSuperMimic/LAFAN1 CSV format.

CSV contract (from UniSuperMimic MotionLib): header-less, one row per frame,
36 columns = root xyz(3) + root quat xyzw(4) + 29 joint angles in G1_JOINT_NAMES
order. Our npz is 50 Hz; train with env.commands.motion.src_fps=50.0 to avoid
resampling loss.
"""
import sys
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

G1_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


def convert(npz_path: Path, out_path: Path) -> dict:
    d = _load_npz_validated(npz_path)
    joint_names = [str(n) for n in d["joint_names"]]
    body_names = [str(n) for n in d["body_names"]]
    assert int(d["fps"][0]) == 50, f"expected 50fps, got {d['fps']}"
    pelvis_idx = body_names.index("pelvis")

    root_pos = d["body_pos_w"][:, pelvis_idx, :]                      # (T,3)
    root_quat_wxyz = d["body_quat_w"][:, pelvis_idx, :]               # (T,4) wxyz
    root_quat_xyzw = np.concatenate([root_quat_wxyz[:, 1:4], root_quat_wxyz[:, 0:1]], axis=1)

    order = [joint_names.index(n) for n in G1_JOINT_NAMES]
    joints = d["joint_pos"][:, order]                                  # (T,29)

    T = root_pos.shape[0]
    rows = np.concatenate([root_pos, root_quat_xyzw, joints], axis=1)
    assert rows.shape == (T, 36), rows.shape

    # sanity: no NaN, quats normalized
    assert np.isfinite(rows).all(), f"NaN in {npz_path}"
    norms = np.linalg.norm(root_quat_xyzw, axis=1)
    assert np.abs(norms - 1).max() < 1e-3, f"quat not normalized: {norms.min()}..{norms.max()}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_path, rows, delimiter=",", fmt="%.6f")
    return {"clip": npz_path.stem, "frames": T, "seconds": T / 50.0}


def main():
    src_root = Path(sys.argv[1])
    out_root = Path(sys.argv[2])
    npzs = sorted(src_root.glob("*.npz"))
    assert npzs, f"no npz in {src_root}"
    total_frames = 0
    for p in npzs:
        info = convert(p, out_root / (p.stem + ".csv"))
        total_frames += info["frames"]
    print(f"converted {len(npzs)} clips, {total_frames} frames, {total_frames/50/3600:.2f} h")


if __name__ == "__main__":
    main()
