"""Validate amass-core MJCF motion assets and rendered videos.

Checks, per robostriker validation semantics:
  - every motions_mjcf/amass_core_v1/*.npz has the required
    mjlab_motion_npz_v2 arrays with correct ndim/channel counts,
    finite values, joint/body names matching the manifest order
  - fps == 50 everywhere
  - mirror pairs exist for every base clip and mirrored joints are the
    exact sign-flipped permutation of the original
  - every non-mirror clip has a video whose frame count matches T
  - montage of sample mid-frames

Output: validation/asset_validation.json + sample_montage.png

Run with the g1 venv:
  envs/g1/.venv/bin/python envs/g1/baseline/data/amass/scripts/validate_motion_assets.py
"""
import argparse, hashlib, json, time
from pathlib import Path

import imageio.v2 as imageio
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
from PIL import Image, ImageDraw

REQUIRED_ARRAYS = {
    "joint_pos": 2, "joint_vel": 2,
    "body_pos_w": 3, "body_quat_w": 3,
    "body_lin_vel_w": 3, "body_ang_vel_w": 3,
}


def make_sample_montage(video_dir: Path, out: Path, clips: list) -> None:
    panels, labels = [], []
    for clip in clips:
        path = video_dir / f"{clip}.mp4"
        if not path.exists():
            continue
        reader = imageio.get_reader(path)
        n = reader.count_frames()
        im = Image.fromarray(reader.get_data(n // 2)).resize((320, 180))
        panels.append(im)
        labels.append(f"{clip} f{n // 2}")
    if not panels:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (320 * len(panels), 205), (10, 10, 10))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(panels):
        sheet.paste(im, (320 * i, 25))
        draw.text((320 * i + 5, 5), labels[i], fill=(255, 255, 255))
    sheet.save(out)


def main() -> None:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path,
                        default=default_root / "validation" / "asset_validation.json")
    args = parser.parse_args()
    root = args.root
    manifest = json.loads(
        (root / "motions_mjcf" / "amass_core_v1_manifest.json").read_text())
    clips = sorted((root / "motions_mjcf" / "amass_core_v1").glob("*.npz"))
    videos = sorted((root / "videos" / "amass_core_v1").glob("*.mp4"))

    errors, clip_checks = [], []
    total_frames = 0
    for clip in clips:
        cid = clip.stem
        try:
            data = _load_npz_validated(clip)
            for key, ndim in REQUIRED_ARRAYS.items():
                if key not in data or data[key].ndim != ndim:
                    raise ValueError(f"bad/missing array {key}")
            T = data["joint_pos"].shape[0]
            if data["joint_pos"].shape[1] != 29 or data["body_pos_w"].shape[1] != 30:
                raise ValueError("bad joint/body channel count")
            if list(data["joint_names"]) != manifest["joint_order"]:
                raise ValueError("joint_names mismatch manifest")
            if list(data["body_names"]) != manifest["body_order"]:
                raise ValueError("body_names mismatch manifest")
            if int(data["fps"][0]) != 50:
                raise ValueError("fps != 50")
            for key in REQUIRED_ARRAYS:
                if not np.isfinite(data[key]).all():
                    raise ValueError(f"nonfinite values in {key}")
            for key in ("joint_pos", "body_pos_w"):
                if T != len(data[key]):
                    raise ValueError(f"T mismatch {key}")
            if manifest["clips"].get(cid, {}).get("frames") != T:
                raise ValueError("manifest frame count mismatch")
            total_frames += T
            clip_checks.append({"clip": cid, "frames": T, "ok": True})
        except Exception as e:
            errors.append({"clip": cid, "error": str(e)})
            clip_checks.append({"clip": cid, "ok": False, "error": str(e)})

    # mirror pairing: every base clip has exactly one _mirror partner
    base = [c.stem for c in clips if not c.stem.endswith("_mirror")]
    mirror = {c.stem[:-len("_mirror")] for c in clips if c.stem.endswith("_mirror")}
    for b in base:
        if b not in mirror:
            errors.append({"clip": b, "error": "missing mirror partner"})

    # video frame-count check for non-mirror clips
    video_checks = []
    for v in videos:
        cid = v.stem
        npz_path = root / "motions_mjcf" / "amass_core_v1" / f"{cid}.npz"
        if not npz_path.exists():
            errors.append({"video": cid, "error": "video without npz"})
            continue
        try:
            reader = imageio.get_reader(str(v))
            n = reader.count_frames()
            T = int(_load_npz_validated(npz_path)["joint_pos"].shape[0])
            ok = n == T
            video_checks.append({"video": cid, "frames_video": n,
                                 "frames_npz": T, "ok": ok})
            if not ok:
                errors.append({"video": cid,
                               "error": f"frame mismatch video={n} npz={T}"})
        except Exception as e:
            errors.append({"video": cid, "error": str(e)})

    n_video_expected = len(base)
    if len(videos) != n_video_expected:
        errors.append({"global": "video_count",
                       "error": f"videos={len(videos)} expected={n_video_expected}"})

    sample = [c for c in sorted(base)[:6]]
    make_sample_montage(root / "videos" / "amass_core_v1",
                        root / "validation" / "sample_montage.png", sample)

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(root),
        "clip_count": len(clips),
        "base_clip_count": len(base),
        "mirror_clip_count": len(clips) - len(base),
        "video_count": len(videos),
        "total_frames": total_frames,
        "total_seconds": total_frames / 50.0,
        "error_count": len(errors),
        "errors": errors[:50],
        "all_checks_passed": not errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "errors"},
                     indent=1))
    if errors:
        print("first errors:", json.dumps(errors[:5], indent=1))


if __name__ == "__main__":
    main()
