"""Validate converted RoboStriker MJCF motion assets and rendered videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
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
  "joint_pos": 2,
  "joint_vel": 2,
  "body_pos_w": 3,
  "body_quat_w": 3,
  "body_lin_vel_w": 3,
  "body_ang_vel_w": 3,
}


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def make_sample_montage(video_dir: Path, out: Path, clips: list[str]) -> None:
  panels = []
  labels = []
  for clip in clips:
    path = video_dir / f"{clip}.mp4"
    if not path.exists():
      continue
    reader = imageio.get_reader(path)
    n = reader.count_frames()
    im = Image.fromarray(reader.get_data(n // 2)).resize((320, 180))
    panels.append(im)
    labels.append(f"{clip} f{n//2}")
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
  parser.add_argument("--output", type=Path, default=default_root / "validation" / "asset_validation.json")
  args = parser.parse_args()
  root = args.root
  manifest_path = root / "motions_mjcf" / "boxing_20251226_manifest.json"
  render_manifest_path = root / "videos" / "boxing_20251226" / "render_manifest.json"
  manifest = json.loads(manifest_path.read_text())
  clips = list((root / "motions_mjcf" / "boxing_20251226").glob("*.npz"))
  videos = list((root / "videos" / "boxing_20251226").glob("*.mp4"))
  errors = []
  clip_checks = []
  for clip in sorted(clips):
    try:
      data = _load_npz_validated(clip)
      for key, ndim in REQUIRED_ARRAYS.items():
        if key not in data or data[key].ndim != ndim:
          raise ValueError(f"bad/missing array {key}")
      T = data["joint_pos"].shape[0]
      if data["joint_pos"].shape[1] != 29 or data["body_pos_w"].shape[1] != 30:
        raise ValueError("bad joint/body channel count")
      if list(data["joint_names"]) != manifest["joint_order"]:
        raise ValueError("joint_names do not match manifest MJCF order")
      if list(data["body_names"]) != manifest["body_order"]:
        raise ValueError("body_names do not match manifest MJCF order")
      if not all(data[key].shape[0] == T for key in REQUIRED_ARRAYS):
        raise ValueError("frame count mismatch")
      if not all(np.isfinite(data[key]).all() for key in REQUIRED_ARRAYS):
        raise ValueError("nonfinite values")
      clip_checks.append({"clip": clip.stem, "frames": T, "ok": True})
    except Exception as exc:  # collect all data-asset errors in the report
      errors.append(f"{clip.name}: {exc}")
      clip_checks.append({"clip": clip.stem, "ok": False, "error": str(exc)})

  expected_hashes = {c["output_file"]: c["output_sha256"] for c in manifest["clips"]}
  hash_bad = []
  for name, expected in expected_hashes.items():
    path = root / "motions_mjcf" / "boxing_20251226" / name
    if not path.exists() or sha256_file(path) != expected:
      hash_bad.append(name)
  if hash_bad:
    errors.append(f"output hash mismatches: {hash_bad[:5]}")

  render_manifest = json.loads(render_manifest_path.read_text()) if render_manifest_path.exists() else {}
  zero_videos = [p.name for p in videos if p.stat().st_size == 0]
  if zero_videos:
    errors.append(f"zero-size videos: {zero_videos[:5]}")
  frame_mismatches = [
    r["clip"] for r in render_manifest.get("results", [])
    if not r.get("skipped", False) and r.get("frames_written") != r.get("source_frames")
  ]
  if frame_mismatches:
    errors.append(f"video frame mismatches: {frame_mismatches[:5]}")

  montage = root / "validation" / "sample_montage.png"
  make_sample_montage(
    root / "videos" / "boxing_20251226",
    montage,
    ["kangning-001", "kangning-001_mirror", "kangning-003", "kangning-003_mirror", "kangning-043"],
  )
  report = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "root": str(root),
    "converted_clip_count": len(clips),
    "video_count": len(videos),
    "expected_clip_count": manifest.get("clip_count"),
    "total_frames": manifest.get("total_frames"),
    "total_duration_s": manifest.get("total_duration_s"),
    "hash_mismatch_count": len(hash_bad),
    "zero_video_count": len(zero_videos),
    "video_frame_mismatch_count": len(frame_mismatches),
    "sample_montage": str(montage),
    "errors": errors,
    "all_checks_passed": not errors and len(clips) == manifest.get("clip_count") and len(videos) == len(clips),
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
