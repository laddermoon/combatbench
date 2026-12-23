"""Render kinematic reference videos for converted MJCF-order RoboStriker clips.

The renderer directly sets the G1 floating-base state and joint positions from
converted npz data, then calls ``mj_forward``. It does not run physics control;
these are reference-motion visualization videos.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from pathlib import Path

import imageio.v2 as imageio
import mujoco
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

MODEL: mujoco.MjModel | None = None
DATA: mujoco.MjData | None = None
RENDERER: mujoco.Renderer | None = None
CAMERA_ID: int | None = None
PELVIS_ID: int | None = None


def _inner_xml(path: Path) -> str:
  text = path.read_text()
  match = re.search(r"<mujoco[^>]*>(.*)</mujoco>", text, re.S)
  if not match:
    raise ValueError(f"Could not extract <mujoco> contents from {path}")
  return match.group(1)


def make_scene_xml(ground_xml: Path, robot_xml: Path) -> str:
  robot = _inner_xml(robot_xml).replace('meshdir="assets"', f'meshdir="{robot_xml.parent / "assets"}"')
  ground = _inner_xml(ground_xml)
  return f'<mujoco model="g1_reference_scene">{ground}\n{robot}</mujoco>'


def init_worker(width: int, height: int, ground_xml: str, robot_xml: str) -> None:
  global MODEL, DATA, RENDERER, CAMERA_ID, PELVIS_ID
  xml = make_scene_xml(Path(ground_xml), Path(robot_xml))
  MODEL = mujoco.MjModel.from_xml_string(xml)
  DATA = mujoco.MjData(MODEL)
  RENDERER = mujoco.Renderer(MODEL, height=height, width=width)
  CAMERA_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_CAMERA, "tracking")
  PELVIS_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "pelvis")


def render_one(task: tuple[str, str, bool, int]) -> dict:
  src_s, dst_s, overwrite, stride = task
  src = Path(src_s)
  dst = Path(dst_s)
  if dst.exists() and not overwrite:
    return {"clip": src.stem, "video": str(dst), "skipped": True}
  assert MODEL is not None and DATA is not None and RENDERER is not None
  assert CAMERA_ID is not None and PELVIS_ID is not None
  motion = _load_npz_validated(src)
  fps = float(motion["fps"].reshape(-1)[0])
  joint_pos = motion["joint_pos"]
  body_pos = motion["body_pos_w"]
  body_quat = motion["body_quat_w"]
  joint_names_model = [mujoco.mj_id2name(MODEL, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, MODEL.njnt)]
  if joint_names_model != [str(x) for x in motion["joint_names"]]:
    raise ValueError(f"Joint order mismatch for {src}")
  dst.parent.mkdir(parents=True, exist_ok=True)
  out_fps = int(round(fps / stride))
  writer = imageio.get_writer(dst, fps=out_fps, codec="libx264", quality=8, macro_block_size=1)
  frames_written = 0
  start = time.perf_counter()
  try:
    for t in range(0, joint_pos.shape[0], stride):
      DATA.qpos[:] = 0.0
      DATA.qpos[0:3] = body_pos[t, 0]
      DATA.qpos[3:7] = body_quat[t, 0]
      DATA.qpos[7:] = joint_pos[t]
      DATA.qvel[:] = 0.0
      mujoco.mj_forward(MODEL, DATA)
      RENDERER.update_scene(DATA, camera=CAMERA_ID)
      writer.append_data(RENDERER.render())
      frames_written += 1
  finally:
    writer.close()
  elapsed = time.perf_counter() - start
  return {
    "clip": src.stem,
    "video": str(dst),
    "skipped": False,
    "source_frames": int(joint_pos.shape[0]),
    "frames_written": frames_written,
    "fps": out_fps,
    "duration_s": frames_written / out_fps,
    "wall_time_s": elapsed,
    "file_size_bytes": dst.stat().st_size if dst.exists() else 0,
  }


def main() -> None:
  default_root = Path(__file__).resolve().parents[1]
  g1_root = Path(__file__).resolve().parents[4]
  parser = argparse.ArgumentParser()
  parser.add_argument("--input-dir", type=Path, default=default_root / "motions_mjcf" / "amass_core_v1")
  parser.add_argument("--output-dir", type=Path, default=default_root / "videos" / "amass_core_v1")
  parser.add_argument("--ground-xml", type=Path, default=g1_root / "ground_flat.xml")
  parser.add_argument(
    "--robot-xml",
    type=Path,
    default=g1_root / ".venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml",
  )
  parser.add_argument("--width", type=int, default=640)
  parser.add_argument("--height", type=int, default=360)
  parser.add_argument("--stride", type=int, default=1, help="Render every Nth frame; default keeps original fps.")
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--overwrite", action="store_true")
  parser.add_argument("--only", type=str, default="", help="Optional substring filter for debugging.")
  parser.add_argument("--exclude", type=str, default="_mirror", help="Exclude clips matching substring (default: mirror variants).")
  args = parser.parse_args()

  files = sorted(args.input_dir.glob("*.npz"))
  if args.only:
    files = [p for p in files if args.only in p.name]
  if args.exclude:
    files = [p for p in files if args.exclude not in p.name]
  if not files:
    raise FileNotFoundError(f"No converted clips found in {args.input_dir}")
  tasks = [(str(p), str(args.output_dir / f"{p.stem}.mp4"), args.overwrite, args.stride) for p in files]
  start = time.perf_counter()
  if args.workers <= 1 or len(tasks) == 1:
    init_worker(args.width, args.height, str(args.ground_xml), str(args.robot_xml))
    results = [render_one(t) for t in tasks]
  else:
    with mp.Pool(
      processes=args.workers,
      initializer=init_worker,
      initargs=(args.width, args.height, str(args.ground_xml), str(args.robot_xml)),
    ) as pool:
      results = []
      for i, result in enumerate(pool.imap_unordered(render_one, tasks), 1):
        results.append(result)
        print(f"[{i:03d}/{len(tasks)}] {result['clip']} skipped={result.get('skipped', False)}")
  elapsed = time.perf_counter() - start
  manifest = {
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "input_dir": str(args.input_dir),
    "output_dir": str(args.output_dir),
    "clip_count": len(files),
    "rendered_count": sum(not r.get("skipped", False) for r in results),
    "skipped_count": sum(bool(r.get("skipped", False)) for r in results),
    "width": args.width,
    "height": args.height,
    "stride": args.stride,
    "workers": args.workers,
    "wall_time_s": elapsed,
    "results": sorted(results, key=lambda x: x["clip"]),
  }
  args.output_dir.mkdir(parents=True, exist_ok=True)
  (args.output_dir / "render_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
  print(f"Rendered {manifest['rendered_count']} clips in {elapsed:.1f}s. Manifest: {args.output_dir / 'render_manifest.json'}")


if __name__ == "__main__":
  main()
