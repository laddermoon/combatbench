"""Render MotionChallenge qpos traces as side-by-side actual/reference videos.

Left pane: actual simulated tracker rollout recorded in MotionChallenge traces.
Right pane: kinematic reference clip at the same timestamp.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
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
from PIL import Image, ImageDraw, ImageFont

MODEL = None
DATA = None
RENDERER = None
CAMERA_ID = None
FONT = None
TRACE_CACHE = {}


def _inner_xml(path: Path) -> str:
    text = path.read_text()
    match = re.search(r"<mujoco[^>]*>(.*)</mujoco>", text, re.S)
    if not match:
        raise ValueError(f"Could not extract <mujoco> contents from {path}")
    return match.group(1)


def make_scene_xml(ground_xml: Path, robot_xml: Path) -> str:
    robot = _inner_xml(robot_xml).replace('meshdir="assets"', f'meshdir="{robot_xml.parent / "assets"}"')
    ground = _inner_xml(ground_xml)
    return f'<mujoco model="g1_trace_scene">{ground}\n{robot}</mujoco>'


def init_worker(width: int, height: int, ground_xml: str, robot_xml: str) -> None:
    global MODEL, DATA, RENDERER, CAMERA_ID, FONT
    xml = make_scene_xml(Path(ground_xml), Path(robot_xml))
    MODEL = mujoco.MjModel.from_xml_string(xml)
    DATA = mujoco.MjData(MODEL)
    RENDERER = mujoco.Renderer(MODEL, height=height, width=width)
    CAMERA_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_CAMERA, "tracking")
    FONT = ImageFont.load_default()


def _render_qpos(qpos: np.ndarray) -> np.ndarray:
    assert MODEL is not None and DATA is not None and RENDERER is not None and CAMERA_ID is not None
    DATA.qpos[:] = qpos
    DATA.qvel[:] = 0.0
    mujoco.mj_forward(MODEL, DATA)
    RENDERER.update_scene(DATA, camera=CAMERA_ID)
    return RENDERER.render()


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 22), fill=(0, 0, 0))
    draw.text((6, 4), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def load_actual_traces(result_dir: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    key = str(result_dir)
    if key in TRACE_CACHE:
        return TRACE_CACHE[key]
    rows: dict[int, list[tuple[float, np.ndarray]]] = {}
    for path in sorted(result_dir.glob("trace-*.npz")):
        z = _load_npz_validated(path)
        clip_id = z["clip_id"]
        time_s = z["time_s"]
        qpos = z["qpos"]
        for slot in range(clip_id.shape[1]):
            for c, t, q in zip(clip_id[:, slot], time_s[:, slot], qpos[:, slot]):
                if c >= 0:
                    rows.setdefault(int(c), []).append((float(t), np.asarray(q, dtype=np.float64)))
    out = {}
    for c, vals in rows.items():
        vals.sort(key=lambda x: x[0])
        out[c] = (np.asarray([x[0] for x in vals]), np.stack([x[1] for x in vals]))
    TRACE_CACHE[key] = out
    return out


def render_one(task: tuple[str, str, str, str, int, int, bool]) -> dict:
    result_dir_s, prepared_s, output_dir_s, tracker_name, clip_id, stride, overwrite = task
    result_dir = Path(result_dir_s)
    prepared = Path(prepared_s)
    output_dir = Path(output_dir_s)
    assert MODEL is not None
    meta = json.loads((prepared / "dataset.json").read_text())
    poses = _load_npz_validated(prepared / "poses.npy", mmap_mode="r")
    names = meta["names"]
    starts = meta["starts"]
    lengths = meta["lengths"]
    fps = float(meta["fps"])
    clip_name = names[clip_id]
    out = output_dir / tracker_name / f"{clip_name}.mp4"
    if out.exists() and not overwrite:
        return {"tracker": tracker_name, "clip": clip_name, "video": str(out), "skipped": True}

    traces = load_actual_traces(result_dir)
    if clip_id not in traces:
        return {"tracker": tracker_name, "clip": clip_name, "error": "missing trace"}
    times, actual = traces[clip_id]
    start = starts[clip_id]
    ref = poses[start:start + lengths[clip_id]]
    n = min(len(times), lengths[clip_id] - 1)
    if n < 2:
        return {"tracker": tracker_name, "clip": clip_name, "error": f"too few frames: {n}"}
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=int(round(fps / stride)), codec="libx264", quality=8, macro_block_size=1)
    written = 0
    try:
        for i in range(0, n, stride):
            actual_q = actual[i]
            frame_idx = min(int(round(times[i] * fps)), lengths[clip_id] - 1)
            rp = ref[frame_idx]
            ref_q = np.zeros_like(actual_q)
            ref_q[:3] = rp[:3]
            ref_q[3:7] = (rp[6], rp[3], rp[4], rp[5])  # stored xyzw -> MuJoCo wxyz
            ref_q[7:] = rp[7:]
            left = _label(_render_qpos(actual_q), f"actual | {tracker_name}")
            right = _label(_render_qpos(ref_q), f"reference | {clip_name} t={times[i]:.2f}s")
            writer.append_data(np.concatenate((left, right), axis=1))
            written += 1
    finally:
        writer.close()
    return {
        "tracker": tracker_name,
        "clip": clip_name,
        "video": str(out),
        "frames_written": written,
        "file_size_bytes": out.stat().st_size if out.exists() else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracker-name", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ground-xml", type=Path, default=Path("/data1/mono/things/combatbench/envs/g1/ground_flat.xml"))
    parser.add_argument("--robot-xml", type=Path, default=Path("/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"))
    args = parser.parse_args()

    meta = json.loads((args.prepared / "dataset.json").read_text())
    tasks = [(str(args.result_dir), str(args.prepared), str(args.output_dir), args.tracker_name,
              i, args.stride, args.overwrite) for i in range(len(meta["names"]))]
    started = time.perf_counter()
    if args.workers <= 1:
        init_worker(args.width, args.height, str(args.ground_xml), str(args.robot_xml))
        results = [render_one(t) for t in tasks]
    else:
        with mp.Pool(args.workers, initializer=init_worker,
                     initargs=(args.width, args.height, str(args.ground_xml), str(args.robot_xml))) as pool:
            results = list(pool.imap_unordered(render_one, tasks))
    ok = [r for r in results if r.get("video")]
    failed = [r for r in results if r.get("error")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tracker": args.tracker_name,
        "result_dir": str(args.result_dir),
        "prepared": str(args.prepared),
        "clip_count": len(tasks),
        "rendered": len([r for r in ok if not r.get("skipped")]),
        "skipped": len([r for r in ok if r.get("skipped")]),
        "failed": failed,
        "wall_time_s": time.perf_counter() - started,
        "results": sorted(results, key=lambda x: x.get("clip", "")),
    }
    (args.output_dir / args.tracker_name / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"tracker": args.tracker_name, "videos": len(ok), "failed": len(failed), "output": str(args.output_dir / args.tracker_name)}))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
