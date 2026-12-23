"""Run MotionChallenge tracker adapters on the CombatBench AMASS padded clips.

This script intentionally reuses the pinned MotionChallenge model repositories and
Core tensor runner instead of reimplementing each tracker observation interface.
It has two responsibilities:

* ``build-dataset``: convert ``mjlab_motion_npz_v1`` padded clips into the
  MotionChallenge prepared pose-cache format.
* ``run``: prepare/convert one MotionChallenge model checkpoint and roll out the
  custom dataset, writing MotionChallenge traces for later video rendering.

The output is an internal visual-evaluation artifact, not an official ranked
MotionChallenge result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024 * 16), b""):
            h.update(block)
    return h.hexdigest()


def load_hash_index(manifest: Path) -> dict[str, Path]:
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text())
    root = Path(data["root"])
    return {row["sha256"]: root / row["path"] for row in data["files"]}


def build_dataset(args: argparse.Namespace) -> Path:
    src = args.input_dir
    out = args.output
    files = sorted(src.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no npz clips in {src}")
    out.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    lengths: list[int] = []
    starts: list[int] = []
    rows: list[np.ndarray] = []
    joint_names: list[str] | None = None
    fps_values: set[int] = set()
    cursor = 0
    for path in files:
        z = _load_npz_validated(path)
        if joint_names is None:
            joint_names = [str(x) for x in z["joint_names"].tolist()]
        elif joint_names != [str(x) for x in z["joint_names"].tolist()]:
            raise ValueError(f"joint order mismatch: {path}")
        if str(z["quaternion_convention"]) != "wxyz":
            raise ValueError(f"expected wxyz reference quaternions: {path}")
        fps = int(np.asarray(z["fps"]).reshape(-1)[0])
        fps_values.add(fps)
        body_names = [str(x) for x in z["body_names"].tolist()]
        root = body_names.index("pelvis")
        n = int(z["joint_pos"].shape[0])
        pos = np.asarray(z["body_pos_w"][:, root, :], dtype=np.float32)
        quat_wxyz = np.asarray(z["body_quat_w"][:, root, :], dtype=np.float32)
        quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]
        joints = np.asarray(z["joint_pos"], dtype=np.float32)
        pose = np.concatenate((pos, quat_xyzw, joints), axis=1).astype(np.float32)
        if pose.shape[1] != 36 or not np.isfinite(pose).all():
            raise ValueError(f"bad converted pose shape/content: {path} {pose.shape}")
        names.append(path.stem)
        lengths.append(n)
        starts.append(cursor)
        rows.append(pose)
        cursor += n
    if len(fps_values) != 1:
        raise ValueError(f"mixed source fps values: {sorted(fps_values)}")

    poses = np.concatenate(rows, axis=0)
    pose_path = out / "poses.npy"
    tmp = out / "poses.partial.npy"
    np.save(tmp, poses)
    os.replace(tmp, pose_path)
    meta = {
        "dataset": "combatbench_amass_rf_padded_clips",
        "pose_format": "xyz-xyzw-joints-f32",
        "joint_names": joint_names,
        "fps": fps_values.pop(),
        "names": names,
        "starts": starts,
        "lengths": lengths,
        "poses_sha256": sha256_file(pose_path),
        "source_dir": str(src),
        "clip_count": len(names),
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"prepared": str(out), "clips": len(names), "frames": int(len(poses))}))
    return out


def _runtime(model_root: Path) -> dict:
    return json.loads((model_root / "runtime.mjwarp.json").read_text())


def _prepare_source_and_artifacts(args: argparse.Namespace, runtime: dict, hash_index: dict[str, Path]):
    from motion_challenge.runtime.mjwarp_entrypoint import original_artifact, prepared_checkpoint

    model_root = args.model_root.resolve()
    cache = args.cache.expanduser().resolve()
    offline = args.offline
    expected = runtime["weights_sha256"]
    if args.weights:
        source = args.weights.expanduser().resolve()
        if sha256_file(source) != expected:
            raise ValueError(f"weight checksum mismatch for {source}")
    elif expected in hash_index:
        source = hash_index[expected].resolve()
    else:
        name = Path(runtime["weights"]).name
        destination = cache / "original" / expected / name
        if runtime.get("prepare_checkpoint"):
            source = prepared_checkpoint(model_root, runtime, destination, cache, offline)
        else:
            source = original_artifact(destination, expected, runtime.get("weights_url"), offline)

    artifacts = {}
    for name, item in runtime.get("artifacts", {}).items():
        if item["sha256"] in hash_index:
            artifacts[name] = hash_index[item["sha256"]].resolve()
        else:
            artifacts[name] = original_artifact(
                cache / "original" / item["sha256"] / Path(item["path"]).name,
                item["sha256"], item.get("url"), offline,
            )
    return source, artifacts


def run_model(args: argparse.Namespace) -> Path:
    model_root = args.model_root.resolve()
    runtime = _runtime(model_root)
    if not runtime.get("tensor_entrypoint"):
        raise ValueError(f"{model_root.name} has no tensor entrypoint")
    hash_index = load_hash_index(args.materials_manifest)
    source, artifacts = _prepare_source_and_artifacts(args, runtime, hash_index)

    from motion_challenge.runtime.mjwarp_entrypoint import converted_weights
    import motion_challenge.evaluation.tensor_run as tensor_run

    weights = converted_weights(model_root, runtime, source, artifacts, args.cache.expanduser().resolve(), args.device)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    prepared = args.prepared.expanduser().resolve()
    if not (prepared / "dataset.json").exists() or not (prepared / "poses.npy").exists():
        raise FileNotFoundError(f"custom prepared dataset missing under {prepared}")

    # tensor_run.evaluate normally derives the prepared cache from frozen LAFAN/SEED
    # inputs. For this visual benchmark we supply an already prepared pose cache.
    tensor_run.prepare = lambda dataset, data, cache: prepared
    result = tensor_run.evaluate(
        model_root,
        "lafan",
        prepared,
        args.cache.expanduser().resolve() / "prepared",
        output,
        weights,
        slots=args.slots,
        device=args.device,
        max_clips=args.max_clips,
        max_steps=args.max_steps,
        no_traces=False,
        data_format="original",
    )
    print(json.dumps({"status": result.get("status"), "output": str(output), "clips": len(result.get("clips", []))}))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build-dataset")
    b.add_argument("--input-dir", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.set_defaults(func=build_dataset)

    r = sub.add_parser("run")
    r.add_argument("--model-root", type=Path, required=True)
    r.add_argument("--prepared", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--cache", type=Path, default=Path("/data1/dev/tracker_scout/mc_cache"))
    r.add_argument("--materials-manifest", type=Path, default=Path("/data1/dev/tracker_scout/evidence/materials_complete_manifest.json"))
    r.add_argument("--weights", type=Path)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--slots", type=int)
    r.add_argument("--max-clips", type=int)
    r.add_argument("--max-steps", type=int)
    r.add_argument("--offline", action="store_true")
    r.set_defaults(func=run_model)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
