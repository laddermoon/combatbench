"""Offline information-sufficiency probes for CPoseClip inputs.

Runs the stage-1 analysis from CPOSE_TASKSPEC.md without training a policy:

1. nearest-neighbour ambiguity in CPose space, compared with random pairs;
2. a small reconstruction MLP from flattened CPoseClip to joint_pos.

Primary ambiguity space is the actual policy input (10x21 flattened clip).
Single-frame 21-dim CPose is also reported as a diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sm_port.cpose import (  # noqa: E402
  CPOSE_DIM,
  CPOSE_WINDOW_LENGTH,
  cpose_features,
  flatten_cpose_clip,
)

MOTION_ARRAYS = (
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
)


def load_clip(path: Path) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
  with _load_npz_validated(path, allow_pickle=False) as source:
    arrays = {
      key: torch.from_numpy(source[key]).float() for key in MOTION_ARRAYS
    }
    body_names = [str(name) for name in source["body_names"].tolist()]
    joint_names = [str(name) for name in source["joint_names"].tolist()]
  return arrays, body_names, joint_names


def future_indices(length: int, horizon: int = CPOSE_WINDOW_LENGTH) -> torch.Tensor:
  starts = torch.arange(length, dtype=torch.long)[:, None]
  offsets = torch.arange(horizon, dtype=torch.long)[None, :]
  return (starts + offsets).clamp_max(length - 1)


def extract_clip_windows(
  arrays: dict[str, torch.Tensor], body_names: list[str]
) -> torch.Tensor:
  length = int(arrays["joint_pos"].shape[0])
  windows = []
  for chunk in future_indices(length).split(128):
    reference = {
      key: arrays[key][chunk] for key in ("body_pos_w", "body_quat_w")
    }
    windows.append(cpose_features(reference, body_names=body_names))
  return torch.cat(windows, dim=0)


def build_dataset(
  motion_root: Path, include_padded: bool = False, target_frame: int = 5
) -> dict[str, torch.Tensor | list[str]]:
  manifest = json.loads((motion_root / "manifest.json").read_text())
  clips, frames, base_groups, clip_names = [], [], [], []
  cpose_windows, joint_pos, joint_pos_target = [], [], []
  root_lin_vel, root_ang_vel = [], []
  joint_names = None
  for clip_id, entry in enumerate(manifest["clips"]):
    stem = Path(entry["file"]).stem
    arrays, body_names, these_joints = load_clip(motion_root / entry["file"])
    if joint_names is None:
      joint_names = these_joints
    elif these_joints != joint_names:
      raise ValueError(f"Joint ordering differs in {entry['file']}")
    windows = extract_clip_windows(arrays, body_names)
    length = len(windows)
    valid = length if include_padded else max(0, length - (CPOSE_WINDOW_LENGTH - 1))
    if valid == 0:
      continue
    indices = future_indices(length)
    cpose_windows.append(windows[:valid])
    joint_pos.append(arrays["joint_pos"][:valid])
    joint_pos_target.append(arrays["joint_pos"][indices[:valid, target_frame]])
    root_lin_vel.append(arrays["body_lin_vel_w"][:valid, 0])
    root_ang_vel.append(arrays["body_ang_vel_w"][:valid, 0])
    clips.extend([clip_id] * valid)
    frames.extend(range(valid))
    base_groups.extend([stem.removesuffix("_mirror")] * valid)
    clip_names.append(stem)
  if not cpose_windows:
    raise ValueError("No valid motion frames")
  return {
    "cpose_window": torch.cat(cpose_windows, dim=0),
    "joint_pos": torch.cat(joint_pos, dim=0),
    "joint_pos_target": torch.cat(joint_pos_target, dim=0),
    "root_lin_vel": torch.cat(root_lin_vel, dim=0),
    "root_ang_vel": torch.cat(root_ang_vel, dim=0),
    "clip_id": torch.tensor(clips, dtype=torch.long),
    "frame_id": torch.tensor(frames, dtype=torch.long),
    "base_group": base_groups,
    "clip_names": clip_names,
    "joint_names": joint_names or [],
  }


def zscore(x: torch.Tensor, mean=None, std=None):
  if mean is None:
    mean = x.mean(0)
  if std is None:
    std = x.std(0, unbiased=False).clamp_min(1e-6)
  return (x - mean) / std, mean, std


@torch.no_grad()
def nearest_neighbour_probe(
  features: torch.Tensor,
  data: dict[str, torch.Tensor | list[str]],
  *,
  num_queries: int,
  exclusion_frames: int,
  seed: int,
  device: torch.device,
  chunk_size: int = 128,
) -> dict[str, torch.Tensor]:
  normalized, mean, std = zscore(features.float())
  normalized = normalized.to(device)
  clip_id = data["clip_id"].to(device)
  frame_id = data["frame_id"].to(device)
  generator = torch.Generator(device="cpu").manual_seed(seed)
  queries = torch.randperm(len(normalized), generator=generator)[:num_queries].to(device)
  nearest = torch.empty_like(queries)
  distances = torch.empty_like(queries, dtype=torch.float32)
  for start in range(0, len(queries), chunk_size):
    qid = queries[start : start + chunk_size]
    distance = torch.cdist(normalized[qid], normalized)
    for row, query in enumerate(qid):
      same_clip = clip_id == clip_id[query]
      close_time = (frame_id - frame_id[query]).abs() <= exclusion_frames
      distance[row, same_clip & close_time] = torch.inf
    values, indices = distance.min(dim=1)
    distances[start : start + len(qid)] = values
    nearest[start : start + len(qid)] = indices
  return {
    "queries": queries.cpu(),
    "nearest": nearest.cpu(),
    "cpose_distance": distances.cpu(),
    "zscore_mean": mean.cpu(),
    "zscore_std": std.cpu(),
  }


def sample_random_pairs(
  data: dict[str, torch.Tensor | list[str]],
  queries: torch.Tensor,
  *,
  exclusion_frames: int,
  seed: int,
) -> torch.Tensor:
  generator = torch.Generator(device="cpu").manual_seed(seed + 1)
  clip_id = data["clip_id"]
  frame_id = data["frame_id"]
  count = len(clip_id)
  result = torch.empty_like(queries)
  for row, query in enumerate(queries):
    while True:
      candidate = int(torch.randint(count, (1,), generator=generator))
      if clip_id[candidate] != clip_id[query] or abs(
        int(frame_id[candidate]) - int(frame_id[query])
      ) > exclusion_frames:
        result[row] = candidate
        break
  return result


def joint_groups(joint_names: list[str]) -> dict[str, list[int]]:
  return {
    "ankle": [i for i, name in enumerate(joint_names) if "ankle_" in name],
    "hip_yaw": [i for i, name in enumerate(joint_names) if "hip_yaw" in name],
    "wrist": [i for i, name in enumerate(joint_names) if "wrist_" in name],
  }


def dense_pair_metrics(
  data: dict[str, torch.Tensor | list[str]], left: torch.Tensor, right: torch.Tensor
) -> dict[str, torch.Tensor]:
  joint_names = data["joint_names"]
  joint_diff = data["joint_pos"][left] - data["joint_pos"][right]
  joint_sq = joint_diff.square()
  metrics = {
    "joint_l2": joint_diff.norm(dim=-1),
    "joint_sq": joint_sq,
    "root_lin_vel_l2": (data["root_lin_vel"][left] - data["root_lin_vel"][right]).norm(dim=-1),
    "root_ang_vel_l2": (data["root_ang_vel"][left] - data["root_ang_vel"][right]).norm(dim=-1),
  }
  groups = joint_groups(joint_names)
  union = set()
  for group, ids in groups.items():
    union.update(ids)
    metrics[f"{group}_l2"] = joint_sq[:, ids].sum(-1).sqrt()
    metrics[f"{group}_sq_fraction"] = joint_sq[:, ids].sum(-1) / joint_sq.sum(-1).clamp_min(1e-12)
  other = sorted(set(range(len(joint_names))) - union)
  metrics["other_l2"] = joint_sq[:, other].sum(-1).sqrt()
  metrics["other_sq_fraction"] = joint_sq[:, other].sum(-1) / joint_sq.sum(-1).clamp_min(1e-12)
  return metrics


def distribution_summary(values: torch.Tensor) -> dict[str, float]:
  return {
    "mean": float(values.mean()),
    "median": float(values.median()),
    "p90": float(torch.quantile(values.float(), 0.9)),
  }


def summarize_nn(
  data: dict[str, torch.Tensor | list[str]],
  result: dict[str, torch.Tensor],
  random_targets: torch.Tensor,
  mode: str,
) -> tuple[dict, list[dict]]:
  queries, nearest = result["queries"], result["nearest"]
  nn_metrics = dense_pair_metrics(data, queries, nearest)
  random_metrics = dense_pair_metrics(data, queries, random_targets)
  rows = []
  for index, name in enumerate(data["joint_names"]):
    nn_rmse = float(nn_metrics["joint_sq"][:, index].mean().sqrt())
    random_rmse = float(random_metrics["joint_sq"][:, index].mean().sqrt())
    rows.append(
      {
        "mode": mode,
        "joint_index": index,
        "joint_name": name,
        "nn_rmse_rad": nn_rmse,
        "random_rmse_rad": random_rmse,
        "nn_over_random": nn_rmse / max(random_rmse, 1e-12),
      }
    )
  keys = (
    "joint_l2",
    "root_lin_vel_l2",
    "root_ang_vel_l2",
    "ankle_l2",
    "hip_yaw_l2",
    "wrist_l2",
    "other_l2",
    "ankle_sq_fraction",
    "hip_yaw_sq_fraction",
    "wrist_sq_fraction",
  )
  summary = {"mode": mode, "metrics": {}}
  for key in keys:
    nn_summary = distribution_summary(nn_metrics[key])
    random_summary = distribution_summary(random_metrics[key])
    summary["metrics"][key] = {
      "nearest": nn_summary,
      "random": random_summary,
      "mean_ratio": nn_summary["mean"] / max(random_summary["mean"], 1e-12),
    }
  summary["cpose_distance"] = distribution_summary(result["cpose_distance"])
  return summary, rows


class ReconstructionMLP(nn.Module):
  def __init__(self):
    super().__init__()
    self.network = nn.Sequential(
      nn.Linear(CPOSE_DIM, 512),
      nn.ELU(),
      nn.Linear(512, 512),
      nn.ELU(),
      nn.Linear(512, 29),
    )

  def forward(self, x):
    return self.network(x)


def reconstruction_probe(
  data: dict[str, torch.Tensor | list[str]],
  *,
  device: torch.device,
  seed: int,
  epochs: int,
  batch_size: int,
  target_frame: int,
) -> dict:
  torch.manual_seed(seed)
  x = flatten_cpose_clip(data["cpose_window"]).float()
  y = data["joint_pos_target"].float()

  # Group split by base clip; a clip and its mirror never straddle train/test.
  groups = sorted(set(data["base_group"]))
  rng = np.random.default_rng(seed)
  order = rng.permutation(len(groups))
  train_count = int(round(0.8 * len(groups)))
  train_groups = {groups[i] for i in order[:train_count]}
  test_groups = sorted(set(groups) - train_groups)
  train_mask = torch.tensor([group in train_groups for group in data["base_group"]])
  test_mask = ~train_mask

  x_train_raw, x_test_raw = x[train_mask], x[test_mask]
  y_train_raw, y_test_raw = y[train_mask], y[test_mask]
  x_mean, x_std = x_train_raw.mean(0), x_train_raw.std(0, unbiased=False).clamp_min(1e-6)
  y_mean, y_std = y_train_raw.mean(0), y_train_raw.std(0, unbiased=False).clamp_min(1e-6)
  x_train = ((x_train_raw - x_mean) / x_std).to(device)
  x_test = ((x_test_raw - x_mean) / x_std).to(device)
  y_train = ((y_train_raw - y_mean) / y_std).to(device)
  y_test = y_test_raw.to(device)
  y_mean_device, y_std_device = y_mean.to(device), y_std.to(device)

  model = ReconstructionMLP().to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
  steps_per_epoch = max(1, math.ceil(len(x_train) / batch_size))
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max(1, epochs * steps_per_epoch)
  )
  started = time.perf_counter()
  for epoch in range(epochs):
    permutation = torch.randperm(len(x_train), device=device)
    total_loss = 0.0
    for batch in permutation.split(batch_size):
      prediction = model(x_train[batch])
      loss = (prediction - y_train[batch]).square().mean()
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()
      scheduler.step()
      total_loss += float(loss.detach()) * len(batch)
    if epoch in (0, epochs // 2, epochs - 1):
      print(
        f"[probe] reconstruction epoch {epoch + 1}/{epochs} "
        f"train_mse={total_loss / len(x_train):.6f}",
        flush=True,
      )

  with torch.no_grad():
    prediction_parts = []
    for batch in torch.arange(len(x_test), device=device).split(4096):
      prediction_parts.append(model(x_test[batch]))
    prediction = torch.cat(prediction_parts, dim=0) * y_std_device + y_mean_device
    error = prediction - y_test
    per_joint_rmse = error.square().mean(0).sqrt().cpu()
    overall_rmse = float(error.square().mean().sqrt())
    baseline = y_mean_device.expand_as(y_test)
    baseline_error = baseline - y_test
    baseline_per_joint = baseline_error.square().mean(0).sqrt().cpu()
    baseline_overall = float(baseline_error.square().mean().sqrt())

  rows = []
  for index, name in enumerate(data["joint_names"]):
    rows.append(
      {
        "joint_index": index,
        "joint_name": name,
        "test_rmse_rad": float(per_joint_rmse[index]),
        "mean_baseline_rmse_rad": float(baseline_per_joint[index]),
        "rmse_over_baseline": float(per_joint_rmse[index] / baseline_per_joint[index].clamp_min(1e-12)),
      }
    )
  groups = joint_groups(data["joint_names"])
  group_summary = {}
  for group, ids in groups.items():
    group_summary[group] = {
      "rmse_rad": float(error[:, ids].square().mean().sqrt()),
      "mean_baseline_rmse_rad": float((baseline_error[:, ids]).square().mean().sqrt()),
    }
  return {
    "target_frame": target_frame,
    "target_semantics": "frame index 5 of the ten-frame future window (first frame after midpoint)",
    "split": "grouped by base clip; mirror pairs kept in the same split",
    "train_samples": int(train_mask.sum()),
    "test_samples": int(test_mask.sum()),
    "train_groups": sorted(train_groups),
    "test_groups": test_groups,
    "epochs": epochs,
    "train_seconds": time.perf_counter() - started,
    "overall_rmse_rad": overall_rmse,
    "mean_baseline_overall_rmse_rad": baseline_overall,
    "rmse_over_baseline": overall_rmse / max(baseline_overall, 1e-12),
    "group_rmse": group_summary,
    "per_joint": rows,
  }


def write_csv(path: Path, rows: list[dict]) -> None:
  if not rows:
    return
  with path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)


def metric_line(report: dict, key: str) -> str:
  metric = report["metrics"][key]
  return (
    f"| `{key}` | {metric['nearest']['mean']:.4f} | {metric['random']['mean']:.4f} "
    f"| {metric['mean_ratio']:.3f} |"
  )


def write_markdown(path: Path, summary: dict) -> None:
  lines = [
    "# CPose offline probe",
    "",
    f"- samples: {summary['sample_count']} (padded clip-end windows excluded)",
    f"- queries per probe: {summary['num_queries']}; same-clip exclusion: ±{summary['exclusion_frames']} frames",
    "",
    "## Nearest-neighbour ambiguity",
    "",
    "Ratio is nearest-neighbour mean error / random-pair mean error. Lower means CPose neighbours are densely similar; values near 1 mean CPose does not constrain that dimension.",
    "",
  ]
  for report in summary["nearest_neighbour"]:
    lines += [
      f"### {report['mode']}",
      "",
      "| metric | NN mean | random mean | ratio |",
      "|---|---:|---:|---:|",
      metric_line(report, "joint_l2"),
      metric_line(report, "root_lin_vel_l2"),
      metric_line(report, "root_ang_vel_l2"),
      metric_line(report, "ankle_l2"),
      metric_line(report, "hip_yaw_l2"),
      metric_line(report, "wrist_l2"),
      metric_line(report, "other_l2"),
      "",
    ]
  reconstruction = summary["reconstruction"]
  lines += [
    "## Reconstruction probe",
    "",
    f"- target: {reconstruction['target_semantics']}",
    f"- split: {reconstruction['split']}",
    f"- test overall joint RMSE: {reconstruction['overall_rmse_rad']:.4f} rad",
    f"- mean-prediction baseline RMSE: {reconstruction['mean_baseline_overall_rmse_rad']:.4f} rad",
    f"- RMSE / baseline: {reconstruction['rmse_over_baseline']:.3f}",
    "",
    "| group | RMSE rad | baseline rad |",
    "|---|---:|---:|",
  ]
  for group, values in reconstruction["group_rmse"].items():
    lines.append(
      f"| {group} | {values['rmse_rad']:.4f} | {values['mean_baseline_rmse_rad']:.4f} |"
    )
  lines += [
    "",
    "Per-joint details are in `cpose_nn_joints.csv` and `cpose_reconstruction_joints.csv`.",
    "",
  ]
  path.write_text("\n".join(lines))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--motion-root",
    type=Path,
    default=ROOT / "data" / "motions" / "boxing_20251226",
  )
  parser.add_argument(
    "--output", type=Path, default=ROOT / "outputs" / "cpose_probe"
  )
  parser.add_argument("--num-queries", type=int, default=1000)
  parser.add_argument("--exclusion-frames", type=int, default=100)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--device", default="cuda:5" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--epochs", type=int, default=150)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--target-frame", type=int, default=5)
  parser.add_argument("--include-padded", action="store_true")
  args = parser.parse_args()

  if not 0 <= args.target_frame < CPOSE_WINDOW_LENGTH:
    raise ValueError("--target-frame must be inside the ten-frame window")
  device = torch.device(args.device)
  if device.type == "cuda" and not torch.cuda.is_available():
    raise ValueError(f"CUDA device requested but unavailable: {args.device}")
  started = time.perf_counter()
  data = build_dataset(args.motion_root, args.include_padded, args.target_frame)
  print(f"[probe] dataset: {len(data['cpose_window'])} samples", flush=True)

  nn_reports, joint_rows = [], []
  flat = flatten_cpose_clip(data["cpose_window"])
  probes = {
    "cpose_clip_210": flat,
    "cpose_frame_21_first": data["cpose_window"][:, 0, :],
  }
  for mode, features in probes.items():
    result = nearest_neighbour_probe(
      features,
      data,
      num_queries=args.num_queries,
      exclusion_frames=args.exclusion_frames,
      seed=args.seed,
      device=device,
    )
    random_targets = sample_random_pairs(
      data,
      result["queries"],
      exclusion_frames=args.exclusion_frames,
      seed=args.seed,
    )
    report, rows = summarize_nn(data, result, random_targets, mode)
    nn_reports.append(report)
    joint_rows.extend(rows)
    print(
      f"[probe] {mode}: joint_l2 ratio {report['metrics']['joint_l2']['mean_ratio']:.3f}",
      flush=True,
    )

  reconstruction = reconstruction_probe(
    data,
    device=device,
    seed=args.seed,
    epochs=args.epochs,
    batch_size=args.batch_size,
    target_frame=args.target_frame,
  )
  summary = {
    "sample_count": len(data["cpose_window"]),
    "num_queries": args.num_queries,
    "exclusion_frames": args.exclusion_frames,
    "include_padded": args.include_padded,
    "seed": args.seed,
    "nearest_neighbour": nn_reports,
    "reconstruction": reconstruction,
    "wall_seconds": time.perf_counter() - started,
  }
  args.output.mkdir(parents=True, exist_ok=True)
  (args.output / "cpose_probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  write_csv(args.output / "cpose_nn_joints.csv", joint_rows)
  write_csv(args.output / "cpose_reconstruction_joints.csv", reconstruction["per_joint"])
  write_markdown(args.output / "CPOSE_PROBE.md", summary)
  print(f"[probe] wrote {args.output}", flush=True)


if __name__ == "__main__":
  main()
