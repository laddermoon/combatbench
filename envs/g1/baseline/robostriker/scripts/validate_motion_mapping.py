"""Validate RoboStriker npz ordering and kinematic semantics in MJLab.

This script reorders upstream Isaac/PhysX-format motion arrays into MJLab/MJCF
joint and body order, writes selected frames into a single MJLab G1 env, and
compares MJLab forward kinematics against the npz body poses/velocities.
"""

from __future__ import annotations

import argparse
import json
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

from mjlab_skill.env import make_g1_skill_env


def quat_angle_error_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Absolute rotation-angle error between wxyz quaternions, in degrees."""
  q1 = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-9)
  dot = (q1 * q2).sum(dim=-1).abs().clamp(max=1.0)
  return torch.rad2deg(2.0 * torch.acos(dot))


def reorder_isaac_to_mjcf(arr: np.ndarray, mjcf_to_isaac: list[int]) -> np.ndarray:
  return arr[..., mjcf_to_isaac, :].copy() if arr.ndim >= 3 else arr[:, mjcf_to_isaac].copy()


def summarize_tensor(x: torch.Tensor) -> dict[str, float]:
  x = x.detach().float().cpu()
  return {
    "max": float(x.max().item()),
    "mean": float(x.mean().item()),
    "p95": float(torch.quantile(x.reshape(-1), 0.95).item()),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--mapping-json",
    type=Path,
    default=Path("envs/g1/baseline/robostriker/artifacts/phase0/isaac_g1_ordering.json"),
  )
  parser.add_argument(
    "--motion-file",
    type=Path,
    default=Path("/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226/kangning-001.npz"),
  )
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("envs/g1/baseline/robostriker/artifacts/phase0/mapping_validation.json"),
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--frames", type=int, nargs="*", default=None)
  args = parser.parse_args()

  mapping = json.loads(args.mapping_json.read_text())
  mjcf_to_isaac_joint = [int(v) for v in mapping["mjcf_to_isaac_joint_indices"]]
  mjcf_to_isaac_body = [int(v) for v in mapping["mjcf_to_isaac_body_indices"]]
  mjcf_joint_names = list(mapping["mjcf_joint_names"])
  mjcf_body_names = list(mapping["mjcf_body_names"])

  npz = _load_npz_validated(args.motion_file)
  required = {
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  }
  missing = required.difference(npz.files)
  if missing:
    raise ValueError(f"Missing keys in {args.motion_file}: {sorted(missing)}")

  joint_pos_isaac = np.asarray(npz["joint_pos"], dtype=np.float32)
  joint_vel_isaac = np.asarray(npz["joint_vel"], dtype=np.float32)
  body_pos_isaac = np.asarray(npz["body_pos_w"], dtype=np.float32)
  body_quat_isaac = np.asarray(npz["body_quat_w"], dtype=np.float32)
  body_lin_vel_isaac = np.asarray(npz["body_lin_vel_w"], dtype=np.float32)
  body_ang_vel_isaac = np.asarray(npz["body_ang_vel_w"], dtype=np.float32)

  joint_pos = joint_pos_isaac[:, mjcf_to_isaac_joint]
  joint_vel = joint_vel_isaac[:, mjcf_to_isaac_joint]
  body_pos = body_pos_isaac[:, mjcf_to_isaac_body]
  body_quat = body_quat_isaac[:, mjcf_to_isaac_body]
  body_lin_vel = body_lin_vel_isaac[:, mjcf_to_isaac_body]
  body_ang_vel = body_ang_vel_isaac[:, mjcf_to_isaac_body]

  env = make_g1_skill_env(num_envs=1, device=args.device, seed=0, auto_reset=False)
  robot = env.scene["robot"]
  if list(robot.joint_names) != mjcf_joint_names:
    raise AssertionError("MJLab joint names do not match mapping JSON MJCF joint names")
  if list(robot.body_names) != mjcf_body_names:
    raise AssertionError("MJLab body names do not match mapping JSON MJCF body names")

  T = int(joint_pos.shape[0])
  frames = args.frames or sorted({0, 1, 10, T // 4, T // 2, (3 * T) // 4, T - 2, T - 1})
  frames = [int(f) for f in frames if 0 <= int(f) < T]

  all_reports = []
  for frame in frames:
    jp = torch.as_tensor(joint_pos[frame], device=args.device).unsqueeze(0)
    jv = torch.as_tensor(joint_vel[frame], device=args.device).unsqueeze(0)
    root_state = torch.cat(
      [
        torch.as_tensor(body_pos[frame, 0], device=args.device).unsqueeze(0),
        torch.as_tensor(body_quat[frame, 0], device=args.device).unsqueeze(0),
        torch.as_tensor(body_lin_vel[frame, 0], device=args.device).unsqueeze(0),
        torch.as_tensor(body_ang_vel[frame, 0], device=args.device).unsqueeze(0),
      ],
      dim=-1,
    )

    robot.write_joint_state_to_sim(jp, jv)
    robot.write_root_state_to_sim(root_state)
    env.sim.forward()

    pos_err = torch.norm(
      robot.data.body_link_pos_w[0] - torch.as_tensor(body_pos[frame], device=args.device), dim=-1
    )
    quat_err = quat_angle_error_deg(
      robot.data.body_link_quat_w[0], torch.as_tensor(body_quat[frame], device=args.device)
    )
    link_lin_vel_err = torch.norm(
      robot.data.body_link_lin_vel_w[0] - torch.as_tensor(body_lin_vel[frame], device=args.device), dim=-1
    )
    lin_vel_err = torch.norm(
      robot.data.body_com_lin_vel_w[0] - torch.as_tensor(body_lin_vel[frame], device=args.device), dim=-1
    )
    ang_vel_err = torch.norm(
      robot.data.body_com_ang_vel_w[0] - torch.as_tensor(body_ang_vel[frame], device=args.device), dim=-1
    )
    joint_pos_err = torch.abs(robot.data.joint_pos[0] - jp[0])
    joint_vel_err = torch.abs(robot.data.joint_vel[0] - jv[0])

    per_body = []
    for i, name in enumerate(mjcf_body_names):
      per_body.append(
        {
          "body": name,
          "pos_err_m": float(pos_err[i].item()),
          "quat_err_deg": float(quat_err[i].item()),
          "lin_vel_err_mps": float(lin_vel_err[i].item()),
          "ang_vel_err_radps": float(ang_vel_err[i].item()),
        }
      )
    all_reports.append(
      {
        "frame": frame,
        "pos_err_m": summarize_tensor(pos_err),
        "quat_err_deg": summarize_tensor(quat_err),
        "com_lin_vel_err_mps": summarize_tensor(lin_vel_err),
        "link_lin_vel_err_mps_diagnostic": summarize_tensor(link_lin_vel_err),
        "ang_vel_err_radps": summarize_tensor(ang_vel_err),
        "joint_pos_write_err_rad": summarize_tensor(joint_pos_err),
        "joint_vel_write_err_radps": summarize_tensor(joint_vel_err),
        "per_body": per_body,
      }
    )

  aggregate = {}
  for key in ["pos_err_m", "quat_err_deg", "com_lin_vel_err_mps", "link_lin_vel_err_mps_diagnostic", "ang_vel_err_radps"]:
    aggregate[key] = {
      "max_of_frame_max": max(r[key]["max"] for r in all_reports),
      "mean_of_frame_mean": sum(r[key]["mean"] for r in all_reports) / len(all_reports),
    }

  output = {
    "motion_file": str(args.motion_file),
    "num_frames": T,
    "fps": float(np.asarray(npz["fps"]).reshape(-1)[0]),
    "frames_tested": frames,
    "joint_order_mapping": "npz Isaac/PhysX order -> MJLab/MJCF order via mjcf_to_isaac_joint_indices",
    "body_order_mapping": "npz Isaac/PhysX order -> MJLab/MJCF order via mjcf_to_isaac_body_indices",
    "root_source": "pelvis body link pose after reordering; npz linear velocities are center-of-mass velocities",
    "aggregate": aggregate,
    "frame_reports": all_reports,
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(output, indent=2) + "\n")
  print(f"[SAVED] {args.output}")
  print(json.dumps(aggregate, indent=2))
  env.close()


if __name__ == "__main__":
  main()
