"""Evaluate the CPose student in the real mjlab skill environment + record videos.

This is the deployment-dynamics test (DAGGER_DESIGN v2 question): the student
was trained in UniSuperMimic's mjwarp dynamics; here it runs in the mjlab skill
env whose observations/actions it was semantically designed for. Per clip:
teleport to reference frame-0 state, then run wall-clock CPose instructions
generated from the reference npz with the frozen cpose_v2 codec.

Usage (mjlab venv python, from things/combatbench):
    PYTHONPATH=envs/g1 envs/g1/.venv/bin/python envs/g1/baseline/cpose/cpose_video_eval.py \
        --student /data1/dev/unisupermimic_ws/dagger_runs/v2_16r/student_r15.pt \
        --out /data1/dev/unisupermimic_ws/skill_eval_v1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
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
import torch

# load the frozen codec by path (combatbench package chain pulls heavy deps)
_spec = importlib.util.spec_from_file_location(
  "cpose_v2", str(Path(__file__).resolve().parent / "cpose_v2.py")
)
cpose = importlib.util.module_from_spec(_spec)
sys.modules["cpose_v2"] = cpose
_spec.loader.exec_module(cpose)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mjlab_skill import make_g1_skill_env  # noqa: E402

AMASS_DIR = Path("/data1/mono/things/combatbench/envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1")
BOXING_DIR = Path("/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker/motions_mjcf/boxing_20251226")

DEFAULT_CLIPS = [
  "boxing/kangning-001",
  "boxing/kangning-005",
  "boxing/kangning-021",
  "amass/accad_m2ma_kicks_g3_front_kick",
  "amass/accad_mawt_e3_advance",
  "amass/accad_m2g_a10_lie_to_crouch",
  "amass/cmu_135_05",
  "amass/accad_m2w_b15_walk_turn_around",
]


class StudentMLP(torch.nn.Module):
  def __init__(self, hidden, in_dim=207, out_dim=29):
    super().__init__()
    layers, prev = [], in_dim
    for width in hidden:
      layers += [torch.nn.Linear(prev, width), torch.nn.ELU()]
      prev = width
    layers.append(torch.nn.Linear(prev, out_dim))
    self.net = torch.nn.Sequential(*layers)

  def forward(self, x):
    return self.net(x)


def resolve_clip(name: str) -> Path:
  kind, stem = name.split("/", 1)
  root = BOXING_DIR if kind == "boxing" else AMASS_DIR
  path = root / f"{stem}.npz"
  if not path.exists():
    raise FileNotFoundError(path)
  return path


def yaw_of(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def cpose_at(ref: dict, body_names, frame: int, total: int) -> torch.Tensor:
  """CPose v2 flat clip anchored at reference `frame`, futures frame+1..+5 clamped."""
  fut = torch.tensor([min(frame + k, total - 1) for k in range(1, 6)])
  window = {
    "body_pos_w": ref["pos"][fut][None],
    "body_quat_w": ref["quat"][fut][None],
  }
  pelvis_q = ref["quat"][frame, 0]
  anchor_xy = ref["pos"][frame, 0, :2][None]
  anchor_yaw = yaw_of(pelvis_q)[None]
  clip = cpose.cpose_encode_clip(window, anchor_xy, anchor_yaw, body_names=body_names)
  return cpose.flatten_cpose_clip(clip)[0]


def run_clip(clip_name: str, student, x_mean, x_std, out_dir: Path, device: str, fps_skip: int = 2):
  npz = _load_npz_validated(resolve_clip(clip_name))
  body_names = tuple(str(n) for n in npz["body_names"])
  ref = {
    "pos": torch.tensor(npz["body_pos_w"], dtype=torch.float32),
    "quat": torch.tensor(npz["body_quat_w"], dtype=torch.float32),
  }
  total = ref["pos"].shape[0]
  joint_pos0 = torch.tensor(npz["joint_pos"][0], dtype=torch.float32)
  joint_vel0 = torch.tensor(npz["joint_vel"][0], dtype=torch.float32)
  pelvis0_pos = ref["pos"][0, 0]
  pelvis0_quat = ref["quat"][0, 0]
  lin0 = torch.tensor(npz["body_lin_vel_w"][0, 0], dtype=torch.float32)
  ang0 = torch.tensor(npz["body_ang_vel_w"][0, 0], dtype=torch.float32)

  env = make_g1_skill_env(num_envs=1, device=device, seed=0, render_mode="rgb_array", auto_reset=False)
  robot = env.scene["robot"]
  obs, _ = env.reset()
  root_state = torch.cat((pelvis0_pos, pelvis0_quat, lin0, ang0))[None].to(device)
  robot.write_root_state_to_sim(root_state)
  robot.write_joint_position_to_sim(joint_pos0[None].to(device))
  robot.write_joint_velocity_to_sim(joint_vel0[None].to(device))

  stem = clip_name.replace("/", "_")
  video_path = out_dir / f"{stem}.mp4"
  ctrl_fps = int(round(1.0 / env.step_dt))
  writer = imageio.get_writer(video_path, fps=max(1, ctrl_fps // fps_skip), codec="libx264", quality=8)

  pelvis_err, z_err, surv = [], [], 0
  terminated = False
  steps = total - 5
  for step_i in range(steps):
    clip110 = cpose_at(ref, body_names, step_i, total).to(device)
    proprio = obs["actor"][0]
    x = torch.cat((proprio, clip110)).float()
    with torch.no_grad():
      action = student((x - x_mean) / x_std).reshape(1, 29)
    obs, reward, term, time_out, extras = env.step(action)
    surv = step_i + 1
    # pelvis world-position tracking error against the reference at the same frame
    pelvis_now = robot.data.root_link_pos_w[0].cpu() if hasattr(robot.data, "root_link_pos_w") else None
    if pelvis_now is not None:
      ref_p = ref["pos"][min(step_i + 1, total - 1), 0]
      pelvis_err.append((pelvis_now - ref_p).norm().item())
      z_err.append(abs(pelvis_now[2].item() - ref_p[2].item()))
    if step_i % fps_skip == 0:
      frame = env.render()
      if frame is not None:
        writer.append_data(frame)
    if bool((term | time_out)[0].item()):
      terminated = bool(term[0].item())
      break
  writer.close()
  env.close()
  metrics = {
    "clip": clip_name,
    "clip_frames": int(total),
    "survived_steps": surv,
    "survival_ratio": round(surv / steps, 3),
    "terminated_early": terminated,
    "pelvis_err_mean": round(float(np.mean(pelvis_err)), 4) if pelvis_err else None,
    "pelvis_err_max": round(float(np.max(pelvis_err)), 4) if pelvis_err else None,
    "z_err_mean": round(float(np.mean(z_err)), 4) if z_err else None,
    "video": str(video_path),
  }
  print(json.dumps(metrics), flush=True)
  return metrics


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--student", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--clips", nargs="*", default=DEFAULT_CLIPS)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  device = args.device if torch.cuda.is_available() else "cpu"
  blob = torch.load(args.student, map_location=device, weights_only=True)
  student = StudentMLP(tuple(blob["hidden"]), blob["in_dim"], blob["out_dim"]).to(device)
  student.load_state_dict(blob["model"])
  student.eval()
  x_mean = blob["x_mean"].to(device).float()
  x_std = blob["x_std"].to(device).float()

  args.out.mkdir(parents=True, exist_ok=True)
  t0 = time.time()
  results = [run_clip(c, student, x_mean, x_std, args.out, device) for c in args.clips]
  summary = {
    "clips": results,
    "survival_mean": round(float(np.mean([r["survival_ratio"] for r in results])), 3),
    "full_survival": sum(1 for r in results if r["survival_ratio"] == 1.0),
    "seconds": round(time.time() - t0, 1),
  }
  (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: v for k, v in summary.items() if k != "clips"}))


if __name__ == "__main__":
  main()
