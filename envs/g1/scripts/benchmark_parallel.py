"""Parallel throughput and contact-pressure benchmark for G1 combat."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import warp as wp

from mjlab_combat import make_g1_combat_env


def _cuda_index(device: str) -> int:
  return int(device.split(":", 1)[1]) if ":" in device else 0


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, required=True)
  parser.add_argument("--steps", type=int, default=200)
  parser.add_argument("--warmup-steps", type=int, default=20)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--policy", choices=("zero", "random"), default="random")
  parser.add_argument("--out", type=Path, default=None)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  free_before = None
  if torch.cuda.is_available() and args.device.startswith("cuda"):
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(_cuda_index(args.device))
    free_before = torch.cuda.mem_get_info(_cuda_index(args.device))[0]

  build_start = time.time()
  env = make_g1_combat_env(
    num_envs=args.num_envs,
    device=args.device,
    seed=args.seed,
    auto_reset=True,
  )
  build_time = time.time() - build_start

  reset_start = time.time()
  obs, _ = env.reset()
  reset_time = time.time() - reset_start

  generator = torch.Generator(device=args.device)
  generator.manual_seed(args.seed)
  if args.policy == "zero":
    actions = torch.zeros((args.steps + args.warmup_steps, args.num_envs, 58), device=args.device)
  else:
    actions = torch.rand(
      (args.steps + args.warmup_steps, args.num_envs, 58),
      device=args.device,
      generator=generator,
    ) * 2.0 - 1.0

  for i in range(args.warmup_steps):
    env.step(actions[i])
  if args.device.startswith("cuda"):
    torch.cuda.synchronize(_cuda_index(args.device))

  finite_ok = torch.ones((), dtype=torch.bool, device=args.device)
  start = time.time()
  for i in range(args.warmup_steps, args.warmup_steps + args.steps):
    obs, _, _, _, _ = env.step(actions[i])
    for value in obs.values():
      finite_ok &= torch.isfinite(value).all()
  if args.device.startswith("cuda"):
    torch.cuda.synchronize(_cuda_index(args.device))
  elapsed = time.time() - start
  finite = bool(finite_ok.item())

  env.reset()
  raw_data = getattr(env.sim.data, "struct", env.sim.data)
  nacon_max = 0
  nacon_sum = 0
  per_world_contact_max = 0
  stress_start = time.time()
  for i in range(args.warmup_steps, args.warmup_steps + args.steps):
    env.step(actions[i])
    nacon = int(wp.to_torch(raw_data.nacon).reshape(-1)[0].item())
    nacon_max = max(nacon_max, nacon)
    nacon_sum += nacon
    if nacon > 0:
      worldid = wp.to_torch(raw_data.contact.worldid)[:nacon].long()
      counts = torch.bincount(worldid, minlength=args.num_envs)
      per_world_contact_max = max(per_world_contact_max, int(counts.max().item()))
  if args.device.startswith("cuda"):
    torch.cuda.synchronize(_cuda_index(args.device))
  stress_elapsed = time.time() - stress_start

  damage = env.scene["combat_damage"]
  result = {
    "num_envs": args.num_envs,
    "steps": args.steps,
    "warmup_steps": args.warmup_steps,
    "policy": args.policy,
    "seed": args.seed,
    "device": args.device,
    "build_time_s": build_time,
    "reset_time_s": reset_time,
    "benchmark_wall_time_s": elapsed,
    "contact_stress_wall_time_s": stress_elapsed,
    "control_steps_per_s": args.steps / elapsed,
    "env_steps_per_s": args.num_envs * args.steps / elapsed,
    "physics_steps_per_s": args.num_envs * args.steps * env.cfg.decimation / elapsed,
    "nacon_mean": nacon_sum / args.steps,
    "nacon_max": nacon_max,
    "per_world_contact_max": per_world_contact_max,
    "all_obs_finite": finite,
    "contact_capacity_per_world_cfg": env.cfg.sim.nconmax,
    "contact_capacity_total": int(raw_data.contact.worldid.shape[0]),
    "hp_a_min": float(damage.hp_a.min().item()),
    "hp_b_min": float(damage.hp_b.min().item()),
    "damage_taken_a_max": float(damage.damage_taken_a_total.max().item()),
    "damage_taken_b_max": float(damage.damage_taken_b_total.max().item()),
    "cuda_max_memory_allocated_mib": (
      torch.cuda.max_memory_allocated(_cuda_index(args.device)) / 1024 / 1024
      if args.device.startswith("cuda") else None
    ),
  }
  free_after = None
  if free_before is not None:
    free_after = torch.cuda.mem_get_info(_cuda_index(args.device))[0]
  result["device_free_before_mib"] = free_before / 1024 / 1024 if free_before is not None else None
  result["device_free_after_benchmark_mib"] = free_after / 1024 / 1024 if free_after is not None else None
  result["device_free_delta_mib"] = (free_before - free_after) / 1024 / 1024 if free_before is not None else None
  env.close()

  if args.out is not None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
  print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
