"""P1 实验:帧跳转成本 vs 帧距离/状态相似度。

设计:多 env 顺序播放 clip,dense tracker 跟踪。每 ROUND_LEN 步注入一次跳转,
跳转幅度按 env 分组(对照组不跳)。测量跳后跟踪 reward 衰减曲线+失败率,
同时记录跳转的状态距离(关节位置+速度 RMSE),用于回归 成本~相似度。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]  # baseline/
SM = ROOT / "supermimic"
VENDOR = SM / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SM))

JUMP_DELTAS = [0, 3, 5, 10, 20, 40]   # 前移帧数,0=对照
ROUND_LEN = 50                        # 每多少步注入一次
MEASURE_HORIZON = 20                  # 跳后观测窗口


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path,
    default=SM / "runs/full86_warmstart/policy_best.pt")
  parser.add_argument("--manifest", type=Path,
    default=SM / "data/motions/boxing_20251226/manifest.json")
  parser.add_argument("--output", type=Path, default=ROOT / "skilluse/outputs/jump_exp_v0")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=60)
  parser.add_argument("--rounds", type=int, default=20)
  args = parser.parse_args()

  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches
  import src.tasks.supermimic.models.kinematics as sm_kinematics
  from src.tasks.supermimic.config.task_cfg import FoundationConfig
  from src.tasks.supermimic.env import SuperMimicEnv
  sys.path.insert(0, str(SM / "scripts"))
  from eval_cpose import load_actor, make_policy

  apply_patches(proprio97=True, env="cb")
  sm_kinematics.robot_metadata = robot_metadata
  actor, saved = load_actor(args.checkpoint, args.device)
  policy = make_policy(actor, "dense")

  env = SuperMimicEnv(
    FoundationConfig(
      robot="g1_29dof", manifest=args.manifest, num_envs=args.num_envs,
      seed=0, episode_length_s=1e9,
      relative_orientation=saved["config"].get("relative_orientation", False),
      motion_anchor_ori_b=saved["config"].get("motion_anchor_ori_b", False),
    ),
    device=args.device,
  )

  ncond = len(JUMP_DELTAS)
  cond_of_env = torch.arange(args.num_envs, device=args.device) % ncond
  lib = env.library

  # 初始 reset:随机 clip,帧 0 附近
  env.reset(seed=0)
  inputs = env.policy_input()

  events = []   # 每个跳转事件一行
  step_count = 0
  total_steps = ROUND_LEN * args.rounds + MEASURE_HORIZON + 5
  # 为每个 env 记录最近一次跳转的 step 与跳前 reward 基线
  last_jump_step = torch.full((args.num_envs,), -999, device=args.device)
  pre_jump_baseline = torch.zeros(args.num_envs, device=args.device)
  reward_hist = torch.zeros(args.num_envs, 10, device=args.device)  # 滑动窗口
  pending = []  # (env_idx, jump_step, delta, state_dist, baseline)

  rewards_since = []
  for step in range(total_steps):
    with torch.inference_mode():
      action = policy(inputs["history"], inputs["future_reference"])
      inputs, reward, terminal, cutoff, extras = env.step(action)
    reward = reward if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)
    # 滑动 reward 窗
    reward_hist = torch.roll(reward_hist, -1, dims=1)
    reward_hist[:, -1] = reward

    # 在 ROUND 边界注入跳转(给测量留 horizon)
    if (step + 1) % ROUND_LEN == 0 and step + MEASURE_HORIZON + 2 < total_steps:
      deltas = torch.as_tensor([JUMP_DELTAS[c] for c in cond_of_env], device=args.device)
      cur = env.frame_id.clone()
      maxlen = lib.lengths[env.motion_id] - 2
      target = (cur + deltas).clamp(torch.zeros_like(maxlen), maxlen)
      # 状态距离:跳前帧 vs 目标帧的 joint_pos/joint_vel RMSE
      ref_pre = lib.get_frame(env.motion_id, cur)
      ref_post = lib.get_frame(env.motion_id, target)
      jp_d = (ref_post["joint_pos"] - ref_pre["joint_pos"]).norm(dim=-1)
      jv_d = (ref_post["joint_vel"] - ref_pre["joint_vel"]).norm(dim=-1)
      # root xy 位移距离(世界系不连续性的度量)
      root_pre = lib.root_state(env.motion_id, cur)
      root_post = lib.root_state(env.motion_id, target)
      xy_d = (root_post[:, :2] - root_pre[:, :2]).norm(dim=-1)
      baseline = reward_hist.mean(dim=1)
      for e in range(args.num_envs):
        pending.append({
          "env": e, "step": step + 1, "delta": int(deltas[e]),
          "jp_dist": float(jp_d[e]), "jv_dist": float(jv_d[e]), "xy_dist": float(xy_d[e]),
          "baseline": float(baseline[e]), "post_rewards": [], "failed": False,
        })
      env.frame_id.copy_(target)
      print(f"[jump] step {step+1} injected, deltas {JUMP_DELTAS}", flush=True)

    # 记录 pending 事件的跳后 reward
    for ev in pending:
      e = ev["env"]
      dt = step - ev["step"] + 1
      if 1 <= dt <= MEASURE_HORIZON and len(ev["post_rewards"]) < MEASURE_HORIZON:
        ev["post_rewards"].append(float(reward[e]))
        if bool(terminal[e]) if torch.is_tensor(terminal) else terminal[e]:
          ev["failed"] = True

  # 汇总:按 delta 分组的 reward 恢复曲线
  args.output.mkdir(parents=True, exist_ok=True)
  (args.output / "events.json").write_text(json.dumps(pending, indent=1))
  import statistics
  summary = {}
  for d in JUMP_DELTAS:
    evs = [e for e in pending if e["delta"] == d and len(e["post_rewards"]) >= 10]
    if not evs: continue
    fr = sum(e["failed"] for e in evs) / len(evs)
    # 跳后第 1/3/5/10 步相对基线的 reward 比
    curve = {}
    for k in [1, 2, 3, 5, 10, 20]:
      vals = [e["post_rewards"][k-1] / max(e["baseline"], 1e-6) for e in evs if len(e["post_rewards"]) >= k]
      if vals: curve[str(k)] = sum(vals) / len(vals)
    summary[str(d)] = {
      "n": len(evs), "fail_rate": fr, "reward_ratio_curve": curve,
      "mean_jp_dist": statistics.mean(e["jp_dist"] for e in evs),
      "mean_xy_dist": statistics.mean(e["xy_dist"] for e in evs),
    }
  (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2), flush=True)
  env.close()


if __name__ == "__main__":
  main()
