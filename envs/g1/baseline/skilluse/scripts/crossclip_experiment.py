"""P1b 实验:跨 clip 跳转成本——motion graph 核心假设验证。

假设:跳到"状态相似"的跨 clip 帧,成本≈同 clip 小跳;跳到不相似帧,成本高。
方法:帧库 kNN 索引驱动跳转,AnchoredLibrary 保证 root 连续。
对照组:不跳/同clip跳/跨clip近邻跳/跨clip随机跳。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "supermimic"
VENDOR = SM / "vendor" / "supermimic_mjlab"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SM))
sys.path.insert(0, str(Path(__file__).parent))

LIB = ROOT / "skilluse/data/frame_library_v0"
MEASURE_HORIZON = 20
ROUND_LEN = 50


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, default=SM / "runs/full86_warmstart/policy_best.pt")
  parser.add_argument("--manifest", type=Path, default=SM / "data/motions/boxing_20251226/manifest.json")
  parser.add_argument("--output", type=Path, default=ROOT / "skilluse/outputs/crossclip_v0")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--num-envs", type=int, default=40)
  parser.add_argument("--rounds", type=int, default=10)
  args = parser.parse_args()

  from sm_port.metadata import robot_metadata
  from sm_port.patches import apply_patches
  import src.tasks.supermimic.models.kinematics as sm_kinematics
  from src.tasks.supermimic.config.task_cfg import FoundationConfig
  from src.tasks.supermimic.env import SuperMimicEnv
  sys.path.insert(0, str(SM / "scripts"))
  from eval_cpose import load_actor, make_policy
  from anchored_library import AnchoredLibrary, yaw_of_quat_torch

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

  # ---- 帧库:library clip 名 -> env motion 索引映射 ----
  # 帧库 clip 名形如 lead_straight_007,源自动捕 kangning-XXX(.mirror)。
  # env 的 motion library 包含 86 个完整 clip —— 跳转目标在完整 clip 里定位。
  libmeta = json.load(open(LIB / 'library_meta.json'))
  owners = json.load(open(LIB / 'frame_owners.json'))
  fidx = np.load(LIB / 'frame_index.npz')
  knn = fidx['knn']
  # env 的 clip 文件名列表(与 manifest 顺序一致)
  env_clip_names = [(c.get('file') or c.get('name') or str(c)).replace('.npz','') if isinstance(c, dict) else str(c).replace('.npz','') for c in json.load(open(args.manifest))['clips']]
  print("[exp] env clips sample:", env_clip_names[:3], flush=True)

  # 帧库帧 -> (env_motion_id, frame_in_clip)
  # 帧库 meta 记录了源 clip 和 f0(在源 clip 中的起始帧),加上 t 偏移
  def libframe_to_envframe(fid):
    o = owners[fid]
    m = libmeta[int(o['clip'].rsplit('_', 1)[1])]
    src = m['clip']  # kangning-XXX 或 _mirror
    # env clip 名匹配:不带 .npz
    try:
      mid = env_clip_names.index(src)
    except ValueError:
      mid = env_clip_names.index(src + '.npz') if src + '.npz' in env_clip_names else -1
    return mid, m['f0'] + o['t']

  # 帧库 z-score 特征(与 frame_similarity.py 一致)
  _jp = fidx['joint_pos']; _jv = fidx['joint_vel']
  _jp_m, _jp_s = _jp.mean(0), _jp.std(0) + 1e-6
  _jv_m, _jv_s = _jv.mean(0), _jv.std(0) + 1e-6
  _feat = np.concatenate([(_jp - _jp_m) / _jp_s, 0.1 * (_jv - _jv_m) / _jv_s], axis=1)
  def nearest_libframe(jp, jv):
    f = np.concatenate([(jp - _jp_m) / _jp_s, 0.1 * (jv - _jv_m) / _jv_s])
    return int(np.linalg.norm(_feat - f[None, :], axis=1).argmin())

  # 包装 AnchoredLibrary
  anchored = AnchoredLibrary(env.library, args.num_envs, args.device)
  env.library = anchored

  env.reset(seed=0)
  inputs = env.policy_input()

  # 条件分组:0=对照 1=同clip近邻跳 2=跨clip近邻跳 3=跨clip远跳(随机)
  COND = ['control', 'same_clip', 'cross_knn', 'cross_random']
  cond_of_env = torch.arange(args.num_envs, device=args.device) % len(COND)

  # 库帧 fid 表:knn 索引基于帧库。当前 env 帧 -> 最近的库帧 fid 的映射粗建:
  # v0 简化——随机选一个库帧作为跳转起点参考,直接跳其 knn。
  events = []
  total_steps = ROUND_LEN * args.rounds + MEASURE_HORIZON + 5
  pending = []
  reward_hist = torch.zeros(args.num_envs, 10, device=args.device)

  for step in range(total_steps):
    with torch.inference_mode():
      action = policy(inputs["history"], inputs["future_reference"])
      inputs, reward, terminal, cutoff, extras = env.step(action)
    reward = reward if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)
    reward_hist = torch.roll(reward_hist, -1, dims=1)
    reward_hist[:, -1] = reward

    if (step + 1) % ROUND_LEN == 0 and step + MEASURE_HORIZON + 2 < total_steps:
      baseline = reward_hist.mean(dim=1)
      for e in range(args.num_envs):
        cond = COND[int(cond_of_env[e])]
        if cond == 'control':
          continue
        cur_motion = int(env.motion_id[e]); cur_frame = int(env.frame_id[e])
        _rc = env.library._base.get_frame(
          torch.as_tensor([cur_motion], device=args.device),
          torch.as_tensor([cur_frame], device=args.device))
        ref_cur_jp = _rc['joint_pos'][0].cpu().numpy()
        ref_cur_jv = _rc['joint_vel'][0].cpu().numpy()
        # 找与当前帧最接近的库帧:简化——随机取一个库帧 fid_src,其 clip/帧与当前位置不需要一致
        # v0 实验语义:测试"跳到 knn 相似帧"vs"跳到随机帧"的成本差异,与起点无关
        if cond == 'same_clip':
          target_motion, target_frame = cur_motion, cur_frame + 5
          dist = -1.0
        elif cond == 'cross_knn':
          # 以机器人当前参考帧的状态为查询,找帧库中最相似帧的近邻
          fid_query = nearest_libframe(ref_cur_jp, ref_cur_jv)
          cands = [int(j) for j in knn[fid_query][:8]]
          # 优先跨 clip 目标
          oq = owners[fid_query]
          cross = [j for j in cands if owners[j]['clip'] != oq['clip']]
          fid_tgt = cross[np.random.randint(len(cross))] if cross else cands[0]
          target_motion, target_frame = libframe_to_envframe(fid_tgt)
          dist = -1.0
        else:  # cross_random
          fid_tgt = np.random.randint(len(owners))
          target_motion, target_frame = libframe_to_envframe(fid_tgt)
          dist = -2.0
        if target_motion < 0:
          continue
        maxlen = int(env.library.lengths[target_motion]) - 2
        target_frame = min(target_frame, maxlen)
        # 计算状态距离:目标帧 vs 当前帧关节距离
        ref_cur = env.library._base.get_frame(
          torch.as_tensor([cur_motion], device=args.device),
          torch.as_tensor([cur_frame], device=args.device))
        ref_tgt = env.library._base.get_frame(
          torch.as_tensor([target_motion], device=args.device),
          torch.as_tensor([target_frame], device=args.device))
        jp_d = float((ref_tgt['joint_pos'] - ref_cur['joint_pos']).norm(dim=-1)[0])
        jv_d = float((ref_tgt['joint_vel'] - ref_cur['joint_vel']).norm(dim=-1)[0])
        # 执行跳转 + 重锚定
        robot_xy = env.robot.data.root_pos_w[e:e+1, :2]
        robot_yaw = yaw_of_quat_torch(env.robot.data.root_quat_w[e:e+1])
        anchored.anchor_at_jump(
          torch.as_tensor([e], device=args.device),
          torch.as_tensor([target_motion], device=args.device),
          torch.as_tensor([target_frame], device=args.device),
          robot_xy, robot_yaw)
        env.motion_id[e] = target_motion
        env.frame_id[e] = target_frame
        pending.append({'env': e, 'step': step + 1, 'cond': cond,
                        'jp_dist': jp_d, 'jv_dist': jv_d,
                        'baseline': float(baseline[e]), 'post_rewards': [], 'failed': False})

    for ev in pending:
      e = ev['env']
      dt = step - ev['step'] + 1
      if 1 <= dt <= MEASURE_HORIZON and len(ev['post_rewards']) < MEASURE_HORIZON:
        ev['post_rewards'].append(float(reward[e]))
        if torch.is_tensor(terminal) and bool(terminal[e]):
          ev['failed'] = True

  args.output.mkdir(parents=True, exist_ok=True)
  (args.output / 'events.json').write_text(json.dumps(pending, indent=1))
  summary = {}
  for cond in COND:
    evs = [e for e in pending if e['cond'] == cond and len(e['post_rewards']) >= 10]
    if not evs: continue
    fr = sum(e['failed'] for e in evs) / len(evs)
    curve = {}
    for k in [1, 2, 3, 5, 10, 20]:
      vals = [e['post_rewards'][k-1] / max(e['baseline'], 1e-6) for e in evs if len(e['post_rewards']) >= k]
      if vals: curve[str(k)] = sum(vals) / len(vals)
    summary[cond] = {'n': len(evs), 'fail_rate': fr, 'curve': curve,
                     'mean_jp': sum(e['jp_dist'] for e in evs) / len(evs),
                     'mean_jv': sum(e['jv_dist'] for e in evs) / len(evs)}
  (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary, indent=2), flush=True)
  env.close()


if __name__ == '__main__':
  main()
