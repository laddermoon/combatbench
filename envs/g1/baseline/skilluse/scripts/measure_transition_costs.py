"""全量转移成本测量:2048x2048 接入点对的 tracker 实测成本。

协议(用户定稿):
- 源帧 i:机器人瞬移到帧 i 参考状态(reset_noise=0,精确)
- 目标帧 j:瞬时跳转+AnchoredLibrary 重锚定,强制续播 10 步
- 记录每步 tracking reward 曲线;尾部 starvation 自然包含
  (clip 末帧复制 padding 规避 motion_end 自动 reset,物理效果等同 get_future clamp)

产出 cost 曲线矩阵 [2048,2048,10] fp16 + 汇总统计,增量 checkpoint。
"""
from __future__ import annotations
import argparse, json, sys, time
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
MEASURE_STEPS = 10
PAD_COPY = 10  # 末帧复制份数(>MEASURE_STEPS 保证不触发 motion_end)


def build_padded_manifest(outdir: Path):
    """27 个 clip 各在尾部追加 PAD_COPY 份末帧,生成测量专用 manifest。"""
    outdir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(LIB / 'library_meta.json'))
    clips = []
    for m in meta:
        d = np.load(LIB / m['file'])
        arr = {k: d[k] for k in d.files}
        n = len(arr['joint_pos'])
        pad = {k: np.concatenate([v, np.repeat(v[-1:], PAD_COPY, axis=0)], axis=0)
               if v.ndim >= 1 and len(v) == n else v for k, v in arr.items()}
        if 'quaternion_order' not in pad:
            pad['quaternion_order'] = np.array('wxyz')
        fname = f"{m['name']}_pad.npz"
        np.savez(outdir / fname, **pad)
        clips.append({'file': fname, 'frames': int(n + PAD_COPY)})
    man = {'schema_version': 1, 'fps': 50,
           'quaternion_order': 'wxyz', 'clips': clips}
    (outdir / 'manifest.json').write_text(json.dumps(man, indent=1))
    return outdir / 'manifest.json'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=SM / 'runs/full86_warmstart/policy_best.pt')
    p.add_argument('--output', type=Path, default=ROOT / 'skilluse/outputs/transition_costs_v1')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-envs', type=int, default=4096)
    p.add_argument("--start-batch", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=None)
    args = p.parse_args()

    from sm_port.metadata import robot_metadata
    from sm_port.patches import apply_patches
    import src.tasks.supermimic.models.kinematics as sm_kinematics
    from src.tasks.supermimic.config.task_cfg import FoundationConfig
    from src.tasks.supermimic.env import SuperMimicEnv
    sys.path.insert(0, str(SM / 'scripts'))
    from eval_cpose import load_actor, make_policy
    from anchored_library import AnchoredLibrary, yaw_of_quat_torch

    apply_patches(proprio97=True, env='cb')
    sm_kinematics.robot_metadata = robot_metadata

    # ---- 测量库(padded) ----
    meas_dir = args.output / 'padded_clips'
    manifest = build_padded_manifest(meas_dir)
    print(f'[meas] padded manifest: {manifest}', flush=True)

    actor, saved = load_actor(args.checkpoint, args.device)
    policy = make_policy(actor, 'dense')

    env = SuperMimicEnv(
        FoundationConfig(
            robot='g1_29dof', manifest=manifest, num_envs=args.num_envs,
            seed=0, episode_length_s=1e9, reset_noise=False,
            terminate_on_failure=False,
            relative_orientation=saved['config'].get('relative_orientation', False),
            motion_anchor_ori_b=saved['config'].get('motion_anchor_ori_b', False),
        ),
        device=args.device,
    )
    anchored = AnchoredLibrary(env.library, args.num_envs, args.device)
    env.library = anchored

    # ---- 接入点映射:entry fid -> (motion_id, frame_id) ----
    owners = json.load(open(LIB / 'frame_owners.json'))
    entry_fids = np.load(LIB / 'entry_frames.npy')
    N_entry = len(entry_fids)
    # clip_idx 顺序 = library_meta 顺序 = manifest clips 顺序,motion_id 一致
    e_motion = torch.as_tensor([owners[int(f)]['clip_idx'] for f in entry_fids], dtype=torch.long, device=args.device)
    e_frame = torch.as_tensor([owners[int(f)]['t'] for f in entry_fids], dtype=torch.long, device=args.device)
    print(f'[meas] entry points: {N_entry}', flush=True)

    # ---- 全量 pair 展平(源优先) ----
    total_pairs = N_entry * N_entry
    B = args.num_envs
    n_batches = (total_pairs + B - 1) // B
    if args.max_batches: n_batches = min(n_batches, args.start_batch + args.max_batches)
    print(f'[meas] total pairs {total_pairs}, batches {n_batches} x {B} envs', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    curve_sum = torch.zeros(N_entry, N_entry, MEASURE_STEPS, dtype=torch.float32)  # cpu 累加
    pair_count = torch.zeros(N_entry, N_entry, dtype=torch.int32)
    baseline_sum = torch.zeros(N_entry, N_entry, dtype=torch.float32)

    env.reset(seed=0)
    t0 = time.time()
    torchinference = torch.inference_mode()
    torchinference.__enter__()
    for batch in range(args.start_batch, n_batches):
        p0 = batch * B
        pids = np.arange(p0, min(p0 + B, total_pairs))
        nb = len(pids)
        src = torch.as_tensor(pids // N_entry, dtype=torch.long, device=args.device)
        tgt = torch.as_tensor(pids % N_entry, dtype=torch.long, device=args.device)
        env_ids = torch.arange(nb, device=args.device)

        # 协议:1) 清零锚定 2) 瞬移到源帧前 SETTLE 帧处 3) 顺播 SETTLE 步进入稳态
        #       4) 到达源帧瞬间重锚定+跳转到目标 5) 测 10 步
        # (瞬移初始化有接触态瞬态,直接跳测的是摔倒不是跳转成本)
        SETTLE = 15
        start_frame = (e_frame[src] - SETTLE).clamp(min=0)
        anchored.xy_offset.zero_(); anchored.yaw.zero_()
        env.reset(env_ids=env_ids, options={
            'motion_id': e_motion[src], 'frame_id': start_frame})
        inputs = env.policy_input()
        settle_rewards = torch.zeros(nb, SETTLE, device=args.device)
        for step in range(SETTLE):
            action = policy(inputs['history'], inputs['future_reference'])
            inputs, reward, terminal, cutoff, extras = env.step(action)
            settle_rewards[:, step] = reward[:nb] if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)[:nb]

        # 稳态基线:顺播最后 5 步奖励均值(用于后续剔除没稳定下来的样本)
        baseline = settle_rewards[:, -5:].mean(dim=1)

        st = env.read_state()
        robot_xy = st[:nb, :2]
        robot_yaw = yaw_of_quat_torch(st[:nb, 3:7])
        anchored.anchor_at_jump(env_ids, e_motion[tgt], e_frame[tgt], robot_xy, robot_yaw)
        env.motion_id[env_ids] = e_motion[tgt]
        env.frame_id[env_ids] = (e_frame[tgt] - 1).clamp(min=0)  # step 自动 +1,首参考帧=j

        rewards = torch.zeros(nb, MEASURE_STEPS, device=args.device)
        for step in range(MEASURE_STEPS):
            action = policy(inputs['history'], inputs['future_reference'])
            inputs, reward, terminal, cutoff, extras = env.step(action)
            rewards[:, step] = reward[:nb] if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)[:nb]

        # 累加(向量化);baseline 另存
        rc = rewards.cpu().float()
        src_c, tgt_c = src.cpu(), tgt.cpu()
        curve_sum[src_c, tgt_c] += rc
        pair_count[src_c, tgt_c] += 1
        if not hasattr(main, '_baseline_acc'):
            pass
        baseline_sum[src_c, tgt_c] += baseline.cpu().float()

        if (batch + 1) % 10 == 0 or batch == n_batches - 1:
            el = time.time() - t0
            done_pairs = min((batch + 1) * B, total_pairs)
            eta = el / max(done_pairs - args.start_batch * B, 1) * (total_pairs - done_pairs)
            print(f'[meas] batch {batch+1}/{n_batches} pairs {done_pairs}/{total_pairs} '
                  f'elapsed {el/60:.1f}min eta {eta/60:.1f}min', flush=True)
            torch.save({'curve_sum': curve_sum, 'pair_count': pair_count, 'baseline_sum': baseline_sum, 'batch': batch},
                       args.output / 'checkpoint.pt')

    torch.save({'curve_sum': curve_sum, 'pair_count': pair_count, 'baseline_sum': baseline_sum},
               args.output / 'curves_raw.pt')
    # 汇总:mean reward curve + cost
    mean_curve = curve_sum / pair_count.clamp(min=1)[:, :, None].float()
    np.save(args.output / 'mean_reward_curve.npy', mean_curve.numpy())
    print('[meas] DONE', flush=True)
    env.close()


if __name__ == '__main__':
    main()
