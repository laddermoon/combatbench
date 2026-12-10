"""Macro 协议转移成本测量:420x420 锚点对。

协议:瞬移到源锚点前 SETTLE 帧 -> 顺播 settle 进入稳态 -> 继续顺播 MACRO_LEN=5 帧
(执行源 macro)-> 跳转到目标锚点(重锚定)-> 测 10 步 tracking reward。
cost(s,j) = 前 3 步奖励损失均值(与 v1 口径一致),raw 曲线全留。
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

LIB = ROOT / "skilluse/data/frame_library_v4"
MEASURE_STEPS = 10
MACRO_LEN = 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=SM / 'runs/full86_warmstart/policy_best.pt')
    p.add_argument('--output', type=Path, default=ROOT / 'skilluse/outputs/macro_costs_v1')
    p.add_argument('--lib', type=Path, default=LIB)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-envs', type=int, default=4096)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import mjlab.utils.os as _os_utils
    if not hasattr(_os_utils, 'update_assets'):
        def update_assets(*a, **k):
            raise RuntimeError('update_assets shim: supermimic env construction not supported under mjlab 1.6')
        _os_utils.update_assets = update_assets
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

    manifest = args.lib / 'padded_clips/manifest.json'
    actor, saved = load_actor(args.checkpoint, args.device)
    policy = make_policy(actor, 'dense')

    import mjlab.envs.manager_based_rl_env as _mbre
    _orig_reset_idx = _mbre.ManagerBasedRlEnv._reset_idx
    def _patched_reset_idx(self, env_ids=None, **kw):
        self.extras.setdefault('log', {})
        return _orig_reset_idx(self, env_ids, **kw)
    _mbre.ManagerBasedRlEnv._reset_idx = _patched_reset_idx

    env = SuperMimicEnv(
        FoundationConfig(
            robot='g1_29dof', manifest=manifest, num_envs=args.num_envs,
            seed=0, episode_length_s=1e9, reset_noise=False,
            terminate_on_failure=False,
            relative_orientation=saved['config'].get('relative_orientation', False),
            motion_anchor_ori_b=saved['config'].get('motion_anchor_ori_b', True),
        ),
        device=args.device,
    )
    anchored = AnchoredLibrary(env.library, args.num_envs, args.device)
    env.library = anchored

    # 锚点表
    info = json.load(open(args.lib / 'anchor_info.json'))
    a_motion = torch.as_tensor([a['clip'] for a in info['anchors']], dtype=torch.long, device=args.device)
    a_frame = torch.as_tensor([a['t'] for a in info['anchors']], dtype=torch.long, device=args.device)
    NA = len(info['anchors'])
    print(f'[meas] anchors: {NA}, pairs: {NA*NA}', flush=True)

    B = args.num_envs
    total_pairs = NA * NA
    n_batches = (total_pairs + B - 1) // B
    curve_sum = torch.zeros(NA, NA, MEASURE_STEPS, dtype=torch.float32)
    pair_count = torch.zeros(NA, NA, dtype=torch.int32)
    baseline_sum = torch.zeros(NA, NA, dtype=torch.float32)

    env.reset(seed=0)
    t0 = time.time()
    SETTLE = 15
    with torch.inference_mode():
        for batch in range(n_batches):
            p0 = batch * B
            pids = np.arange(p0, min(p0 + B, total_pairs))
            nb = len(pids)
            src = torch.as_tensor(pids // NA, dtype=torch.long, device=args.device)
            tgt = torch.as_tensor(pids % NA, dtype=torch.long, device=args.device)
            env_ids = torch.arange(nb, device=args.device)

            # 1) 瞬移到源锚点前 SETTLE+MACRO 帧处
            backup = SETTLE + MACRO_LEN
            start_frame = (a_frame[src] - backup).clamp(min=0)
            anchored.xy_offset.zero_(); anchored.yaw.zero_()
            env.reset(env_ids=env_ids, options={
                'motion_id': a_motion[src], 'frame_id': start_frame})
            inputs = env.policy_input()
            # 2) 顺播 settle+macro 步(到达源锚点并执行完 macro)
            rewards_pre = torch.zeros(nb, backup, device=args.device)
            for step in range(backup):
                action = policy(inputs['history'], inputs['future_reference'])
                inputs, reward, terminal, cutoff, extras = env.step(action)
                rewards_pre[:, step] = reward[:nb] if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)[:nb]
            baseline = rewards_pre[:, -5:-1].mean(dim=1) if backup > 5 else rewards_pre[:, -1]

            # 3) 跳转到目标锚点
            st = env.read_state()
            robot_xy = st[:nb, :2]
            robot_yaw = yaw_of_quat_torch(st[:nb, 3:7])
            anchored.anchor_at_jump(env_ids, a_motion[tgt], a_frame[tgt], robot_xy, robot_yaw)
            env.motion_id[env_ids] = a_motion[tgt]
            env.frame_id[env_ids] = (a_frame[tgt] - 1).clamp(min=0)

            rewards = torch.zeros(nb, MEASURE_STEPS, device=args.device)
            for step in range(MEASURE_STEPS):
                action = policy(inputs['history'], inputs['future_reference'])
                inputs, reward, terminal, cutoff, extras = env.step(action)
                rewards[:, step] = reward[:nb] if torch.is_tensor(reward) else torch.as_tensor(reward, device=args.device)[:nb]

            rc = rewards.cpu().float()
            src_c, tgt_c = src.cpu(), tgt.cpu()
            curve_sum[src_c, tgt_c] += rc
            pair_count[src_c, tgt_c] += 1
            baseline_sum[src_c, tgt_c] += baseline.cpu().float()

            if (batch + 1) % 5 == 0 or batch == n_batches - 1:
                el = time.time() - t0
                done_pairs = min((batch + 1) * B, total_pairs)
                print(f'[meas] {batch+1}/{n_batches} pairs {done_pairs}/{total_pairs} elapsed {el:.0f}s', flush=True)

    torch.save({'curve_sum': curve_sum, 'pair_count': pair_count, 'baseline_sum': baseline_sum},
               args.output / 'curves_raw.pt')
    mean_curve = (curve_sum / pair_count.clamp(min=1)[:, :, None].float()).numpy()
    np.save(args.output / 'mean_reward_curve.npy', mean_curve)
    # cost = 前 3 步奖励损失(baseline 参照满奖励 0.1 口径同 v1:用 loss=0.1-r 还是 baseline-r?
    # v1 口径:cost = 满奖励(0.1)与测得奖励差。这里同样。)
    loss3 = (0.1 - mean_curve[:, :, :3]).mean(axis=2)
    np.save(args.output / 'cost_matrix_macro.npy', loss3)
    print(f'[meas] DONE in {time.time()-t0:.0f}s; cost p50={np.percentile(loss3,50):.4f}', flush=True)
    env.close()


if __name__ == '__main__':
    main()
