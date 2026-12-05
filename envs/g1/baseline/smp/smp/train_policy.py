"""Train a pure-SMP PPO policy in the MJLab G1 skill environment."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from ppoframework.experiment import Experiment, CallbackInstrumentation
from ppoframework.models import CriticMLP, GaussianActor
from ppoframework.ppo import PPOConfig
from ppoframework.runner import OnPolicyRunner, RunnerConfig

from .env_wrapper import G1SMPVecEnv, SMPVecEnvConfig
from .gsi import GSIInitialStateSampler
from .motion_lib import RoboStrikerMotionLib
from .obs_norm import NormedCritic, NormedGaussianActor, ObsNormalizer
from .prior import load_tinymdm_prior
from .rewards import SMPRewardComposer


def scale_actor_output(actor: GaussianActor, scale: float) -> None:
    last = actor.mean_net[-1]
    with torch.no_grad():
        last.weight.mul_(scale)
        last.bias.mul_(scale)


def init_actor_output_mimickit(actor: GaussianActor, scale: float) -> None:
    """Match MimicKit DistributionGaussianDiagBuilder output initialization."""
    last = actor.mean_net[-1]
    with torch.no_grad():
        last.weight.uniform_(-scale, scale)
        last.bias.zero_()


def train(args: argparse.Namespace) -> Path:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.debug_nan and args.debug_nan_dir is None:
        args.debug_nan_dir = str(out / "nan_debug")
    run_cfg = vars(args).copy()
    (out / "policy_config.json").write_text(json.dumps(run_cfg, indent=2))
    shutil.copy2(args.prior_model, out / "prior_model_source.pt")

    device = torch.device(args.device)
    env_cfg = SMPVecEnvConfig(
        data_dir=args.data_dir,
        g1_xml=args.g1_xml,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        episode_length_s=args.episode_length_s,
        initialization=args.initialization,
    )
    prior = load_tinymdm_prior(args.prior_model, device)
    initial_sampler = None
    if args.initialization == "gsi":
        # Build the sampler before env construction so even the first training
        # reset comes from the diffusion prior rather than reference motion RSI.
        kin_lib = RoboStrikerMotionLib(args.data_dir, args.g1_xml, device=device)
        initial_sampler = GSIInitialStateSampler(
            prior,
            kin_lib,
            device,
            buffer_size=args.gsi_buffer_size,
            num_steps=args.num_hist_steps,
            dt=1.0 / args.control_freq,
            sampler=args.gsi_sampler,
            num_inference_steps=args.gsi_inference_steps,
            batch_size=args.gsi_batch_size,
        )
    env = G1SMPVecEnv(env_cfg, initial_sampler=initial_sampler)
    composer = SMPRewardComposer(
        prior,
        num_hist_steps=args.num_hist_steps,
        diffusion_steps=tuple(int(x) for x in args.diffusion_steps),
        sds_loss_scale=args.sds_loss_scale,
        normalizer_update_interval=args.num_steps,
    )

    use_mimickit_trunk = (not args.legacy_arch) or args.mimickit_exact_arch or args.mimickit_trunk_arch
    use_mimickit_output_init = (not args.legacy_arch) or args.mimickit_exact_arch or args.mimickit_output_init
    if args.hidden_dims:
        hidden_dims = tuple(int(x) for x in args.hidden_dims.split(","))
    else:
        hidden_dims = (1024, 512) if use_mimickit_trunk else (1024, 1024)
    if args.activation == "relu":
        activation = torch.nn.ReLU
    elif args.activation == "elu":
        activation = torch.nn.ELU
    else:
        activation = torch.nn.ReLU if use_mimickit_trunk else torch.nn.ELU
    zero_bias = args.zero_bias or use_mimickit_trunk
    actor_hidden_dims = hidden_dims
    critic_hidden_dims = hidden_dims
    actor_activation = activation
    critic_activation = activation
    actor_zero_bias = zero_bias
    critic_zero_bias = zero_bias
    if args.actor_legacy_arch:
        actor_hidden_dims = (1024, 1024)
        actor_activation = torch.nn.ELU
        actor_zero_bias = False
    if args.critic_legacy_arch:
        critic_hidden_dims = (1024, 1024)
        critic_activation = torch.nn.ELU
        critic_zero_bias = False
    run_cfg.update({
        "resolved_hidden_dims": list(hidden_dims),
        "resolved_activation": "relu" if activation is torch.nn.ReLU else "elu",
        "resolved_zero_bias": bool(zero_bias),
        "resolved_mimickit_trunk": bool(use_mimickit_trunk),
        "resolved_mimickit_output_init": bool(use_mimickit_output_init),
        "resolved_actor_hidden_dims": list(actor_hidden_dims),
        "resolved_actor_activation": "relu" if actor_activation is torch.nn.ReLU else "elu",
        "resolved_actor_zero_bias": bool(actor_zero_bias),
        "resolved_critic_hidden_dims": list(critic_hidden_dims),
        "resolved_critic_activation": "relu" if critic_activation is torch.nn.ReLU else "elu",
        "resolved_critic_zero_bias": bool(critic_zero_bias),
    })
    (out / "policy_config.json").write_text(json.dumps(run_cfg, indent=2))
    actor = GaussianActor(
        env.agent_spec.actor_obs_dim,
        env.agent_spec.action_dim,
        hidden_dims=actor_hidden_dims,
        init_log_std=torch.log(torch.tensor(args.action_std)).item(),
        activation=actor_activation,
        zero_bias=actor_zero_bias,
    ).to(device)
    # MimicKit SMP uses a fixed action std rather than a learned state-independent std.
    if not args.learn_action_std:
        actor.log_std.requires_grad_(False)
    if use_mimickit_output_init:
        init_actor_output_mimickit(actor, args.actor_init_output_scale)
    else:
        scale_actor_output(actor, args.actor_init_output_scale)
    obs_norm = ObsNormalizer(env.agent_spec.actor_obs_dim, device=device, clip=10.0)
    actor = NormedGaussianActor(actor, obs_norm).to(device)
    critics = {
        ch.name: NormedCritic(
            CriticMLP(
                env.agent_spec.critic_obs_dim,
                hidden_dims=critic_hidden_dims,
                activation=critic_activation,
                zero_bias=critic_zero_bias,
            ),
            obs_norm,
        ).to(device)
        for ch in composer.channels
    }

    writer = SummaryWriter(out / "tb")
    t0 = time.time()

    def on_update_end(update_index: int, stats, runner) -> None:
        for key, value in composer.consume_last_info().items():
            stats[f"smp/{key}"] = value
        stats["smp/root_height"] = float(env._physical_state()[0][:, 2].mean().detach().cpu().item())
        stats["env/contact_resets"] = float(env.reset_stats["contact"])
        stats["env/timeout_resets"] = float(env.reset_stats["timeout"])
        stats["env/total_resets"] = float(env.reset_stats["total"])
        stats["env/episode_len_mean"] = float(
            env.reset_stats["len_sum"] / max(1, env.reset_stats["len_count"])
        )
        env.reset_stats.update({"contact": 0, "timeout": 0, "total": 0, "len_sum": 0.0, "len_count": 0})
        # MimicKit records rollout observations but updates the frozen normalizer only
        # after the PPO update, preserving old-logprob consistency within the update.
        if runner.last_storage is not None:
            obs_norm.update_batch(runner.last_storage.obs)
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(key, float(value), update_index)
        if (update_index + 1) % args.checkpoint_interval == 0 or update_index + 1 == args.num_updates:
            runner.save_checkpoint(str(out / f"checkpoint_u{update_index + 1:06d}.pt"))
            runner.save_checkpoint(str(out / "checkpoint_latest.pt"))
        with (out / "train_stats.jsonl").open("a") as f:
            f.write(json.dumps({k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}, sort_keys=True) + "\n")
        print(
            f"[policy] update {update_index + 1}/{args.num_updates} "
            f"smp_r={stats.get('smp/smp_reward_mean', float('nan')):.4f} "
            f"sds={stats.get('smp/sds_loss_mean', float('nan')):.4f} "
            f"fps={stats.get('time/rollout_frames_per_s', float('nan')):.1f}",
            flush=True,
        )

    experiment = Experiment(
        reward_composer=composer,
        instrumentation=CallbackInstrumentation(on_update_end),
    )
    runner = OnPolicyRunner(
        env=env,
        actor=actor,
        critics=critics,
        experiment=experiment,
        runner_cfg=RunnerConfig(
            num_steps_per_update=args.num_steps,
            num_updates=args.num_updates,
            seed=args.seed,
            keep_last_storage=True,
        ),
        ppo_cfg=PPOConfig(
            learning_rate=args.learning_rate,
            critic_learning_rate=args.learning_rate,
            num_epochs=args.actor_epochs,
            num_minibatches=args.num_minibatches,
            clip_eps=args.ppo_clip,
            entropy_coef=args.entropy_coef,
            max_grad_norm=args.max_grad_norm,
            target_kl=(args.target_kl if args.target_kl > 0 else None),
            use_confidence_weighting=False,
            optimizer_type=args.optimizer_type,
            sgd_momentum=args.sgd_momentum,
            critic_num_epochs=args.critic_epochs,
            critic_num_minibatches=args.critic_num_minibatches,
            adv_clip=args.norm_adv_clip,
            action_bound_weight=args.action_bound_weight,
            value_clip_eps=None,
            debug_nan=bool(args.debug_nan),
            debug_dir=args.debug_nan_dir,
        ),
    )
    if args.resume_from:
        runner.load_checkpoint(args.resume_from)
        start_update = args.start_update
        if start_update < 0:
            start_update = len(runner.history)
        runner.runner_cfg = replace(runner.runner_cfg, start_update=start_update)
        print(f"[policy] resumed from {args.resume_from} at update {start_update}", flush=True)
    runner.learn()
    writer.close()
    env.close()
    (out / "train_done.json").write_text(json.dumps({"seconds": time.time() - t0, "updates": args.num_updates}, indent=2))
    return out


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/data1/mono/things/combatbench/envs/g1/baseline/data/robostriker")
    parser.add_argument("--g1-xml", default="/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml")
    parser.add_argument("--prior-model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--num-updates", type=int, default=100)
    parser.add_argument("--episode-length-s", type=float, default=10.0)
    parser.add_argument("--control-freq", type=float, default=50.0)
    parser.add_argument("--num-hist-steps", type=int, default=10)
    parser.add_argument("--initialization", choices=("rsi", "gsi"), default="rsi")
    parser.add_argument("--gsi-buffer-size", type=int, default=4096)
    parser.add_argument("--gsi-batch-size", type=int, default=256)
    parser.add_argument("--gsi-sampler", choices=("ddpm", "ddim"), default="ddpm")
    parser.add_argument("--gsi-inference-steps", type=int, default=10)
    parser.add_argument("--diffusion-steps", type=int, nargs="+", default=[22, 15, 8])
    parser.add_argument("--sds-loss-scale", type=float, default=6.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--actor-epochs", type=int, default=5)
    parser.add_argument("--num-minibatches", type=int, default=8, help="MimicKit actor_batch_size=4*num_envs with steps_per_iter=32 => 8 minibatches")
    parser.add_argument("--critic-num-minibatches", type=int, default=16, help="MimicKit critic_batch_size=2*num_envs => 16 minibatches")
    parser.add_argument("--max-grad-norm", type=float, default=0.0, help="<=0 disables clipping, matching MimicKit default")
    parser.add_argument("--critic-epochs", type=int, default=2)
    parser.add_argument("--optimizer-type", choices=("adam", "sgd"), default="sgd")
    parser.add_argument("--sgd-momentum", type=float, default=0.9)
    parser.add_argument("--norm-adv-clip", type=float, default=4.0)
    parser.add_argument("--action-bound-weight", type=float, default=10.0)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--target-kl", type=float, default=0.0, help="<=0 disables target-KL early stopping, matching MimicKit PPO")
    parser.add_argument("--action-std", type=float, default=0.05)
    parser.add_argument("--learn-action-std", action="store_true", help="debug/ablation only: allow state-independent log_std to train")
    parser.add_argument("--actor-init-output-scale", type=float, default=0.01)
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--debug-nan", action="store_true", help="enable per-minibatch finite-value diagnostics")
    parser.add_argument("--debug-nan-dir", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--start-update", type=int, default=-1, help="absolute update index; -1 infers from checkpoint history")
    parser.add_argument("--legacy-arch", action="store_true", help="debug/ablation only: use the original incorrect ELU [1024,1024] nonzero-bias architecture")
    parser.add_argument("--mimickit-exact-arch", action="store_true", help="use MimicKit fc_2layers_1024units semantics: ReLU [1024,512], zero biases, uniform output init (default)")
    parser.add_argument("--mimickit-trunk-arch", action="store_true", help="ablation: only use MimicKit ReLU [1024,512] zero-bias trunk")
    parser.add_argument("--mimickit-output-init", action="store_true", help="ablation: only use MimicKit uniform actor-output initialization")
    parser.add_argument("--hidden-dims", default=None, help="comma-separated trunk hidden dimensions for architecture ablations")
    parser.add_argument("--activation", choices=("relu", "elu"), default=None, help="override trunk activation for architecture ablations")
    parser.add_argument("--zero-bias", action="store_true", help="zero-initialize Linear biases for architecture ablations")
    parser.add_argument("--actor-legacy-arch", action="store_true", help="ablation: use the incorrect legacy trunk only for the actor")
    parser.add_argument("--critic-legacy-arch", action="store_true", help="ablation: use the incorrect legacy trunk only for the critic")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
