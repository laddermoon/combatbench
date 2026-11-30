"""Unified training CLI — PPO + SAC.

Usage::

    python3 baseline/framework/train.py --experiment basic_balance
    python3 baseline/framework/train.py --experiment basic_balance --smoke
    python3 baseline/framework/train.py --experiment basic_balance --background
    python3 baseline/framework/train.py --experiment sac_balance --algo sac
    python3 baseline/framework/train.py --list-experiments
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _ppo_registry():
    from baseline.experiments_ppo import get_ppo_experiment, list_ppo_experiments
    return get_ppo_experiment, list_ppo_experiments


def _sac_registry():
    from baseline.experiments_sac import get_sac_experiment, list_sac_experiments
    return get_sac_experiment, list_sac_experiments


def _bptt_registry():
    from baseline.experiments_dynabptt import (
        get_dynabptt_experiment, list_dynabptt_experiments,
    )
    return get_dynabptt_experiment, list_dynabptt_experiments


def _parse_args() -> Tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(
        description="Unified trainer — PPO and SAC."
    )
    parser.add_argument(
        "--experiment", type=str, default=None,
        help="Experiment name (e.g. basic_balance, hybrid_standup_balance).",
    )
    parser.add_argument(
        "--algo", type=str, default=None, choices=["ppo", "sac", "bptt"],
        help="Training algorithm (default: ppo). With --list-experiments, "
             "limits the listed registry when provided.",
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Short smoke run (max_updates=2, episodes_per_update=8, eval_episodes=4).",
    )
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument(
        "--config-lock", action="store_true",
        help="SAC only: resume requires checkpoint config to match exactly "
             "(no whitelisted optimization overrides).",
    )
    parser.add_argument(
        "--reset-update", action="store_true",
        help="Reset update counter to 0 when resuming (for new generation training).",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--list-experiments", action="store_true",
        help="List available experiments and exit.",
    )
    parser.add_argument(
        "--no-confidence", action="store_true",
        help="Disable EV-based confidence weighting in advantage combination.",
    )
    parser.add_argument(
        "--no-snapshot", action="store_true",
        help="Skip git code snapshot (default: snapshot enabled).",
    )
    parser.add_argument(
        "--run-dir", type=str, default=None,
        help="Explicit run output directory (default: baseline/runs/<run_name>"
             " for ppo, baseline/runs_sac/<run_name> for sac).",
    )
    parser.add_argument(
        "--background", action="store_true",
        help="Run in background (like nohup). Logs go to run_dir/train.log, PID to run_dir/pid.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override experiment seed (default: use experiment's built-in seed).",
    )
    parser.add_argument(
        "--adv-winsorize-sigma", type=float, default=None,
        help="Winsorize (clip) normalized combined advantage to ±sigma "
             "before it enters the PPO surrogate. Omitted = disabled.",
    )
    parser.add_argument(
        "--adv-winsorize-from-update", type=int, default=0,
        help="Update index from which --adv-winsorize-sigma applies "
             "(default 0 = every update).",
    )
    parser.add_argument(
        "--adv-norm", choices=["zscore", "std", "gauss_rank"],
        default=None,
        help="Override advantage normalization method. With "
             "--adv-norm-from-update, the switch happens at that update "
             "(resume-time intervention); default 0 = every update.",
    )
    parser.add_argument(
        "--adv-norm-from-update", type=int, default=0,
        help="Update index from which --adv-norm applies "
             "(default 0 = every update).",
    )
    parser.add_argument(
        "--dual-clip-c", type=float, default=None,
        help="Dual-Clip floor for the adv<0 blind quadrant: surrogate "
             "capped at c·adv (typical c=3). Omitted = disabled.",
    )
    parser.add_argument(
        "--dual-clip-from-update", type=int, default=0,
        help="Update index from which --dual-clip-c applies "
             "(default 0 = every update).",
    )
    parser.add_argument(
        "--dump-at", action="append", default=[], metavar="UPDATE[,UPDATE...]",
        help="Schedule a dump at absolute update N for PPO, or at absolute "
             "critic tick N for SAC. Repeatable or comma-separated.",
    )
    parser.add_argument(
        "--dump-hypothesis", type=str, default="",
        help="Hypothesis recorded into each scheduled dump's request.json "
             "(optional; default labels it as a --dump-at schedule).",
    )
    parser.add_argument(
        "--dump-full-grad", action="store_true",
        help="Scheduled dumps also capture the full flat actor gradient "
             "(epoch 0, minibatch 0; large).",
    )
    parser.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE[@UPDATE]",
        help="Generic per-update parameter patch applied on top of the "
             "experiment's param_overrides() (CLI wins on conflicts). "
             "FIELD must be a CommonParams/PPOParams field "
             "(name/seed/rollout_workers excluded). "
             "Example: --param dual_clip_c=3@282 activates dual-clip "
             "from update 282; omit @UPDATE for every update. "
             "Repeatable.",
    )
    parser.add_argument(
        "--collector", choices=["cpu", "device"], default="cpu",
        help="Rollout collector backend. 'cpu' = ParallelRollouter "
             "worker pool (default, unchanged). 'device' = "
             "DeviceRollouter — wave-synchronous batch episodes on "
             "mujoco-warp (PPO only; requires the env blueprint's "
             "plugins/observers to be NATIVE in the capability "
             "registry, unsupported configs fail fast).",
    )
    parser.add_argument(
        "--collector-batch-size", type=int, default=64,
        help="Device collector wave size (envs stepped in lockstep). "
             "Ignored with --collector cpu.",
    )
    parser.add_argument(
        "--collector-devices", type=str, default="",
        help="Comma-separated physical GPU indices for multi-device "
             "rollout workers, e.g. '0,1,2,3'. Only with "
             "--collector device: >1 index spawns per-device worker "
             "processes (MultiDeviceRollouter); empty/single keeps "
             "the in-process DeviceRollouter on the default device.",
    )
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="Set experiment parameter (can be repeated). For "
             "class-attribute-style experiments each KEY must be a "
             "declared class attribute; the value is coerced to the "
             "declared type. "
             "Example: --set uncertainty_floor=0.5 "
             "--set explore_factor=0.3",
    )
    return parser.parse_args(), parser


def _validate_sac_args(args: argparse.Namespace) -> None:
    """Reject PPO-only flags instead of silently ignoring them for SAC."""
    if args.algo != "sac":
        return

    unsupported = []
    if args.no_confidence:
        unsupported.append("--no-confidence")
    if args.adv_winsorize_sigma is not None:
        unsupported.append("--adv-winsorize-sigma")
    if args.adv_winsorize_from_update != 0:
        unsupported.append("--adv-winsorize-from-update")
    if args.adv_norm is not None:
        unsupported.append("--adv-norm")
    if args.adv_norm_from_update != 0:
        unsupported.append("--adv-norm-from-update")
    if args.dual_clip_c is not None:
        unsupported.append("--dual-clip-c")
    if args.dual_clip_from_update != 0:
        unsupported.append("--dual-clip-from-update")
    if args.dump_full_grad:
        unsupported.append("--dump-full-grad")
    if args.collector != "cpu":
        unsupported.append(f"--collector={args.collector}")
    if args.collector_batch_size != 64:
        unsupported.append("--collector-batch-size")
    if args.collector_devices:
        unsupported.append("--collector-devices")

    if unsupported:
        raise SystemExit(
            "Error: the following options are PPO-only or not yet supported "
            f"by SAC: {', '.join(unsupported)}"
        )


def _validate_bptt_args(args: argparse.Namespace) -> None:
    """Reject PPO-diagnostic flags that have no BPTT counterpart."""
    if args.algo != "bptt":
        return
    unsupported = []
    if args.no_confidence:
        unsupported.append("--no-confidence")
    if args.adv_winsorize_sigma is not None:
        unsupported.append("--adv-winsorize-sigma")
    if args.adv_norm is not None:
        unsupported.append("--adv-norm")
    if args.dual_clip_c is not None:
        unsupported.append("--dual-clip-c")
    if args.dump_at:
        unsupported.append("--dump-at")
    if args.dump_full_grad:
        unsupported.append("--dump-full-grad")
    if args.collector != "cpu":
        unsupported.append(f"--collector={args.collector}")
    if args.collector_batch_size != 64:
        unsupported.append("--collector-batch-size")
    if args.collector_devices:
        unsupported.append("--collector-devices")
    if unsupported:
        raise SystemExit(
            "Error: the following options are not supported "
            f"by BPTT: {', '.join(unsupported)}"
        )


def _setup_logging(run_dir: Path, background: bool) -> Path:
    """Set up file logging to run_dir/train.log.

    In foreground mode, output goes to both console and file.
    In background mode, output goes to file only.
    """
    import logging

    log_path = run_dir / "train.log"
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(file_fmt)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)

    if not background:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger.addHandler(console_handler)

    # Redirect stdout/stderr to the log file as well (for print() and C-level output)
    sys.stdout = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stderr = open(log_path, "a", buffering=1, encoding="utf-8")

    if not background:
        # In foreground mode, also tee stdout to console via a custom stream
        sys.stdout = _TeeStream(open(log_path, "a", buffering=1, encoding="utf-8"), sys.__stdout__)
        sys.stderr = _TeeStream(open(log_path, "a", buffering=1, encoding="utf-8"), sys.__stderr__)

    return log_path


class _TeeStream:
    """Write to both a file and a console stream."""

    def __init__(self, file_stream, console_stream):
        self._file = file_stream
        self._console = console_stream

    def write(self, data):
        self._file.write(data)
        self._file.flush()
        self._console.write(data)
        self._console.flush()

    def flush(self):
        self._file.flush()
        self._console.flush()

    def close(self):
        self._file.close()


def main() -> None:
    args, parser = _parse_args()
    _validate_sac_args(args)
    _validate_bptt_args(args)

    if args.list_experiments:
        requested_algo = args.algo
        print("Available experiments:")
        if requested_algo in (None, "ppo"):
            get_ppo_experiment, list_ppo_experiments = _ppo_registry()
            print("  [PPO]")
            for name in list_ppo_experiments():
                try:
                    exp = get_ppo_experiment(name)
                    channels = exp.reward_channels()
                    print(f"    {name}: channels={[ch.name for ch in channels]}")
                except Exception as e:
                    print(f"    {name}: (requires constructor args: {e})")
        if requested_algo in (None, "sac"):
            get_sac_experiment, list_sac_experiments = _sac_registry()
            sac_exps = list_sac_experiments()
            if sac_exps:
                print("  [SAC]")
                for name in sac_exps:
                    try:
                        exp = get_sac_experiment(name)
                        channels = exp.reward_channels()
                        print(f"    {name}: channels={[ch.name for ch in channels]}")
                    except Exception as e:
                        print(f"    {name}: (requires constructor args: {e})")
        if requested_algo in (None, "bptt"):
            from baseline.framework.bptt.experiment import (
                ExperimentDynaBPTT)
            get_bptt_experiment, list_bptt_experiments = _bptt_registry()
            print("  [BPTT]")
            for name in list_bptt_experiments():
                try:
                    exp = get_bptt_experiment(name)
                    if not isinstance(exp, ExperimentDynaBPTT):
                        print(f"    {name}: (legacy dynabptt — not a "
                              f"bptt-backend experiment)")
                        continue
                    channels = exp.reward_channels()
                    print(f"    {name}: channels={[ch.name for ch in channels]}")
                except Exception as e:
                    print(f"    {name}: ({e})")
        return

    if args.experiment is None:
        print("Error: --experiment is required. Use --list-experiments to see options.")
        raise SystemExit(1)

    # Parse --set key=value pairs into a dict
    set_params = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"Error: --set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        set_params[key.strip()] = value.strip()

    algo = args.algo or "ppo"
    if args.config_lock and algo != "sac":
        raise SystemExit("Error: --config-lock is only supported for --algo sac")

    # Try the appropriate registry based on algo
    if algo == "sac":
        get_sac_experiment, list_sac_experiments = _sac_registry()
        try:
            experiment = get_sac_experiment(args.experiment, **set_params)
        except KeyError:
            print(f"Error: Unknown SAC experiment {args.experiment!r}.")
            print(f"  Available SAC: {list_sac_experiments()}")
            raise SystemExit(1)
    elif algo == "bptt":
        get_bptt_experiment, list_bptt_experiments = _bptt_registry()
        try:
            experiment = get_bptt_experiment(args.experiment, **set_params)
        except KeyError:
            print(f"Error: Unknown BPTT experiment {args.experiment!r}.")
            print(f"  Available BPTT: {list_bptt_experiments()}")
            raise SystemExit(1)
    else:
        get_ppo_experiment, list_ppo_experiments = _ppo_registry()
        try:
            experiment = get_ppo_experiment(args.experiment, **set_params)
        except KeyError:
            print(f"Error: Unknown experiment {args.experiment!r}.")
            print(f"  Available: {list_ppo_experiments()}")
            raise SystemExit(1)

    # --- Override seed if requested ---
    if args.seed is not None:
        experiment.seed = args.seed
        print(f"[seed] overridden to {args.seed}", flush=True)

    # --- Per-update parameter patches ---
    # Generic mechanism: [(from_update, field, value)] resolved by the
    # loop each update after experiment.param_overrides() (CLI wins).
    # The three specialized flag pairs below are kept as compatibility
    # shims — they now just translate into the same patch list instead
    # of mutating ppo_params directly.
    param_patches = []

    def _param_value(raw: str):
        if raw.lower() in ("true", "false"):
            return raw.lower() == "true"
        for conv in (int, float):
            try:
                return conv(raw)
            except ValueError:
                pass
        return raw

    for item in args.param:
        if "=" not in item:
            raise SystemExit(
                f"Error: --param expects KEY=VALUE[@UPDATE], got {item!r}"
            )
        key, val = item.split("=", 1)
        key, val = key.strip(), val.strip()
        if "@" in val:
            val, _, from_u = val.rpartition("@")
            try:
                from_u = int(from_u)
            except ValueError:
                raise SystemExit(
                    f"Error: --param expects integer @UPDATE, got {item!r}"
                )
        else:
            from_u = 0
        param_patches.append((from_u, key, _param_value(val)))

    # --- Scheduled dumps (--dump-at) ---
    dump_updates = set()
    for item in args.dump_at:
        for tok in item.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                dump_updates.add(int(tok))
            except ValueError:
                raise SystemExit(
                    f"Error: --dump-at expects integer update indices, "
                    f"got {item!r}"
                )
    if dump_updates:
        noun = "critic ticks" if algo == "sac" else "updates"
        print(
            f"[dump] scheduled at {noun} {sorted(dump_updates)}"
            + (f" (full_grad)" if args.dump_full_grad else ""),
            flush=True,
        )

    if args.adv_winsorize_sigma is not None and algo == "ppo":
        param_patches.append((
            args.adv_winsorize_from_update,
            "adv_winsorize_sigma", args.adv_winsorize_sigma,
        ))
        print(
            f"[winsorize] combined_adv clipped to "
            f"±{args.adv_winsorize_sigma}σ from update "
            f"{args.adv_winsorize_from_update}", flush=True,
        )

    if args.adv_norm is not None and algo == "ppo":
        param_patches.append((
            args.adv_norm_from_update,
            "adv_norm", args.adv_norm,
        ))
        print(
            f"[adv_norm] switching to '{args.adv_norm}' from update "
            f"{args.adv_norm_from_update}", flush=True,
        )

    if args.dual_clip_c is not None and algo == "ppo":
        param_patches.append((
            args.dual_clip_from_update,
            "dual_clip_c", args.dual_clip_c,
        ))
        print(
            f"[dual_clip] surrogate floored at {args.dual_clip_c}·adv "
            f"from update {args.dual_clip_from_update}", flush=True,
        )

    if param_patches and algo in ("ppo", "bptt"):
        for from_u, key, val in sorted(param_patches):
            print(f"[param] {key}={val} from update {from_u}", flush=True)

    if args.smoke:
        import dataclasses
        if algo == "sac":
            cp = experiment.common_params()
            sp = experiment.sac_params()
            cp = dataclasses.replace(
                cp, max_env_steps=10_000, episodes_per_update=8,
                eval_episodes=4, eval_interval=2_000,
                rollout_workers=2,
            )
            sp = dataclasses.replace(
                sp, warmup_steps=200, batch_size=64, utd_ratio=0.5,
                replay_buffer_size=10_000,
            )
            experiment.common_params = lambda: cp
            experiment.sac_params = lambda: sp
        elif algo == "bptt":
            cp = experiment.common_params()
            bp = experiment.bptt_params()
            cp = dataclasses.replace(cp, max_updates=2, episodes_per_update=8,
                                     eval_episodes=4, eval_interval=1,
                                     rollout_workers=2)
            bp = dataclasses.replace(
                bp, warmup_episodes=8, warmup_wm_updates=5,
                wm_batches=2, wm_batch=64, starts=32,
                real_critic_eps=4, real_critic_batches=2,
                critic_epochs=2)
            experiment.common_params = lambda: cp
            experiment.bptt_params = lambda: bp
        else:
            cp = experiment.common_params()
            pp = experiment.ppo_params()
            cp = dataclasses.replace(cp, max_updates=2, episodes_per_update=8,
                                     eval_episodes=4, eval_interval=1,
                                     rollout_workers=2)
            pp = dataclasses.replace(pp, minibatch_size=64)
            experiment.common_params = lambda: cp
            experiment.ppo_params = lambda: pp

    # The experiment owns run identity; the framework owns only the
    # storage root below.  PPO experiments expose run_name() (default
    # reproduces the historical train_<name>_<algo>_<ts> convention);
    # the SAC path keeps the inline format until SAC migrates.
    if args.run_name:
        run_name = args.run_name
    elif algo == "ppo" or algo == "bptt":
        run_name = experiment.run_name()
    else:
        run_name = f"train_{experiment.name}_{algo}_{time.strftime('%Y%m%d_%H%M%S')}"

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        runs_root = "runs_sac" if algo == "sac" else "runs"
        run_dir = Path(__file__).resolve().parent.parent / runs_root / run_name

    if run_dir.exists():
        raise SystemExit(f"Error: run_dir already exists: {run_dir}")

    # --- Background fork ---
    if args.background:
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        pid = os.fork()
        if pid > 0:
            # Parent: print info and exit
            with open(run_dir / "pid", "w") as f:
                f.write(str(pid) + "\n")
            print(f"[run] started in background")
            print(f"[run] dir: {run_dir}")
            print(f"[run] log: {log_path}")
            print(f"[run] pid: {pid}")
            print(f"[run] monitor: tail -f {log_path}")
            print(f"[run] stop: kill {pid}")
            return
        # Child: detach from terminal
        os.setsid()
        # Redirect stdin/stdout/stderr to log file
        log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log_fd, 0)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "pid", "w") as f:
            f.write(str(os.getpid()) + "\n")

    # --- Logging setup ---
    log_path = _setup_logging(run_dir, background=args.background)

    resume_from = Path(args.resume_from).resolve() if args.resume_from else None

    if algo == "sac" and args.collector != "cpu":
        print(f"[error] --collector {args.collector} is only supported "
              f"for --algo ppo", flush=True)
        sys.exit(2)
    if args.collector_devices and args.collector != "device":
        print(f"[error] --collector-devices requires --collector device",
              flush=True)
        sys.exit(2)

    if algo == "sac":
        from baseline.framework.sac.loop import save_run_config_sac
        save_run_config_sac(experiment, run_dir, smoke=args.smoke)
    elif algo == "bptt":
        from baseline.framework.bptt.loop import save_run_config_bptt
        save_run_config_bptt(experiment, run_dir, smoke=args.smoke)
    else:
        from baseline.framework.ppo.loop import save_run_config
        save_run_config(experiment, run_dir, smoke=args.smoke, algo=algo,
                        dump_at=sorted(dump_updates),
                        collector=args.collector,
                        collector_devices=args.collector_devices)
    print(f"[config] saved to {run_dir / 'config.json'}", flush=True)
    print(f"[algo] {algo.upper()}", flush=True)
    print(f"[log] {log_path}", flush=True)

    # --- Code snapshot for reproducibility ---
    if not args.no_snapshot:
        from baseline.framework.code_snapshot import create_code_snapshot, format_repro_command
        snapshot_info = create_code_snapshot(run_name=run_name, run_dir=run_dir)
        if snapshot_info is not None:
            print(f"[snapshot] branch {snapshot_info['branch']} created (commit {snapshot_info['commit'][:8]})", flush=True)
            repro = format_repro_command(
                snapshot_info, args=args, parser=parser,
                original_run_dir=run_dir,
                original_repo_root=Path(snapshot_info["repo_root"]),
            )
            repro_path = run_dir / "REPRODUCE.md"
            with open(repro_path, "w") as f:
                f.write(repro + "\n")
            print(f"[snapshot] reproduction guide saved to {repro_path}", flush=True)
            print(repro, flush=True)

    use_confidence = not args.no_confidence
    if algo == "ppo":
        print(f"[confidence] {'on' if use_confidence else 'off'}", flush=True)

    if algo == "sac":
        from baseline.framework.sac.loop import train_sac
        train_sac(
            experiment,
            run_dir=run_dir,
            resume_from=resume_from,
            reset_update=args.reset_update,
            config_lock=args.config_lock,
            dump_ticks=dump_updates,
            dump_hypothesis=args.dump_hypothesis,
            param_patches=param_patches,
        )
    elif algo == "bptt":
        from baseline.framework.bptt.loop import train_bptt
        train_bptt(
            experiment,
            run_dir=run_dir,
            resume_from=resume_from,
            reset_update=args.reset_update,
            param_patches=param_patches,
        )
    else:
        from baseline.framework.ppo.loop import train_ppo
        train_ppo(
            experiment, run_dir=run_dir, resume_from=resume_from,
            use_confidence=use_confidence, reset_update=args.reset_update,
            param_patches=param_patches,
            dump_updates=dump_updates,
            dump_hypothesis=args.dump_hypothesis,
            dump_full_grad=args.dump_full_grad,
            collector=args.collector,
            collector_batch_size=args.collector_batch_size,
            collector_devices=args.collector_devices,
        )


if __name__ == "__main__":
    main()
