"""跨动力学交叉验证 — 用 A 动力学训出的站立策略在 B 动力学里还能不能站。

矩阵：env（explicit / implicit 阻尼动力学）× policy（各 run 的 best-of-run
导出策略），每格跑 N 个确定性 eval episode（与训练 eval 完全同一管线：
build_jobs(stochastic=False) + ParallelRollouter + experiment.on_eval），
指标定义与训练日志的 [eval] 行逐项一致。

用法：
    PYTHONPATH=. python3 baseline/cross_eval_dynamics.py [--episodes 64] [--workers 32]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from envs.framework.policy import PolicyBlueprint  # noqa: E402
from baseline.framework.rollout.parallel_rollouter import ParallelRollouter  # noqa: E402
from baseline.experiments_ppo.exp_v2_s1_standup_step_beta1 import V2S1StandupStepBeta1  # noqa: E402
from baseline.experiments_ppo.exp_v2_s1_standup_step_beta1_implicit import (  # noqa: E402
    V2S1StandupStepBeta1Implicit,
)

RUNS = _ROOT / "baseline" / "runs"

# env 标签 -> 实验类（其 _env_pb 决定动力学配置）
ENVS = {
    "explicit(旧)": V2S1StandupStepBeta1,
    "implicit(新)": V2S1StandupStepBeta1Implicit,
}

# policy 标签 -> (导出目录, 训练时动力学描述)
POLICIES = {
    "beta1@explicit": (
        RUNS / "train_v2_s1_standup_step_beta1_ppo_20261127_235728" / "policy",
        "explicit+beta1 训练 (u524 中断, success=1.0)",
    ),
    "beta1@implicit": (
        RUNS / "train_v2_s1_standup_step_beta1_implicit_ppo_20261130_112217" / "policy",
        "implicit+beta1 训练 (u1340+, success=1.0)",
    ),
    "legacy@explicit": (
        RUNS / "train_v2_s1_standup_step_ppo_20261129_181027" / "policy",
        "explicit+beta0 训练 (u1500 完整, success=0.99)",
    ),
}


def make_policy_bp(policy_dir: Path) -> PolicyBlueprint:
    return PolicyBlueprint(
        cls=f"file:{policy_dir}/policy.py:ExportedStateMixtureBoundedStdTruncNormPolicy",
        config={},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=123456)
    args = ap.parse_args()

    experiments = {label: cls() for label, cls in ENVS.items()}
    results = {}

    with ParallelRollouter(num_workers=args.workers) as rollouter:
        for env_label, exp in experiments.items():
            for pol_label, (pol_dir, _desc) in POLICIES.items():
                bp = make_policy_bp(pol_dir)
                jobs = exp.build_jobs(
                    bp, args.seed, args.episodes,
                    update=0, stochastic=False,
                )
                episodes = rollouter.collect(jobs)
                out = exp.on_eval(episodes, 0)
                results[(env_label, pol_label)] = out["info"]
                print(f"[done] env={env_label} policy={pol_label}", flush=True)

    # 汇总矩阵
    keys = ("success", "final_pot", "max_h", "max_pot", "cycles", "pose", "cad")
    header = f"{'env':<14} {'policy':<16}" + "".join(f"{k:>10}" for k in keys)
    print("\n" + header)
    print("-" * len(header))
    for (env_label, pol_label), info in results.items():
        row = f"{env_label:<14} {pol_label:<16}"
        for k in keys:
            v = info.get(k)
            row += f"{v:>10.3f}" if isinstance(v, float) else f"{'-':>10}"
        print(row)


if __name__ == "__main__":
    main()
