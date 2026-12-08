"""Export a Plan B checkpoint to upper ONNX and evaluate vs frozen initial policy.

Deployment-faithful: both sides run through the submission policy chain
(per-row state machines), new policy as robot_a, original as robot_b.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
sys.path.insert(0, "/data1/mono/things/combatbench-research/learn/HoloMotion")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    out = Path(args.out or (Path(args.checkpoint).parent / f"eval_{Path(args.checkpoint).stem}"))
    out.mkdir(parents=True, exist_ok=True)

    upper_new = out / "upper_finetuned.onnx"
    if not upper_new.exists():
        from holoboxing.training.export import export_policy
        export_policy(args.checkpoint, upper_new)
        print("exported", upper_new, flush=True)

    from submission.policy import HoloBoxingMigratedPolicy
    from mjlab_combat.round_runner import G1RoundRunner

    assets = Path(__file__).resolve().parents[1] / "submission" / "assets"
    policy_new = HoloBoxingMigratedPolicy(
        upper_model=str(upper_new), lower_model=str(assets / "lower.onnx"),
        robot_xml=str(assets / "g1.xml"))
    policy_orig = HoloBoxingMigratedPolicy(
        upper_model=str(assets / "upper.onnx"), lower_model=str(assets / "lower.onnx"),
        robot_xml=str(assets / "g1.xml"))

    video = out / "round.mp4" if args.video else None
    replay = out / "replay.hdf5"
    with G1RoundRunner() as runner:
        result = runner.run(
            policy_new, policy_orig, seed=args.seed,
            max_steps=args.max_steps, video_path=video, replay_path=replay,
        )
    print("result:", result.result if hasattr(result, "result") else result, flush=True)
    for attr in ("hp_a", "hp_b", "hit_count_a", "hit_count_b", "winner", "termination"):
        if hasattr(result, attr):
            print(f"  {attr}: {getattr(result, attr)}")
    print("saved to", out)


if __name__ == "__main__":
    main()
