"""Run one round with the packaged submission via the platform batch runner."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
SUB = "/data1/mono/things/combatbench/envs/g1/baseline/holoboxing/submission"
sys.path.insert(0, SUB)

from mjlab_combat.round_runner import G1RoundRunner  # noqa: E402
from policy import HoloBoxingMigratedPolicy  # noqa: E402


def main():
    out = Path(__file__).resolve().parents[1] / "runs" / "submission_selfmatch"
    out.mkdir(parents=True, exist_ok=True)
    pa = HoloBoxingMigratedPolicy()
    pb = HoloBoxingMigratedPolicy()
    start = time.time()
    with G1RoundRunner(device="cuda:0", viewer_width=1280, viewer_height=720) as runner:
        result = runner.run(
            pa, pb,
            seed=0,
            max_steps=1500,
            video_path=out / "round.mp4",
            replay_path=out / "replay.json",
        )
    data = result.to_json_dict()
    (out / "round_result.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "trace"}, indent=2)[:800])
    print("wall:", time.time() - start)


if __name__ == "__main__":
    main()
