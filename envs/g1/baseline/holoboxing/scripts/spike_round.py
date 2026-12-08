"""Spike: migrated HoloBoxing chain vs ZeroPolicy in the MJLab combat env."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.evaluation import run_g1_combat_round  # noqa: E402
from mjlab_combat.policies import ZeroPolicy  # noqa: E402
from holomig.policy import make_policy_pair  # noqa: E402


def main():
    out = Path(__file__).resolve().parents[1] / "runs" / "spike_vs_zero"
    out.mkdir(parents=True, exist_ok=True)
    policy_a, policy_b = make_policy_pair(device_id=0)
    start = time.time()
    result = run_g1_combat_round(
        policy_a,
        ZeroPolicy(),
        seed=0,
        device="cuda:0",
        video_path=out / "round.mp4",
        width=1280,
        height=720,
        max_steps=1500,
        record_trace=True,
    )
    data = result.to_json_dict()
    trace = data.pop("trace", None)
    (out / "round_result.json").write_text(json.dumps(data, indent=2) + "\n")
    if trace is not None:
        (out / "round_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    print(json.dumps(data, indent=2))
    print("wall:", time.time() - start)


if __name__ == "__main__":
    main()
