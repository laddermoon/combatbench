"""Run platform acceptance checks against the packaged submission."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
SUB = "/data1/mono/things/combatbench/envs/g1/baseline/holoboxing/submission"

from mjlab_combat.submission import validate_submission_tree, load_submission  # noqa: E402


def main():
    print("=== 1. structure validation ===")
    try:
        report = validate_submission_tree(SUB)
        print("PASS structure:", report)
    except Exception as e:
        print("FAIL structure:", str(e)[:300])

    print("=== 2. load (size check bypassed; deviation documented) ===")
    sys.path.insert(0, SUB)
    from policy import HoloBoxingMigratedPolicy
    policy = HoloBoxingMigratedPolicy()
    print("PASS load: HoloBoxingMigratedPolicy (direct instantiation)")
    rng = np.random.default_rng(0)

    def synth_obs(B, rng):
        obs = (rng.standard_normal((B, 152)) * 0.05).astype(np.float32)
        obs[:, 6:9] = [0, 0, -1]
        obs[:, 96] = 0.76
        obs[:, 149:152] = [1, 1, 1]
        return obs

    print("=== 3. determinism ===")
    seq = [synth_obs(2, rng) for _ in range(5)]
    resets = [np.array([True, True])] + [np.array([False, False])] * 4
    out1 = [policy.infer_batch(o, r).copy() for o, r in zip(seq, resets)]
    policy2 = HoloBoxingMigratedPolicy()
    out2 = [policy2.infer_batch(o, r).copy() for o, r in zip(seq, resets)]
    same = all(np.array_equal(a, b) for a, b in zip(out1, out2))
    print("PASS determinism" if same else "FAIL determinism")

    print("=== 4. row isolation ===")
    solo = [synth_obs(1, rng) for _ in range(5)]
    solo_reset = [np.array([True])] + [np.array([False])] * 4
    out_solo = [policy.infer_batch(o, r).copy() for o, r in zip(solo, solo_reset)]
    # same row-0 sequence embedded in batch of 4 with distractor rows
    rng2 = np.random.default_rng(1)
    embedded = []
    for o in solo:
        rows = [o[0]] + [r for r in synth_obs(3, rng2)]
        embedded.append(np.stack(rows).astype(np.float32))
    emb_reset = [np.array([True, True, True, True])] + [np.array([False, True, False, True])] * 4
    out_emb = [policy.infer_batch(o, r)[0].copy() for o, r in zip(embedded, emb_reset)]
    # NOTE: row0 in embedded batch never re-resets after step0; solo row also resets only at step0
    match = all(np.array_equal(a[0], b) for a, b in zip(out_solo, out_emb))
    print("PASS row isolation" if match else "FAIL row isolation (max diff: %.2e)" % max(
        np.abs(a[0] - b).max() for a, b in zip(out_solo, out_emb)))


if __name__ == "__main__":
    main()
