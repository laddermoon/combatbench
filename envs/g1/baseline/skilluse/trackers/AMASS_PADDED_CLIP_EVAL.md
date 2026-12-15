# AMASS padded-clips tracker rollout/video evaluation

This note records the local visual smoke evaluation requested for
`envs/g1/baseline/skilluse/data/frame_library_amass_rf/padded_clips`.

## Outputs

All large/generated outputs are intentionally outside the git repository:

- Master browser index: `/data1/dev/tracker_scout/amass_tracker_eval/index.html`
- Per-tracker and per-clip comparison pages: `/data1/dev/tracker_scout/amass_tracker_eval/index_pages/`
- Videos: `/data1/dev/tracker_scout/amass_tracker_eval/videos/<tracker>/*.mp4`
- Rollout traces/results: `/data1/dev/tracker_scout/amass_tracker_eval/rollouts/`
- Metrics table: `/data1/dev/tracker_scout/amass_tracker_eval/SUMMARY.md` and `summary.csv`
- Logs: `/data1/dev/tracker_scout/amass_tracker_eval/logs/`

At the recorded checkpoint there were 26 tracker/video sets and 40 non-empty MP4s per set:
1,040 videos total, about 515 MiB.

## What was run

Most checkpoints were run through the pinned MotionChallenge MJWarp tensor adapters, because those adapters preserve the authors' exact observation/history/action semantics and are parity-checked during weight conversion. CombatBench padded clips were first converted into a MotionChallenge pose cache using:

```bash
PYTHONPATH=/data1/dev/tracker_scout/MotionChallenge-Core-py311/src \
  envs/g1/.venv/bin/python envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py \
  build-dataset \
  --input-dir envs/g1/baseline/skilluse/data/frame_library_amass_rf/padded_clips \
  --output /data1/dev/tracker_scout/mc_amass_prepared
```

Representative single-model rollout command:

```bash
PYTHONPATH=/data1/dev/tracker_scout/MotionChallenge-Core-py311/src \
  envs/g1/.venv/bin/python envs/g1/baseline/skilluse/scripts/mc_amass_benchmark.py \
  run --model-root /data1/dev/tracker_scout/repos/MotionChallenge-grit \
  --prepared /data1/dev/tracker_scout/mc_amass_prepared \
  --output /data1/dev/tracker_scout/amass_tracker_eval/rollouts/grit \
  --cache /data1/dev/tracker_scout/mc_cache --device cuda:0
```

Representative video render command:

```bash
MUJOCO_GL=egl envs/g1/.venv/bin/python \
  envs/g1/baseline/skilluse/scripts/render_mc_trace_videos.py \
  --result-dir /data1/dev/tracker_scout/amass_tracker_eval/rollouts/grit \
  --prepared /data1/dev/tracker_scout/mc_amass_prepared \
  --output-dir /data1/dev/tracker_scout/amass_tracker_eval/videos \
  --tracker-name grit --workers 8
```

PinTracker is not part of MotionChallenge, so it was run with the author's native mjlab evaluator after converting the same padded clips to the author NPZ format in `/data1/dev/tracker_scout/pintracker_clips/`.

## Result snapshot

These are **local smoke results**, useful for visual comparison and engineering triage. They are not official MotionChallenge leaderboard numbers: the local runtime used Python 3.11, torch 2.8, warp 1.17, and a patched no-linear-velocity protocol. PinTracker rows use its own evaluator, so MPJPE is not exactly the same metric as MotionChallenge MPKPE.

| tracker | success | completion | aligned MPKPE/MPJPE mm |
|---|---:|---:|---:|
| humanoid-gpt | 40/40 | 1.000 | 41.9 |
| humanoid-gpt-transformer-216 | 39/40 | 0.993 | 52.8 |
| sonic-v1-1 | 39/40 | 0.988 | 37.6 |
| grit | 39/40 | 0.987 | 43.9 |
| twist2 | 39/40 | 0.986 | 53.1 |
| holomotion-v2-0-0 | 39/40 | 0.985 | 38.4 |
| teleopit | 39/40 | 0.984 | 47.7 |
| holomotion-v1-5-0 | 39/40 | 0.984 | 24.1 |
| pintracker-s | 39/40 | 0.978 | 42.9 |
| pintracker-l | 39/40 | 0.978 | 40.2 |
| heft | 38/40 | 0.979 | 37.5 |
| scalebfm-m | 38/40 | 0.971 | 43.8 |
| bfm-zero | 38/40 | 0.968 | 62.9 |
| sonic-original | 38/40 | 0.968 | 39.2 |
| mimic-lite | 37/40 | 0.962 | 37.1 |
| mosaic | 37/40 | 0.960 | 50.7 |
| protomotions | 36/40 | 0.947 | 63.9 |
| pmt-rgmt | 36/40 | 0.941 | 49.1 |
| omnixtreme | 31/40 | 0.870 | 91.4 |
| any2track-v2 | 28/40 | 0.861 | 82.3 |

See the complete CSV/MD tables for all HoloMotion versions and additional rows.

## Caveats

- Video quality/behavior is the primary evidence; scalar metrics are secondary because the protocol was adapted for local smoke testing.
- MotionChallenge video panes are `actual | tracker` on the left and kinematic `reference` on the right. PinTracker videos use the author's overlay renderer (solid actual robot plus blue reference ghost).
- `bfm-zero` required regenerating its ONNX under the local torch version; its checkpoint hash was therefore not the upstream pinned export hash. Numerical TensorGraph parity still passed before rollout.
- Not every checkpoint variant has a MotionChallenge tensor adapter. This run covers the available tensor-ready candidates/versions; absent or non-tensor variants (for example TextOp and some PMT/ScaleBFM variants) were not silently treated as evaluated.
