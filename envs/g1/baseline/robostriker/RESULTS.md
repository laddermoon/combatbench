# RoboStriker MJLab Stage1 Results

## Phase0: motion ordering / mapping validation

Status: **passed**

Artifacts:

- `artifacts/phase0/isaac_g1_ordering.json`
- `artifacts/phase0/mapping_validation.json`

Key result:

- Isaac/PhysX npz ordering was extracted explicitly and remapped to MJCF ordering.
- MJLab FK body position error: max `< 1e-6 m`.
- Quaternion error: max `0.056 deg`, mean `0.001 deg`.
- npz `body_lin_vel_w` matches MJLab **COM linear velocity** much better than link-origin velocity; Stage1 therefore uses `body_com_lin_vel_w` for robot-side velocity comparison.

## Phase1: Stage1 environment interface validation

Status: **passed**

Artifact:

- `artifacts/phase1/stage1_env_validation.json`

Validated shapes:

| quantity | shape/value |
|---|---:|
| actor observation | 428 |
| critic observation | 554 |
| motion command | 290 |
| action | 29 |
| trajectories | 86 |
| fps | 50 |

The `290`-dim command is `5 frames × 29 joint pos + 5 frames × 29 joint vel`, because upstream `num_future_frames=4` means **current + 4 future frames** in code, despite misleading comments in the upstream config.

End-of-clip semantics also match upstream:

- if the full future window is unavailable, position/orientation repeat the **current** frame;
- joint-velocity command is all zero for that env;
- validation errors are exactly `0.0` for these checks.

## Phase1: 300-iteration smoke training

Status: **pipeline passed; early learning trend positive; not converged**

Run directory:

- `runs/stage1/robostriker_stage1/2026-12-03_01-07-11_smoke300_contactfix/`

Artifacts:

- `artifacts/phase1/smoke300_tensorboard_summary.json`
- `artifacts/phase1/smoke300_rollout/stage1_rollout.mp4`
- `artifacts/phase1/smoke300_rollout/stage1_rollout_montage.png`
- `artifacts/phase1/smoke300_rollout/stage1_rollout_result.json`

Training setup:

- GPU6, 1024 parallel envs, 300 PPO iterations
- upstream-style `[512,256,128]` actor/critic, 24 steps/env
- TensorBoard local logging, no W&B
- upstream-aligned tracking rewards/terminations, including `undesired_contacts` weight `-0.1`

Key TensorBoard metrics:

| metric | iteration 0 | iteration 299 |
|---|---:|---:|
| mean reward | -0.4609 | +0.1589 |
| mean episode length | 6.51 | 15.49 |
| anchor pos error | 0.0704 m | 0.1446 m |
| anchor rot error | 0.2940 rad | 0.2656 rad |
| body pos error | 0.0945-ish after first-step anomaly | 0.1210 m |
| body lin vel error | 1.289 m/s | 1.127 m/s |
| body ang vel error | 7.818 rad/s | 6.458 rad/s |

Interpretation:

- Reward and episode length improve clearly, so the PPO loop is learning rather than collapsing.
- Absolute tracking errors are still high; this is expected because 300 iterations is only a small smoke run, far below upstream-scale training.
- Anchor position error increasing while episode length increases is not necessarily a regression: early untrained episodes terminate almost immediately near the reset pose, while longer episodes expose larger accumulated tracking error.
- `undesired_contacts` remained zero in this short run.

Rollout video:

- 300 control steps / 6 simulated seconds from `model_299.pt`.
- The robot remains upright in the sampled visualization frames and attempts boxing-like arm motion, but the video should be treated as a smoke artifact, not converged motion quality.


## Phase1/2 transition: Stage2 latent distillation implementation smoke

Status: **implementation/interface passed; optimization smoke passed; not a quality result**

Artifacts:

- `artifacts/phase1/stage2_env_validation.json`
- `artifacts/phase1/stage2_smoke4_summary.json`
- smoke run: `runs/stage2/robostriker_stage2_latent/2026-12-03_09-03-40_smoke4/`

Implemented upstream main continuous-latent Stage2 path:

| component | shape/value |
|---|---:|
| teacher observation | 428 |
| student observation | 90 |
| encoder observation | 2 × 554 |
| prior observation | 10 × 90 |
| latent | 32 |
| action | 29 |

Smoke behavior-cloning loss decreased `0.07668 -> 0.04221` over four iterations, verifying that the student/encoder/prior training path is executable. A 60-step `prior-mean` rollout completed without termination and produced `artifacts/phase1/stage2_smoke_rollout/stage2_rollout.mp4`; the montage shows an upright robot with continuous motion. This used the weak 300-iteration Stage1 smoke teacher and a 4-iteration student, so it is only an engineering smoke test and not motion-quality evidence.

## Known caveats before full Stage1/Stage2 training

1. Stage1 smoke is not converged; long3000 Stage1 is currently the first longer training attempt.
2. MJLab base tracking randomization uses foot friction + encoder bias. Upstream Isaac additionally uses broader rigid-body material/default-joint-position randomization. We intentionally did not stack both yet because encoder bias and default-joint randomization can overlap.
3. Stage2 continuous-latent training and prior-conditioned inference/video export are implemented; FSQ/VQ ablations are not implemented yet.
