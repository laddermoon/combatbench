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


## Phase1: 3000-iteration long Stage1 training

Status: **completed; strong early teacher; not fully converged**

Run directory:

- `runs/stage1/robostriker_stage1/2026-12-03_08-57-15_long3000/`

Artifacts:

- `artifacts/phase1/long3000_tensorboard_summary.json`
- `artifacts/phase1/long3000_rollout/stage1_rollout.mp4`
- `artifacts/phase1/long3000_rollout/stage1_rollout_montage.png`
- `artifacts/phase1/long3000_rollout/stage1_rollout_result.json`

Key metrics first → final:

| metric | first | final |
|---|---:|---:|
| mean reward | -0.4917 | 23.52 |
| mean episode length | 7.12 | 464.8 / 500 |
| body pos error | 1.4807 initial anomaly | 0.0651 m |
| body rot error | 0.6036 | 0.2596 rad |
| body lin vel error | 1.292 | 0.677 m/s |
| body ang vel error | 7.849 | 2.774 rad/s |
| joint pos error | 1.932 | 0.899 rad |
| ee_body_pos termination | 260.1 | 0.2917 |

A 300-step deterministic rollout from `model_2999.pt` had no termination, mean anchor position error `0.1839 m`, and the montage shows stable upright boxing guard/punch motion. This checkpoint is suitable as the first real Stage2 teacher, though root/anchor horizontal tracking still deserves further analysis because the aggregate training anchor-position error remains high.

## Known caveats before full Stage1/Stage2 training

1. Stage1 smoke is not converged; long3000 Stage1 is currently the first longer training attempt.
2. MJLab base tracking randomization uses foot friction + encoder bias. Upstream Isaac additionally uses broader rigid-body material/default-joint-position randomization. We intentionally did not stack both yet because encoder bias and default-joint randomization can overlap.
3. Stage2 continuous-latent training and prior-conditioned inference/video export are implemented; FSQ/VQ ablations are not implemented yet.

## Combat endpoint bridge: Stage2 prior/decoder autopilot in dual-G1 combat env

Status: **interface bridge passed; autopilot combat capability not sufficient**

Implementation:

- `envs/g1/mjlab_robostriker/combat_policy.py`
- `scripts/validate_combat_adapter.py`
- `scripts/rollout_combat_autopilot.py`

The external policy contract remains the frozen combat interface `152 -> 29`. Internally the policy reconstructs the Stage2 90-dim decoder/prior frame from combat obs slices `[3:6], [9:38], [38:67], [67:96]`, maintains a 10-step prior history with reset backfill, computes normalized prior-mean latent, and runs the frozen Stage2 decoder.

Interface validation artifact:

- `artifacts/combat_bridge/adapter_validation_seed3/combat_adapter_validation.json`

Validation passed:

- actor obs shapes and finite checks passed;
- decoder/AMP extraction shapes are 90/61;
- decoder slice semantics exactly match the frozen combat layout;
- A/B raw action echo error is zero;
- student/prior normalizers load correctly;
- first-frame history backfill and oldest-to-newest ordering match MJLab semantics;
- first policy action is finite and shape `(29,)`.

Rollout artifacts:

- standard 10s vs zero opponent: `artifacts/combat_bridge/verify1000_autopilot_zero_seed3/`
- close 0.65m autopilot vs autopilot 6s: `artifacts/combat_bridge/verify1000_autopilot_vs_autopilot_close_seed3/`
- close 0.65m autopilot vs scripted punch 4s: `artifacts/combat_bridge/verify1000_autopilot_vs_scripted_close_seed3/`
- standard full-round autopilot vs autopilot 30s: `artifacts/combat_bridge/verify1000_autopilot_vs_autopilot_standard_full_seed3/`

Key findings:

1. **Endpoint interface is validated.** A stateful RoboStriker hierarchical policy can run inside the dual-G1 combat environment without changing the frozen observation/action contract.
2. **Short-horizon behavior is promising.** In close autopilot-vs-autopilot, both robots remain standing for 6s and show boxing-like guard/punch motion even near contact.
3. **No meaningful offense yet.** HP/damage remained zero in these tests. The autopilot does not aim, close distance deliberately, or hit head/torso reliably.
4. **Long-horizon autonomy fails.** In the standard 30s autopilot-vs-autopilot round, both robots initially box upright but drift toward the arena edge and eventually fall; the round ends as a 100HP/100HP timeout draw. This is not a contract/interface failure. It shows the need for high-level arena/opponent control and longer-horizon combat training.
5. **Current checkpoint caveat.** These tests use the verify1000 Stage2 pipeline checkpoint distilled from Stage1-3000, not the final formal Stage2. Results should be interpreted as endpoint/interface evidence, not final combat skill quality.
6. **Submission-contract caveat.** `envs/g1/SUBMISSION_CONTRACT.md` is currently a draft for an ONNX-only, stateless, single-model submission format. If frozen in that form while combat observations remain single-frame, the current torch stateful prior-history wrapper is a training/evaluation bridge rather than a legal v1 submission. This contract conflict must be resolved before the final endpoint.

## Stage3a vectorized combat trainer skeleton and warmup smoke

Status: **trainer/interface/deployment smoke passed; combat quality not validated**

Implemented:

- `envs/g1/mjlab_robostriker/stage3/hierarchy.py`
  - batched frozen Stage2 prior/decoder controller;
  - vectorized 10-frame prior history with reset backfill;
  - latent-residual composition `z = normalize(z_prior + dz)`;
  - vector opponents: `zero`, `random`, frozen `autopilot`.
- `envs/g1/mjlab_robostriker/stage3/models.py`
  - zero-init high-level actor `152 -> dz32`;
  - privileged critic `339 -> value`;
  - upstream-style actor/critic widths `[512,256,128]`.
- `envs/g1/mjlab_robostriker/stage3/storage.py`
  - PPO rollout storage, GAE, timeout bootstrap flags, minibatch generator.
- `envs/g1/mjlab_robostriker/stage3/rewards.py`
  - training-only warmup shaping: HP damage, punch proximity, glove distance, facing, approach velocity, upright balance, latent L2 hook, terminal win/loss.
- `envs/g1/mjlab_robostriker/stage3/runner.py`
  - vectorized PPO trainer for one ego side against a frozen/simple opponent;
  - manual partial resets with `auto_reset=False` so terminal-state reward shaping is computed before reset;
  - adaptive-KL PPO using upstream-like hyperparameters.
- `envs/g1/mjlab_robostriker/stage3/deploy.py`
  - deployable loader mapping a Stage3 checkpoint back into the endpoint `152 -> 29` hierarchical policy.
- scripts:
  - `scripts/validate_stage3a.py`
  - `scripts/train_stage3a.py`
  - `scripts/rollout_stage3a_video.py`

Interface validation artifacts:

- `artifacts/stage3a/validation_seed7/stage3a_validation.json` for `robot_a`
- `artifacts/stage3a/validation_sideB_seed8/stage3a_validation.json` for `robot_b`

Both validations passed:

- obs dims: actor `152`, critic `339`;
- latent action shape `(num_envs,32)`, joint actions `(num_envs,29)`, env action `(num_envs,58)`;
- zero-init actor mean is exactly zero before learning;
- normalized input latent norm is 1;
- ego/opponent raw action echo error is zero;
- first-frame history backfill and oldest-to-newest update order are correct;
- shaped reward components are finite;
- forced-KO manual partial reset restores HP, clears episode length, backfills history, clears `_manual_reset_pending`, and produces finite post-reset actions.

Smoke training run:

- run dir: `runs/stage3a/robostriker_stage3a/2026-12-03_14-52-07_smoke50_autopilot_seed21/`
- artifact summary: `artifacts/stage3a/smoke50_autopilot_seed21/`
- config: 64 envs, 24 steps/env, 50 iterations, 76,800 env steps, frozen autopilot opponent
- wall time: 25.9s, roughly 3k env steps/s including PPO updates
- checkpoints: `model_0.pt`, `model_25.pt`, `model_49.pt`
- no NaN/inf crash; adaptive LR decreased from `1e-3` to about `2e-4`; entropy remained finite.

Important smoke interpretation:

- This proves the training/update/deployment chain is executable, not that the combat behavior is good.
- `damage` stayed near zero in 50 iterations.
- Initial broad latent exploration (`std=1`) destabilizes the weak verify1000 low-level controller: TensorBoard aggregate `face_opponent` and `balance` fall substantially during training rollouts.
- Because AMP is not yet implemented, the upstream-style proximity/facing shaping can be partially reward-hacked by poor body posture. This is expected at this stage and is a key reason AMP/style regularization remains necessary before formal warmup training.

Deployment validation:

- checkpoint: `runs/stage3a/robostriker_stage3a/2026-12-03_14-52-07_smoke50_autopilot_seed21/model_49.pt`
- rollout artifact: `artifacts/stage3a/smoke50_rollout_close_seed7/`
- setting: ego Stage3 policy vs frozen autopilot opponent, controlled initial separation 0.65m, 300 steps / 6s
- result: no termination, all observations finite, HP 100/100, no hits/damage
- high-level deterministic residual `dz` L2 mean about `1.34`; low-level latent norm remains exactly about 1 after normalization
- video/montage show both robots remain upright for the short horizon but separate rather than sustaining engagement. This is consistent with a 50-iteration smoke and is not a combat-quality result.


## Stage1 formal30k iter20000 Clip41 evaluation

Status: **strong intermediate quality; visible improvement over iter9500**

Artifact:

- `artifacts/phase1/formal30k_iter20000_clip41_rollout/`

Single hard clip: `kangning-041.npz`, 500 steps / 10s.

| metric | iter9500 | iter20000 |
|---|---:|---:|
| reward sum | 42.220 | **44.1295** |
| mean reward/step | 0.0844 | **0.08826** |
| anchor pos error mean | 0.1163m | **0.0529m** |
| anchor pos error max | 0.2528m | **0.1631m** |
| terminations | 0 | **0** |

Visual result: policy remains upright for the full episode and now follows Clip41 timing much more closely, including turning, knee-lift/weight-shift rhythm, and punch timing. Lower-limb amplitude is still slightly conservative relative to reference, but substantially improved versus iter9500.






## Stage2 scheduled-sampling first result

Status: **major stability improvement, but prior motion collapse**

Persistent per-env scheduled sampling was tested from mature upstream `model_12000.pt`. At iteration 12250:

| run/case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| sched25 prior_noterm | -8.91 | 1.780 | 0.283 | 0.217 | -0.601 |
| sched50 prior_noterm | **21.65** | **0.620** | **0.784** | **0.994** | **0.962** |
| sched50 encoder_noterm | 41.73 | 0.144 | 0.741 | 0.997 | 0.984 |

Compared with the iter12000 baseline prior (`reward -105.98`, uprightness `0.317`, min upright `-0.932`), 50% prior rollout training dramatically improves closed-loop physical stability. This is strong evidence that distribution shift was a major failure mechanism.

However, the stabilized prior is nearly frozen temporally: on Clip41, prior z step cosine is `0.99995` and action step L2 is `0.151`, versus encoder oracle `0.89993` and `1.013`. The robot mostly stands/leans conservatively instead of tracking dynamic motion. Thus this is not yet a good motion-tracking prior, but it may be a much safer zero-residual initialization for Stage3 than a falling prior.

## Stage2 KL-only fine-tune result

Status: **negative; pivoting to scheduled sampling**

Inverse KL and projected normalized KL were fine-tuned from mature upstream `model_12000.pt` for 250 iterations. Training-distribution diagnostics improved (`prior_encoder_action_mse` about `0.0027` versus roughly `0.009` expected at baseline), and encoder-oracle rollouts remained stable. However deployable prior-only rollouts still fell rapidly across Clip001/041/046:

| run/case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| inverse prior_noterm | -109.95 | 1.125 | 0.241 | 0.068 | -0.910 |
| inverse encoder_noterm | 41.34 | 0.123 | 0.741 | 0.993 | 0.963 |
| normkl prior_noterm | -132.50 | 2.164 | 0.331 | 0.095 | -0.968 |
| normkl encoder_noterm | 40.17 | 0.206 | 0.748 | 0.993 | 0.969 |

Conclusion: changing KL direction/normalization alone does **not** solve prior-only closed-loop instability. The next ablation is DAgger-style scheduled sampling with `prior_rollout_fraction` 0.25/0.50, using forward raw KL and the same mature initialization.

## Stage2 KL objective ablations in progress

Status: **running; pivoted to fine-tuning from mature iter12000**

Initial scratch ablations (`teacher20000_abl_inversekl3k`, `teacher20000_abl_normkl3k`) were stopped after an important control result: at iteration 250–500, even the **encoder oracle** is not physically stable in no-termination rollout. Therefore early scratch checkpoints cannot isolate prior-objective effects.

Key control measurements across Clip001/041/046:

| checkpoint/case | reward | anchor err | base height | uprightness | min upright |
|---|---:|---:|---:|---:|---:|
| upstream iter500 encoder_noterm | 15.59 | 0.772 | 0.621 | 0.758 | -0.525 |
| upstream iter12000 encoder_noterm | **41.86** | **0.144** | **0.744** | **0.996** | **0.973** |
| upstream iter12000 prior_noterm | -105.98 | 1.890 | 0.355 | 0.317 | -0.932 |

Thus iter12000 is a suitable mature starting point: encoder/decoder is stable, while prior-only still falls. The active ablations are now 1000-iteration fine-tunes initialized from upstream `model_12000.pt`:

| run | GPU | mode | purpose |
|---|---:|---|---|
| `teacher20000_finetune12000_inversekl1k` | 0 | `inverse` | test mode-seeking `KL(Prior || Encoder)` |
| `teacher20000_finetune12000_normkl1k` | 5 | `forward_normalized` | test projected normalized-latent KL |

Both use `512` envs and otherwise keep the upstream Stage2 hyperparameters fixed. Acceptance must be based on deployable prior-mean rollout and no-termination physical stability, not encoder-conditioned training reward.

## Stage2 prior-only closed-loop investigation

Status: **real structural problem; not a simple interface wiring bug**

Artifacts:

- `artifacts/phase1/stage2_prior_investigation/oracle_state_prior_diagnostic.json`
- `artifacts/phase1/stage2_prior_investigation/clip41_prior_noterm.mp4`
- `artifacts/phase1/stage2_prior_investigation/clip41_prior_noterm_montage.png`

Findings:

1. Prior history backfill/flatten/normalizer path is consistent between training and rollout; no simple observation-order bug was found.
2. On encoder-oracle state distributions, prior direction is close to encoder direction: cosine about `0.993` against normalized encoder mean and `0.987` against normalized sampled z.
3. Despite that, prior-only closed-loop rollout is physically unstable. With tracking terminations disabled, `model_12000` falls/rolls on the ground within a few seconds on both Clip41 and Clip001.
4. `prior-sample` is not better than `prior-mean`; disabling observation noise also does not fix it.
5. Upstream play code explicitly sets `self.use_prior=False`, so upstream's normal play path falls back to encoder latent and does **not** validate prior-only deployment.

Interpretation: prior-only failure is primarily a closed-loop distribution/objective problem rather than a simple implementation wiring error. The prior is trained on encoder-conditioned rollout action histories, but small closed-loop action errors move its own proprioceptive/action history off that distribution. Multimodal latent futures and the upstream mismatch between normalized decoder latent and unnormalized KL space are additional suspects. This is a critical risk for Stage3 because zero-residual high-level initialization assumes the prior/decoder primitive is at least physically useful.

## Stage2 teacher20000 iter8500 Clip41 evaluation

Status: **encoder oracle promising; deployable prior still weak on hard clip**

Artifacts:

- deployable prior: `artifacts/phase1/stage2_teacher20000_iter8500_clip41_rollout/`
- encoder oracle diagnostic: `artifacts/phase1/stage2_teacher20000_iter8500_clip41_rollout_encoder/`

Checkpoint: `teacher20000_formal40k/model_8500.pt`; Clip41, 500 steps / 10s.

| metric | prior-mean deployable | encoder oracle |
|---|---:|---:|
| reward sum | 31.517 | **32.853** |
| mean reward/step | 0.0630 | **0.0657** |
| anchor pos error mean | 0.1108m* | 0.3042m |
| anchor pos error max | 0.3961m* | 0.6046m |
| terminations | **15** | **0** |

\* prior-mean error is lowered by repeated termination/auto-reset and is not comparable as a full-episode tracking metric.

Visual interpretation: prior-mean remains upright in sampled frames but is overly conservative and repeatedly resets on this hard clip. Encoder oracle shows visibly richer reference-like lower-body/turning motion and no termination, suggesting the current bottleneck is primarily prior latent prediction/coverage rather than the deployment interface. The checkpoint is only 8500/40000 iterations, so this is an intermediate diagnostic rather than a final Stage2 quality judgment.

## Stage3a AMP motion-prior integration and smoke

Status: **AMP trainer/interface passed; positive stability signal; combat quality still not validated**

Implemented:

- `envs/g1/mjlab_robostriker/stage3/amp.py`
  - chronological 2-step AMP observation history, `2 × 61 = 122` dims;
  - demo buffer loading converted MJCF-order RoboStriker clips;
  - agent replay buffer;
  - AMP discriminator `[1024,1024,512]`;
  - BCE discriminator training with current/replay/demo batches, logit regularization, and gradient penalty;
  - AMP reward and task/AMP reward scheduling.
- `scripts/validate_amp_distribution.py`
  - compares zero-residual autopilot AMP feature/logit distribution against reference motion.

Two upstream inconsistencies were intentionally corrected rather than copied:

1. Demo joint positions are converted to `joint_pos_rel`, matching the env observation.
2. Demo pelvis world angular velocity is transformed into pelvis/body frame, matching the pelvis IMU gyro. This was verified numerically against the simulator sensor with max error about `3e-8`.
3. Additionally, both demo and agent history use consistent chronological `[previous,current]` order; upstream appears internally inconsistent here.

Validation artifact:

- `artifacts/stage3a/validation_amp_seed9/stage3a_validation.json`

Passed checks include:

- full Stage3a contract checks from the previous step;
- 4-clip debug demo loading: 3,584 AMP samples;
- AMP sample shape `(16,122)` and finite values;
- motion joint names exactly match env joint order;
- pelvis-body angular velocity matches the IMU gyro;
- agent AMP history is chronological and reset correctly;
- AMP normalization/reward/discriminator update are finite.

AMP smoke runs:

- 50-iteration schedule-switch smoke: `artifacts/stage3a/amp_smoke50_sched20_seed32/`
- 200-iteration main smoke: `artifacts/stage3a/amp_smoke200_sched50_seed33/`
  - 64 envs, 24 steps/env, 307,200 env steps;
  - 113s wall time, about 2.7k env steps/s including PPO + AMP discriminator updates;
  - full 86-clip reference set, 88,226 demo samples;
  - first 50 iterations pure AMP warmup, then mixed `0.8 task + 0.2 disc`.

Key 200-iteration signals:

| metric | first | iter49 pure-AMP | iter100 mixed | final iter199 |
|---|---:|---:|---:|---:|
| task shaped reward | 0.1188 | 0.0469 | 0.0876 | 0.1061 |
| training reward | 0.1319 | 0.0085 | 0.0729 | 0.0873 |
| face opponent | 0.9996 | 0.1831 | 0.5741 | **0.9582** |
| balance | 0.9818 | 0.1694 | 0.8345 | **0.9624** |
| discriminator demo acc | 0.533 | 0.9999 | 1.0 | 1.0 |
| discriminator agent acc | 0.748 | 0.9996 | 0.966 | 0.9955 |
| disc loss | 497.0 | 13.9 | 4.40 | 2.13 |

Interpretation:

- AMP/discriminator training itself works: demo accuracy rises to 1.0, agent/replay fake detection stays high, loss and gradient penalty decrease smoothly.
- The initial latent exploration still strongly destabilizes the weak verify1000 low-level controller during the first 50 iterations.
- After mixed training continues, facing and upright balance recover strongly by iteration 200. This is a positive AMP/style-learning signal, but not yet a controlled ablation and not final combat quality.
- Final glove distance becomes very small and damage remains zero: the policy is still not learning useful engagement/offense. This is expected for a 200-iteration smoke with a weak low-level checkpoint.

Deployment rollout artifact:

- `artifacts/stage3a/amp_smoke200_rollout_close_seed7/`
- close 0.65m vs frozen autopilot, 300 steps / 6s;
- no termination, all observations finite, HP 100/100, no damage;
- both robots remain upright in the montage, but separate rather than sustaining combat engagement.

AMP distribution diagnostic:

- `artifacts/stage3a/amp_distribution_seed13/amp_distribution_validation.json`
- zero-residual autopilot is still classified as fake for about 99.2% of samples by the trained discriminator;
- autopilot mean AMP reward about `0.012` vs demo mean reward about `0.214`;
- feature means are broadly comparable, but autopilot joint-velocity magnitude is higher (`mean_abs 1.24` vs demo `0.79`) and joint-position spread is narrower than reference.

This diagnostic is important: even zero-residual autopilot is far from the reference distribution under the discriminator. Possible causes are the weak verify1000 Stage2 checkpoint, combat-distribution perturbations, and residual simulator/motion statistics differences. Therefore formal warmup training should wait for the stronger formal Stage1/Stage2 low-level model before interpreting AMP combat quality.

## Stage2 long-training and final scheduled-sampling controls

Status: **negative; longer standard training does not fix deployment prior**

Artifacts:

- `artifacts/phase1/stage2_prior_ablation/upstream_formal40k_iter34000/stage2_prior_ablation_summary.json`
- `artifacts/phase1/stage2_prior_ablation/upstream_formal40k_iter34000_clip41_prior_montage.png`
- `artifacts/phase1/stage2_prior_ablation/schedprior25_final12999/stage2_prior_ablation_summary.json`
- `artifacts/phase1/stage2_prior_ablation/schedprior50_final12999/stage2_prior_ablation_summary.json`

The formal upstream-style Stage2 run was evaluated at iteration 34000 on Clip001/041/046 with tracking terminations disabled. Encoder oracle remained strong, but deployable prior-only still fell:

| iter34000 case | reward | anchor err | uprightness | min upright |
|---|---:|---:|---:|---:|
| prior-only | -13.96 | 1.218 | 0.398 | -0.682 |
| encoder oracle | 42.59 | 0.141 | 0.994 | 0.970 |

Thus the prior gap is not solved by simply continuing standard Stage2 training.

The scheduled-sampling final checkpoints (`model_12999.pt`) also regressed relative to the earlier sched50 iter12250 result:

| final12999 prior-only | reward | anchor err | uprightness | min upright |
|---|---:|---:|---:|---:|
| sched25 | 14.40 | 1.193 | 0.845 | -0.359 |
| sched50 | 12.13 | 1.815 | 0.941 | -0.605 |

The failure mode is checkpoint- and clip-dependent: sched25 still falls on Clip041; sched50 can stand almost frozen on Clip041 but falls on Clip046. The final sched50 Clip41 temporal signature is nearly frozen (`z_step_l2≈0.001`, `z cosine≈0.99999`, `action step L2≈0.024`), so standing survival there is not evidence of motion tracking.

## Stage2 oracle-to-prior handoff diagnostic

Status: **completed; idle-start anchoring inflates prior-only results, but is not the root cause**

Motivation: the motion clips share a similar idle segment at the beginning. This can act as an anchor for the prior and make pure-prior rollouts look deceptively stable. To test this, the rollout script now supports `--handoff-step N`: encoder oracle drives the first `N` steps, then control is switched to deployable prior-mean. Metrics are split into pre-handoff encoder and post-handoff prior phases.

Artifacts:

- `artifacts/phase1/stage2_prior_handoff/upstream34k/stage2_handoff_summary.json`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250/stage2_handoff_summary.json`
- `artifacts/phase1/stage2_prior_handoff/upstream34k/stage2_handoff_long_summary.json`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250/stage2_handoff_long_summary.json`
- `artifacts/phase1/stage2_prior_handoff/upstream34k_kangning-041_h250long_post_montage.png`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250_kangning-001_h250long_post_montage.png`
- `artifacts/phase1/stage2_prior_handoff/sched50iter12250_kangning-041_h250long_post_montage.png`

Short-horizon 500-step rollouts (post-handoff lengths 400 steps for h100 and 250 steps for h250), averaged over Clip001/041/046:

| checkpoint / handoff | post reward | post anchor err | post upright | post min upright | z step L2 | action step L2 |
|---|---:|---:|---:|---:|---:|---:|
| upstream iter34000 h100 | -21.94 | 1.985 | 0.327 | -0.690 | 0.0992 | 2.703 |
| upstream iter34000 h250 | -17.11 | 1.243 | 0.348 | -0.770 | 0.0814 | 3.146 |
| sched50 iter12250 h100 | 2.99 | 1.235 | 0.758 | 0.314 | 0.0457 | 1.342 |
| sched50 iter12250 h250 | **11.76** | **0.331** | **0.992** | **0.971** | 0.0252 | 0.583 |

The short-horizon sched50 h250 result initially looked stable on all three clips, but this was a horizon artifact. Extending the same h250 rollout to 750 total steps (500 post-handoff steps) caused failure on all three clips:

| long h250 checkpoint | clip | post reward | post anchor err | post upright | post min upright | z step L2 | action step L2 |
|---|---|---:|---:|---:|---:|---:|---:|
| upstream iter34000 | kangning-001 | -15.7 | 1.513 | 0.168 | -0.926 | 0.1117 | 2.468 |
| upstream iter34000 | kangning-041 | -32.1 | 1.590 | 0.307 | -0.386 | 0.0733 | 3.254 |
| upstream iter34000 | kangning-046 | -51.1 | 0.980 | 0.060 | -0.954 | 0.1180 | 3.947 |
| sched50 iter12250 | kangning-001 | -1.7 | 2.419 | 0.781 | -0.806 | 0.0625 | 2.104 |
| sched50 iter12250 | kangning-041 | -22.0 | 1.526 | 0.363 | -0.684 | 0.0681 | 1.738 |
| sched50 iter12250 | kangning-046 | -9.2 | 1.407 | 0.454 | -0.551 | 0.0586 | 1.232 |

Key interpretation:

- Pre-handoff encoder tracking was accurate (`anchor err` roughly `0.068–0.142`), so the prior really was initialized on a correct mid-motion state distribution.
- Upstream iter34000 still falls immediately or soon after handoff despite small latent handoff jumps (`z jump≈0.11–0.12`). Its post-handoff latent/action variation is large (`z step L2≈0.07–0.12`, action step L2≈2.5–3.9), consistent with unstable closed-loop flailing rather than a frozen latent.
- sched50 iter12250 has larger handoff latent jumps (`z jump≈0.41–0.42`) and often survives the first few seconds, but over a 10s post-handoff horizon it drifts/falls on all three clips. The apparent short-horizon h250 stability is therefore not robust deployment competence.
- The shared idle prefix does inflate pure-prior evaluation: starting from idle gives the prior an easy attractor. However, oracle mid-motion initialization does **not** rescue the prior; it exposes the same closed-loop instability more clearly.
- Current conclusion: the idle-start anchor is a confound in evaluation, not the root cause. The dominant problem remains prior closed-loop distribution shift plus insufficient phase/motion inference from proprioceptive-action history.

## Stage2 prior-as-base residual reachability diagnostic

Status: **completed; sched50 is a plausible Stage3 base candidate, upstream prior is not**

Motivation: the paper does not require the Stage2 prior to be a standalone reference-tracking policy. Stage3 uses it as a behavioral base and adds a learned latent residual. Therefore the correct acceptance question is not only whether the prior can track a clip by itself, but whether oracle/target latent directions are reachable by reasonable residual corrections and whether the decoder is steerable around the prior base.

Diagnostic implementation:

- `scripts/diagnose_stage2_residual_reachability.py`
- oracle-state sweep: encoder rollout, measure prior/encoder alignment, required residual norm, and decoder response to corrective vs random residuals;
- off-distribution sweep: encoder oracle drives the first 250 steps, then zero-residual prior drives the environment; metrics are collected only after handoff.

Artifacts:

- `artifacts/phase1/stage2_residual_reachability/upstream37000/stage2_residual_reachability_summary.json`
- `artifacts/phase1/stage2_residual_reachability/sched50iter12250/stage2_residual_reachability_summary.json`
- `artifacts/phase1/stage2_residual_reachability/upstream37000_handoff250/stage2_residual_reachability_offdist_summary.json`
- `artifacts/phase1/stage2_residual_reachability/sched50iter12250_handoff250/stage2_residual_reachability_offdist_summary.json`

### Oracle-state coverage

Averaged over Clip001/041/046 on encoder-generated states:

| checkpoint | prior/encoder cos | angle | raw prior norm | mean raw min residual | action L2 prior-vs-encmu |
|---|---:|---:|---:|---:|---:|
| upstream iter37000 | 0.999 | 2.20° | 156.45 | 6.02 | 0.289 |
| sched50 iter12250 | 0.994 | 5.95° | 37.41 | 3.87 | 0.685 |

Corrective residuals are locally effective on these oracle states. For upstream, corrective residual magnitude 5 reduces mean decoder action distance to encoder-mean action from `0.289` to `0.083`, while random magnitude-5 residuals slightly increase it to `0.305`. For sched50, corrective magnitude 4 reduces the distance from `0.685` to `0.165`, while random magnitude-4 residuals increase it to `0.793`. Thus the decoder is locally steerable when the state remains in the oracle distribution.

### Off-distribution handoff coverage

After handoff at step 250, zero-residual prior controls the environment and metrics are collected only post-handoff.

| checkpoint / horizon | angle | raw min residual | action L2 prior-vs-encmu | fraction residual ≤20 |
|---|---:|---:|---:|---:|
| upstream post100 | 17.56° | 43.68 | 2.178 | about 0.19 |
| upstream post250 | 21.73° | 48.97 | 2.248 | about 0.11 |
| sched50 post100 | 17.46° | 10.98 | 3.085 | about 0.91 |
| sched50 post250 | 25.93° | 16.02 | 4.644 | about 0.79 |

Corrective residuals still reduce decoder distance to the encoder direction, but the required magnitude is much larger off-distribution. In post250, sched50 corrective magnitude 10 reduces action distance to encoder from `4.64` to `2.67`, and magnitude 20 to `2.24`; random residuals do not improve. Upstream requires magnitude about 40 for a comparable improvement (`2.25` to `1.04`), largely because its raw prior norm is about `156` versus sched50's `37`.

Interpretation:

- On the oracle state distribution, both priors cover the encoder direction well; closed-loop failure is therefore not explained by simple one-step coverage failure.
- Off-distribution, alignment degrades and the raw additive Stage3 interface makes upstream correction extremely expensive. This helps explain why high-level noise/residual may need to become very large to influence the latent direction.
- sched50 is substantially more steerable: required residual magnitudes are moderate, and many states are within the plausible range of a learned residual policy. This is a positive signal for using sched50 iter12250 as the first Stage3 base candidate.
- Caveat: once the robot is falling/fallen, encoder and teacher are themselves outside their training distribution, so off-distribution numbers should be read as a relative steerability diagnostic rather than exact control requirements.

Decision: use sched50 iter12250 for a Stage3a smoke warmup before any formal Stage3 run. Do not use upstream iter37000 as the initial Stage3 base.

### Stage3a smoke warmup using sched50 iter12250

A corrective Stage3a smoke run was launched after the reachability diagnostic. Note that the older run named `amp_smoke200_sched50_seed33` was misleading: its metadata shows it actually used the weak `verify1000` Stage2 checkpoint, not sched50. The new run is:

`runs/stage3a/robostriker_stage3a/2026-12-04_12-06-12_amp_smoke200_sched50iter12250_seed81/`

Configuration: correct sched50 `model_12250.pt` low-level base, 64 envs, 200 iterations, AMP enabled, zero-initialized residual mean, initial residual std 1.

Result: completed 200 iterations / 307200 environment steps in 207s without numerical failure. Key scalar changes:

| metric | iter0 | final iter199 |
|---|---:|---:|
| mean latent std | 1.000 | 1.032 |
| latent residual squared L2 | 32.1 | 47.0 |
| raw z_prior norm | 38.2 | 37.6 |
| balance reward component | 0.994 | 0.095 |
| face-opponent component | 0.980 | 0.289 |
| AMP agent accuracy | 0.802 | 0.952 |
| AMP demo accuracy | 0.487 | 1.000 |

Interpretation: the run is technically healthy, but behaviorally not yet good. Random/learned residuals are large enough to perturb the prior base, yet they initially destroy balance/style; the AMP discriminator easily separates agent motions from demos. This is not a pass/fail validation because 200 iterations are far too short for warmup learning. It does confirm that residual exploration has control authority and that the pipeline can train with the sched50 base. Based on this, a 1000-iteration formal Stage3a warmup experiment was launched:

`runs/stage3a/robostriker_stage3a/2026-12-04_12-11-55_amp_warmup1k_sched50iter12250_seed82/`

This formal warmup is a learnability experiment, not yet a validated Stage3 solution. It should be judged by whether balance/style recover as the residual mean learns, not by the earliest iterations.

### Stage3a warmup1k completion and initial combat evaluation

The 1000-iteration Stage3a warmup using sched50 iter12250 completed successfully:

`runs/stage3a/robostriker_stage3a/2026-12-04_12-11-55_amp_warmup1k_sched50iter12250_seed82/model_999.pt`

Training completed 1000 iterations / 6.144M environment steps in 1087s. There were no numerical failures. Important final trends:

| metric | iter0 | iter999 |
|---|---:|---:|
| mean latent std | 1.003 | 1.469 |
| latent residual squared L2 | 32.1 | 145.3 |
| raw z_prior norm | 38.2 | 38.6 |
| balance component | 0.994 | 0.078 |
| face-opponent component | 0.980 | 0.693 |
| punch-proximity component | 0.000 | 0.062 |
| AMP agent accuracy | 0.805 | 0.956 |
| AMP demo accuracy | 0.636 | 0.972 |

A 600-step deterministic evaluation against the zero-residual autopilot opponent was run:

- artifact: `artifacts/phase1/stage3a_warmup1k_eval/model999_autopilot_seed0/stage3a_combat_montage.png`
- 12 simulated seconds, no termination, both robots survived;
- Stage3 robot HP 100, autopilot opponent HP 99.913;
- Stage3 robot took zero damage and caused only 0.087 HP damage;
- contact/hit count was high (1481), but damage was tiny;
- residual L2 during deployment: mean 6.98, max 12.24.

Visual inspection shows the Stage3 policy closes distance and enters sustained contact/clinch-like behavior rather than falling immediately. It does not yet look like a clean striking policy. Combined with low balance reward and high AMP agent accuracy, the correct interpretation is:

**warmup training completed and the prior base is trainable/steerable, but this checkpoint is not yet a good combat or motion-style policy.** It is a successful pipeline/learnability milestone, not a final warmup quality pass.

### Stage3b mirror self-play formal run launched

A formal Stage3b run has been launched from the Stage3a warmup checkpoint:

`runs/stage3b/robostriker_stage3b/2026-12-04_16-05-06_mirror5k_fromwarmup999_sched50iter12250_seed92/`

It initializes from `amp_warmup1k_sched50iter12250_seed82/model_999.pt` at iteration 1000 and runs 5000 additional iterations. The opponent is a frozen Stage3 mirror actor using the same Stage2 low-level, refreshed from the current ego actor every 500 iterations. This is the effective upstream behavior, not LS-NFSP and not alternating two-sided PPO.

### Stage3b mirror5k completion and video evaluation

The Stage3b mirror self-play run completed 5000 additional iterations:

`runs/stage3b/robostriker_stage3b/2026-12-04_16-05-06_mirror5k_fromwarmup999_sched50iter12250_seed92/model_5999.pt`

Training itself completed without numerical failure: 5000 iterations / 30.72M env steps. However, scalar trends show the predicted residual-domination failure mode:

| metric | iter1000 | iter5999 |
|---|---:|---:|
| mean latent std | 1.47 | 3.48 |
| latent residual squared L2 | 120.6 | 3467.4 |
| raw z_prior norm | 37.5 | 38.0 |
| entropy | 57.6 | 84.4 |
| disc reward | 0.054 | 0.009 |
| AMP agent accuracy | 0.993 | 0.957 |

The nominal task reward increased strongly, but this is not evidence of good boxing. Video evaluation shows physical degeneration.

Two 900-step self-play evaluation videos were produced:

- final checkpoint: `artifacts/phase1/stage3b_mirror5k_eval/model5999_selfplay_seed0/stage3a_combat.mp4`
- intermediate checkpoint: `artifacts/phase1/stage3b_mirror5k_eval/model3000_selfplay_seed0/stage3a_combat.mp4`

In both videos the robots fall to the ground within the first few seconds and remain there. The final checkpoint does register HP damage (`robot_a` 97.44, `robot_b` 98.04 after 18s), but this damage arises during ground contact/entanglement rather than upright boxing. Deployment residual magnitude confirms prior override: final checkpoint residual L2 mean `58.98`, max `72.43`, versus raw prior norm about `38`.

Conclusion: Stage3b training completed, but the learned policy is not a successful combat policy. It exploits the combat/reward interface by collapsing into ground contact while residual magnitude grows enough to dominate the Stage2 prior. This validates the earlier concern about the raw-prior additive interface and insufficient latent regularization/anchoring.
