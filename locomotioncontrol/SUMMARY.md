# Controller-under-Combat PoC Summary

## The correct path

1. Work from `/data1/mono/things/combatbench` and use the G1 environment Python:
   ```bash
   cd /data1/mono/things/combatbench
   export PYTHONPATH=/data1/mono/things/combatbench
   PY=envs/g1/.venv/bin/python
   ```
2. Bootstrap the pinned external HoloMotion adapter/checkpoint (sha256-verified):
   ```bash
   bash locomotioncontrol/scripts/bootstrap_external.sh
   ```
3. Run the complete pipeline:
   ```bash
   bash locomotioncontrol/reproduce.sh
   ```
   This performs admission tracking, two independent-seed leagues, robustness cards,
   comparison video panels, and regenerates `locomotioncontrol/RESULTS.md`.
4. Large/generated artifacts stay in gitignored `locomotioncontrol/runs/`.
   The report itself is `locomotioncontrol/RESULTS.md`; the chronological implementation
   record is `locomotioncontrol/LOG_DETAIL.md`.

## Frozen evaluation design

- Do not modify the combat env contract: 200 Hz physics, 50 Hz control, 30 s round,
  raw action `(q_target-default)/scale`, no clipping/tanh.
- Tactical primitives are fixed in `configs/primitives.yaml`; script parameters are
  `attack_range_m=0.85`, `far_range_m=1.55`, `punch_cooldown_steps=8`, and the
  experimental grounded-press switch is disabled (`grounded_opponent_delta_m=0`).
- C-weak is only a validity control: C0 + 2 control steps (40 ms) privileged-state
  delay + additive Gaussian action noise sigma=0.01. It is not expected to pass admission.
- League design: first 20 rounds/pair include self-play references; cross-controller
  pairs are then extended to 60 rounds/pair. Self-play is excluded from Bradley-Terry
  and from bootstrap resampling because it contains no relative-strength information.
- T1-T4 robustness settings are fixed in `configs/robustness.yaml` and are actually
  read by `harness/robustness.py`.

## Key facts

- C0 native anchor: `envs/g1/baseline/supermimic/runs/full86_warmstart/best_checkpoint.json`
  reports 86/86 successes and mean completion 1.0 in its native SuperMimic evaluation.
- HoloMotion adapter evidence: the pinned MotionChallenge adapter contains
  `validation/lafan-evaluation.json` with 24/40 LAFAN successes and macro completion
  0.782. A local clean rerun is blocked by torch/CUDA-13 requirements versus the
  machine's CUDA-12.4 driver; this is documented as an infrastructure limitation.
- HoloMotion adapter code is Apache-2.0, but the observed Hugging Face weight metadata
  was CC-BY-NC-SA-4.0. Treat weight redistribution/commercial use as unresolved until
  the license is confirmed.

## Pitfalls and solutions

### Primitive clips can drift away from the opponent

- Symptom: early rounds were all 100/100-HP draws and separation increased instead of closing.
- Cause: arbitrary clip slices had large pre-rotated root yaw/lateral displacement.
- Solution: select slices by planar displacement in initial-root-yaw coordinates, use
  `attack_range_m=0.85`, and validate a smoke round for nonzero hit count.

### Admission clips must fit the fixed round length

- Symptom: `kangning-008` appeared to fail admission despite good tracking.
- Cause: it has 1544 frames, exceeding the 1500-control-step/30 s round.
- Solution: use `kangning-013` in the 10-clip admission set.

### Self-play dilutes bootstrap information

- Symptom: confidence intervals were unnecessarily wide.
- Cause: self-play rounds are symmetric and carry no cross-controller strength information.
- Solution: exclude self-play from BT/bootstrap; use it only as a sanity reference.
  Bootstrap is stratified within fixed pair strata.

### Sigma=0.05 noise can dominate behavior

- Symptom: C-weak T4 produced 64.4 hits and damage approximately 1.0, looking like
  random offensive flailing rather than a clean stability degradation.
- Solution: calibrate sigma to 0.01. Admission degradation remains almost unchanged
  because the 40 ms delay itself causes tracking failure, while T4 noise-flailing is reduced.

### Grounded opponents expose a damage-rule loophole

- Symptom: C-weak can spend most of a round with root height below 0.45 m yet still
  get enough contact hits to win/draw small-HP rounds.
- Cause: timeout does not punish falling; KO is HP-only and damage can be generated
  during ground/clinch contact.
- What did not work: a grounded-press script pilot increased ground contact massively
  and did not reliably favor the standing controller, so it was rejected.
- Consequence: this is a core platform-rule obstacle and is explicitly reported in RESULTS.
  Do not silently patch the env contract in this PoC.

### T2 guard blocking can hide all hits

- Symptom: initial T2 results were zero hits for every controller.
- Cause: a perfect guard keeps attack geoms away from scoring head/torso geoms.
- Solution: the T2 subject executes the fixed advance reference while the attacker is
  fixed C0 running the standard script.

### MotionChallenge local clean rerun is driver-blocked

- Symptom: adapter runtime fails before evaluation.
- Cause: the current machine has NVIDIA driver CUDA 12.4, while the official locked
  runtime uses torch 2.14.1+cu130/CUDA 13; torch 2.8 is rejected by the protocol gate.
- Solution: record hash-pinned adapter evidence plus the infrastructure limitation;
  do not claim a completed local native clean rerun.
