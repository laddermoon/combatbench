# CPose Expansion Controlled Pilot Results

Date: 2026-02-13

## Question

Can a CPose tracker distilled on split `D_A` be expanded on unseen boxing clips
`D_B` using only CPose rewards/critic, with dense reference states used only for
episode resets and hidden evaluation?

## Data and stage-1 baseline

Splits are grouped by base clip; mirrored clips never cross splits.

| split | base/clips | role |
|---|---:|---|
| splitA | 21/42 | dense tracker + CPose distillation |
| splitB | 11/22 | CPose-only expansion; dense hidden eval |
| splitTest | 11/22 | untouched held-out eval |

Final independent deterministic eval of the distilled `cpose_A` checkpoint
(`runs/splitA_cpose_distill/policy_best.pt`):

| model / eval | success | completion | normalized return |
|---|---:|---:|---:|
| dense oracle, splitA | 42/42 | 1.000 | 0.861 |
| dense oracle, splitB | 22/22 | 1.000 | 0.780 |
| dense oracle, splitTest | 21/22 | 0.988 | 0.807 |
| cpose_A, splitA | 42/42 | 1.000 | 0.874 |
| cpose_A, splitB | 21/22 | 0.976 | 0.762 |
| cpose_A, splitTest | 22/22 | 1.000 | 0.775 |
| cpose_A splitA shuffle | 40/42 | 0.975 | 0.457 |
| cpose_A splitA zero | 0/42 | 0.018 | 0.007 |

`cpose_A` therefore generalized reasonably to unseen boxing CPose clips before
expansion. The zero/shuffle controls still show strong CPose dependence.

## Experiment 1: one-step CPose reward (v1)

The first expansion implementation rewarded agreement with the next CPose frame
only. It used a CPose critic, reference-free physical termination, dense-state
resets, frozen decoder, and a weak frozen-policy prior (`prior_weight=0.01`).

On splitA sanity training (`runs/splitA_cpose_only_sanity`):

| iteration | splitA hidden dense return | root pos err | root ori err |
|---:|---:|---:|---:|
| 0 | 0.873 | 0.171 | 0.133 |
| 250 | 0.740 | 0.315 | 0.726 |
| 500 | 0.750 | 0.317 | 0.667 |

On splitB expansion (`runs/splitB_cpose_expand`):

| iteration | splitB hidden dense return | root pos err | root ori err |
|---:|---:|---:|---:|
| 0 | 0.773 | 0.397 | 0.410 |
| 500 | 0.709 | 0.448 | 0.742 |
| 1000 | 0.704 | 0.454 | 0.785 |
| 2000 | 0.697 | 0.447 | 0.824 |

The final v1 expansion policy dropped to **0.658 on splitTest**, versus **0.775**
before expansion. Meanwhile the one-step CPose metrics improved (for example
imagined limb error about 0.135 -> 0.080). This is a clear negative result:
optimizing the sparse reward did not preserve dense tracking.

## Reward correction: windowed CPose reward

A root cause was that one-step relative rewards cannot correct integrated drift:
each CPose window is re-anchored, so small accumulated yaw/path errors are weakly
penalized. I changed the imagination reward to compare complete 10-frame actual
CPose windows with the same 10-frame target windows consumed by the actor, and
fixed actual-CPose yaw unwrapping to exactly match reference extraction
(commit `7f9930dd`).

## Experiment 2: windowed reward + prior sweep

500-step splitA sanity hidden dense returns:

| prior weight | initial | iter250 | iter500 | interpretation |
|---:|---:|---:|---:|---|
| 0.01 | 0.873 | 0.730 | 0.747 | still degrades |
| 1.0 | 0.874 | 0.776 | 0.778 | partial mitigation |
| 10.0 | 0.874 | 0.837 | 0.838 | mostly stable, small cost |

Thus the frozen stage-1 policy prior is not optional under the current reward;
it is the main thing preventing drift/hacking.

## Experiment 3: splitB expansion with windowed reward, prior 10

Run: `runs/splitB_cpose_expand_window_prior10`, 1000 iterations, initialized
from the original distilled `cpose_A`, CPose-only reward/critic, dense resets.

In-training hidden dense eval on splitB:

| iteration | success | normalized return | body pos err | body ori err | root pos err | root ori err |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22/22 | 0.773 | 0.045 | 0.221 | 0.392 | 0.412 |
| 250 | 22/22 | 0.767 | 0.043 | 0.220 | 0.409 | 0.486 |
| 500 | 22/22 | 0.772 | 0.041 | 0.218 | 0.405 | 0.472 |
| 750 | 22/22 | 0.776 | 0.041 | 0.218 | 0.403 | 0.441 |
| 1000 | 22/22 | 0.774 | - | - | - | - |

CPose-window training metrics improved substantially:

| metric | iter1 | iter1000 |
|---|---:|---:|
| imagined reward/step | 0.02798 | 0.03970 |
| root path error | 0.07676 | 0.06253 |
| pelvis orientation error | 0.22657 | 0.20623 |
| torso orientation error | 0.18262 | 0.13548 |
| limb error | 0.17762 | 0.11851 |

However independent held-out eval of the final expansion policy was:

| eval | cpose_A before expansion | after splitB expansion |
|---|---:|---:|
| splitB hidden dense return | 0.762 independent / 0.773 in-training initial | 0.774 in-training final |
| splitTest hidden dense return | **0.775** | **0.760** |

## Conclusion

The controlled pilot does **not yet support** the hypothesis that CPose-only
rewards can expand the tracking distribution with positive transfer.

What we learned:

1. CPose-only reward optimization can improve CPose metrics substantially.
2. Without a strong prior, those gains coincide with large hidden dense tracking
   regressions, especially root orientation/path drift.
3. Windowed rewards and strong frozen-policy trust regularization prevent the
   collapse, but the resulting expansion is approximately neutral on splitB and
   slightly negative on splitTest.
4. Therefore the current CPose reward is best viewed as a weak/shaping signal,
   not yet as a sufficient replacement for dense tracking supervision.

## Next recommended step

Before external mocap, implement a CPose-only long-horizon odometry reward:
chain overlapping CPose windows into multi-second relative root displacement
and yaw trajectories, and reward accumulated path/orientation agreement rather
than only isolated 200 ms clips. Also consider a small learnable adapter rather
than direct encoder adaptation, plus deterministic latent-space trust-region
constraints. External data should not be added until this boxing pilot shows a
positive splitTest delta.
