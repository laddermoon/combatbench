# Shot E1: Generation-Line Validation — Results

> Question: is the generate-in-sparse-CPose-space architecture viable?
> i.e. (a) how thick is the tracker's success region around the data manifold,
> (b) can a diffusion prior over CPose sequences be trained,
> (c) are its samples directly trackable? All three answered positively.

## 1. Manifold thickness (noise probe, student = v3_big_holdout r11)

Calibrated noise injected into cpose110 instruction stream of 256 real clips
(sigma in units of per-channel data std). Termination = catastrophic failure.

| sigma | iid term | smooth term | note |
|---|---|---|---|
| 0    | ~9%  | ~9%  | baseline |
| 0.1  | 10.5%| 12%  | reward drop mostly mechanical |
| 0.2  | 18%  | 18%  | still safe |
| 0.35 | 85%  | 64%  | collapse |
| 0.5  | 98%  | 93%  | dead |

**Trackable region = tube of radius ~0.2 channel-std around the data manifold.**
Reward decreases at low sigma are dominated by the intended-deviation confound
(robot follows corrupted instructions, diverging from original dense reference).

## 2. Diffusion prior (v0, unconditional)

- data: 821,770 self-anchored 50-frame CPose segments from 35,674 AMASS npz clips
  (encode_segments.py, codec reuse, 27s for full library)
- model: 5M-param transformer denoiser, DDPM eps-prediction cosine schedule,
  60k steps / 47min / single 4090
- sample statistics vs real: xy step speed 0.0062 vs 0.0058 m/frame,
  temporal delta ratio 0.89, std ratio 1.24 (slightly overdispersed —
  sampler/EMA tuning headroom remains)
- KNOWN GAP: boxing clips not yet in the segment cache (npz outside amass_full_v1)

## 3. Decisive end-to-end test (track_generated.py)

256 diffusion samples + 256 real-segment controls, same batch rollout (1s):
generated rows initialized at nearest real frame-0 dense state (disadvantage
vs controls which use exact states).

| metric | generated | control |
|---|---|---|
| survival | **92.6%** | 94.9% |
| z error  | 3.3cm | 2.0cm |
| xy error | 29cm  | 15cm (part of gen surplus = init mismatch artifact) |

**Sparse-space generation + tracker realization works on first contact.**
TrackerErrorModel's role is thereby reframed from load-bearing to optimization
(predict/avoid the residual ~7% failures).

## Next frontier

- long-horizon chaining/consistency (beyond 1s segments)
- conditioning (direction/speed/style) — combat needs controllability
- boxing data into segment cache + retrain
- TrackerErrorModel v0 (seed data: noise probe + generation rollouts)
