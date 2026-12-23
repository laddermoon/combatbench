# AMASS Core Motion Data for Unitree G1

This directory is the canonical home for the **AMASS → G1 motion
retargeting pipeline** and the resulting local data assets.

Two kinds of content:

1. **Pipeline scripts** (`scripts/`) — small, reusable, committed to git.
2. **Data assets** (`motions_mjcf/`, `videos/`, `validation/`, `cache/`)
   — large local data, **must not enter git** (see `.gitignore`).

## Source data

AMASS smplx npz lives in `combatbench/mocap/amass/` (see
`combatbench-research/learn/reproduce/AMASS_DATA.md` for the raw-data
layout). The clip selection is the shared 172-clip combat Core manifest
— single source of truth:
`combatbench/mocap/humanoid21/gmr/build_core.py:clip_list()`
(same clips as the humanoid21/humanoid28 Core sets).

## Pipeline

Three stages, mirroring the robostriker pipeline structure:

```bash
cd /data1/mono/things/combatbench

# 1. AMASS -> GMR/mink IK -> raw 30fps qpos cache  (~20-30 min for 172)
mocap/gmr/.venv/bin/python \
  envs/g1/baseline/data/amass/scripts/retarget_core.py [--only SUBSTR]

# 2. cache -> mjlab_motion_npz_v2 (resample 30->50Hz, mirror variants,
#    FK velocities on mjlab g1.xml)  -> 172 base + 172 mirror = 344 npz
envs/g1/.venv/bin/python \
  envs/g1/baseline/data/amass/scripts/build_mjlab_npz.py [--only SUBSTR]

# 3. render reference videos (base clips only, mirrors excluded)
cd envs/g1
MUJOCO_GL=osmesa PYTHONPATH=$PWD .venv/bin/python \
  baseline/data/amass/scripts/render_reference_clips.py --workers 6

# validate everything
cd /data1/mono/things/combatbench
envs/g1/.venv/bin/python \
  envs/g1/baseline/data/amass/scripts/validate_motion_assets.py
```

## Data semantics

Output schema: `mjlab_motion_npz_v2`. See `../MOTION_NPZ_V2.md` for the
mandatory velocity contract and migration provenance. Per-clip npz in `motions_mjcf/amass_core_v1/`:

| key | shape | meaning |
|---|---|---|
| `fps` | `(1,)` | 50 |
| `joint_pos` / `joint_vel` | `(T,29)` | MJCF/XML order, radians |
| `body_pos_w` / `body_quat_w` | `(T,30,3/4)` | world, wxyz, MJCF body order |
| `body_lin_vel_w` / `body_ang_vel_w` | `(T,30,3)` | body COM velocity in world |
| `joint_names` / `body_names` | | self-describing MJCF order |
| `clip_meta_json` | | clip_id/labels/split/src/mirror flags |

Conversion semantics — unlike robostriker (pure reorder), this pipeline
**creates** the motion:

- IK at 30fps via upstream `smplx_to_g1.json` (GMR stock config — smoke
  tests showed full punch extension without the elbow bias the
  humanoid pipelines needed; revisit if artifacts appear)
- ground calibration: clip-level root-z shift so median stance foot
  sole (exact capsule lowest point) sits at z=0; dz recorded in meta
- resample 30→50fps by lerp/slerp; velocities finite-differenced on
  the 50Hz grid (`mj_differentiatePos` for the freejoint) so every
  stored frame is kinematically self-consistent
- mirror variants (`<clip_id>_mirror`): left-right reflection across
  the x-z plane at qpos level (roll/yaw flip, pitch keep, left↔right
  swap); body arrays then FK-derived so they are exact mirrors by
  construction (verified ~1e-5 m consistency)
- videos are rendered for **base clips only** (172); mirrors exist
  only as npz

## Velocity contract

All schema-bearing motion npz files in this tree are `mjlab_motion_npz_v2`.
Legacy `mjlab_motion_npz_v1` files are rejected because AMASS-lineage v1 files
stored raw MuJoCo `cvel` while claiming body-COM semantics. See
`../MOTION_NPZ_V2.md` for the exact contract, conversion formula, backup path,
and verification summary.

## Rendering

Same method as robostriker: kinematic replay on mjlab `g1.xml` +
`ground_flat.xml`, `tracking` camera, one mp4 per clip. These are
reference-motion visualizations, not physics-control rollouts.

## Downstream use

Consumers should read `joint_names`/`body_names` from the npz and
assert they match the simulator XML ordering rather than hard-coding
positions. `clip_meta_json.labels` carries the Core label taxonomy
(strike_punch/strike_kick/stance_guard/footwork/walk/run/block/dodge/
getup/fall/general_misc); `split` is train/val (1 val clip:
cmu_13_18).
