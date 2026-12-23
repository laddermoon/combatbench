# RoboStriker G1 Motion Data Assets

This directory is the canonical home for the **Isaac/PhysX → MJLab/MJCF motion conversion pipeline** and the resulting local data assets.

It contains two different kinds of assets:

1. **Technical assets** — conversion/rendering/validation scripts and documentation. These are small, reusable, and should be committed to git.
2. **Data assets** — converted npz clips, rendered mp4 videos, manifests, and validation artifacts. These are large/local experiment data and **must not enter git**.

The local `.gitignore` intentionally excludes:

```text
motions_mjcf/
videos/
validation/
cache/
```

## Data conversion semantics

Source data:

```text
/data1/dev/robostriker/data/motions_gdrive/motions/boxing_20251226
```

The source npz files are Isaac/PhysX articulation-order arrays, not MJCF-order arrays. The conversion performs **channel reordering only**:

- no mirroring;
- no resampling;
- no filtering/smoothing;
- no coordinate-frame conversion;
- no quaternion-order conversion.

Output schema: `mjlab_motion_npz_v2`

Required arrays:

| key | shape | meaning |
|---|---|---|
| `fps` | `(1,)` | motion fps, currently 50 |
| `joint_pos` | `(T,29)` | joint positions, MJCF/XML order |
| `joint_vel` | `(T,29)` | joint velocities, MJCF/XML order |
| `body_pos_w` | `(T,30,3)` | body link-frame positions in world, MJCF/XML body order |
| `body_quat_w` | `(T,30,4)` | body orientations in world, wxyz, MJCF/XML body order |
| `body_lin_vel_w` | `(T,30,3)` | body COM linear velocity in world |
| `body_ang_vel_w` | `(T,30,3)` | body COM angular velocity in world |
| `joint_names` | `(29,)` | self-describing MJCF joint order |
| `body_names` | `(30,)` | self-describing MJCF body order |

Important velocity note: the original Isaac arrays correspond closely to **center-of-mass body velocities**, not link-origin velocities. Downstream tracking rewards should therefore compare against MJLab `body_com_lin_vel_w` / `body_com_ang_vel_w` semantics.

## Velocity contract

RoboStriker/Isaac-lineage files retain their source body-COM velocity arrays
and are marked `velocity_provenance=external_body_com_semantics_validated_v1`.
They were not numerically converted during the 2026-12-24 v2 migration. See
`../MOTION_NPZ_V2.md` for the schema rules and validation evidence.

## Generated local data assets

Converted MJCF-order clips:

```text
motions_mjcf/boxing_20251226/*.npz
motions_mjcf/boxing_20251226_manifest.json
```

Reference-motion videos:

```text
videos/boxing_20251226/*.mp4
videos/boxing_20251226/render_manifest.json
```

Validation artifacts:

```text
validation/asset_validation.json
validation/sample_montage.png
```

Current validated asset summary:

- 86 clips = 43 original + 43 upstream-provided mirror clips
- 88,312 total frames
- 1,766.24 seconds = about 29.44 minutes
- fps = 50
- 86 rendered videos, one per clip
- validation passed with no hash mismatch, no zero-size video, and no frame-count mismatch

## Commands

Run from `envs/g1` unless otherwise noted.

### 1. Convert Isaac-order npz to MJCF-order npz

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python \
  baseline/data/robostriker/scripts/convert_isaac_npz_to_mjlab.py
```

The script validates exact roundtrip equality for every reordered array and writes a manifest containing shapes, durations, and SHA256 hashes.

### 2. Render every converted clip

```bash
cd /data1/mono/things/combatbench/envs/g1
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=4 PYTHONPATH=$PWD .venv/bin/python \
  baseline/data/robostriker/scripts/render_reference_clips.py --workers 6
```

The renderer kinematically sets:

```text
floating-base pos/quat <- pelvis body_pos_w/body_quat_w
qpos joints             <- joint_pos
```

and calls `mj_forward` for each frame. These are reference-motion visualization videos, not physics-control rollout videos.

### 3. Validate data and videos

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python \
  baseline/data/robostriker/scripts/validate_motion_assets.py
```

Expected key output:

```json
"all_checks_passed": true
```

## Downstream use

Current Stage1 training still reads the original Isaac-order npz files and performs the same reorder in memory inside `mjlab_robostriker.motion`. The converted dataset here is intentionally independent and self-describing so future MJLab loaders, visualization tools, retargeting pipelines, or external consumers can use MJCF-order data directly without knowing Isaac ordering details.

If a future training loader switches to this dataset, it should read `joint_names`/`body_names` from the npz and assert they match the simulator XML ordering rather than relying on hard-coded positional assumptions.
