# `mjlab_motion_npz_v2` velocity contract

## Purpose

`mjlab_motion_npz_v2` is the only accepted schema for schema-bearing G1 motion
npz files under `envs/g1/baseline`. It exists because legacy
`mjlab_motion_npz_v1` AMASS-derived files declared
`linear_velocity_semantics=body_com_lin_vel_w` but actually stored raw MuJoCo
`mjData.cvel[:, 3:6]`.

Raw `cvel` is a c-frame spatial velocity whose reference point is the whole
kinematic-chain subtree COM. It is neither a single body's COM velocity nor a
link-origin velocity. Therefore v1 files are rejected rather than silently
reinterpreted.

## Required semantics

For every frame `t` and body `b`:

```text
body_lin_vel_w[t,b] = world-frame linear velocity of that body's own COM
body_ang_vel_w[t,b] = world-frame angular velocity of that rigid body
```

The angular velocity is reference-point independent for a rigid body, so its
semantics are unchanged. Linear velocity must obey:

```text
linear_velocity_semantics  = body_com_lin_vel_w
angular_velocity_semantics = body_com_ang_vel_w
schema_version             = mjlab_motion_npz_v2
velocity_provenance        = one of:
  corrected_from_mujoco_cvel_cframe_v1
  generated_body_com_direct_v2
  external_body_com_semantics_validated_v1
```

Loaders must reject `mjlab_motion_npz_v1`, unknown schemas, missing/unknown
velocity provenance, or mismatched velocity semantics. Unversioned foreign
formats such as vendor LAFAN test data are outside this contract; they do not
claim mjlab schema metadata.

## Correct cvel conversion

MuJoCo/mjlab's cvel relation is:

```text
v(p) = cvel_lin - omega x (subtree_com_root - p)
```

where `subtree_com_root` is the whole-robot subtree COM, not each body's own
subtree COM. Hence the migration used:

```text
body_com_vel[b]
  = cvel_lin[b] - omega[b] x (subtree_com_root - body_com_pos[b])
body_com_pos[b]
  = body_pos_w[b] + R(body_quat_w[b]) @ body_ipos[b]
```

`body_ipos` and masses come from the exact mjlab G1 XML. The conversion is
implemented once in `envs/g1/motion_npz_contract.py` and is algebraically
tested against `mj_jacBodyCom @ qvel` for all bodies.

## Migration of 2026-12-24

All schema-bearing motion npz files under `envs/g1/baseline` were migrated in
place while preserving their original filenames. The original v1 bytes were
moved to:

```text
/data1/dev/motion_npz_v1_backup_combatbench_baseline_20261224_011425/
```

The backup preserves paths relative to `envs/g1/baseline`. Migration manifest:

```text
/data1/dev/motion_npz_v1_backup_combatbench_baseline_20261224_011425_manifest.json
```

Verification result:

```text
/data1/dev/motion_npz_v2_migration_verify.json
```

Summary:

- 37,155 files migrated and verified;
- 36,826 AMASS-lineage files converted from raw cvel to true body-COM velocity;
- 329 RoboStriker/Isaac-lineage files were metadata-stamped as externally
  validated body-COM data, with all motion arrays bitwise unchanged;
- zero migration or invariant-verification failures.

For AMASS-lineage files every array other than `body_lin_vel_w` and schema /
provenance metadata is invariant. For RoboStriker-lineage files even
`body_lin_vel_w` is invariant.

## Generation rules

New AMASS generation scripts (`build_mjlab_npz.py`, `build_full.py`) compute
body-COM velocity directly during FK using the formula above and write:
`velocity_provenance=generated_body_com_direct_v2`.

Derived clipping, padding, mirroring, cropping, and time-scaling scripts may
transform time series, but must propagate `schema_version` and
`velocity_provenance` unchanged. Scaling all linear/angular velocities by the
same time scale is valid because the cvel-to-COM transform is linear and
frame-local.

## Practical notes

- Evaluator-produced reference npz files propagate the input clip's velocity
  provenance.
- Evaluator-produced tracked rollout npz files use
  `generated_body_com_direct_v2` because their velocities are read back from
  mjlab `body_com_*` state.
- Reusing old eval metrics across this migration is forbidden. The evaluator
  cache key includes the input clip SHA256, so same-name v1 results cannot be
  silently reused for v2 clips.
