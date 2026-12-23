"""Shared mjlab motion npz schema and velocity-semantics contract."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

SCHEMA_V1 = 'mjlab_motion_npz_v1'
SCHEMA_V2 = 'mjlab_motion_npz_v2'
LINVEL_BODY_COM = 'body_com_lin_vel_w'
ANGVEL_BODY_COM = 'body_com_ang_vel_w'
PROVENANCE_GENERATED_V2 = 'generated_body_com_direct_v2'
PROVENANCE_CORRECTED_CVEL_V1 = 'corrected_from_mujoco_cvel_cframe_v1'
PROVENANCE_EXTERNAL_VALIDATED_V1 = 'external_body_com_semantics_validated_v1'
VALID_VELOCITY_PROVENANCE = {
    PROVENANCE_GENERATED_V2,
    PROVENANCE_CORRECTED_CVEL_V1,
    PROVENANCE_EXTERNAL_VALIDATED_V1,
}

MOTION_REQUIRED_KEYS = (
    'fps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
    'body_lin_vel_w', 'body_ang_vel_w', 'joint_names', 'body_names',
)
DEFAULT_G1_XML = (Path(__file__).resolve().parent / '.venv' / 'lib' / 'python3.11' /
                  'site-packages' / 'mjlab' / 'asset_zoo' / 'robots' / 'unitree_g1' / 'xmls' / 'g1.xml')


class MotionNpzContractError(ValueError):
    pass


def np_scalar(arr, default=''):
    try:
        value = np.asarray(arr)
        if value.shape == ():
            return str(value.item())
        if value.size == 1:
            return str(value.reshape(-1)[0])
    except Exception:
        pass
    return default


def is_motion_npz(z) -> bool:
    keys = getattr(z, 'files', None)
    if keys is None:
        try:
            keys = z.keys()
        except Exception:
            return False
    return all(k in keys for k in MOTION_REQUIRED_KEYS)


def has_mjlab_motion_schema(z) -> bool:
    return is_motion_npz(z) and ('schema_version' in z or 'linear_velocity_semantics' in z)


def validate_mjlab_motion_npz(z, path='<?>') -> bool:
    """Validate schema-bearing mjlab motion npz; unversioned foreign motion data is out of scope."""
    if not has_mjlab_motion_schema(z):
        return False
    schema = np_scalar(z['schema_version']) if 'schema_version' in z else ''
    if schema != SCHEMA_V2:
        if schema == SCHEMA_V1:
            raise MotionNpzContractError(
                f'{path}: legacy {SCHEMA_V1} motion data is forbidden because its linear velocity '
                f'may be raw MuJoCo cvel despite claiming {LINVEL_BODY_COM}; migrate it to {SCHEMA_V2}')
        raise MotionNpzContractError(f'{path}: unsupported motion schema_version {schema!r}; expected {SCHEMA_V2}')
    linsem = np_scalar(z['linear_velocity_semantics']) if 'linear_velocity_semantics' in z else ''
    if linsem != LINVEL_BODY_COM:
        raise MotionNpzContractError(f'{path}: linear_velocity_semantics {linsem!r} != {LINVEL_BODY_COM!r}')
    angsem = np_scalar(z['angular_velocity_semantics']) if 'angular_velocity_semantics' in z else ''
    if angsem != ANGVEL_BODY_COM:
        raise MotionNpzContractError(f'{path}: angular_velocity_semantics {angsem!r} != {ANGVEL_BODY_COM!r}')
    provenance = np_scalar(z['velocity_provenance']) if 'velocity_provenance' in z else ''
    if provenance not in VALID_VELOCITY_PROVENANCE:
        raise MotionNpzContractError(
            f'{path}: missing/unknown velocity_provenance {provenance!r}; expected one of {sorted(VALID_VELOCITY_PROVENANCE)}')
    return True


def load_npz_validated(path, *args, **kwargs):
    z = np.load(path, *args, **kwargs)
    validate_mjlab_motion_npz(z, str(path))
    return z


@lru_cache(maxsize=8)
def _g1_model(model_xml: str):
    return mujoco.MjModel.from_xml_path(model_xml)


@lru_cache(maxsize=32)
def _body_metadata(model_xml: str, body_names: tuple[str, ...]):
    model = _g1_model(model_xml)
    expected = {model.body(i).name for i in range(1, model.nbody)}
    actual = set(body_names)
    if actual != expected or len(body_names) != len(expected):
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise MotionNpzContractError(
            f'body_names must exactly cover the full G1 non-world body set; missing={missing}, extra={extra}')
    ids = np.array([model.body(name).id for name in body_names], dtype=np.int64)
    mass = model.body_mass[ids].astype(np.float64)
    ipos = model.body_ipos[ids].astype(np.float64)
    if np.any(mass <= 0):
        raise MotionNpzContractError('G1 body mass must be positive for subtree COM reconstruction')
    return ids, mass, ipos


def quat_apply_wxyz(q, v):
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    qv = q[..., 1:]
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def body_com_positions(body_pos_w, body_quat_w, body_names, model_xml=DEFAULT_G1_XML):
    """Reconstruct per-body COM positions from link-origin positions/orientations."""
    names = tuple(str(x) for x in body_names)
    _, _, ipos = _body_metadata(str(model_xml), names)
    pos = np.asarray(body_pos_w, dtype=np.float64)
    quat = np.asarray(body_quat_w, dtype=np.float64)
    return pos + quat_apply_wxyz(quat, np.broadcast_to(ipos, pos.shape))


def subtree_com_positions(body_com_pos, body_names, model_xml=DEFAULT_G1_XML):
    """Mass-weighted whole-robot subtree COM for each frame."""
    names = tuple(str(x) for x in body_names)
    _, mass, _ = _body_metadata(str(model_xml), names)
    com = np.asarray(body_com_pos, dtype=np.float64)
    weights = mass.reshape((1,) * (com.ndim - 2) + (-1, 1))
    return (com * weights).sum(axis=-2) / mass.sum()


def convert_cvel_to_body_com(body_pos_w, body_quat_w, cvel_lin, cvel_ang,
                             body_names, model_xml=DEFAULT_G1_XML):
    """Convert raw MuJoCo cvel linear parts to true per-body COM linear velocities.

    MuJoCo cvel is a c-frame spatial velocity whose reference point is the whole
    kinematic subtree COM.  For any world point p:
        v(p) = cvel_lin - omega x (subtree_com_root - p)
    """
    names = tuple(str(x) for x in body_names)
    com = body_com_positions(body_pos_w, body_quat_w, names, model_xml)
    subtree = subtree_com_positions(com, names, model_xml)
    lin = np.asarray(cvel_lin, dtype=np.float64)
    ang = np.asarray(cvel_ang, dtype=np.float64)
    return lin - np.cross(ang, subtree[..., None, :] - com)


def body_com_finite_difference_metrics(body_pos_w, body_quat_w, body_lin_vel_w,
                                       body_names, fps: float, model_xml=DEFAULT_G1_XML):
    """Approximate independent consistency metric against finite differences of COM positions."""
    com = body_com_positions(body_pos_w, body_quat_w, body_names, model_xml)
    fd = np.zeros_like(com)
    fd[1:-1] = (com[2:] - com[:-2]) * float(fps) / 2.0
    fd[0] = (com[1] - com[0]) * float(fps)
    fd[-1] = (com[-1] - com[-2]) * float(fps)
    err = np.linalg.norm(np.asarray(body_lin_vel_w, dtype=np.float64) - fd, axis=-1)
    interior = err[1:-1] if len(err) > 2 else err
    return {
        'mean': float(interior.mean()),
        'p95': float(np.percentile(interior, 95)),
        'max': float(interior.max()),
        'root_mean': float(interior[:, 0].mean()),
        'root_max': float(interior[:, 0].max()),
    }
