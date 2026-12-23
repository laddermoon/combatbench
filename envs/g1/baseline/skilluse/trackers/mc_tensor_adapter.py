"""MotionChallenge tensor-adapter bridge for CombatBench tracker standard adapters.

This module is deliberately tracker-generic.  Concrete trackers only declare which
pinned MotionChallenge model repository to load; all observation/reference/action
conversion lives here so the 20+ variants share one implementation.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from tracker_base import MotionTrackerAdapter, ReferenceSpec

SCOUT_ROOT = Path(os.environ.get('TRACKER_SCOUT_ROOT', '/data1/dev/tracker_scout'))
MC_CORE_SRC = Path(os.environ.get('MOTION_CHALLENGE_CORE_SRC', str(SCOUT_ROOT / 'MotionChallenge-Core-py311/src')))
MC_CACHE = Path(os.environ.get('MOTION_CHALLENGE_CACHE', str(SCOUT_ROOT / 'mc_cache')))
MATERIALS_MANIFEST = Path(os.environ.get(
    'TRACKER_MATERIALS_MANIFEST', str(SCOUT_ROOT / 'evidence/materials_complete_manifest.json')))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024 * 16), b''):
            h.update(block)
    return h.hexdigest()


def ensure_mc_core():
    src = str(MC_CORE_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def load_hash_index(manifest: Path = MATERIALS_MANIFEST) -> dict[str, Path]:
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text())
    root = Path(data['root'])
    return {row['sha256']: root / row['path'] for row in data['files']}


def purge_model_modules(root: Path):
    """Remove same-named top-level model modules before loading a different model repo.

    MotionChallenge repos frequently use generic module names (tensor_adapter.py,
    torch_policy.py, convert_weights.py).  Existing instantiated adapter objects keep
    references to their own module globals, so dropping these sys.modules entries is
    safe and prevents silent cross-tracker module reuse in one Python process.
    """
    for path in root.glob('*.py'):
        sys.modules.pop(path.stem, None)


def load_module_isolated(path: Path, unique_name: str, extra_path: Path):
    purge_model_modules(extra_path)
    # Some pinned repos vendor the upstream tracker as a source tree rather than
    # a Python package dependency (currently HoloMotion v1.5).
    extra_paths = [extra_path]
    vendor_holo = extra_path / 'vendor/HoloMotion'
    if vendor_holo.exists():
        extra_paths.insert(0, vendor_holo)
    inserted = []
    try:
        for item in reversed(extra_paths):
            sys.path.insert(0, str(item))
            inserted.append(str(item))
        spec = importlib.util.spec_from_file_location(unique_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for item in inserted:
            try:
                sys.path.remove(item)
            except ValueError:
                pass


def prepare_mc_weights(root: Path, runtime: dict, device: str, checkpoint: str | None = None) -> Path:
    """Return the converted weight directory, preparing it offline from local materials if needed."""
    ensure_mc_core()
    from motion_challenge.runtime.mjwarp_entrypoint import converted_weights, original_artifact, prepared_checkpoint

    expected = runtime['weights_sha256']
    hash_index = load_hash_index()
    if checkpoint:
        source = Path(checkpoint).expanduser().resolve()
        if sha256_file(source) != expected:
            raise ValueError(f'{root.name}: checkpoint checksum mismatch: {source}')
    elif expected in hash_index:
        source = hash_index[expected].resolve()
    else:
        destination = MC_CACHE / 'original' / expected / Path(runtime['weights']).name
        if runtime.get('prepare_checkpoint'):
            source = prepared_checkpoint(root, runtime, destination, MC_CACHE, True)
        else:
            source = original_artifact(destination, expected, runtime.get('weights_url'), True)

    artifacts = {}
    for name, item in runtime.get('artifacts', {}).items():
        if item['sha256'] in hash_index:
            artifacts[name] = hash_index[item['sha256']].resolve()
        else:
            artifacts[name] = original_artifact(
                MC_CACHE / 'original' / item['sha256'] / Path(item['path']).name,
                item['sha256'], item.get('url'), True,
            )

    purge_model_modules(root)
    # MotionChallenge's converter prepends the model root to sys.path and does not
    # remove it.  Restore the path so sequential adapter construction cannot leak
    # one tracker repo into another tracker's module resolution.
    old_path = list(sys.path)
    try:
        return converted_weights(root, runtime, source, artifacts, MC_CACHE, device)
    finally:
        sys.path[:] = old_path


def _quat_apply_wxyz(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_inv_wxyz(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def reference_offsets(runtime: dict) -> tuple[int, ...]:
    """Convert MotionChallenge reference seconds/steps to integer 50fps library frames."""
    if runtime.get('reference_steps') is not None:
        return tuple(int(x) for x in runtime['reference_steps'])
    dt = float(runtime['control_period_s'])
    if abs(dt - 0.02) > 1e-9:
        raise ValueError(f'MotionChallenge control period {dt} is not 50Hz')
    out = []
    for seconds in runtime['reference_offsets_s']:
        frames = float(seconds) / dt
        if abs(frames - round(frames)) > 1e-7:
            raise ValueError(f'non-integer 50fps reference offset: {seconds}s')
        out.append(int(round(frames)))
    return tuple(out)


class _VirtualStreamClock:
    """Tracker-local virtual reference-stream clock.

    The stream has no clip endpoint semantics: every successful act() advances the
    virtual sample index by one control frame, even if consecutive reference frames
    are identical.  Times are constructed from integer sample indices rather than
    by adding a floating-point base plus offsets, so overlapping future/current
    samples have bitwise-identical float64 keys.
    """

    def __init__(self, num_envs: int, offsets_frames: tuple[int, ...], control_dt_s: float, device: str):
        self.control_dt_s = float(control_dt_s)
        self.offsets = torch.as_tensor(tuple(offsets_frames), dtype=torch.long, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, env_ids: torch.Tensor):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.steps.device)
        self.steps[env_ids] = 0

    def state_time(self) -> torch.Tensor:
        return self.steps.to(torch.float64) * self.control_dt_s

    def reference_times(self) -> torch.Tensor:
        sample_index = self.steps[:, None] + self.offsets[None, :]
        return sample_index.to(torch.float64) * self.control_dt_s

    def advance(self):
        self.steps += 1


class MotionChallengeTensorAdapter(MotionTrackerAdapter):
    """Base class for trackers already parity-packaged as MotionChallenge tensor adapters.

    Subclasses only set ``mc_repo``.  The wrapped tensor adapter receives exactly the
    same privileged-free state/reference contract as in MotionChallenge.  Its absolute
    joint target output is then converted to CombatBench canonical normalized action.
    """

    mc_repo: str = ''
    trainable = False  # 默认 eval-only;性能实测后可对轻量模型改标 trainable

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        if not self.mc_repo:
            raise ValueError(f'{type(self).__name__}: mc_repo not configured')
        root = Path(os.environ.get(f'MC_ROOT_{self.name.upper().replace("-", "_")}',
                                   str(SCOUT_ROOT / 'repos' / self.mc_repo))).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f'{self.name}: MotionChallenge repo missing: {root}')
        self.mc_root = root
        self.runtime = json.loads((root / 'runtime.mjwarp.json').read_text())
        self.ref_spec = ReferenceSpec(offsets=reference_offsets(self.runtime))
        self.control_dt_s = float(self.runtime['control_period_s'])
        if abs(self.control_dt_s - 0.02) > 1e-9:
            raise ValueError(f'{self.name}: virtual stream requires 50Hz control, got {self.control_dt_s}')
        self._stream_clocks = [
            _VirtualStreamClock(num_envs, self.ref_spec.offsets, self.control_dt_s, device)
            for _ in range(2)
        ]
        self.weights_dir = prepare_mc_weights(root, self.runtime, device, checkpoint)

        module_name, cls_name = self.runtime['tensor_entrypoint'].split(':')
        module_path = root / (module_name.replace('.', '/') + '.py')
        module = load_module_isolated(module_path, f'cbmc_{self.name.replace("-", "_")}_{module_name.replace(".", "_")}', root)
        cls = getattr(module, cls_name)
        # One independent controller batch per combat robot.  They share no mutable
        # history, so resetting robot_a cannot contaminate robot_b.
        self.impls = [
            cls(root, self.runtime, tuple(action_spec.joint_names_entity), num_envs, device, self.weights_dir)
            for _ in range(2)
        ]
        self._ref_perm = self.joint_perm(action_spec.joint_names_library, action_spec.joint_names_entity)

    def reset(self, env_ids, rb=None):
        super().reset(env_ids, rb)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        if rb is None:
            for clock in self._stream_clocks:
                clock.reset(env_ids)
        else:
            self._stream_clocks[rb].reset(env_ids)
        with torch.inference_mode():
            if rb is None:
                for impl in self.impls:
                    impl.reset(env_ids)
            else:
                self.impls[rb].reset(env_ids)

    def _state_packet(self, entity, rb):
        data = entity.data
        quat_xyzw = data.root_link_quat_w[:, [1, 2, 3, 0]]
        return SimpleNamespace(
            joint_names=tuple(self.action_spec.joint_names_entity),
            time_s=self._stream_clocks[rb].state_time(),
            joint_position_rad=data.joint_pos,
            joint_velocity_rad_s=data.joint_vel,
            root_orientation_xyzw=quat_xyzw,
            root_angular_velocity_world_rad_s=data.root_link_ang_vel_w,
        )

    def _local_com_offsets(self, entity, body_names):
        """Infer constant link-local COM offsets from live mjlab entity data.

        The AMASS npz metadata declares body velocities as COM velocities, whereas
        MotionChallenge reference packets use root/link-origin velocities.  mjlab
        exposes both live quantities, so we recover the constant offsets once and
        use them to convert reference velocities exactly.
        """
        if getattr(self, '_com_local', None) is not None and self._com_names == tuple(body_names):
            return self._com_local
        offsets = []
        for name in body_names:
            idx = list(entity.body_names).index(name)
            off_w = entity.data.body_com_pos_w[:, idx] - entity.data.body_link_pos_w[:, idx]
            local = _quat_apply_wxyz(_quat_inv_wxyz(entity.data.body_link_quat_w[:, idx]), off_w)
            offsets.append(local.mean(dim=0))
        self._com_names = tuple(body_names)
        self._com_local = torch.stack(offsets).to(self.device)
        return self._com_local

    def _reference_packet(self, window, entity, rb):
        ref = self.anchored_frames(window)
        root = list(window.body_names).index('pelvis')
        pos = ref['body_pos_w'][:, :, root]
        root_quat_wxyz = ref['body_quat_w'][:, :, root]
        quat_xyzw = root_quat_wxyz[..., [1, 2, 3, 0]]
        com_lin = ref['body_lin_vel_w'][:, :, root]
        ang = ref['body_ang_vel_w'][:, :, root]
        offsets = self._local_com_offsets(entity, window.body_names)
        com_offset_w = _quat_apply_wxyz(root_quat_wxyz, offsets[root].view(1, 1, 3))
        # v_com = v_link + omega x (p_com - p_link)
        lin = com_lin - torch.cross(ang, com_offset_w, dim=-1)
        jp = ref['joint_pos'][:, :, self._ref_perm]
        jv = ref['joint_vel'][:, :, self._ref_perm]
        times = self._stream_clocks[rb].reference_times()
        if times.shape[0] != pos.shape[0]:
            raise RuntimeError(f'{self.name}: virtual stream batch {times.shape[0]} != reference batch {pos.shape[0]}')
        return SimpleNamespace(
            requested_time_s=times,
            source_time_s=times.clone(),
            joint_position_rad=jp,
            root_position_world_m=pos,
            root_orientation_xyzw=quat_xyzw,
            joint_velocity_rad_s=jv,
            root_linear_velocity_world_m_s=lin,
            root_angular_velocity_world_rad_s=ang,
        )

    def act(self, entity, window, rb):
        impl = self.impls[rb]
        commands = impl.act(self._state_packet(entity, rb), self._reference_packet(window, entity, rb))
        q_des = commands[:, 0].to(dtype=torch.float32)
        action = self.to_canonical(q_des)
        self._stream_clocks[rb].advance()
        return action
