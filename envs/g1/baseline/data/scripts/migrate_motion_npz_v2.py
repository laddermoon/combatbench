#!/usr/bin/env python3
"""Backup and migrate schema-bearing mjlab motion npz files to velocity-contract v2."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

G1_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(G1_ROOT))
from motion_npz_contract import (  # noqa: E402
    PROVENANCE_CORRECTED_CVEL_V1,
    PROVENANCE_EXTERNAL_VALIDATED_V1,
    SCHEMA_V1,
    SCHEMA_V2,
    MotionNpzContractError,
    convert_cvel_to_body_com,
    np_scalar,
    validate_mjlab_motion_npz,
)

BASELINE = G1_ROOT / 'baseline'
MIGRATION_TOOL_VERSION = 'motion_npz_v2_migration_20261219_v1'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def move_file_preserve(src: Path, dst: Path):
    try:
        os.rename(src, dst)
    except OSError as e:
        if e.errno != 18:  # EXDEV: fall back to verified copy + remove
            raise
        shutil.copy2(src, dst)
        if sha256_file(src) != sha256_file(dst):
            raise RuntimeError(f'verified backup copy failed: {src} -> {dst}')
        src.unlink()


def scalar(z, key):
    return np_scalar(z[key]) if key in z else ''


def is_motion_v1(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            required = {'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w',
                        'body_ang_vel_w', 'joint_names', 'body_names', 'schema_version'}
            return required.issubset(z.files) and scalar(z, 'schema_version') == SCHEMA_V1
    except Exception:
        return False


def is_motion_v2(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return 'schema_version' in z and scalar(z, 'schema_version') == SCHEMA_V2
    except Exception:
        return False


def scan_v1(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob('*.npz') if '__pycache__' not in str(p) and is_motion_v1(p))


def lineage(z, path: Path) -> str:
    source_ordering = scalar(z, 'source_ordering_convention').lower()
    source_file = scalar(z, 'source_file')
    meta = scalar(z, 'clip_meta_json')
    name = path.name
    if 'isaac' in source_ordering or 'kangning' in name or 'kangning' in source_file:
        return 'external_body_com'
    if 'src_amass' in meta or source_file.startswith(('ACCAD/', 'CMU/')) or '/amass' in str(path):
        return 'amass_raw_cvel'
    # All currently inventoried skilluse AMASS derivatives retain either src_amass or
    # an AMASS-like source_file.  Anything else is ambiguous and must fail loudly.
    raise MotionNpzContractError(f'{path}: cannot determine velocity lineage; refusing to migrate')


def migrate_one(task):
    src_s, backup_root_s, run_id = task
    src = Path(src_s)
    backup_root = Path(backup_root_s)
    rel = src.relative_to(BASELINE)
    backup = backup_root / rel
    result = {'path': str(src), 'backup': str(backup), 'status': 'failed'}
    try:
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists() and src.exists() and is_motion_v1(src):
            raise RuntimeError(f'both source and backup exist for unmigrated file: {src}')
        if not backup.exists():
            input_hash_before_move = sha256_file(src)
            move_file_preserve(src, backup)
        else:
            input_hash_before_move = sha256_file(backup)
        result['input_sha256'] = input_hash_before_move

        with np.load(backup, allow_pickle=False) as z:
            kind = lineage(z, src)
            out = {k: z[k] for k in z.files}
            body_names = [str(x) for x in z['body_names'].tolist()]
            if kind == 'amass_raw_cvel':
                corrected = convert_cvel_to_body_com(
                    z['body_pos_w'], z['body_quat_w'], z['body_lin_vel_w'], z['body_ang_vel_w'], body_names)
                correction = np.linalg.norm(corrected - z['body_lin_vel_w'], axis=-1)
                out['body_lin_vel_w'] = corrected.astype(np.float32)
                provenance = PROVENANCE_CORRECTED_CVEL_V1
                result['correction_norm'] = {
                    'mean': float(correction.mean()), 'p95': float(np.percentile(correction, 95)),
                    'max': float(correction.max()), 'root_mean': float(correction[:, 0].mean()),
                    'root_max': float(correction[:, 0].max()),
                }
            elif kind == 'external_body_com':
                provenance = PROVENANCE_EXTERNAL_VALIDATED_V1
            else:
                raise AssertionError(kind)
            migration_meta = {
                'tool': MIGRATION_TOOL_VERSION,
                'run_id': run_id,
                'lineage': kind,
                'backup_sha256': input_hash_before_move,
            }
            out['schema_version'] = np.asarray(SCHEMA_V2)
            out['velocity_provenance'] = np.asarray(provenance)
            out['velocity_migration_json'] = np.asarray(json.dumps(migration_meta, sort_keys=True))
            frames = int(z['joint_pos'].shape[0])
            result['lineage'] = kind
            result['frames'] = frames

        tmp = src.with_name(src.name + f'.tmp-{os.getpid()}')
        try:
            with tmp.open('wb') as f:
                np.savez_compressed(f, **out)
            # Metadata contract check before replacing the active path.
            with np.load(tmp, allow_pickle=False) as check:
                validate_mjlab_motion_npz(check, str(tmp))
                for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_ang_vel_w'):
                    if not np.array_equal(check[key], out[key]):
                        raise RuntimeError(f'roundtrip mismatch after write: {key}')
                if not np.array_equal(check['body_lin_vel_w'], out['body_lin_vel_w']):
                    raise RuntimeError('roundtrip mismatch after write: body_lin_vel_w')
            os.replace(tmp, src)
        finally:
            tmp.unlink(missing_ok=True)

        result['output_sha256'] = sha256_file(src)
        result['status'] = 'migrated'
        return result
    except Exception as e:
        result['error'] = f'{type(e).__name__}: {e}'
        # If the active source disappeared because the move succeeded but writing failed,
        # restore the backup byte-for-byte so a failed migration never leaves a missing clip.
        try:
            if backup.exists() and not src.exists():
                move_file_preserve(backup, src)
                result['restore'] = 'backup_restored_to_source'
        except Exception as restore_error:
            result['restore_error'] = f'{type(restore_error).__name__}: {restore_error}'
        return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=BASELINE)
    ap.add_argument('--backup-root', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', default='', help='substring filter for deterministic small migrations/tests')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--manifest', type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    if root != BASELINE and BASELINE not in root.parents:
        raise ValueError(f'--root must be {BASELINE} or one of its children')
    files = scan_v1(root)
    if args.only:
        files = [p for p in files if args.only in str(p)]
    if args.limit:
        files = files[:args.limit]
    print(f'legacy v1 motion files selected: {len(files)}')
    if args.dry_run:
        from collections import Counter
        counts = Counter(str(p.parent) for p in files)
        for parent, count in counts.most_common(30):
            print(f'{count:6d} {parent}')
        return
    if not files:
        return
    run_id = time.strftime('%Y%m%d_%H%M%S')
    tasks = [(str(p), str(args.backup_root), run_id) for p in files]
    started = time.time()
    rows = []
    with mp.Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(migrate_one, tasks, chunksize=1), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(tasks):
                failed = sum(r['status'] != 'migrated' for r in rows)
                print(f'[{i}/{len(files)}] failed={failed} elapsed={time.time()-started:.1f}s', flush=True)
    failed = [r for r in rows if r['status'] != 'migrated']
    manifest = {
        'run_id': run_id,
        'tool': MIGRATION_TOOL_VERSION,
        'root': str(root),
        'backup_root': str(args.backup_root),
        'selected': len(files),
        'migrated': len(rows) - len(failed),
        'failed': len(failed),
        'elapsed_s': time.time() - started,
        'rows': rows,
    }
    out = args.manifest or (args.backup_root / f'migration_manifest_{run_id}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: manifest[k] for k in ('selected', 'migrated', 'failed', 'elapsed_s')}, indent=2))
    print('manifest', out)
    if failed:
        print('first failures:')
        for row in failed[:10]:
            print(row['path'], row.get('error'))
        raise SystemExit(2)


if __name__ == '__main__':
    main()
