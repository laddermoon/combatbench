#!/usr/bin/env python3
"""Verify v1 backup -> active v2 migration invariants."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

G1_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(G1_ROOT))
from motion_npz_contract import (  # noqa: E402
    PROVENANCE_CORRECTED_CVEL_V1,
    PROVENANCE_EXTERNAL_VALIDATED_V1,
    SCHEMA_V2,
    validate_mjlab_motion_npz,
)

INVARIANT_KEYS = (
    'fps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_ang_vel_w',
    'joint_names', 'body_names', 'quaternion_order', 'angular_velocity_semantics',
    'linear_velocity_semantics', 'source_file', 'source_ordering_convention',
    'ordering_convention', 'clip_meta_json',
)


def verify_one(task):
    active_s, backup_s = task
    active = Path(active_s)
    backup = Path(backup_s)
    row = {'path': active_s, 'status': 'ok'}
    try:
        with np.load(backup, allow_pickle=False) as old, np.load(active, allow_pickle=False) as new:
            validate_mjlab_motion_npz(new, active_s)
            if str(new['schema_version'].item()) != SCHEMA_V2:
                raise ValueError('active schema is not v2')
            provenance = str(new['velocity_provenance'].item())
            old_keys = set(old.files)
            for key in INVARIANT_KEYS:
                if key in old_keys and not np.array_equal(old[key], new[key]):
                    raise ValueError(f'invariant changed: {key}')
            if provenance == PROVENANCE_EXTERNAL_VALIDATED_V1:
                if not np.array_equal(old['body_lin_vel_w'], new['body_lin_vel_w']):
                    raise ValueError('external body-com clip linear velocity changed during metadata-only migration')
            elif provenance == PROVENANCE_CORRECTED_CVEL_V1:
                if old['body_lin_vel_w'].shape != new['body_lin_vel_w'].shape:
                    raise ValueError('corrected body_lin_vel_w shape changed')
                correction = np.linalg.norm(new['body_lin_vel_w'].astype(np.float64) - old['body_lin_vel_w'], axis=-1)
                row['correction_mean'] = float(correction.mean())
                row['correction_root_mean'] = float(correction[:, 0].mean())
                row['correction_max'] = float(correction.max())
            else:
                raise ValueError(f'unexpected provenance {provenance}')
            unexpected = (set(old.files) - set(new.files)) - {'velocity_migration_json'}
            if unexpected:
                raise ValueError(f'keys missing after migration: {sorted(unexpected)}')
        return row
    except Exception as e:
        row['status'] = 'failed'
        row['error'] = f'{type(e).__name__}: {e}'
        return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    tasks = [(r['path'], r['backup']) for r in manifest['rows'] if r['status'] == 'migrated']
    if args.limit:
        tasks = tasks[:args.limit]
    rows = []
    with mp.Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(verify_one, tasks, chunksize=1), 1):
            rows.append(row)
            if i % 1000 == 0 or i == len(tasks):
                print(f'[{i}/{len(tasks)}] failed={sum(r["status"] != "ok" for r in rows)}', flush=True)
    failed = [r for r in rows if r['status'] != 'ok']
    corrected = [r for r in rows if 'correction_mean' in r]
    summary = {
        'checked': len(rows),
        'failed': len(failed),
        'corrected_clips': len(corrected),
        'correction_mean_mean': float(np.mean([r['correction_mean'] for r in corrected])) if corrected else 0.0,
        'correction_root_mean_mean': float(np.mean([r['correction_root_mean'] for r in corrected])) if corrected else 0.0,
        'correction_max_max': float(max(r['correction_max'] for r in corrected)) if corrected else 0.0,
    }
    args.out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))
    print('wrote', args.out)
    if failed:
        for row in failed[:10]:
            print(row['path'], row.get('error'))
        raise SystemExit(2)


if __name__ == '__main__':
    main()
