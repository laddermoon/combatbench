"""League 代际同步与 checkpoint 工具。"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch


def version_path(sync_dir: str | Path, seat: int, gen: int) -> Path:
    return Path(sync_dir) / f'gen{int(gen):02d}' / f'seat{int(seat):02d}.pt'


def write_version_snapshot(sync_dir: str | Path, seat: int, gen: int,
                           actor_state: dict, legal_indices, role: str, metadata: dict | None = None) -> Path:
    """原子写 sync/genXX/seatXX.pt。内容为方案约定的版本快照。"""
    path = version_path(sync_dir, seat, gen)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    payload = {
        'actor': actor_state,
        'legal_indices': list(legal_indices),
        'role': role,
        'gen': int(gen),
        'seat': int(seat),
    }
    if metadata:
        payload.update(metadata)
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def wait_barrier(sync_dir: str | Path, gen: int, seats,
                 timeout_s: float = 1800.0, interval_s: float = 2.0) -> None:
    """等待 sync/genXX 下 seats(显式席位列表;int 则兼容为 range)的 seat 文件齐全;ABORT 或超时立即失败。"""
    sync_dir = Path(sync_dir)
    abort = sync_dir / 'ABORT'
    t0 = time.time()
    if isinstance(seats, int):
        seats = range(seats)
    seats = [int(s) for s in seats]
    expected = [version_path(sync_dir, seat, gen) for seat in seats]
    while True:
        if abort.exists():
            raise RuntimeError(f'league sync ABORT 存在,Gen {gen} barrier 退出: {abort}')
        missing = [p for p in expected if not p.exists()]
        if not missing:
            return
        if time.time() - t0 > timeout_s:
            names = [str(p) for p in missing]
            raise TimeoutError(f'Gen {gen} barrier 超时({timeout_s}s),缺 {len(missing)} 个席位: {names}')
        time.sleep(interval_s)


def save_league_checkpoint(runner, path: str | Path, infos: dict) -> None:
    """按 OnPolicyRunner.save 的内容保存完整训练状态,并附加 league infos/ledger。"""
    saved_dict = runner.alg.save()
    saved_dict['iter'] = runner.current_learning_iteration
    saved_dict['infos'] = infos
    if 'ledger' in infos:
        saved_dict['ledger'] = infos['ledger']
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(saved_dict, tmp)
    os.replace(tmp, path)


def load_league_checkpoint(runner, path: str | Path, device: str) -> dict:
    """恢复 runner 完整训练状态,返回原始 checkpoint blob(调用方恢复 ledger)。"""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    runner.load(str(path), map_location=device)
    return blob
