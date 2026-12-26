"""冻结池装载:adapter 单元(异构 tracker×技能)与托管靶子——Defender 世界输入。"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def build_actor(num_obs: int, n_actions: int, device: str) -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(num_obs, 512), torch.nn.ELU(),
        torch.nn.Linear(512, 512), torch.nn.ELU(),
        torch.nn.Linear(512, n_actions)).to(device)


def load_actor_ckpt(path: Path, device: str) -> torch.nn.Module:
    ckpt = torch.load(path, weights_only=False, map_location=device)
    actor = build_actor(int(ckpt['num_obs']), int(ckpt['n_actions']), device)
    actor.load_state_dict({k[len('mlp.'):]: v for k, v in ckpt['actor'].items()})
    actor.eval()
    return actor


def load_adapter_units(v32dir: Path, device: str,
                       include_seeds: tuple = ('s0',)) -> list[dict]:
    """全部既有 adapter 产物全量入池:adp300(supermimic×13)+ xt(18T×3)。"""
    units = []
    seen = set()
    for d in sorted((v32dir / 'adapters_xt').glob('*_s0')) + \
             sorted((v32dir / 'adapters').glob('adp300_*_s0')):
        if not (d / 'policy.pt').exists() or not (d / 'unit_meta.json').exists():
            continue
        meta = json.loads((d / 'unit_meta.json').read_text())
        key = (meta['tracker'], meta['attack_clip'])
        if key in seen:
            continue  # xt 与 adp300 的 supermimic 3 技能重复——去重(同协议复制对)
        seen.add(key)
        units.append({
            'name': d.name, 'skill': meta['attack_clip'], 'tracker': meta['tracker'],
            'n_actions': int(meta['n_actions']),
            'actor': load_actor_ckpt(d / 'policy.pt', device),
        })
    return units


def load_custody_target(v32dir: Path, device: str, name: str = 'tgt_r00'):
    d = v32dir / 'targets' / name
    return load_actor_ckpt(d / 'policy.pt', device)
