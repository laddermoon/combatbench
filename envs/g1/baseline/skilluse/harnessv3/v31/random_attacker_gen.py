"""V3.1 随机 attacker 资产生成器(D0 bootstrap 对手)。

构造:加载任一现存 attacker final_policy 的网络结构与 legal_indices,
权重整体重随机化(xavier 尺度保持 fan-in,动作分布随 obs 变化但无战术语义)。
产出与 league 版本文件同格式,可直接入池。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True, help='任一 attacker final_policy.pt(借结构)')
    ap.add_argument('--out', required=True, help='输出路径')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    blob = torch.load(args.template, map_location='cpu', weights_only=False)
    if 'actor' not in blob or 'legal_indices' not in blob:
        raise KeyError('template 缺 actor/legal_indices')
    g = torch.Generator().manual_seed(args.seed)
    sd = {}
    for name, w in blob['actor'].items():
        if not torch.is_floating_point(w):
            sd[name] = w
            continue
        if w.dim() >= 2:
            fan_in = w.shape[1]
            scale = 1.0 / max(fan_in, 1) ** 0.5
            sd[name] = torch.randn(w.shape, generator=g) * scale
        else:
            sd[name] = torch.randn(w.shape, generator=g) * 0.1   # bias 小幅噪声
    out = {'actor': sd, 'role': 'attacker', 'agent_id': int(blob.get('agent_id', 0)),
           'legal_indices': blob['legal_indices'], 'random_policy': True, 'seed': args.seed}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'[random-attacker] -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
