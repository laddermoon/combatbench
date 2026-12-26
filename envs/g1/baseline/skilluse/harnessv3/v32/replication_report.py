#!/usr/bin/env python3
"""复现性分析:s0 vs s1 逐细胞对比 + 秩相关。
读 eval_xt/<cell>.json 配对,产出复制噪声的定量画像。"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ev = HERE / 'eval_xt'

pairs = []
for f0 in sorted(ev.glob('*_s0.json')):
    f1 = ev / f0.name.replace('_s0.json', '_s1.json')
    if not f1.exists():
        continue
    cell = f0.name.replace('.json', '')
    tracker_skill = cell.replace('_s0', '')
    r0 = json.loads(f0.read_text())
    r1 = json.loads(f1.read_text())
    pairs.append((tracker_skill, r0['settle_income_per_ep'], r1['settle_income_per_ep']))

if not pairs:
    print('no pairs yet')
    raise SystemExit

print(f'{len(pairs)} replication pairs')
print(f"{'cell':<38}{'s0':>8}{'s1':>8}{'ratio':>7}{'|Δ|/mean':>9}")
x, y = [], []
for name, a, b in sorted(pairs):
    x.append(a)
    y.append(b)
    mean = (a + b) / 2
    rel = abs(a - b) / max(mean, 1e-9)
    print(f'{name:<38}{a:>8.1f}{b:>8.1f}{b/max(a,1e-9):>7.2f}{rel:>8.0%}')

# Spearman 秩相关
def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for rank, i in enumerate(order):
        r[i] = rank
    return r
rx, ry = ranks(x), ranks(y)
n = len(x)
d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
rho = 1 - 6 * d2 / (n * (n * n - 1))
# Pearson
mx, my = sum(x)/n, sum(y)/n
cov = sum((a-mx)*(b-my) for a, b in zip(x, y))/n
sx = math.sqrt(sum((a-mx)**2 for a in x)/n)
sy = math.sqrt(sum((b-my)**2 for b in y)/n)
pearson = cov / max(sx*sy, 1e-12)
med_rel = sorted(abs(a-b)/max((a+b)/2, 1e-9) for _, a, b in pairs)[n//2]
print(f'\nSpearman ρ = {rho:.3f} | Pearson r = {pearson:.3f} | median |Δ|/mean = {med_rel:.0%}')
print('解读参考:ρ>0.9 排序高度可复现;median|Δ|/mean 为典型相对偏差')
