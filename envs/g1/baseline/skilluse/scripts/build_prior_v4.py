"""v4 macro 先验构建 + 可视化。

raw: w=exp(-cost/tau) 未归一化核权重(实测能力图谱)
norm: 行内重配(顺播质量4 : 跳跃总质量1, 跳跃间按核权重比例)
可视化: 成本矩阵/核权重矩阵 heatmap + 顺播结构 + 统计
"""
import json
import sys
from pathlib import Path

import numpy as np

V4 = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v4')
OUT = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/outputs/macro_costs_v4')
TAU = 0.05
C_CONT, J_TOTAL = 4.0, 1.0


def main():
    import torch
    raw_meas = torch.load(OUT / 'curves_raw.pt', weights_only=False)
    cnt = raw_meas['pair_count'].clamp(min=1).float()
    mean_curve = (raw_meas['curve_sum'] / cnt[:, :, None]).numpy()
    baseline = (raw_meas['baseline_sum'] / cnt).numpy()
    # 增量成本: 跳后 3 步奖励相对跳前稳态基线的下降(可为负=跳转反而改善跟踪)
    cost = (baseline[:, :, None] - mean_curve[:, :, :3]).mean(axis=2)
    np.save(OUT / 'cost_matrix_incremental.npy', cost)
    print('增量成本已重算(baseline-relative)')
    info = json.load(open(V4 / 'anchor_info.json'))
    acont = np.array(info['continuation'])
    NA = cost.shape[0]
    print('cost matrix:', cost.shape, 'min %.4f max %.4f neg_frac %.3f' % (cost.min(), cost.max(), (cost < 0).mean()))

    # --- raw 核权重 ---
    raw = np.exp(-cost / TAU)
    np.save(V4 / 'prior_macro_raw.npy', raw)

    # --- 行内重配 ---
    norm = np.zeros_like(raw)
    for i in range(NA):
        row = raw[i].copy()
        cont = acont[i]
        if cont >= 0:
            row[cont] = 0.0
        jsum = row.sum()
        if jsum > 0:
            row = row / jsum * J_TOTAL
        norm[i] = row
        if cont >= 0:
            norm[i, cont] = C_CONT
        elif row.sum() > 0:
            norm[i] = row / row.sum() * (J_TOTAL + C_CONT)
    np.save(V4 / 'prior_macro_norm.npy', norm)

    # --- 统计 ---
    eye = np.eye(NA, dtype=bool)
    cont_mask = np.zeros((NA, NA), dtype=bool)
    for i in range(NA):
        if acont[i] >= 0:
            cont_mask[i, acont[i]] = True
    jump = ~(cont_mask | eye)
    cc = cost[cont_mask]
    jc = cost[jump]
    print('顺播成本: p50 %.4f p90 %.4f max %.4f' % (np.percentile(cc, 50), np.percentile(cc, 90), cc.max()))
    print('跳跃成本: p50 %.4f p90 %.4f max %.4f' % (np.percentile(jc, 50), np.percentile(jc, 90), jc.max()))
    print('核权重: 顺播 %.3f 跳跃 p50 %.3f' % (np.exp(-np.percentile(cc, 50) / TAU), np.percentile(raw[jump], 50)))

    # --- 可视化 ---
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(22, 18))

    ax = axes[0, 0]
    im = ax.imshow(cost, cmap='viridis', vmin=0, vmax=np.percentile(jc, 95), aspect='auto')
    ax.set_title('cost matrix (3-step reward loss), clip-blocked')
    ax.set_xlabel('target anchor'); ax.set_ylabel('source anchor')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 1]
    im = ax.imshow(raw, cmap='magma', vmin=0, vmax=1, aspect='auto')
    ax.set_title('prior kernel weights exp(-cost/tau), tau=%.2f' % TAU)
    ax.set_xlabel('target anchor'); ax.set_ylabel('source anchor')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # 行统计: 每行跳跃成本分布
    ax = axes[1, 0]
    rowmean = np.array([cost[i][jump[i]].mean() for i in range(NA)])
    rowmin = np.array([cost[i][jump[i]].min() for i in range(NA)])
    ax.plot(rowmean, label='mean jump cost', alpha=0.8)
    ax.plot(rowmin, label='min jump cost', alpha=0.8)
    if (acont >= 0).any():
        ccost = np.full(NA, np.nan)
        for i in range(NA):
            if acont[i] >= 0:
                ccost[i] = cost[i, acont[i]]
        ax.plot(ccost, label='continuation cost', alpha=0.8)
    ax.set_title('per-row cost stats (x = source anchor, grouped by clip)')
    ax.legend(); ax.set_xlabel('source anchor')

    # 成本直方图
    ax = axes[1, 1]
    ax.hist(jc, bins=100, alpha=0.6, label='jump pairs', density=True)
    ax.hist(cc, bins=50, alpha=0.6, label='continuation pairs', density=True)
    ax.set_title('cost distribution'); ax.legend()
    ax.set_xlabel('cost (reward loss, max 0.1)')

    # clip 分隔线: anchor 的 clip 边界
    bounds = []
    prev = -1
    for i, a in enumerate(info['anchors']):
        if a['clip'] != prev:
            bounds.append(i)
            prev = a['clip']
    for ax in (axes[0, 0], axes[0, 1]):
        for b in bounds:
            ax.axhline(b - 0.5, color='white', lw=0.3, alpha=0.5)
            ax.axvline(b - 0.5, color='white', lw=0.3, alpha=0.5)

    plt.tight_layout()
    plt.savefig(V4 / 'prior_v4_visual.png', dpi=110)
    print('visual saved:', V4 / 'prior_v4_visual.png')

    # clip 间成本矩阵(38x38 聚合) —— 看哪些 clip 间转移便宜
    nclips = max(a['clip'] for a in info['anchors']) + 1
    clipcost = np.zeros((nclips, nclips))
    clipcnt = np.zeros((nclips, nclips))
    for i, ai in enumerate(info['anchors']):
        for j, aj in enumerate(info['anchors']):
            if jump[i, j]:
                clipcost[ai['clip'], aj['clip']] += cost[i, j]
                clipcnt[ai['clip'], aj['clip']] += 1
    with np.errstate(invalid='ignore'):
        clipcost = clipcost / np.maximum(clipcnt, 1)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(clipcost, cmap='viridis', aspect='auto')
    ax.set_title('clip-to-clip mean jump cost (38 clips, ordered alphabetically)')
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(V4 / 'clipcost_v4_visual.png', dpi=110)
    print('clip cost visual saved')


if __name__ == '__main__':
    main()
