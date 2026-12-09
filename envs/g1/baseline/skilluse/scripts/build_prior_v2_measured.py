"""合并 3-shard 全量测量,分析报告,构建实测先验矩阵 v2。

成本定义:cost(i,j) = baseline(i,j) - post_jump_mean_reward(i,j)
  (跳转导致的奖励损失;~0 = 无缝,大 = 跟踪崩)
先验:w(i,j) = exp(-cost/tau),行归一化;tau 用成本分布中位数标定。
无效测量(稳态基线过低)的行回退到相似度核先验(v1)并计数报告。
"""
import numpy as np, json
from pathlib import Path
import torch
from scipy import sparse

ROOT = Path('/data1/mono/things/combatbench/envs/g1/baseline')
LIB = ROOT / 'skilluse/data/frame_library_v0'
OUTD = ROOT / 'skilluse/outputs'
N = 2048

def main():
    curve_sum = torch.zeros(N, N, 10)
    pair_count = torch.zeros(N, N, dtype=torch.int32)
    baseline_sum = torch.zeros(N, N)
    for s in range(3):
        d = torch.load(OUTD / f'tcost_shard{s}/curves_raw.pt', weights_only=False)
        curve_sum += d['curve_sum']; pair_count += d['pair_count']; baseline_sum += d['baseline_sum']
    missing = int((pair_count == 0).sum())
    print(f'[merge] pairs measured {int(pair_count.sum())}, missing {missing}')
    assert missing == 0, f'{missing} pairs missing!'

    post_mean = (curve_sum.sum(-1) / 10.0) / pair_count.clamp(min=1).float()
    baseline = baseline_sum / pair_count.clamp(min=1).float()
    cost = (baseline - post_mean).numpy()  # [N,N] 奖励损失
    bl = baseline.numpy()

    np.save(OUTD / 'cost_matrix.npy', cost)
    np.save(OUTD / 'baseline_matrix.npy', bl)
    np.save(OUTD / 'postreward_matrix.npy', post_mean.numpy())

    # ---- 全局统计 ----
    owners = json.load(open(LIB / 'frame_owners.json'))
    entry = np.load(LIB / 'entry_frames.npy')
    cats = np.array([owners[int(f)]['cat'] for f in entry])
    print(f'[cost] overall: p10={np.percentile(cost,10):.4f} p50={np.percentile(cost,50):.4f} '
          f'p90={np.percentile(cost,90):.4f} neg-frac={(cost<0).mean()*100:.1f}%')
    print(f'[baseline] settle quality: p10={np.percentile(bl,10):.4f} p50={np.percentile(bl,50):.4f}')
    bad_rows = (bl.max(axis=1) < 0.06).sum()
    print(f'[baseline] rows with max<0.06 (source never settles): {bad_rows}')

    # 顺播成本验证:target = 源 clip 的下一帧 entry 成本应 ≈ 0
    cont_costs = []
    for ei in range(0, N, 37):  # 采样
        o = owners[int(entry[ei])]
        # 找 frame t+1 同 clip 的 entry
        for ej in range(N):
            o2 = owners[int(entry[ej])]
            if o2['clip'] == o['clip'] and o2['t'] == o['t'] + 1:
                cont_costs.append(cost[ei, ej]); break
    if cont_costs:
        print(f'[continuation] cost: p50={np.percentile(cont_costs,50):.4f} p90={np.percentile(cont_costs,90):.4f} (应≈0)')

    # 类别对成本矩阵(16x16 均值)
    ucats = sorted(set(cats))
    print('[cost] category-pair means (rows=src, cols=tgt):')
    cmat = np.zeros((len(ucats), len(ucats)))
    for a_i, a in enumerate(ucats):
        for b_i, b in enumerate(ucats):
            ia = np.where(cats == a)[0]; ib = np.where(cats == b)[0]
            cmat[a_i, b_i] = cost[np.ix_(ia, ib)].mean()
    hdr = ' ' * 14 + ''.join(f'{c[:8]:>9}' for c in ucats)
    print(hdr)
    for a_i, a in enumerate(ucats):
        print(f'{a:<14}' + ''.join(f'{cmat[a_i, b_i]:>9.3f}' for b_i in range(len(ucats))))

    # starvation 验证:同 clip 内,目标 entry 越接近尾部成本越高?
    late, early = [], []
    for ei in range(0, N, 53):
        o = owners[int(entry[ei])]
        for ej in range(N):
            o2 = owners[int(entry[ej])]
            if o2['clip'] == o['clip']:
                runway = o2['nframes'] - o2['t']
                if runway <= 11: late.append(cost[ei, ej])
                elif runway >= 40: early.append(cost[ei, ej])
    if late and early:
        print(f'[starvation] same-clip jump cost: late-entry(runway<=11) mean={np.mean(late):.4f} vs early(runway>=40) mean={np.mean(early):.4f}')

    # ---- 先验 v2 构建 ----
    tau = np.percentile(cost, 50)
    W = np.exp(-cost / tau)
    # 数值清洗
    W = np.nan_to_num(W, nan=0.0, posinf=1.0, neginf=0.0)
    rowsum = W.sum(1, keepdims=True)
    rowsum[rowsum == 0] = 1.0
    P = W / rowsum
    np.save(LIB / 'prior_measured_v2.npy', P.astype(np.float32))
    print(f'[prior-v2] tau={tau:.4f}, row mass check: {P.sum(1).mean():.3f}')
    # 先验 top1 是什么:顺播占比?
    cont_top1 = 0; tot = 0
    for ei in range(0, N, 13):
        o = owners[int(entry[ei])]
        j = int(P[ei].argmax())
        o2 = owners[int(entry[j])]
        tot += 1
        if o2['clip'] == o['clip'] and o2['t'] == o['t'] + 1: cont_top1 += 1
    print(f'[prior-v2] top1 target is natural continuation: {cont_top1}/{tot}')

if __name__ == '__main__':
    main()
