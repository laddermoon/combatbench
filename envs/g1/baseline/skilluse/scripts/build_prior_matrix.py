"""P2: 帧级 motion graph 先验转移矩阵构建。

矩阵语义:P[j | i] = 在帧 i 时,下一步播帧 j 的先验概率。
结构:
1. 时间边:同 clip 内 i -> i+1,高权重(连续播放是"免费"的)
2. 跳跃边:跨 clip 的 kNN 帧,权重 = exp(-d^2/2sigma^2)(动态相似度核)
3. clip 末帧:无时间边,只有跳跃边(出招必由之路)

sigma 用 kNN 距离中位数自动标定。输出 scipy CSR + 连通性统计。
"""
import numpy as np, json
from pathlib import Path
from scipy import sparse

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')
FPS = 50.0
W_VEL = 0.1          # 与 crossclip 实验一致(已验证)
K_JUMP = 12           # 每帧最多保留的跨 clip 跳跃边
EXCL_RADIUS = 10     # 跳跃候选排除同 clip ±10 帧(时间边已覆盖)
SIGMA_PCTL = 50      # 核宽 = kNN 距离该分位数

def load_library():
    """加载 v2 片段库,重建 library_meta(v2 格式)与统一帧表。"""
    sel = json.load(open(LIB / 'selection.json'))
    jp_all, jv_all, owners, meta = [], [], [], []
    for m in sel:
        d = np.load(LIB / 'clips' / f"{m['name']}.npz")
        n = d['joint_pos'].shape[0]
        jp_all.append(d['joint_pos']); jv_all.append(d['joint_vel'])
        meta.append({'name': m['name'], 'cat': m['cat'], 'clip': m['src'],
                     'f0': m['src_frames'][0], 'nframes': n, 'mirror': m['mirror'],
                     'file': f"clips/{m['name']}.npz"})
        for t in range(n):
            owners.append({'clip_idx': len(meta) - 1, 'clip': m['name'], 'cat': m['cat'], 't': t, 'nframes': n})
    json.dump(meta, open(LIB / 'library_meta.json', 'w'), indent=1)
    return {'joint_pos': np.concatenate(jp_all), 'joint_vel': np.concatenate(jv_all)}, owners, meta

def build_features(frames):
    jp, jv = frames['joint_pos'], frames['joint_vel']
    jp_z = (jp - jp.mean(0)) / (jp.std(0) + 1e-6)
    jv_z = (jv - jv.mean(0)) / (jv.std(0) + 1e-6)
    return np.concatenate([jp_z, W_VEL * jv_z], axis=1).astype(np.float32)

def main():
    frames, owners, meta = load_library()
    N = len(owners)
    nclips = len(meta)
    print(f"[prior] library: {N} frames, {nclips} clips")

    feats = build_features(frames)
    # clip id / frame pos 数组化
    clip_id = np.array([o['clip_idx'] for o in owners])
    t_in = np.array([o['t'] for o in owners])
    nf = np.array([o['nframes'] for o in owners])

    # ---- 全对距离(分块)找跳跃候选 ----
    # N ~3300 -> N^2 = 11M floats = 44MB,一次算完
    print("[prior] computing pairwise distances...")
    sq = (feats ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * feats @ feats.T
    np.fill_diagonal(D2, np.inf)
    D = np.sqrt(np.maximum(D2, 0))

    # 掩码:同 clip 且 |dt| <= EXCL_RADIUS 的候选排除(时间边覆盖)
    same_clip = clip_id[:, None] == clip_id[None, :]
    near_time = np.abs(t_in[:, None] - t_in[None, :]) <= EXCL_RADIUS
    jump_mask = ~(same_clip & near_time)
    # 接入点约束(v3):tracker future_length=10,末 9 帧不可作为跳跃目标,
    # 只作稠密参考窗口的 padding。列(目标)维度上加掩码。
    is_entry = t_in <= (nf - 10)
    jump_mask &= is_entry[None, :]

    D_jump = np.where(jump_mask, D, np.inf)
    # ---- 多样性感知边选择 ----
    # 问题:纯 kNN 的槽位全被同 clip 近似重复帧(组合拳周期重复)占满,
    # 跨类别的"桥帧"(idle/收势瞬间)挤不进来 -> 图碎片化。
    # 策略:每帧从最近 POOL 个候选中贪心挑选,每个目标 clip 最多 MAX_PER_CLIP 条边,
    # 保证边的目标多样性,跨类桥帧才有机会入选。
    POOL = 64
    MAX_PER_CLIP = 2
    pool_idx = np.argsort(D_jump, axis=1)[:, :POOL]
    cat_arr = np.array([o['cat'] for o in owners])
    knn_idx = np.zeros((N, K_JUMP), dtype=np.int64)
    knn_dist = np.full((N, K_JUMP), np.inf)
    for i in range(N):
        per_clip = {}
        picked = 0
        for j in pool_idx[i]:
            if not np.isfinite(D_jump[i, j]): break
            cj = clip_id[j]
            if per_clip.get(cj, 0) >= MAX_PER_CLIP: continue
            per_clip[cj] = per_clip.get(cj, 0) + 1
            knn_idx[i, picked] = j
            knn_dist[i, picked] = D_jump[i, j]
            picked += 1
            if picked >= K_JUMP: break
    valid = np.isfinite(knn_dist)

    valid = np.isfinite(knn_dist)
    sigma = np.percentile(knn_dist[valid], SIGMA_PCTL)
    print(f"[prior] jump kNN dist: p10={np.percentile(knn_dist[valid],10):.2f} "
          f"p50={np.percentile(knn_dist[valid],50):.2f} p90={np.percentile(knn_dist[valid],90):.2f}; sigma={sigma:.2f}")

    # ---- 装配稀疏矩阵(固定配比语义) ----
    # 每行:时间边质量 (1-EPS_JUMP),跳跃边总质量 EPS_JUMP 按相似度核分配。
    # clip 末帧无时间边,全部质量归跳跃边。
    EPS_JUMP = 0.1
    rows, cols, vals = [], [], []
    for i in range(N):
        # 时间边 = "选择下一帧接入点"的特例;下一帧必须是合法接入点(t+1 <= nf-10)
        # 否则该帧无顺播动作可选,padding 区结构上不可达,全部质量归跳跃边
        has_temporal = (t_in[i] + 1 < nf[i]) and (t_in[i] + 1 <= nf[i] - 10)
        # 跳跃核权重
        ws, js = [], []
        for kk in range(K_JUMP):
            if not valid[i, kk]: continue
            w = np.exp(-knn_dist[i, kk] ** 2 / (2 * sigma ** 2))
            ws.append(w); js.append(int(knn_idx[i, kk]))
        wsum = sum(ws)
        jump_mass = EPS_JUMP if has_temporal else 1.0
        if wsum > 0:
            for w, j in zip(ws, js):
                rows.append(i); cols.append(j); vals.append(float(jump_mass * w / wsum))
        if has_temporal:
            rows.append(i); cols.append(i + 1); vals.append(1.0 - jump_mass if wsum > 0 else 1.0)
    P = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))
    rs = np.asarray(P.sum(1)).flatten()
    rs[rs == 0] = 1.0
    P = sparse.diags(1.0 / rs) @ P
    P = P.tocsr()

    # ---- 统计 ----
    nnz_per_row = np.diff(P.indptr)
    temporal_rows = int((t_in + 1 < nf).sum())
    end_frames = int((t_in + 1 >= nf).sum())
    entropy = -np.asarray([(P.data[P.indptr[i]:P.indptr[i+1]] * np.log(P.data[P.indptr[i]:P.indptr[i+1]] + 1e-12)).sum() for i in range(N)])
    mass_temporal = np.zeros(N)
    for i in range(N):
        if t_in[i] + 1 < nf[i]:
            row = P.indices[P.indptr[i]:P.indptr[i+1]]
            dat = P.data[P.indptr[i]:P.indptr[i+1]]
            hit = np.where(row == i + 1)[0]
            mass_temporal[i] = dat[hit[0]] if len(hit) else 0.0
    print(f"[prior] matrix: nnz/row mean={nnz_per_row.mean():.1f} max={nnz_per_row.max()}")
    print(f"[prior] temporal rows={temporal_rows} clip-end rows={end_frames}")
    print(f"[prior] P(temporal|row) mass: mean={mass_temporal[t_in+1<nf].mean():.2f}  (目标:大部分质量在顺播)")
    print(f"[prior] row entropy: mean={entropy.mean():.2f} bits-ish  p90={np.percentile(entropy,90):.2f}")
    # 跨类别连通性:跳跃边连接不同类别的比例
    cat_arr = np.array([o['cat'] for o in owners])
    n_cross_cat, n_jump = 0, 0
    for i in range(0, N, 7):  # 采样加速
        row = P.indices[P.indptr[i]:P.indptr[i+1]]
        for j in row:
            if j != i + 1:
                n_jump += 1
                if cat_arr[j] != cat_arr[i]: n_cross_cat += 1
    print(f"[prior] jump edges crossing category: {n_cross_cat}/{n_jump} ({n_cross_cat/max(n_jump,1)*100:.0f}%)")

    # 强连通分量:跳跃+时间边图是否全连通(任意帧可达任意帧)
    ncomp, labels = sparse.csgraph.connected_components(P, directed=True, connection='strong')
    sizes = np.bincount(labels)
    print(f"[prior] strongly connected components: {ncomp}, largest={sizes.max()}/{N} ({sizes.max()/N*100:.0f}%)")

    # 动作索引映射:policy 输出 2048 维,每维对应一个有效接入帧
    entry_fids = np.where(is_entry)[0].astype(np.int64)
    assert len(entry_fids) == 2048, f'entry points {len(entry_fids)} != 2048'
    np.save(LIB / 'entry_frames.npy', entry_fids)
    print(f"[out] entry_frames.npy: action dim {len(entry_fids)}")

    np.savez_compressed(LIB / 'prior_matrix.npz',
        data=P.data, indices=P.indices, indptr=P.indptr, shape=P.shape,
        sigma=sigma, w_vel=W_VEL, k_jump=K_JUMP,
        feat_mean=np.concatenate([frames['joint_pos'].mean(0), frames['joint_vel'].mean(0)]),
        feat_std=np.concatenate([frames['joint_pos'].std(0) + 1e-6, frames['joint_vel'].std(0) + 1e-6]))
    json.dump(owners, open(LIB / 'frame_owners.json', 'w'))
    print(f"[out] prior_matrix.npz ({N}x{N}, nnz={P.nnz}), frame_owners.json, library_meta.json")

if __name__ == '__main__':
    main()
