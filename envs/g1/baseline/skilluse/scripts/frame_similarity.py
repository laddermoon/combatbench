"""帧级动态相似度:为跨 clip 跳转和先验矩阵提供度量。

状态特征:关节位置(29) + 关节速度(29) 加权组合——v0 不用 body 位姿,
因为关节角已完整决定运动学形态(除 root 平移/朝向——那是重锚定要处理的)。
"""
import numpy as np, json
from pathlib import Path

LIB = Path('/data1/mono/things/combatbench/envs/g1/baseline/skilluse/data/frame_library_v0')

def load_library():
    """加载片段库为统一帧表。返回 frames: dict with arrays [N, ...], meta per frame。"""
    meta = json.load(open(LIB / 'library_meta.json'))
    jp_all, jv_all, owners = [], [], []
    for m in meta:
        d = np.load(LIB / m['file'])
        n = d['joint_pos'].shape[0]
        jp_all.append(d['joint_pos'])
        jv_all.append(d['joint_vel'])
        for t in range(n):
            owners.append({'clip': m['name'], 'cat': m['cat'], 't': t, 'nframes': n})
    jp = np.concatenate(jp_all, axis=0)
    jv = np.concatenate(jv_all, axis=0)
    return {'joint_pos': jp, 'joint_vel': jv}, owners

def state_features(frames, w_pos=1.0, w_vel=0.1):
    """归一化状态特征向量。速度权重低(量纲差异)。"""
    jp = frames['joint_pos']
    jv = frames['joint_vel']
    jp_z = (jp - jp.mean(0)) / (jp.std(0) + 1e-6)
    jv_z = (jv - jv.mean(0)) / (jv.std(0) + 1e-6)
    return np.concatenate([w_pos * jp_z, w_vel * jv_z], axis=1)

def knn_indices(feats, k=10):
    """每帧的 k 近邻(排除自身同 clip 相邻帧)。"""
    from numpy.linalg import norm
    N = feats.shape[0]
    # 分批计算距离防内存爆炸
    knn = np.zeros((N, k), dtype=np.int64)
    knn_d = np.zeros((N, k), dtype=np.float32)
    B = 512
    for i in range(0, N, B):
        batch = feats[i:i+B]
        d = np.linalg.norm(batch[:, None, :] - feats[None, :, :], axis=-1)  # [b, N]
        idx = np.argsort(d, axis=1)[:, :k+1]
        for bi in range(len(batch)):
            knn[i+bi] = idx[bi, 1:k+1]
            knn_d[i+bi] = d[bi, idx[bi, 1:k+1]]
    return knn, knn_d

if __name__ == '__main__':
    frames, owners = load_library()
    print(f"library: {len(owners)} frames from {len(set(o['clip'] for o in owners))} clips")
    feats = state_features(frames)
    knn, knn_d = knn_indices(feats, k=10)
    # 跨 clip 近邻比例:衡量动作库的连通性
    cross = 0
    for i, o in enumerate(owners):
        if any(owners[j]['clip'] != o['clip'] for j in knn[i]):
            cross += 1
    print(f"frames with cross-clip neighbors in top10: {cross}/{len(owners)} ({cross/len(owners)*100:.0f}%)")
    print(f"knn distance: mean={knn_d.mean():.2f} p50={np.percentile(knn_d,50):.2f} p90={np.percentile(knn_d,90):.2f}")
    np.savez_compressed(LIB / 'frame_index.npz',
        joint_pos=frames['joint_pos'], joint_vel=frames['joint_vel'],
        knn=knn, knn_dist=knn_d)
    json.dump(owners, open(LIB / 'frame_owners.json','w'))
    print('[out] frame_index.npz + frame_owners.json')
