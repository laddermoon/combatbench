"""Manifold-residual measurement: how far are diffusion samples from the real-data manifold,
in units of per-channel std — directly comparable to the noise-probe thickness (~0.2 sigma).
"""
import torch
DEV = torch.device('cuda')

s = torch.load('/data1/dev/shot_ws/samples_v1.pt', map_location='cpu', weights_only=False)['samples'].float()
d = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
real = d['segments'].float()
std = d['std']
mean = d['mean']

# normalize both by channel stats -> residual measured in channel-std units
sn = (s - mean) / std          # (N,50,22)
rn = (real - mean) / std       # (M,50,22)
sn = sn.reshape(sn.shape[0], -1).to(DEV)   # (N,1100)
# subsample real for memory: chunked cdist
res = []
N_CHUNK = 20000
rn = rn.reshape(rn.shape[0], -1)
use = rn[torch.randperm(rn.shape[0])[:200000]].to(DEV)
# scale: per-frame-channel RMS residual, not full-sequence distance
dim = sn.shape[1]
for i in range(0, sn.shape[0], 64):
    q = sn[i:i+64]
    best = torch.full((q.shape[0],), 1e9, device=DEV)
    for j in range(0, use.shape[0], N_CHUNK):
        chunk = use[j:j+N_CHUNK]
        dist = torch.cdist(q, chunk)  # (64, K) sq euclidean? cdist is euclidean
        best = torch.minimum(best, dist.min(dim=1).values)
    # convert euclidean distance over 1100 dims to per-channel RMS in std units
    res.append((best / (dim ** 0.5)).cpu())
res = torch.cat(res)
print(f'per-channel-std-unit RMS residual to nearest real segment:')
print(f'  mean {res.mean():.3f} median {res.median():.3f} p10 {res.quantile(0.1):.3f} p90 {res.quantile(0.9):.3f} max {res.max():.3f}')
print(f'  probe reference: iid noise fatal threshold ~0.35, safe below ~0.2')
print(f'  NOTE: nearest-neighbor distance overestimates off-manifold deviation (shot noise in 1100-dim space)')
