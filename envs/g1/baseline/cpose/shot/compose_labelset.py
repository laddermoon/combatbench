"""Compose the error-model training input set: quality-spectrum coverage.
  diffusion samples        15k   (deployment distribution)
  diffusion + noise        10k   (sigma 0.05-0.4)
  real segments             5k   (positive anchors)
  real + noise             10k   (sigma 0.05-0.4)
Noise: smooth variant (moving-average k=9), matching diffusion error structure.
"""
import torch
torch.manual_seed(7)

def smooth_noise(shape, k=9):
    n = torch.randn(shape)
    pad = k // 2
    xp = torch.cat([n[:, :1].repeat(1, pad, 1), n, n[:, -1:].repeat(1, pad, 1)], 1)
    ker = torch.ones(shape[-1], 1, k) / k
    x = xp.transpose(1, 2).reshape(-1, 1, xp.shape[1])
    # simple time-axis smoothing per channel via conv on (B*C,1,T)
    xin = xp.permute(0, 2, 1).reshape(-1, 1, xp.shape[1])
    ns = torch.nn.functional.conv1d(xin, torch.ones(1, 1, k) / k).reshape(shape[0], shape[-1], -1)
    ns = ns.permute(0, 2, 1)
    return ns / ns.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)

segdata = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
std = segdata['std']
gen = torch.load('/data1/dev/shot_ws/samples_v1.pt', map_location='cpu', weights_only=False)['samples'].float()
real_all = segdata['segments'].float()
rsel = torch.randperm(real_all.shape[0])[:15000]
real = real_all[rsel]

print('gen', gen.shape, 'real pool', real.shape)
parts = []
# 1. raw diffusion samples (cap 15k)
g = gen[:15000]
parts.append(g)
# 2. diffusion + noise 10k
g2 = gen[:10000].clone()
sig = torch.rand(10000, 1, 1) * 0.35 + 0.05
g2 = g2 + smooth_noise(g2.shape) * sig * std
parts.append(g2)
# 3. real 5k
parts.append(real[:5000])
# 4. real + noise 10k
r2 = real[5000:15000].clone()
sig2 = torch.rand(10000, 1, 1) * 0.35 + 0.05
r2 = r2 + smooth_noise(r2.shape) * sig2 * std
parts.append(r2)

allseg = torch.cat(parts)
print('total', allseg.shape)
torch.save({'segments': allseg}, '/data1/dev/shot_ws/labelset_input.pt')
print('saved labelset_input.pt')
