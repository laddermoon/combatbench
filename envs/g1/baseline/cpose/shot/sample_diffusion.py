"""Sample from the CPose diffusion prior (DDIM) + basic manifold statistics comparison.

Outputs raw samples and a stats comparison vs real data: per-channel marginal
mean/std and temporal smoothness (frame-to-frame delta magnitude) — the two
cheapest meaningful distribution checks before the tracker test.
"""
import json, math, sys
from pathlib import Path
import torch
import torch.nn as nn

DEV = torch.device('cuda')
T = 1000

def cosine_alphas(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return (ab[1:] / ab[:-1]).clamp(1e-4, 0.9999).float()

class Denoiser(nn.Module):
    def __init__(self, ch=22, seq=50, d=256, layers=6, heads=8):
        super().__init__()
        self.inp = nn.Linear(ch, d)
        self.pos = nn.Parameter(torch.randn(1, seq, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        enc_layer = nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.tr = nn.TransformerEncoder(enc_layer, layers)
        self.out = nn.Linear(d, ch)
        self.d = d
    def time_embed(self, t):
        half = self.d // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        ang = t[:, None].float() * freq[None]
        return torch.cat([ang.sin(), ang.cos()], -1)
    def forward(self, x, t):
        h = self.inp(x) + self.pos
        h = h + self.time_mlp(self.time_embed(t))[:, None, :]
        return self.out(self.tr(h))

@torch.no_grad()
def ddim_sample(model, n, steps=50, ch=22, seq=50):
    alphas = cosine_alphas(T).to(DEV)
    ac = torch.cumprod(alphas, 0)
    ts = torch.linspace(0, T - 1, steps, device=DEV).long().flip(0)
    x = torch.randn(n, seq, ch, device=DEV)
    for i, t in enumerate(ts):
        tb = torch.full((n,), int(t), device=DEV, dtype=torch.long)
        eps = model(x, tb)
        a_t = ac[t]
        a_prev = ac[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=DEV)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x0 = x0.clamp(-4, 4)   # normalized space safety clamp
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else '/data1/dev/shot_ws/diff_v1/diff_latest.pt'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    blob = torch.load(ckpt, map_location=DEV, weights_only=True)
    model = Denoiser(**blob['arch']).to(DEV)
    model.load_state_dict(blob['model'])
    model.eval()
    mean, std = blob['mean'].to(DEV), blob['std'].to(DEV)
    x = ddim_sample(model, n)
    xu = x * std + mean                                    # unnormalized samples
    torch.save({'samples': xu.half().cpu(), 'ckpt': ckpt}, '/data1/dev/shot_ws/samples_v1.pt')

    real = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)['segments']
    real = real[torch.randperm(real.shape[0])[:n]].float().to(DEV)
    def stats(t, name):
        m = t.mean(dim=(0, 1)); s = t.std(dim=(0, 1))
        d = (t[:, 1:] - t[:, :-1]).norm(dim=-1).mean()
        return {'mean': m, 'std': s, 'delta': d.item()}
    sr, ss = stats(real, 'real'), stats(xu, 'sample')
    comp = {
        'mean_l1': (sr['mean'] - ss['mean']).abs().mean().item(),
        'std_ratio_mean': (ss['std'] / sr['std'].clamp_min(1e-6)).mean().item(),
        'delta_real': sr['delta'], 'delta_sample': ss['delta'],
        'delta_ratio': ss['delta'] / sr['delta'],
        'xy_step_real': (real[:, 1:, :2] - real[:, :-1, :2]).norm(dim=-1).mean().item(),
        'xy_step_sample': (xu[:, 1:, :2] - xu[:, :-1, :2]).norm(dim=-1).mean().item(),
    }
    print(json.dumps(comp, indent=1))

if __name__ == '__main__':
    main()
