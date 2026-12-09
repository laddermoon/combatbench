"""CPose-sequence diffusion prior: transformer denoiser over 50-frame segments.

DDPM eps-prediction, cosine schedule, per-channel normalized input.
The model IS both the style scorer (frozen later) and the generator init —
see STAGE2_RESULTS/discussion. Unconditional v0.
"""
import json, math, time
from pathlib import Path
import torch
import torch.nn as nn

DEV = torch.device('cuda')
OUT = Path('/data1/dev/shot_ws/diff_v1')
OUT.mkdir(exist_ok=True)

# ---------------- diffusion schedule ----------------
T = 1000
def cosine_alphas(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return (ab[1:] / ab[:-1]).clamp(1e-4, 0.9999).float()  # alpha_t per step

alphas = cosine_alphas(T).to(DEV)
alphas_cum = torch.cumprod(alphas, 0)

# ---------------- model ----------------
class Denoiser(nn.Module):
    def __init__(self, ch=22, seq=50, d=256, layers=6, heads=8):
        super().__init__()
        self.inp = nn.Linear(ch, d)
        self.pos = nn.Parameter(torch.randn(1, seq, d) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        enc_layer = nn.TransformerEncoderLayer(
            d, heads, d * 4, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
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
        temb = self.time_mlp(self.time_embed(t))
        h = h + temb[:, None, :]
        h = self.tr(h)
        return self.out(h)

def load_data():
    d = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    seg = d['segments'].float()
    mean, std = d['mean'].to(DEV), d['std'].to(DEV)
    return seg, mean, std

def main():
    torch.manual_seed(0)
    seg, mean, std = load_data()
    n = seg.shape[0]
    print(f'{n} segments', flush=True)
    model = Denoiser().to(DEV)
    ema = Denoiser().to(DEV)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    steps, bs, warmup = 60000, 512, 1000
    ema_decay = 0.999
    log = []
    t0 = time.time()
    for step in range(steps):
        sel = torch.randint(0, n, (bs,))
        x1 = seg[sel].to(DEV, non_blocking=True)
        x1 = (x1 - mean) / std
        t = torch.randint(0, T, (bs,), device=DEV)
        noise = torch.randn_like(x1)
        ab = alphas_cum[t][:, None, None]
        xt = ab.sqrt() * x1 + (1 - ab).sqrt() * noise
        pred = model(xt, t)
        loss = nn.functional.mse_loss(pred, noise)
        lr_scale = min(1.0, (step + 1) / warmup)
        for g in opt.param_groups: g['lr'] = 3e-4 * lr_scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1 - ema_decay)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if step % 500 == 0:
            row = {'step': step, 'loss': loss.item(), 'sec': time.time() - t0}
            log.append(row)
            print(json.dumps(row), flush=True)
        if step % 10000 == 0 or step == steps - 1:
            torch.save({'model': ema.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(),
                        'step': step, 'arch': {'ch': 22, 'seq': 50, 'd': 256, 'layers': 6, 'heads': 8}},
                       OUT / f'diff_s{step}.pt')
            torch.save({'model': ema.state_dict(), 'mean': mean.cpu(), 'std': std.cpu(),
                        'step': step, 'arch': {'ch': 22, 'seq': 50, 'd': 256, 'layers': 6, 'heads': 8}},
                       OUT / 'diff_latest.pt')
    (OUT / 'train_log.json').write_text(json.dumps(log))
    print('done', time.time() - t0, flush=True)

if __name__ == '__main__':
    main()
