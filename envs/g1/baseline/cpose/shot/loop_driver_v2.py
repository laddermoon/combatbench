"""Mini-loop v2: adds sample-space style anchor (SDS-flavored prior projection).

v1 lesson: weight-space anchor insufficient — diffusion output distribution is
sensitive to tiny weight drift; error model exploited within ONE round.
v2 anchors behavior in sample space: noise the generated sample to x_t, query the
FROZEN prior for its denoised x0 prediction, pull the sample toward it
(projection toward the real-motion manifold). This is the SMP/SDS-style mechanism
the full Shot design specifies — now in its proper load-bearing role.

loss = error_cost + w_style * ||x0_gen - x0_prior_hat||²
"""
import json, math, time
from pathlib import Path
import torch
import torch.nn as nn

DEV = torch.device('cuda')
T = 1000
OUT = Path('/data1/dev/shot_ws/loop_v2')
JOBS = OUT / 'jobs'
JOBS.mkdir(parents=True, exist_ok=True)

def cosine_alphas(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return (ab[1:] / ab[:-1]).clamp(1e-4, 0.9999).float()

ALPHAS = cosine_alphas(T).to(DEV)
AC = torch.cumprod(ALPHAS, 0)

class Denoiser(nn.Module):
    def __init__(self, ch=22, seq=50, d=256, layers=6, heads=8):
        super().__init__()
        self.inp = nn.Linear(ch, d)
        self.pos = nn.Parameter(torch.randn(1, seq, d) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.tr = nn.TransformerEncoder(enc, layers)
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

class ErrMLP(nn.Module):
    def __init__(self, in_dim=1100, hidden=(1024, 512, 256), out_dim=4):
        super().__init__()
        layers, prev = [], in_dim
        for w in hidden:
            layers += [nn.Linear(prev, w), nn.ELU(), nn.LayerNorm(w)]
            prev = w
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

@torch.no_grad()
def ddim_sample(model, n, steps=50):
    ts = torch.linspace(0, T - 1, steps, device=DEV).long().flip(0)
    x = torch.randn(n, 50, 22, device=DEV)
    for i, t in enumerate(ts):
        tb = torch.full((n,), int(t), device=DEV, dtype=torch.long)
        eps = model(x, tb)
        a_t = AC[t]
        a_prev = AC[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=DEV)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x0 = x0.clamp(-4, 4)
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x

def ddim_sample_grad(model, n, steps=12):
    ts = torch.linspace(0, T - 1, steps, device=DEV).long().flip(0)
    x = torch.randn(n, 50, 22, device=DEV)
    for i, t in enumerate(ts):
        tb = torch.full((n,), int(t), device=DEV, dtype=torch.long)
        eps = model(x, tb)
        a_t = AC[t]
        a_prev = AC[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=DEV)
        x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
    return x

def train_errm(X, Y, steps=4000, bs=1024, lr=1e-3):
    model = ErrMLP().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    y_mean = Y[:, 1:].mean(0)
    y_std = Y[:, 1:].std(0).clamp_min(1e-4)
    for step in range(steps):
        sel = torch.randint(0, X.shape[0], (bs,), device=DEV)
        xb, yb = X[sel], Y[sel]
        pred = model(xb)
        loss_term = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], yb[:, 0])
        yc = (yb[:, 1:] - y_mean) / y_std
        loss_cont = nn.functional.smooth_l1_loss(pred[:, 1:], yc)
        loss = 3.0 * loss_term + loss_cont
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval(), y_mean, y_std

def wait_labels(name, timeout=600):
    out = JOBS / f'{name}.labeled.pt'
    t0 = time.time()
    while not out.exists():
        if time.time() - t0 > timeout:
            raise TimeoutError(name)
        time.sleep(1.0)
    d = torch.load(out, map_location='cpu', weights_only=False)
    out.unlink()
    return d['labels'].float()

def submit_segments(name, segs):
    tmp = JOBS / f'{name}.input.tmp'
    torch.save({'segments': segs}, tmp)
    tmp.rename(JOBS / f'{name}.input.pt')

def main():
    torch.manual_seed(0)
    stats = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    mean, std = stats['mean'].to(DEV), stats['std'].to(DEV)

    d0 = torch.load('/data1/dev/shot_ws/labelset_v1.pt', map_location='cpu', weights_only=False)
    X_acc = ((d0['segments'].float() - mean.cpu()) / std.cpu()).reshape(d0['segments'].shape[0], -1).to(DEV)
    Y_acc = d0['labels'].float().to(DEV)

    blob = torch.load('/data1/dev/shot_ws/diff_v1/diff_latest.pt', map_location=DEV, weights_only=True)
    prior = Denoiser().to(DEV)
    prior.load_state_dict(blob['model'])
    prior.eval()
    for p in prior.parameters(): p.requires_grad_(False)
    gen = Denoiser().to(DEV)
    gen.load_state_dict(blob['model'])

    rounds = 8
    draft_steps, draft_bs, draft_lr, w_style = 120, 64, 2e-5, 5.0
    log = []
    for rnd in range(rounds):
        t0 = time.time()
        xb = ddim_sample(gen, 512)
        xb_phys = (xb * std + mean).cpu()
        submit_segments(f'r{rnd}', xb_phys)
        lab = wait_labels(f'r{rnd}')
        X_new = ((xb_phys - mean.cpu()) / std.cpu()).reshape(512, -1).to(DEV)
        X_acc = torch.cat([X_acc, X_new], 0)
        Y_acc = torch.cat([Y_acc, lab.to(DEV)], 0)
        errm, y_mean, y_std = train_errm(X_acc, Y_acc)
        with torch.no_grad():
            pred = errm(X_new)
            p_term = torch.sigmoid(pred[:, 0])
            pred_cost = (pred[:, 1] * y_std[0] + y_mean[0] + pred[:, 2] * y_std[1] + y_mean[1] + p_term).mean().item()
        real_term = lab[:, 0].mean().item()
        real_z = lab[:, 1].mean().item()
        real_xy = lab[:, 2].mean().item()
        real_cost = real_z + real_xy + real_term

        gen.train()
        opt = torch.optim.AdamW(gen.parameters(), lr=draft_lr, weight_decay=0.0)
        def cost_fn(x):
            pred = errm(x.reshape(x.shape[0], -1))
            p_term = torch.sigmoid(pred[:, 0])
            return (pred[:, 1] * y_std[0] + y_mean[0] + pred[:, 2] * y_std[1] + y_mean[1] + p_term)

        @torch.no_grad()
        def prior_projection(x0):
            # noise x0 to a random mid-level t, get frozen prior's denoised prediction
            b = x0.shape[0]
            t = torch.randint(T // 4, 3 * T // 4, (b,), device=DEV)
            noise = torch.randn_like(x0)
            ab = AC[t][:, None, None]
            xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
            eps = prior(xt, t)
            return (xt - (1 - ab).sqrt() * eps) / ab.sqrt()

        dloss, cerr, csty = 0.0, 0.0, 0.0
        for it in range(draft_steps):
            x = ddim_sample_grad(gen, draft_bs)
            e_cost = cost_fn(x).mean()
            proj = prior_projection(x)
            style = ((x - proj) ** 2).mean()
            loss = e_cost + w_style * style
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt.step()
            dloss, cerr, csty = loss.item(), e_cost.item(), style.item()
        row = {'round': rnd, 'real_term': real_term, 'real_z': real_z, 'real_xy': real_xy,
               'real_cost': real_cost, 'pred_cost': pred_cost, 'gap': pred_cost - real_cost,
               'draft_loss': dloss, 'err_cost': cerr, 'style_cost': csty,
               'dataset': int(X_acc.shape[0]), 'sec': time.time() - t0}
        log.append(row)
        print(json.dumps(row), flush=True)
        torch.save({'gen': gen.state_dict(), 'round': rnd}, OUT / f'gen_r{rnd}.pt')
        (OUT / 'loop_log.json').write_text(json.dumps(log, indent=1))
    print('loop done', flush=True)

if __name__ == '__main__':
    main()
