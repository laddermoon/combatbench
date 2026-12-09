"""TrackerErrorModel v0: predict real tracking outcome from a CPose trajectory.

Multi-task heads: term (binary), z_err / xy_err / alive_frac (continuous).
Small MLP on flattened channel-normalized segment. The scalar cost used later
for gradient optimization: cost = w_term*P(term) + w_z*z_err + w_xy*xy_err.
"""
import json, time
from pathlib import Path
import torch
import torch.nn as nn

DEV = torch.device('cuda')
OUT = Path('/data1/dev/shot_ws/errmodel_v1')
OUT.mkdir(exist_ok=True)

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

def main():
    d = torch.load('/data1/dev/shot_ws/labelset_v1.pt', map_location='cpu', weights_only=False)
    seg = d['segments'].float()
    lab = d['labels'].float()
    stats = torch.load('/data1/dev/shot_ws/segments_v1.pt', map_location='cpu', weights_only=False)
    mean, std = stats['mean'].to(DEV), stats['std'].to(DEV)
    N = seg.shape[0]
    print(f'{N} labeled rows; term rate {lab[:,0].mean():.3f} z_err mean {lab[:,1].mean():.3f}', flush=True)

    X = ((seg - mean.cpu()) / std.cpu()).reshape(N, -1)
    Y = lab.clone()
    # normalize continuous targets; keep term raw (bce)
    y_mean = Y[:, 1:].mean(0)
    y_std = Y[:, 1:].std(0).clamp_min(1e-4)
    idx = torch.randperm(N)
    nval = 4000
    vi, ti = idx[:nval], idx[nval:]
    Xv, Yv = X[vi].to(DEV), Y[vi].to(DEV)
    Xt, Yt = X[ti].to(DEV), Y[ti].to(DEV)

    model = ErrMLP().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps, bs = 20000, 1024
    w_term = 3.0
    t0 = time.time()
    log = []
    for step in range(steps):
        sel = torch.randint(0, Xt.shape[0], (bs,), device=DEV)
        xb, yb = Xt[sel], Yt[sel]
        pred = model(xb)
        loss_term = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], yb[:, 0])
        yc = (yb[:, 1:] - y_mean.to(DEV)) / y_std.to(DEV)
        loss_cont = nn.functional.smooth_l1_loss(pred[:, 1:], yc)
        loss = w_term * loss_term + loss_cont
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == steps - 1:
            with torch.no_grad():
                pv = model(Xv)
                prob = torch.sigmoid(pv[:, 0])
                # AUC-ish: rank correlation via mean prob of pos/neg
                posm = prob[Yv[:, 0] > 0.5].mean().item()
                negm = prob[Yv[:, 0] < 0.5].mean().item()
                zpred = pv[:, 1] * y_std[0].to(DEV) + y_mean[0].to(DEV)
                zmae = (zpred - Yv[:, 1]).abs().mean().item()
                row = {'step': step, 'loss': loss.item(), 'prob_pos': posm, 'prob_neg': negm,
                       'sep': posm - negm, 'z_mae': zmae, 'sec': time.time() - t0}
                log.append(row)
                print(json.dumps(row), flush=True)
    torch.save({'model': model.state_dict(), 'y_mean': y_mean, 'y_std': y_std,
                'chan_mean': mean.cpu(), 'chan_std': std.cpu(),
                'arch': {'in_dim': 1100, 'hidden': (1024, 512, 256), 'out_dim': 4}}, OUT / 'errm_latest.pt')
    (OUT / 'train_log.json').write_text(json.dumps(log))
    print('done', flush=True)

if __name__ == '__main__':
    main()
