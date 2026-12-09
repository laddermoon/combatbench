"""Q2 decisive experiment: are error-model gradients truthful?

Take diffusion samples, optimize the trajectory itself against the frozen error
model (input-space gradient descent), then re-label with REAL rollouts.
Compare real outcomes before/after. Placebo control: random directions of
matched magnitude. If real tracking improves for gradient group but not placebo,
the iterative-optimization IDEA's core mechanism is validated.
"""
import json, time
from pathlib import Path
import torch
import torch.nn as nn

DEV = torch.device('cuda')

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

blob = torch.load('/data1/dev/shot_ws/errmodel_v1/errm_latest.pt', map_location=DEV, weights_only=True)
model = ErrMLP().to(DEV)
model.load_state_dict(blob['model'])
model.eval()
for p in model.parameters(): p.requires_grad_(False)
mean, std = blob['chan_mean'].to(DEV), blob['chan_std'].to(DEV)
y_mean, y_std = blob['y_mean'].to(DEV), blob['y_std'].to(DEV)

W_TERM = 1.0
def cost_fn(x_norm):
    """x_norm (B,50,22) channel-normalized -> scalar cost per row."""
    pred = model(x_norm.reshape(x_norm.shape[0], -1))
    p_term = torch.sigmoid(pred[:, 0])
    z = pred[:, 1] * y_std[0] + y_mean[0]
    xy = pred[:, 2] * y_std[1] + y_mean[1]
    return z + xy + W_TERM * p_term, torch.stack([p_term, z, xy], -1)

def main():
    torch.manual_seed(11)
    gen = torch.load('/data1/dev/shot_ws/samples_v1.pt', map_location='cpu', weights_only=False)['samples'].float()
    # pick 512 samples with highest error-model cost (the informative hard cases)
    with torch.no_grad():
        xn_all = ((gen[:4000] - mean.cpu()) / std.cpu()).to(DEV)
        c, _ = cost_fn(xn_all)
        order = c.argsort(descending=True)
    sel = order[:512]
    base = gen[:4000][sel.cpu()].to(DEV)          # (512,50,22) physical units
    base_n = (base - mean) / std                   # normalized

    # ---- gradient optimization, two variants: unconstrained and trust-region
    def optimize(x0, steps, lr, trust_rms=None):
        x = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        for it in range(steps):
            c, _ = cost_fn(x)
            loss = c.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if trust_rms is not None:
                with torch.no_grad():
                    d = x - x0
                    rms = d.norm(dim=(1, 2), keepdim=True) / (50 * 22) ** 0.5
                    scale = (trust_rms / rms.clamp_min(1e-9)).clamp(max=1.0)
                    x.data = x0 + d * scale
        return x.detach()

    x_unc = optimize(base_n, 200, 0.02, None)
    x_opt = optimize(base_n, 200, 0.02, 0.15)
    with torch.no_grad():
        c_before, parts_before = cost_fn(base_n)
        c_after, parts_after = cost_fn(x_opt)
        c_unc, _ = cost_fn(x_unc)
        step_mag = (x_opt - base_n).norm(dim=(1, 2)) / (50 * 22) ** 0.5
        step_unc = (x_unc - base_n).norm(dim=(1, 2)) / (50 * 22) ** 0.5
    print(json.dumps({'em_cost_before': c_before.mean().item(),
                      'em_cost_trust': c_after.mean().item(), 'step_trust_rms': step_mag.mean().item(),
                      'em_cost_unconstr': c_unc.mean().item(), 'step_unc_rms': step_unc.mean().item()}), flush=True)

    # ---- placebo: random direction, matched magnitude
    torch.manual_seed(99)
    rnd = torch.randn_like(base_n)
    rnd = rnd / rnd.norm(dim=(1, 2), keepdim=True) * (x_opt - base_n).norm(dim=(1, 2))[:, None, None]
    x_rnd = base_n + rnd
    with torch.no_grad():
        c_rnd, _ = cost_fn(x_rnd)
    print(json.dumps({'em_cost_placebo': c_rnd.mean().item()}), flush=True)
    x_unc_out = x_unc

    # ---- denormalize and save all three groups for real rollout labeling
    def denorm(x):
        return (x * std + mean).cpu()
    out = torch.cat([denorm(base_n), denorm(x_opt), denorm(x_rnd), denorm(x_unc_out)], 0)
    torch.save({'segments': out}, '/data1/dev/shot_ws/surgery_input.pt')
    print('groups: 0:512 base, 512:1024 trust-region, 1024:1536 placebo, 1536:2048 unconstrained')
    torch.save({'sel': sel.cpu(), 'em_before': c_before.cpu(), 'em_after': c_after.cpu(), 'em_placebo': c_rnd.cpu()},
               '/data1/dev/shot_ws/surgery_meta.pt')
    print('saved surgery_input.pt', flush=True)

if __name__ == '__main__':
    main()
