"""Offline BC training of the CPose student (DAGGER_DESIGN step 2).

Student: proprio97 + CPoseClip110 -> action29, MLP. Trained purely supervised on
teacher rollout triples. Clip-level holdout: generalization is measured on clips
never seen in training (row-level splits would leak — adjacent frames within a
clip are near-duplicates).

Usage:
    python3 train_bc.py --data /data1/dev/unisupermimic_ws/bc_data/bc_v1.pt \
        --out /data1/dev/unisupermimic_ws/bc_runs/v1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

PROPRIO_DIM = 97
CPOSE_DIM = 110
ACTION_DIM = 29


class StudentMLP(nn.Module):
    def __init__(self, hidden=(512, 256, 128), in_dim=PROPRIO_DIM + CPOSE_DIM, out_dim=ACTION_DIM):
        super().__init__()
        layers, prev = [], in_dim
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ELU()]
            prev = width
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--holdout-every", type=int, default=10,
                        help="every Nth clip (sorted) goes to the generalization holdout")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.data, weights_only=False)
    clip_id = data["clip_id"]
    num_clips = len(data["clip_names"])
    order = sorted(range(num_clips), key=lambda i: data["clip_names"][i])
    holdout_clips = set(order[args.holdout_every // 2 :: args.holdout_every])
    is_holdout = torch.tensor([int(c in holdout_clips) for c in clip_id.tolist()], dtype=torch.bool)

    x_all = torch.cat((data["proprio97"].float(), data["cpose110"].float()), dim=-1)
    y_all = data["action29"].float()
    x_train, x_test = x_all[~is_holdout], x_all[is_holdout]
    y_train, y_test = y_all[~is_holdout], y_all[is_holdout]

    mean = x_train.mean(0)
    std = x_train.std(0).clamp_min(1e-6)
    # dead dims (constant channels, e.g. unused) must not blow up after normalization
    x_train = ((x_train - mean) / std).to(device)
    x_test = ((x_test - mean) / std).to(device)
    y_train, y_test = y_train.to(device), y_test.to(device)

    model = StudentMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    n = x_train.shape[0]
    steps_per_epoch = (n + args.batch - 1) // args.batch
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps)

    args.out.mkdir(parents=True, exist_ok=True)
    log = {"holdout_clips": sorted(holdout_clips), "holdout_clip_names": sorted(data["clip_names"][i] for i in holdout_clips), "epochs": []}
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        model.train()
        for start in range(0, n, args.batch):
            idx = perm[start : start + args.batch]
            loss = torch.nn.functional.mse_loss(model(x_train[idx]), y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            train_mse = tot / n
            test_mse = torch.nn.functional.mse_loss(model(x_test), y_test).item()
            # per-dim normalized error spread: how errors distribute across joints
            err = (model(x_test) - y_test).abs().mean(0)
        log["epochs"].append({"epoch": epoch, "train_mse": train_mse, "test_mse": test_mse})
        if epoch % 10 == 9 or epoch == 0:
            print(f"ep {epoch}: train {train_mse:.4f} test {test_mse:.4f} "
                  f"joint-err max {err.max().item():.3f} mean {err.mean().item():.3f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(
        {
            "model": model.state_dict(),
            "hidden": (512, 256, 128),
            "x_mean": mean,
            "x_std": std,
            "in_dim": PROPRIO_DIM + CPOSE_DIM,
            "out_dim": ACTION_DIM,
            "proprio_dim": PROPRIO_DIM,
            "cpose_dim": CPOSE_DIM,
            "final": log["epochs"][-1],
            "holdout_clip_names": log["holdout_clip_names"],
        },
        args.out / "student_bc.pt",
    )
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved -> {args.out}/student_bc.pt  final test_mse {log['epochs'][-1]['test_mse']:.4f}")


if __name__ == "__main__":
    main()
