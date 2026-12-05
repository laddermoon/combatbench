"""Train the unconditional multi-clip TinyMDM SMP motion prior."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from .features import FRAME_FEATURE_DIM
from .motion_inverse import smp_obs_to_motion_frames
from .motion_lib import RoboStrikerMotionLib
from .tinymdm.tinymdm_model import TinyMDMModel


def fixseed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_batch(mlib: RoboStrikerMotionLib, n: int, steps: int, dt: float, chunk: int = 4096) -> torch.Tensor:
    outs = []
    remaining = n
    while remaining > 0:
        b = min(chunk, remaining)
        outs.append(mlib.sample_disc_obs(b, num_steps=steps, dt=dt, global_obs=False, root_height_obs=True))
        remaining -= b
    return torch.cat(outs, dim=0)


@torch.no_grad()
def generate_samples(model: TinyMDMModel, mlib: RoboStrikerMotionLib, out_dir: Path, device, num_samples: int = 8) -> dict:
    model.eval()
    steps = model.num_disc_obs_steps
    channels = model.input_channel
    gen_norm = model.sample_ema(
        shape=(model.input_dim,),
        batch_size=num_samples,
        device=device,
        sampler="ddim",
        num_inference_steps=model.T,
    ) if model.model_ema else model.sample(
        shape=(model.input_dim,), batch_size=num_samples, device=device, sampler="ddim", num_inference_steps=model.T
    )
    gen = model.unnormalize(gen_norm.reshape(num_samples, steps, channels)).detach().cpu()
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = []
    axes = mlib.joint_axes.detach().cpu()
    for i in range(num_samples):
        frames = smp_obs_to_motion_frames(gen[i], axes)  # [H,35]
        np.savez_compressed(
            out_dir / f"sample_{i:03d}.npz",
            frames=frames.numpy().astype(np.float32),
            fps=np.array([mlib.motion_fps[0].item()], dtype=np.float32),
        )
        root_h = frames[:, 2]
        joint_abs = frames[:, 6:].abs()
        metrics.append(
            {
                "sample": i,
                "root_height_mean": float(root_h.mean()),
                "root_height_min": float(root_h.min()),
                "root_height_max": float(root_h.max()),
                "joint_abs_max": float(joint_abs.max()),
                "finite": bool(torch.isfinite(frames).all()),
            }
        )
    summary = {
        "root_height_mean_avg": float(np.mean([m["root_height_mean"] for m in metrics])),
        "root_height_min": float(np.min([m["root_height_min"] for m in metrics])),
        "joint_abs_max": float(np.max([m["joint_abs_max"] for m in metrics])),
        "all_finite": bool(all(m["finite"] for m in metrics)),
        "samples": metrics,
    }
    (out_dir / "sample_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def train(cfg_path: str, out_dir: str, device: str, smoke_iters: int | None = None) -> Path:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, out / "diffusion_config.yaml")
    fixseed(int(cfg.get("seed", 0)))

    dev = torch.device(device)
    mlib = RoboStrikerMotionLib(cfg["data_dir"], cfg["g1_xml"], device=dev)
    input_dim = int(cfg["num_disc_obs_steps"]) * FRAME_FEATURE_DIM
    cfg["input_dim"] = input_dim
    cfg["input_channel"] = FRAME_FEATURE_DIM
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    print(f"[prior] loaded {mlib.num_motions} motions, input_dim={input_dim}, device={dev}", flush=True)
    stat_samples = sample_batch(
        mlib,
        int(cfg["num_samples_stat"]),
        int(cfg["num_disc_obs_steps"]),
        1.0 / float(cfg["control_freq"]),
    )
    model = TinyMDMModel(cfg, dev)
    model.update_normalizer(stat_samples.reshape(stat_samples.shape[0], cfg["num_disc_obs_steps"], FRAME_FEATURE_DIM))
    del stat_samples
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    model.to(dev)
    model.train()
    num_params = sum(p.numel() for p in model.dmodel.parameters() if p.requires_grad)
    print(f"[prior] trainable DiT params: {num_params / 1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(cfg["lr"]))
    writer = SummaryWriter(out / "tb")
    num_iters = int(cfg["num_iterations"] if smoke_iters is None else smoke_iters)
    output_iter = int(cfg["output_iter"])
    loss_sum = 0.0
    loss_count = 0
    t0 = time.time()
    ckpt_path = out / "model.pt"

    for it in range(num_iters):
        batch = mlib.sample_disc_obs(
            int(cfg["batch_size"]),
            num_steps=int(cfg["num_disc_obs_steps"]),
            dt=1.0 / float(cfg["control_freq"]),
            global_obs=bool(cfg["global_obs"]),
            root_height_obs=bool(cfg["root_height_obs"]),
        ).detach()
        batch = model.normalize(batch.reshape(batch.shape[0], cfg["num_disc_obs_steps"], FRAME_FEATURE_DIM)).reshape(batch.shape[0], -1)
        loss = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip_norm", 1.0)))
        opt.step()
        if model.model_ema:
            model.ema_dmodel.update()
        loss_sum += float(loss.item())
        loss_count += 1
        writer.add_scalar("train/loss", float(loss.item()), it)

        if (it + 1) % output_iter == 0 or it + 1 == num_iters:
            avg_loss = loss_sum / max(loss_count, 1)
            samples_summary = generate_samples(model, mlib, out / "samples" / f"iter_{it + 1:07d}", dev)
            torch.save({"model": model.state_dict(), "config": cfg, "iteration": it + 1}, ckpt_path)
            torch.save({"model": model.state_dict(), "config": cfg, "iteration": it + 1}, out / f"model_iter_{it + 1:07d}.pt")
            writer.add_scalar("train/avg_loss", avg_loss, it + 1)
            writer.add_scalar("sample/root_height_mean_avg", samples_summary["root_height_mean_avg"], it + 1)
            writer.add_scalar("sample/root_height_min", samples_summary["root_height_min"], it + 1)
            writer.add_scalar("sample/joint_abs_max", samples_summary["joint_abs_max"], it + 1)
            elapsed = time.time() - t0
            ips = (it + 1) / max(elapsed, 1e-9)
            print(
                f"[prior] iter {it + 1}/{num_iters} loss={avg_loss:.6f} ips={ips:.2f} "
                f"sample_h={samples_summary['root_height_mean_avg']:.3f} finite={samples_summary['all_finite']}",
                flush=True,
            )
            loss_sum = 0.0
            loss_count = 0
            model.train()

    writer.close()
    (out / "train_done.json").write_text(json.dumps({"iterations": num_iters, "seconds": time.time() - t0}, indent=2))
    return ckpt_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "tinymdm_g1_boxing.yaml"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-iters", type=int, default=None)
    args = parser.parse_args()
    train(args.config, args.out_dir, args.device, args.smoke_iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
