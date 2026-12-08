"""Validate vectorized reconstruction vs deployment row chain on live data."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

from mjlab_combat.env import make_g1_combat_env  # noqa: E402
from mjlab_combat.policies import ZeroPolicy  # noqa: E402
from holomig.policy import make_policy_pair  # noqa: E402
from planb.adapter import (  # noqa: E402
    ReconstructionInput,
    VectorizedReconstructor,
    KEYPOINT_BODIES,
)
import chain_core  # noqa: E402

STEPS = 120


def body_ids(entity, names):
    return [entity.find_bodies(n, preserve_order=True)[0][0] for n in names]


def main():
    env = make_g1_combat_env(num_envs=1, device="cuda:0", seed=0, auto_reset=False)
    obs, _ = env.reset(seed=0)
    policy_a, _pb = make_policy_pair(device_id=0)
    zero = ZeroPolicy()

    robot = env.scene["robot_a"]
    kp_ids_local = body_ids(robot, KEYPOINT_BODIES)
    # entity-local -> global scene indices for raw warp arrays (cvel/subtree_com)
    body_map = robot.indexing.body_ids.cpu().numpy()
    kp_ids_global = body_map[np.asarray(kp_ids_local)].tolist()
    kp_ids = kp_ids_local
    root_body = robot.indexing.root_body_id

    seq = []
    for t in range(STEPS):
        oa = obs["actor_a"][0].detach().cpu().numpy().astype(np.float32)
        data = robot.data
        raw = data.data  # mjwarp.Data
        seq.append({
            "obs": oa.copy(),
            "kp_pos": data.body_link_pose_w[0, kp_ids, 0:3].cpu().numpy().copy(),
            "kp_quat": data.body_link_pose_w[0, kp_ids, 3:7].cpu().numpy().copy(),
            "kp_cvel": raw.cvel[0, kp_ids_global, :].cpu().numpy().copy(),
            "com": raw.subtree_com[0, root_body].cpu().numpy().copy(),
            "root_pos": data.root_link_pos_w[0].cpu().numpy().copy(),
            "root_quat": data.root_link_quat_w[0].cpu().numpy().copy(),
            "root_lin_vel": data.root_link_lin_vel_w[0].cpu().numpy().copy(),
        })
        act = policy_a.act(oa)
        ob = obs["actor_b"][0].detach().cpu().numpy().astype(np.float32)
        action = torch.cat([
            torch.as_tensor(act, device="cuda:0"),
            torch.as_tensor(zero.act(ob)[0], device="cuda:0"),
        ])
        obs, _r, _term, _to, _x = env.step(action.unsqueeze(0))
    print(f"captured {len(seq)} frames")

    # --- replay through deployment row chain with probe ----------------
    captured = []
    def probe(name, value):
        if name == "upper_obs":
            captured.append(value.copy())

    row = chain_core.RowChain(chain_core.SharedBackbone(
        str(Path(__file__).resolve().parents[1] / "submission" / "assets" / "upper.onnx"),
        str(Path(__file__).resolve().parents[1] / "submission" / "assets" / "lower.onnx"),
        str(Path(__file__).resolve().parents[1] / "submission" / "assets" / "g1.xml"),
        device="cuda",
    ))
    row._probe = probe
    row.reset()
    for frame in seq:
        row.step(frame["obs"])
    print(f"row chain produced {len(captured)} upper obs")

    # --- replay through vectorized reconstruction ----------------------
    recon = VectorizedReconstructor(1, "cuda:0")
    vec_obs = []
    for frame in seq:
        truth = ReconstructionInput(
            torch.tensor(frame["kp_pos"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["kp_quat"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["kp_cvel"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["com"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["root_pos"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["root_quat"][None], device="cuda:0", dtype=torch.float32),
            torch.tensor(frame["root_lin_vel"][None], device="cuda:0", dtype=torch.float32),
        )
        o152 = torch.tensor(frame["obs"][None], device="cuda:0", dtype=torch.float32)
        upper_obs, _info = recon.step(o152, truth)
        vec_obs.append(upper_obs[0].cpu().numpy().copy())

    # --- compare --------------------------------------------------------
    diffs = []
    for i, (a, b) in enumerate(zip(captured, vec_obs)):
        diffs.append(np.abs(a[0] - b).max())
    diffs = np.array(diffs)
    print(f"max abs diff per frame: mean {diffs.mean():.2e} p50 {np.median(diffs):.2e} "
          f"max {diffs.max():.2e} @frame {diffs.argmax()}")
    worst = diffs.argmax()
    a, b = captured[worst][0], vec_obs[worst]
    idx = np.abs(a - b).argmax()
    print(f"worst frame {worst}: worst dim {idx} row {a[idx]:.6f} vec {b[idx]:.6f}")
    report = {
        "frames": len(seq),
        "diff_mean": float(diffs.mean()),
        "diff_max": float(diffs.max()),
        "pass": bool(diffs.max() < 2e-3),
    }
    print("VALIDATION:", "PASS" if report["pass"] else "FAIL", report)


if __name__ == "__main__":
    main()
