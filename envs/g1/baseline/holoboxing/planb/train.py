"""Plan B PPO finetuning of the HoloBoxing upper policy in the mjlab combat env.

Fidelity notes:
- Actor/normalizer/decoder use the ORIGINAL holoboxing training classes,
  bit-verified against the deployed upper.onnx (max diff 2.4e-6).
- DEVIATION: exploration is a plain Normal distribution. The original training
  used exploration_rho=0.9 temporally-correlated noise (mode machine); we use
  independent Gaussian noise per step. Recorded as a fidelity deviation.
- Critic is fresh, trained on mjlab's native critic obs (339), since the
  original critic input format is tied to the IsaacLab training host.
- v1: ego (robot_a) trains; opponent (robot_b) is the frozen initial policy
  acting deterministically (mean latent, no noise).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")
sys.path.insert(0, "/data1/mono/things/combatbench-research/learn/HoloMotion")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_combat.env import make_g1_combat_env  # noqa: E402

from holoboxing.training.export import load_policy  # noqa: E402
from holoboxing.training.spherical_actor import actor_from_state  # noqa: E402
from holoboxing.training.spherical_rl import SphericalActorCritic  # noqa: E402
from holoboxing.training.tasks.combat.config.sandbag import TrainConfig  # noqa: E402
from holoboxing.training.rsl_rl.modules.normalization import ActorNormalizer  # noqa: E402

from .adapter import VectorizedReconstructor, ReconstructionInput, KEYPOINT_BODIES  # noqa: E402
from .lower_chain import VectorizedLowerChain, COMMAND_LINK_NAMES, LOWER_ONNX  # noqa: E402

CHECKPOINT = "/data1/mono/things/combatbench-research/learn/reproduce/holoboxing/runs/paper/boxing-rl-long/model_640.pt"


def body_ids_local(entity, names):
    return [entity.find_bodies(n, preserve_order=True)[0][0] for n in names]


class FighterTruthExtractor:
    def __init__(self, entity, device):
        self.entity = entity
        self.device = device
        self.kp_local = body_ids_local(entity, KEYPOINT_BODIES)
        self.link14_local = body_ids_local(entity, COMMAND_LINK_NAMES)
        body_map = entity.indexing.body_ids.cpu().numpy()
        self.kp_global = torch.tensor(
            body_map[np.asarray(self.kp_local)], dtype=torch.long, device=device
        )
        self.root_body = entity.indexing.root_body_id

    def read(self):
        data = self.entity.data
        raw = data.data
        return {
            "kp_pos": data.body_link_pose_w[:, self.kp_local, 0:3],
            "kp_quat": data.body_link_pose_w[:, self.kp_local, 3:7],
            "kp_cvel": raw.cvel[:, self.kp_global, :],
            "com": raw.subtree_com[:, self.root_body, :],
            "root_pos": data.root_link_pos_w,
            "root_quat": data.root_link_quat_w,
            "root_lin_vel": data.root_link_lin_vel_w,
            "link14_pos": data.body_link_pose_w[:, self.link14_local, 0:3],
            "link14_quat": data.body_link_pose_w[:, self.link14_local, 3:7],
            "jpos": data.joint_pos, "jvel": data.joint_vel,
        }


def truth_input(truth):
    return ReconstructionInput(
        truth["kp_pos"], truth["kp_quat"], truth["kp_cvel"], truth["com"],
        truth["root_pos"], truth["root_quat"], truth["root_lin_vel"],
    )


def transform14(truth, rel_rot, root_pos_est, q_root_est):
    from .adapter import quat_mul_wxyz, quat_inv_wxyz
    delta = truth["link14_pos"] - truth["root_pos"].unsqueeze(1)
    pos = root_pos_est.unsqueeze(1) + torch.einsum("bij,bkj->bki", rel_rot, delta)
    q_rel = quat_mul_wxyz(q_root_est, quat_inv_wxyz(truth["root_quat"]))
    quat = quat_mul_wxyz(q_rel.unsqueeze(1).expand(-1, 14, -1), truth["link14_quat"])
    return pos, quat


def normalize_obs(normalizer, obs):
    history = obs[..., :1080]
    current = history[..., -108:]
    other = obs[..., 1080:1095]
    task = torch.cat((current, other), -1)
    return normalizer(dict(self=current, task=task, history=history))


class ChainState:
    def __init__(self, num_envs, device, lower_session):
        self.recon = VectorizedReconstructor(num_envs, device)
        self.lower = VectorizedLowerChain(num_envs, device, lower_session=lower_session)

    def reset(self, mask):
        self.recon.reset(mask)
        self.lower.reset(mask)


def run_chain(chain, obs152, truth, target225):
    """Advance lower chain with an already-decoded target pose.
    NOTE: reconstruction must have been stepped for this fighter already this tick."""
    info = chain.recon.last_info
    pos14, quat14 = transform14(truth, info["rel_rot"], info["root_pos_est"], info["q_root_est"])
    truth14 = {
        "link_pos": pos14, "link_quat": quat14,
        "grav_b": obs152[:, 6:9], "ang_vel_b": obs152[:, 3:6],
        "jpos_abs": truth["jpos"], "jvel": truth["jvel"],
    }
    return chain.lower.step(target225, truth14, info["root_pos_est"], info["q_root_est"], obs152)


def load_sac(device):
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = TrainConfig(**saved["config"])
    actor_state = {
        n.removeprefix("taskpolicy_ego."): v
        for n, v in saved["policy"].items() if n.startswith("taskpolicy_ego.")
    }
    actor = actor_from_state(actor_state, saved["policy_spec"], config)
    sac = SphericalActorCritic(actor, config)
    sac.load_state_dict(saved["policy"], strict=True)
    sac.to(device)
    norm_state = {
        n.removeprefix("actor_ego."): v
        for n, v in saved["normalizers"].items() if n.startswith("actor_ego.")
    }
    normalizer = ActorNormalizer(until=int(norm_state["until"]))
    normalizer.load_state_dict(norm_state, strict=True)
    normalizer.to(device)
    for p in normalizer.parameters():
        p.requires_grad_(False)
    return sac, normalizer, config, saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--steps-per-env", type=int, default=24)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/planb_v1")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--opp-refresh", type=int, default=100,
                    help="snapshot ego into opponent pool every N updates (0=never)")
    ap.add_argument("--resume", default=None,
                    help="resume ego+critic from a planb checkpoint")
    ap.add_argument("--entropy-coef", type=float, default=0.005)
    ap.add_argument("--pool-size", type=int, default=4,
                    help="max lagged ego snapshots in opponent pool (original always included)")
    args = ap.parse_args()

    dev = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    B = args.num_envs

    env = make_g1_combat_env(num_envs=B, device=dev, seed=0, auto_reset=True)
    obs, _ = env.reset(seed=0)
    CRITIC_DIM = obs["critic"].shape[-1]
    print(f"critic obs dim: {CRITIC_DIM}", flush=True)

    sac, normalizer, config, saved = load_sac(dev)
    # freeze opponent decoder reuse: opponent uses same sac weights deterministically
    critic = torch.nn.Sequential(
        torch.nn.Linear(CRITIC_DIM, 256), torch.nn.ELU(),
        torch.nn.Linear(256, 128), torch.nn.ELU(),
        torch.nn.Linear(128, 1),
    ).to(dev)
    if args.resume:
        res = torch.load(args.resume, map_location="cpu", weights_only=False)
        sac.load_state_dict(res["policy"], strict=True)
        critic.load_state_dict(res["critic_mjlab"])
        print(f"resumed ego+critic from {args.resume} (update {res.get('update')})", flush=True)

    trainable = list(sac.taskpolicy_ego.latent_policy.parameters()) + [sac.std_ego] + list(critic.parameters())
    opt = torch.optim.Adam(trainable, lr=args.lr)
    # freeze everything else
    for n, p in sac.named_parameters():
        if not any(p is q for q in trainable):
            p.requires_grad_(False)

    extract_a = FighterTruthExtractor(env.scene["robot_a"], dev)
    extract_b = FighterTruthExtractor(env.scene["robot_b"], dev)
    import onnxruntime as ort
    lower_session = ort.InferenceSession(
        LOWER_ONNX, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    chain_a = ChainState(B, dev, lower_session)
    chain_b = ChainState(B, dev, lower_session)

    # opponent pool: index 0 is ALWAYS the original initial policy (contact pressure);
    # lagged ego snapshots appended every opp-refresh updates.
    import copy
    opp_pool = [copy.deepcopy(sac.taskpolicy_opponent.latent_policy.state_dict())]
    opp_current = 0

    gamma, lam, clip = 0.99, 0.95, 0.2
    epochs, minibatches = 5, 4
    entropy_coef, vf_coef = args.entropy_coef, 1.0

    log_path = out / "train.log"
    t_start = time.time()
    for update in range(args.updates):
        t0 = time.time()
        store = {k: [] for k in ("nobs", "cobs", "action", "logprob", "reward", "done", "value")}
        for step in range(args.steps_per_env):
            truth_a = extract_a.read()
            truth_b = extract_b.read()
            oa, ob = obs["actor_a"], obs["actor_b"]

            upper_obs_a, info_a = chain_a.recon.step(oa, truth_input(truth_a))
            chain_a.recon.last_info = info_a
            upper_obs_b, info_b = chain_b.recon.step(ob, truth_input(truth_b))
            chain_b.recon.last_info = info_b

            with torch.no_grad():
                nobs_a = normalize_obs(normalizer, upper_obs_a)
                mean = sac.actor_mean("ego", nobs_a)
                std = sac.std_ego.exp().clamp(1e-4, 10).expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                action = dist.sample()
                logprob = dist.log_prob(action).sum(-1)
                target_a = sac.execute("ego", action)
                value = critic(obs["critic"]).squeeze(-1)

                nobs_b = normalize_obs(normalizer, upper_obs_b)
                mean_b = sac.actor_mean("opponent", nobs_b)
                target_b = sac.execute("opponent", mean_b)

            raw_a = run_chain(chain_a, oa, truth_a, target_a.detach())
            raw_b = run_chain(chain_b, ob, truth_b, target_b.detach())

            store["nobs"].append(nobs_a.detach())
            store["cobs"].append(obs["critic"].detach())
            store["action"].append(action.detach())
            store["logprob"].append(logprob.detach())
            store["value"].append(value.detach())

            obs, reward, terminated, time_out, extras = env.step(torch.cat((raw_a, raw_b), -1))
            r = reward.squeeze(-1) if reward.ndim > 1 else reward
            done = (terminated | time_out).float()
            store["reward"].append(r.detach())
            store["done"].append(done)
            if done.any():
                chain_a.reset(done.bool())
                chain_b.reset(done.bool())

        with torch.no_grad():
            last_value = critic(obs["critic"]).squeeze(-1)
        T = args.steps_per_env
        rewards = torch.stack(store["reward"])
        dones = torch.stack(store["done"])
        values = torch.stack(store["value"])
        adv = torch.zeros_like(rewards)
        lastgae = torch.zeros_like(rewards[0])
        for t in reversed(range(T)):
            nextvalue = last_value if t == T - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * nextvalue * nonterminal - values[t]
            lastgae = delta + gamma * lam * nonterminal * lastgae
            adv[t] = lastgae
        returns = adv + values

        b_nobs = torch.cat(store["nobs"])
        b_cobs = torch.cat(store["cobs"])
        b_act = torch.cat(store["action"])
        b_logprob = torch.cat(store["logprob"])
        b_adv = adv.flatten()
        b_ret = returns.flatten()
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        n = b_nobs.shape[0]
        idx = torch.arange(n, device=dev)
        pl = vl = ent = 0.0
        for ep in range(epochs):
            perm = idx[torch.randperm(n)]
            for mb in range(minibatches):
                sel = perm[mb * n // minibatches:(mb + 1) * n // minibatches]
                mean = sac.actor_mean("ego", b_nobs[sel])
                std = sac.std_ego.exp().clamp(1e-4, 10).expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                lp = dist.log_prob(b_act[sel]).sum(-1)
                ratio = (lp - b_logprob[sel]).exp()
                pg_loss = -torch.min(ratio * b_adv[sel], ratio.clamp(1 - clip, 1 + clip) * b_adv[sel]).mean()
                v = critic(b_cobs[sel]).squeeze(-1)
                v_loss = ((v - b_ret[sel]) ** 2).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = pg_loss + vf_coef * v_loss - entropy_coef * entropy
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                pl, vl, ent = pg_loss.item(), v_loss.item(), entropy.item()

        if args.opp_refresh and update > 0 and update % args.opp_refresh == 0:
            snap = copy.deepcopy(sac.taskpolicy_ego.latent_policy.state_dict())
            opp_pool.append(snap)
            if len(opp_pool) > 1 + args.pool_size:
                opp_pool.pop(1)  # drop oldest lagged snapshot, keep original at 0
            print(f"update {update}: ego snapshot added to pool (size {len(opp_pool)})", flush=True)

        # sample this update's opponent uniformly from pool
        opp_current = int(torch.randint(len(opp_pool), (1,)).item())
        sac.taskpolicy_opponent.latent_policy.load_state_dict(opp_pool[opp_current])

        line = (f"update {update} [opp{opp_current}]: reward {rewards.mean().item():.4f} ret {returns.mean().item():.3f} "
                f"pg {pl:.4f} vf {vl:.4f} ent {ent:.2f} wall {time.time() - t0:.1f}s")
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

        if (update + 1) % args.save_every == 0 or update == args.updates - 1:
            torch.save({
                "policy": sac.state_dict(),
                "critic_mjlab": critic.state_dict(),
                "update": update + 1,
                "normalizers": {"actor_ego." + k: v for k, v in normalizer.state_dict().items()},
                "config": saved["config"],
                "policy_spec": saved["policy_spec"],
                "format": saved["format"],
                "opp_pool_size": len(opp_pool),
            }, out / f"model_{update + 1}.pt")

    print(f"done in {time.time() - t_start:.0f}s, checkpoints in {out}", flush=True)


if __name__ == "__main__":
    main()
