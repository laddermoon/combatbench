"""MJLab G1 skill-env adapter for SMP PPO training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab_skill.env_cfg import make_g1_skill_env_cfg

from ppoframework.envs import MultiAgentVecEnv
from ppoframework.types import AgentSpec, MultiAgentStep

from .features import KEY_BODY_NAMES, compute_disc_features, joint_pos_to_rot
from .kinematics import wxyz_to_xyzw, xyzw_to_wxyz
from .motion_lib import MotionWindow, RoboStrikerMotionLib


def make_smp_skill_env(
    num_envs: int,
    device: str,
    seed: int | None = None,
    episode_length_s: float = 10.0,
    render_mode: str | None = None,
    viewer_width: int = 1280,
    viewer_height: int = 720,
) -> ManagerBasedRlEnv:
    """Create the frozen skill env with SMP episode/contact instrumentation."""
    cfg = make_g1_skill_env_cfg(
        num_envs=num_envs,
        seed=seed,
        auto_reset=False,
        viewer_width=viewer_width,
        viewer_height=viewer_height,
    )
    cfg.episode_length_s = float(episode_length_s)
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="nonfoot_ground_contact",
            primary=ContactMatch(
                mode="body",
                pattern=".*",
                entity="robot",
                exclude=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            secondary=ContactMatch(mode="body", pattern="ground", entity="ground"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            history_length=4,
        ),
    )
    return ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)


class InitialStateSampler(Protocol):
    def sample(self, n: int) -> MotionWindow:
        """Sample canonical oldest-to-newest windows [n,H,...]."""


class RSIInitialStateSampler:
    def __init__(self, motion_lib: RoboStrikerMotionLib, num_steps: int, dt: float):
        self.motion_lib = motion_lib
        self.num_steps = num_steps
        self.dt = dt

    def sample(self, n: int) -> MotionWindow:
        return self.motion_lib.sample_motion_window(n, self.num_steps, self.dt)


@dataclass(frozen=True)
class SMPVecEnvConfig:
    data_dir: str
    g1_xml: str
    num_envs: int = 1
    device: str = "cuda:0"
    seed: int | None = None
    episode_length_s: float = 10.0
    control_freq: float = 50.0
    num_hist_steps: int = 10
    contact_force_threshold: float = 1.0
    initialization: str = "rsi"  # rsi | gsi; GSI requires an externally supplied sampler
    render_mode: str | None = None


class G1SMPVecEnv(MultiAgentVecEnv):
    """Single-agent fixed-roster SMP environment.

    The adapter owns episode resets so it can install RSI/GSI initial states and
    preserve the pre-reset terminal observation needed by the PPO framework.
    ``evidence['disc_obs']`` is the post-transition 10-frame SMP feature window.
    """

    def __init__(self, cfg: SMPVecEnvConfig, initial_sampler: InitialStateSampler | None = None):
        self.cfg = cfg
        self.env = make_smp_skill_env(
            num_envs=cfg.num_envs,
            device=cfg.device,
            seed=cfg.seed,
            episode_length_s=cfg.episode_length_s,
            render_mode=cfg.render_mode,
        )
        self.num_envs = int(self.env.num_envs)
        self.device = torch.device(self.env.device)
        self.robot = self.env.scene["robot"]
        self.motion_lib = RoboStrikerMotionLib(cfg.data_dir, cfg.g1_xml, device=self.device)
        if initial_sampler is None:
            if cfg.initialization != "rsi":
                raise ValueError("initial_sampler is required when initialization != rsi")
            initial_sampler = RSIInitialStateSampler(
                self.motion_lib, cfg.num_hist_steps, 1.0 / cfg.control_freq
            )
        self.initial_sampler = initial_sampler

        names = list(KEY_BODY_NAMES)
        self.key_body_ids = torch.tensor(
            self.robot.find_bodies(names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )
        if len(self.key_body_ids) != len(names):
            raise ValueError(f"failed to resolve all key bodies: {names}")
        self.episode_counter = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self.reset_stats = {"contact": 0, "timeout": 0, "total": 0, "len_sum": 0.0, "len_count": 0}
        h = cfg.num_hist_steps
        b = self.num_envs
        j = len(self.motion_lib.joint_names)
        k = len(KEY_BODY_NAMES)
        self.hist_root_pos = torch.zeros(b, h, 3, device=self.device)
        self.hist_root_rot = torch.zeros(b, h, 4, device=self.device)
        self.hist_root_vel = torch.zeros(b, h, 3, device=self.device)
        self.hist_root_ang_vel = torch.zeros(b, h, 3, device=self.device)
        self.hist_joint_pos = torch.zeros(b, h, j, device=self.device)
        self.hist_joint_rot = torch.zeros(b, h, j, 4, device=self.device)
        self.hist_key_pos = torch.zeros(b, h, k, 3, device=self.device)

        obs, _ = self.env.reset()
        rows = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_rows_to_samples(rows)
        obs = self._refresh_obs(rows)
        actor = obs["actor"].to(torch.float32)
        self.agent_spec = AgentSpec(
            agent_ids=("robot",),
            actor_obs_dim=int(actor.shape[-1]),
            critic_obs_dim=int(actor.shape[-1]),
            action_dim=29,
        )
        self._initial_obs = actor.clone()

    def _pack_obs(self, obs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        actor = obs["actor"].to(torch.float32).unsqueeze(1)
        return actor, actor.clone()

    def _refresh_obs(self, rows: torch.Tensor) -> dict:
        self.env.sim.forward()
        self.env.sim.sense()
        return self.env.observation_manager.compute(update_history=True, env_ids=rows)

    def _write_window_state(self, rows: torch.Tensor, window: MotionWindow) -> None:
        n = rows.numel()
        assert window.root_pos.shape[0] == n
        latest = -1
        origins = self.env.scene.env_origins[rows]
        root_pos = window.root_pos[:, latest] + origins
        root_quat_wxyz = xyzw_to_wxyz(window.root_rot[:, latest])
        root_vel = window.root_vel[:, latest]
        root_ang_vel = window.root_ang_vel[:, latest]
        joint_pos = window.joint_pos[:, latest].clone()
        joint_vel = window.joint_vel[:, latest].clone()

        # Do not clip reference states to the action-space soft limits here.  RSI/GSI
        # is a physical state initialization, not an action command; clipping would
        # make the physical pose disagree with the motion-history features.
        root_state = torch.cat([root_pos, root_quat_wxyz, root_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=rows)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=rows)
        self.robot.reset(env_ids=rows)

        # Store the canonical kinematic history in the same world coordinates as
        # the simulator. Constant x/y offsets cancel in SMP features but keeping
        # them explicit makes raw-history continuity easy to audit.
        self.hist_root_pos[rows] = window.root_pos + origins.unsqueeze(1)
        self.hist_root_rot[rows] = window.root_rot
        self.hist_root_vel[rows] = window.root_vel
        self.hist_root_ang_vel[rows] = window.root_ang_vel
        self.hist_joint_pos[rows] = window.joint_pos
        self.hist_joint_rot[rows] = window.joint_rot
        key_pos = window.body_pos.index_select(-2, self.motion_lib.key_body_ids)
        self.hist_key_pos[rows] = key_pos + origins.unsqueeze(1).unsqueeze(1)

    def _reset_rows_to_samples(self, rows: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        # First run the env's own partial reset so episode counters, action state,
        # sensor state, termination state, and observation history are cleared.
        self.env.reset(env_ids=rows)
        window = self.initial_sampler.sample(rows.numel()).to(self.device)
        self._write_window_state(rows, window)
        self.env.sim.forward()
        self.env.sim.sense()
        self.episode_counter[rows] += 1

    def _physical_state(self) -> tuple[torch.Tensor, ...]:
        data = self.robot.data
        root_pos = data.root_link_pos_w
        root_rot = wxyz_to_xyzw(data.root_link_quat_w)
        root_vel = data.root_link_lin_vel_w
        root_ang_vel = data.root_link_ang_vel_w
        joint_pos = data.joint_pos
        joint_rot = joint_pos_to_rot(joint_pos, self.motion_lib.joint_axes)
        key_pos = data.body_link_pos_w.index_select(1, self.key_body_ids)
        return root_pos, root_rot, root_vel, root_ang_vel, joint_pos, joint_rot, key_pos

    def _append_physical_history(self) -> None:
        root_pos, root_rot, root_vel, root_ang_vel, joint_pos, joint_rot, key_pos = self._physical_state()
        for buf, value in (
            (self.hist_root_pos, root_pos),
            (self.hist_root_rot, root_rot),
            (self.hist_root_vel, root_vel),
            (self.hist_root_ang_vel, root_ang_vel),
            (self.hist_joint_pos, joint_pos),
            (self.hist_joint_rot, joint_rot),
            (self.hist_key_pos, key_pos),
        ):
            buf.copy_(torch.roll(buf, shifts=-1, dims=1))
            buf[:, -1] = value

    def _current_disc_obs(self) -> torch.Tensor:
        return compute_disc_features(
            root_pos=self.hist_root_pos,
            root_rot=self.hist_root_rot,
            root_vel=self.hist_root_vel,
            root_ang_vel=self.hist_root_ang_vel,
            joint_rot=self.hist_joint_rot,
            key_pos=self.hist_key_pos,
            global_obs=False,
            root_height_obs=True,
        )

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._initial_obs is not None:
            actor = self._initial_obs
            self._initial_obs = None
        else:
            rows = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self.episode_counter.zero_()
            self._reset_rows_to_samples(rows)
            obs = self._refresh_obs(rows)
            actor = obs["actor"].to(torch.float32)
        actor = actor.unsqueeze(1)
        return actor.clone(), actor.clone()

    def _nonfoot_contact(self) -> torch.Tensor:
        sensor = self.env.scene["nonfoot_ground_contact"]
        force = sensor.data.force
        force_hist = sensor.data.force_history
        if force is None and force_hist is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        hit = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if force is not None:
            mag = torch.linalg.vector_norm(force, dim=-1)
            hit |= (mag > self.cfg.contact_force_threshold).any(dim=-1)
        if force_hist is not None:
            mag_hist = torch.linalg.vector_norm(force_hist, dim=-1)
            hit |= (mag_hist > self.cfg.contact_force_threshold).any(dim=(-1, -2))
        return hit

    def step(self, actions: torch.Tensor) -> MultiAgentStep:
        expected = (self.num_envs, 1, self.agent_spec.action_dim)
        if tuple(actions.shape) != expected:
            raise ValueError(f"actions must have shape {expected}, got {tuple(actions.shape)}")
        raw_obs, _, base_terminated, timeout, extras = self.env.step(actions[:, 0])

        # raw_obs is the post-transition terminal/pre-reset observation because the
        # underlying env has auto_reset=False.
        final_actor = raw_obs["actor"].to(torch.float32).unsqueeze(1).clone()
        final_critic = final_actor.clone()
        self._append_physical_history()
        disc_obs = self._current_disc_obs().clone()
        contact_term = self._nonfoot_contact()
        terminated = (base_terminated.to(torch.bool) | contact_term).clone()
        truncated = timeout.to(torch.bool).clone()
        done = terminated | truncated
        transition_episode_id = self.episode_counter.unsqueeze(-1).expand(self.num_envs, 1).clone()

        done_lens = self.env.episode_length_buf[done].to(torch.float32) if bool(done.any().detach().cpu().item()) else None
        reset_rows = done.nonzero(as_tuple=False).squeeze(-1)
        if reset_rows.numel() > 0:
            self._reset_rows_to_samples(reset_rows)
            post_obs = self._refresh_obs(reset_rows)
        else:
            post_obs = raw_obs
        next_actor = post_obs["actor"].to(torch.float32).unsqueeze(1).clone()
        next_critic = next_actor.clone()

        self.reset_stats["contact"] += int(((contact_term & done)).sum().detach().cpu().item())
        self.reset_stats["timeout"] += int((truncated & done).sum().detach().cpu().item())
        self.reset_stats["total"] += int(done.sum().detach().cpu().item())
        if done_lens is not None:
            self.reset_stats["len_sum"] += float(done_lens.sum().detach().cpu().item())
            self.reset_stats["len_count"] += int(done_lens.numel())
        evidence = {
            "disc_obs": disc_obs.unsqueeze(1),
            "nonfoot_contact": contact_term.unsqueeze(1),
            "root_height": self._physical_state()[0][:, 2].unsqueeze(1),
        }
        return MultiAgentStep(
            next_obs=next_actor,
            next_critic_obs=next_critic,
            final_obs=final_actor,
            final_critic_obs=final_critic,
            transition_valid=torch.ones(self.num_envs, 1, dtype=torch.bool, device=self.device),
            terminated=terminated.unsqueeze(1),
            truncated=truncated.unsqueeze(1),
            env_done=done.clone(),
            episode_id=transition_episode_id,
            evidence=evidence,
            info={"mjlab_extras": extras},
        )

    def close(self) -> None:
        self.env.close()
