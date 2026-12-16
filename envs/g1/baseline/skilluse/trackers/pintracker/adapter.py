"""PinTracker-S/L CombatBench standard adapters.

PinTracker is not part of MotionChallenge, so this adapter implements its public
inference contract directly: ten-step proprio history, f+1..f+10 torso-anchor goal,
and reference-skip normalized actions.
"""
from __future__ import annotations

import torch

from pintracker_impl import (
    G1_JOINTS, HIST, NJ, OBS_DIM, gravity_b, load_actor, quat_apply_inv,
    quat_conj, quat_mul, rot6d,
)
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker

SMALL_CKPT = '/data1/dev/tracker_scout/materials/pintracker/pintracker_g1_small_full.pt'
BIG_CKPT = '/data1/dev/tracker_scout/materials/pintracker/pintracker_g1_big_full.pt'
ANCHOR_BODY = 'torso_link'


class PinTrackerBase(MotionTrackerAdapter):
    ref_spec = ReferenceSpec(offsets=tuple(range(1, 11)))  # f+1..f+10
    proprio_history_len = HIST
    required_body_names = (ANCHOR_BODY,)
    default_checkpoint = SMALL_CKPT

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        self.actor = load_actor(checkpoint or self.default_checkpoint, device)
        self._init_history(OBS_DIM)
        self.prev_action = torch.zeros(2, num_envs, NJ, device=device)
        self.ent_to_tracker = self.joint_perm(action_spec.joint_names_entity, G1_JOINTS)
        self.tracker_to_ent = self.joint_perm(G1_JOINTS, action_spec.joint_names_entity)
        self.lib_to_tracker = self.joint_perm(action_spec.joint_names_library, G1_JOINTS)
        self.default_q = self.actor.ref_q0.to(device).float()
        self.scale = self.actor.ref_scale.to(device).float()

    def reset(self, env_ids, rb=None):
        super().reset(env_ids, rb)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        if rb is None:
            self.prev_action[:, env_ids] = 0.0
        else:
            self.prev_action[rb, env_ids] = 0.0

    def _obs_frame(self, entity, rb):
        data = entity.data
        q = data.joint_pos[:, self.ent_to_tracker]
        qd = data.joint_vel[:, self.ent_to_tracker]
        quat = data.root_link_quat_w
        gyro = quat_apply_inv(quat, data.root_link_ang_vel_w)
        grav = gravity_b(quat)
        return torch.cat((q - self.default_q, qd, gyro, grav, self.prev_action[rb]), dim=-1)

    def _goal(self, entity, window: RawRefWindow):
        ref = self.anchored_frames(window)
        anchor_idx = list(window.body_names).index(ANCHOR_BODY)
        ent_anchor_idx = list(entity.body_names).index(ANCHOR_BODY)
        ap = entity.data.body_link_pos_w[:, ent_anchor_idx]
        aq = entity.data.body_link_quat_w[:, ent_anchor_idx]
        r_ap = ref['body_pos_w'][:, :, anchor_idx]
        r_aq = ref['body_quat_w'][:, :, anchor_idx]
        rel_p = quat_apply_inv(aq[:, None, :].expand_as(r_aq), r_ap - ap[:, None, :])
        rel_q = rot6d(quat_mul(quat_conj(aq[:, None, :]).expand_as(r_aq), r_aq))
        jp = ref['joint_pos'][:, :, self.lib_to_tracker]
        jv = ref['joint_vel'][:, :, self.lib_to_tracker] / 5.0
        return torch.cat((jp, jv, rel_p, rel_q), dim=-1).flatten(1)

    @torch.no_grad()
    def act(self, entity, window: RawRefWindow, rb):
        obs = self._obs_frame(entity, rb)
        hist = self.hist_push(rb, obs)
        action = self.actor(hist, self._goal(entity, window)).float()
        self.prev_action[rb] = action.detach()
        q_des = self.default_q + self.scale * action       # tracker joint order
        q_des_ent = q_des[:, self.tracker_to_ent]
        return self.to_canonical(q_des_ent)


@register_tracker
class PinTrackerSmallAdapter(PinTrackerBase):
    name = 'pintracker-s'
    default_checkpoint = SMALL_CKPT
    trainable = True


@register_tracker
class PinTrackerLargeAdapter(PinTrackerBase):
    name = 'pintracker-l'
    default_checkpoint = BIG_CKPT
    trainable = False
