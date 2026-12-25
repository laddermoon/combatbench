"""SuperMimic 低层 tracker 推理引擎(v32 原生拷贝)。

契约来源: combatbench-research supermimic 完整复现(320k iters,
mean normalized return 0.9532)。本文件是 skilluse/trackers/supermimic/
supermimic_impl.py 数学内核的独立拷贝(用户裁决:v32 不 import 旧栈,
只抽取必要精髓)。推理契约要点:

  参考窗:   [t, t+5, ..., t+45] 10 帧 stride 5,越界钳到 clip 末帧
  内容:     每帧 [joint_pos(29), joint_vel(29)] 原值不缩放 → 580d
  rel_ori:  参考 pelvis 姿态相对当前 root 姿态,rot6d 前两行 flatten → 60d
  actor目标: 580 + 60 = 640d;rep: [z,g_b,v_b,w_b,qj,vj] 68d root 系
  动作:     输出即 canonical normalized(env 内 default + scale*a)
  历史:     history_length=1,无帧间缓冲

关键架构事实: goal 内容全部为关节空间量 + 相对姿态,锚定变换(世界系
yaw/xy 重定位)对该 goal 数学上恒等无影响——因此 v32 运行时不需要任何
世界系锚定变换机制,播放状态就是纯粹的 (clip, frame) 指针。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .quatmath import quat_apply_inverse, quat_inv, quat_mul, quat_to_rot6d

NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
NUM_JOINTS = 29
REP_STATE_DIM = 68
ACTOR_GOAL_DIM = 640

DEFAULT_CKPT = '/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt'


def gencoord_rep_state(root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel):
    """[z, g_b, v_b, w_b, qj, vj] 68d,全部 root 系。"""
    world_down = torch.zeros_like(root_lin_vel)
    world_down[..., 2] = -1.0
    return torch.cat((
        root_pos[..., 2:3],
        quat_apply_inverse(root_quat, world_down),
        quat_apply_inverse(root_quat, root_lin_vel),
        quat_apply_inverse(root_quat, root_ang_vel),
        joint_pos,
        joint_vel,
    ), dim=-1)


def actor_goal_from_reference(root_quat: torch.Tensor, ref_joint_pos: torch.Tensor,
                              ref_joint_vel: torch.Tensor, ref_pelvis_quat: torch.Tensor) -> torch.Tensor:
    """640d actor goal。

    root_quat:        (B, 4) 当前 root 姿态(wxyz)
    ref_joint_pos:    (B, 10, 29) 参考窗关节角
    ref_joint_vel:    (B, 10, 29) 参考窗关节角速度
    ref_pelvis_quat:  (B, 10, 4) 参考窗 pelvis 姿态
    """
    content = torch.cat((ref_joint_pos, ref_joint_vel), dim=-1).reshape(root_quat.shape[0], -1)
    b, n = ref_pelvis_quat.shape[:2]
    root_q = root_quat[:, None, :].expand(b, n, 4).reshape(-1, 4)
    rel_q = quat_mul(quat_inv(root_q), ref_pelvis_quat.reshape(-1, 4))
    rel_ori = quat_to_rot6d(rel_q).reshape(b, -1)
    return torch.cat((content, rel_ori), dim=-1)


class FrozenEmpiricalNormalization(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.eps = 1e-2
        self.register_buffer('_mean', torch.zeros(1, dim))
        self.register_buffer('_var', torch.ones(1, dim))
        self.register_buffer('_std', torch.ones(1, dim))
        self.register_buffer('count', torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return (x - self._mean) / (self._std + self.eps)


def build_mlp(input_dim, hidden_dims, output_dim):
    layers = []
    cur = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(cur, h), nn.LayerNorm(h), nn.GELU()]
        cur = h
    layers.append(nn.Linear(cur, output_dim))
    return nn.Sequential(*layers)


class SuperMimicActor(nn.Module):
    """state-dict 兼容的 supermimic MultiEncoderAE 最小拷贝。"""

    def __init__(self):
        super().__init__()
        hidden = (2048, 1024, 512, 256)
        self.obs_normalizer = FrozenEmpiricalNormalization(REP_STATE_DIM)
        self.goal_normalizers = nn.ModuleDict({
            'motion': FrozenEmpiricalNormalization(ACTOR_GOAL_DIM),
            'velocity': FrozenEmpiricalNormalization(3),
        })
        self.encoders = nn.ModuleDict({
            'motion': build_mlp(ACTOR_GOAL_DIM, hidden, 32),
            'velocity': build_mlp(3, hidden, 32),
        })
        self.decoder = build_mlp(32 + REP_STATE_DIM, hidden, NUM_JOINTS)

    def forward_motion(self, rep_state, goal_motion):
        goal_n = self.goal_normalizers['motion'](goal_motion)
        z = torch.tanh(self.encoders['motion'](goal_n))
        hist_n = self.obs_normalizer(rep_state.unsqueeze(1))
        return self.decoder(torch.cat((z, hist_n.flatten(start_dim=1)), dim=-1))


class SuperMimicTracker:
    """复现 checkpoint 加载 + 单控步推理。"""

    def __init__(self, checkpoint: str | None, device: str):
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint else Path(DEFAULT_CKPT)
        if not self.checkpoint.exists():
            raise FileNotFoundError(f'SuperMimic checkpoint 不存在: {self.checkpoint}')
        self.actor = SuperMimicActor().to(device)
        sd = torch.load(self.checkpoint, map_location=device, weights_only=True)
        self.actor.load_state_dict(sd, strict=True)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

    @staticmethod
    def rep_state(entity) -> torch.Tensor:
        data = entity.data
        return gencoord_rep_state(
            data.root_link_pos_w, data.root_link_quat_w, data.joint_pos,
            data.root_link_lin_vel_w, data.root_link_ang_vel_w, data.joint_vel,
        )

    @torch.no_grad()
    def act(self, entity, ref_joint_pos, ref_joint_vel, ref_pelvis_quat) -> torch.Tensor:
        """单控制步推理 → (B, 29) canonical normalized 关节动作。"""
        rep = self.rep_state(entity)
        goal = actor_goal_from_reference(
            entity.data.root_link_quat_w, ref_joint_pos, ref_joint_vel, ref_pelvis_quat)
        return self.actor.forward_motion(rep, goal)
