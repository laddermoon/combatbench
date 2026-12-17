"""SuperMimic 完整复现版推理引擎(正式/ranking 参赛版)。

来源: combatbench-research/learn/reproduce/supermimic 完整复现(320k iters,
129,487 clips,mean normalized return 0.9532,REPRODUCTION_REPORT.md)。
checkpoint 为复现训练的 actor.pt(GenCoord 表示)。

推理契约(逐项对照上游源码核实,差异为零的设计依据):
  参考窗:   [t, t+5, ..., t+45] 10帧 stride5,钳到 clip 末帧
            (upstream representations.goal_window_indices 精确一致)
  内容:     每帧 [joint_pos(29), joint_vel(29)] 原值不缩放(motion_goal_window)
  锚定:     参考 pelvis 姿态相对当前 root(pelvis)姿态,rot6d(前两行flatten,
            upstream quat_to_rot6d 的行序怪癖原样保留);actor 只给 rel_ori,
            平移反馈是 world-model-only——这是 SuperMimic 的架构设计,不是遗漏
  actor目标: [content 580, rel_ori 60] = 640d
  rep:      [z, g_b, v_b, w_b, qj, vj] 68d root 系(compute_gencoord_state)
  网络:     MultiEncoderAE motion encoder → z32 tanh,decoder(z ++ rep)
  动作:     输出即 canonical normalized(env 内 default + scale*a,
            两边 G1_ACTION_SCALE 同公式同 mjlab1.6 同源,数值一致)
  历史:     history_length=1(上游 evaluate_coverage 默认),无帧间缓冲

与 trackers/gencoord(toy)的关系: 数值上应当比特级一致——toy 本身就是本契约的
忠实移植。两者独立成目录: toy 是研发期遗迹不参与排名;本目录是正式参赛版,
 lineage 独立(直接对照上游源码而非 toy)。若实测出现数值差异,以本版为准并查 toy。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

SMFULL_CKPT = Path('/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/actor.pt')
NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
NUM_JOINTS = 29
REP_STATE_DIM = 68
ACTOR_GOAL_DIM = 640


def quat_apply(q, v):
    qv = q[..., 1:]
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (q[..., :1] * uv + uuv)


def quat_inv(q):
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_apply_inverse(q, v):
    return quat_apply(quat_inv(q), v)


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), dim=-1)


def matrix_from_quat(quaternions):
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((
        1 - two_s * (j*j + k*k), two_s * (i*j - k*r), two_s * (i*k + j*r),
        two_s * (i*j + k*r), 1 - two_s * (i*i + k*k), two_s * (j*k - i*r),
        two_s * (i*k - j*r), two_s * (j*k + i*r), 1 - two_s * (i*i + j*j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def quat_to_rot6d_upstream(q):
    """上游精确 rot6 布局(矩阵前两行 flatten;docstring 说列但代码是行,原样保留)。"""
    return matrix_from_quat(q)[..., :2].flatten(-2, -1)


def gencoord_rep_state(root_pos, root_quat, joint_pos, root_lin_vel, root_ang_vel, joint_vel):
    """[z,g_b,v_b,w_b,qj,vj] 68d,全部 root 系。"""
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


def actor_goal_from_reference(root_quat, ref):
    """640d actor goal: 10帧 × 每帧[qj29,vj29] + rel-anchor-rot6(60d)。

    ref 为已锚定窗;joint 内容锚定不变,rel_ori 在一致刚体变换下不变,
    故锚定变换对本 goal 无影响(数学上恒等),但窗必须是同一世界系。
    """
    jp = ref['joint_pos']
    jv = ref['joint_vel']
    content = torch.cat((jp, jv), dim=-1).reshape(jp.shape[0], -1)
    target_q = ref['body_quat_w'][..., 0, :]  # pelvis(root)
    b, n = target_q.shape[:2]
    root_q = root_quat[:, None, :].expand(b, n, 4).reshape(-1, 4)
    rel_q = quat_mul(quat_inv(root_q), target_q.reshape(-1, 4))
    rel_ori = quat_to_rot6d_upstream(rel_q).reshape(b, -1)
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
    """state-dict 兼容的 supermimic.models.MultiEncoderAE 最小拷贝。"""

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
    """复现 checkpoint 加载 + 输入装配。"""

    def __init__(self, checkpoint, device):
        self.device = device
        self.checkpoint = Path(checkpoint) if checkpoint else SMFULL_CKPT
        self.actor = SuperMimicActor().to(device)
        sd = torch.load(self.checkpoint, map_location=device)
        self.actor.load_state_dict(sd, strict=True)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

    def rep_state(self, entity):
        data = entity.data
        return gencoord_rep_state(
            data.root_link_pos_w, data.root_link_quat_w, data.joint_pos,
            data.root_link_lin_vel_w, data.root_link_ang_vel_w, data.joint_vel,
        )

    @torch.no_grad()
    def act(self, entity, ref):
        rep = self.rep_state(entity)
        goal = actor_goal_from_reference(entity.data.root_link_quat_w, ref)
        return self.actor.forward_motion(rep, goal)
