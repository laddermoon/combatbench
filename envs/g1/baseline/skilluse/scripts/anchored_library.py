"""AnchoredLibrary:MotionLibrary 的 root-centric 重锚定包装器。

核心机制:每个 env 维护一个 (xy_offset, yaw) 变换。库帧数据在返回前
应用该变换,使得:
- 跳转瞬间:新目标帧的 root 与机器人当前 root 对齐(位置+朝向连续)
- 顺序播放:变换不变,clip 内部位移按原始动捕形态展开

tracker 输入本身是 root-relative 不变量(已验证),此变换主要服务于:
1. reward 中 root_position/root_orientation 的绝对项
2. failure_terms 的绝对 root 检查
3. 机器人在世界系中的实际位移( combat 需要移动能力)
"""
import torch


def yaw_quat_torch(yaw):
    """yaw 角 -> 四元数 (wxyz)。"""
    half = yaw * 0.5
    q = torch.zeros(*yaw.shape, 4, device=yaw.device, dtype=yaw.dtype)
    q[..., 0] = torch.cos(half)
    q[..., 3] = torch.sin(half)
    return q


def quat_mul_torch(q1, q2):
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), dim=-1)


def rot_z(xy, yaw):
    """xy 平面旋转:yaw 角。xy: [..., 2]"""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x = xy[..., 0] * c - xy[..., 1] * s
    y = xy[..., 0] * s + xy[..., 1] * c
    return torch.stack((x, y), dim=-1)


def yaw_of_quat_torch(q):
    """从四元数提取 yaw(wxyz)。"""
    return torch.atan2(
        2.0 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
        1.0 - 2.0 * (q[..., 2] ** 2 + q[..., 3] ** 2),
    )


class AnchoredLibrary:
    """包装 env.library,透明应用 per-env 锚定变换。"""

    def __init__(self, base_library, num_envs, device):
        self._base = base_library
        self.num_envs = num_envs
        self.device = device
        self.xy_offset = torch.zeros(num_envs, 2, device=device)
        self.yaw = torch.zeros(num_envs, device=device)

    # ---- 透明转发 ----
    def __getattr__(self, name):
        return getattr(self._base, name)

    # ---- 锚定控制 ----
    def anchor_at_jump(self, env_ids, motion_ids, frame_ids, robot_root_xy, robot_root_yaw):
        """跳转时计算新变换:使目标帧 root 对齐机器人当前 root。

        yaw_new = robot_yaw - frame_yaw_in_clip
        offset  = robot_xy - R(yaw_new) @ frame_xy_in_clip
        """
        ref = self._base.get_frame(motion_ids, frame_ids)
        fpos = ref['body_pos_w'][:, 0, :]   # pelvis [b, 3]
        fquat = ref['body_quat_w'][:, 0, :]
        fyaw = yaw_of_quat_torch(fquat)
        yaw_new = robot_root_yaw - fyaw
        xy_rot = rot_z(fpos[:, :2], yaw_new)
        offset = robot_root_xy - xy_rot
        self.yaw[env_ids] = yaw_new
        self.xy_offset[env_ids] = offset

    # ---- 变换应用 ----
    def _bcast(self, val, target):
        """val: [B] -> 形状可广播到 target [B, ...] """
        return val.view(-1, *([1] * (target.dim() - 1)))

    def _apply(self, ref, env_ids=None):
        """对 get_frame/get_future 输出应用 per-env 变换。dim0 = env batch。"""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        yaw = self.yaw[env_ids]       # [B]
        off = self.xy_offset[env_ids] # [B, 2]
        out = dict(ref)

        # positions: [B, ..., 3]
        pos = ref['body_pos_w']
        y = self._bcast(yaw, pos[..., 0])
        o = off.view(-1, *([1] * (pos.dim() - 2)), 2)
        xy = rot_z(pos[..., :2], y) + o
        out['body_pos_w'] = torch.cat((xy, pos[..., 2:3]), dim=-1)

        # quats: [B, ..., 4] —— 左乘 yaw quat
        q = ref['body_quat_w']
        yq = yaw_quat_torch(yaw)
        yq = yq.view(-1, *([1] * (q.dim() - 2)), 4).expand_as(q)
        out['body_quat_w'] = quat_mul_torch(yq, q)

        # velocities: 纯旋转 z
        for vk in ('body_lin_vel_w', 'body_ang_vel_w'):
            v = ref[vk]
            yv = self._bcast(yaw, v[..., 0])
            vxy = rot_z(v[..., :2], yv)
            out[vk] = torch.cat((vxy, v[..., 2:3]), dim=-1)
        return out

    def get_frame(self, motion_ids, frame_ids):
        ref = self._base.get_frame(motion_ids, frame_ids)
        # batch 行序 == 查询 env 顺序(调用方按 env 顺序查询)
        env_ids = torch.arange(len(motion_ids), device=self.device)
        return self._apply(ref, env_ids)

    def get_future(self, motion_ids, frame_ids, length):
        ref = self._base.get_future(motion_ids, frame_ids, length)
        env_ids = torch.arange(len(motion_ids), device=self.device)
        return self._apply(ref, env_ids)

    def root_state(self, motion_ids, frame_ids):
        root = self._base.root_state(motion_ids, frame_ids).clone()
        env_ids = torch.arange(len(motion_ids), device=self.device)
        yaw = self.yaw[env_ids]
        xy = rot_z(root[:, :2], yaw) + self.xy_offset[env_ids]
        root[:, 0] = xy[:, 0]; root[:, 1] = xy[:, 1]
        yq = yaw_quat_torch(yaw)
        root[:, 3:7] = quat_mul_torch(yq, root[:, 3:7])
        # 线速度旋转
        vxy = rot_z(root[:, 7:9], yaw)
        root[:, 7] = vxy[:, 0]; root[:, 8] = vxy[:, 1]
        return root
