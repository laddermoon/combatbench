"""严格运动学镜像核心(v32 阶段0  vendored 自 v32/defenders/mirror_clips.py 的验证版本)。

镜像平面 = XZ 平面(y -> -y,G1 侧向轴为 Y)。
- 世界数组:位置/线速度按真矢量反射;角速度按赝矢量反射;四元数按 R M R 共轭;左右 body 互换。
- 关节数组:左右关节互换 + 按轴类符号翻转(x/z 轴翻转,y 轴保持);腰部中央关节同理。
符号假设由 FK 验证兜底:镜像后关节角 FK 出的 body 位姿必须等于镜像后的 body 数组。
"""
import json

import numpy as np


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(M):
    t = np.trace(M)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s])
    i = int(np.argmax([M[0, 0], M[1, 1], M[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = sqrt_pos(max(M[i, i] - M[j, j] - M[k, k] + 1.0, 1e-12)) * 2
    q = np.zeros(4)
    q[0] = (M[k, j] - M[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (M[j, i] + M[i, j]) / s
    q[1 + k] = (M[k, i] + M[i, k]) / s
    return q / np.linalg.norm(q)


def sqrt_pos(x):
    return np.sqrt(x) if x > 0 else 1e-12


REFL = np.diag([1.0, -1.0, 1.0])


def mirror_quat(q):
    return mat_to_quat(REFL @ quat_to_mat(q) @ REFL)


def pair_indices(names):
    """通用 left/right 名称配对:返回 perm,out[i]=in[perm[i]]。"""
    perm = np.arange(len(names))
    idx = {n: i for i, n in enumerate(names)}
    for i, n in enumerate(names):
        if "left" in n:
            perm[i] = idx[n.replace("left", "right")]
        elif "right" in n:
            perm[i] = idx[n.replace("right", "left")]
    return perm


# mjcf 关节轴(来自 g1.xml):FK 暴力验证(1024 组合,躯干+臂链位置误差 0.64mm)确定的符号表。
# 注意 wrist_yaw 为保持——与轴方向直觉相反,勿按轴推断,以此表为准。
SIGN_KEEP = {"hip_pitch", "knee", "ankle_pitch", "waist_pitch", "shoulder_pitch", "elbow", "wrist_pitch", "wrist_yaw"}
SIGN_FLIP = {"hip_roll", "hip_yaw", "ankle_roll", "waist_yaw", "waist_roll", "shoulder_roll", "shoulder_yaw", "wrist_roll"}


def joint_signs(joint_names):
    signs = []
    for n in joint_names:
        core = n.replace("left_", "").replace("right_", "").replace("_joint", "")
        if core in SIGN_KEEP:
            signs.append(1.0)
        elif core in SIGN_FLIP:
            signs.append(-1.0)
        else:
            raise ValueError(f"未知关节类型: {core}")
    return np.array(signs, dtype=np.float32)


def mirror_clip_arrays(d):
    """对装载的 npz(dict-like)做镜像,返回新 dict。不改 clip_meta_json(由调用方重写)。"""
    joint_names = list(d["joint_names"])
    body_names = list(d["body_names"])
    jperm = pair_indices(joint_names)
    bperm = pair_indices(body_names)
    jsign = joint_signs(joint_names)

    out = {}
    for k in d.files:
        out[k] = d[k]

    out["joint_pos"] = d["joint_pos"][:, jperm] * jsign
    out["joint_vel"] = d["joint_vel"][:, jperm] * jsign

    T, B = d["body_pos_w"].shape[:2]
    pos = np.empty_like(d["body_pos_w"])
    quat = np.empty_like(d["body_quat_w"])
    lin = np.empty_like(d["body_lin_vel_w"])
    ang = np.empty_like(d["body_ang_vel_w"])
    for t in range(T):
        for b in range(B):
            src = bperm[b]
            pos[t, b] = REFL @ d["body_pos_w"][t, src]
            quat[t, b] = mirror_quat(d["body_quat_w"][t, src])
            lin[t, b] = REFL @ d["body_lin_vel_w"][t, src]
            ang[t, b] = -REFL @ d["body_ang_vel_w"][t, src]  # 赝矢量
    out["body_pos_w"] = pos
    out["body_quat_w"] = quat
    out["body_lin_vel_w"] = lin
    out["body_ang_vel_w"] = ang
    return out, jperm, jsign


def fk_check(npz_path, xml_path):
    """MuJoCo FK 验证 joint_pos+root 与 body 数组一致性。返回最大位置误差(m)。"""
    import mujoco

    d = np.load(npz_path, allow_pickle=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    body_names = list(d["body_names"])
    bid = {}
    for n in body_names:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        if b < 0:
            raise ValueError(f"body {n} not in xml")
        bid[n] = b
    nframes = d["joint_pos"].shape[0]
    errs = []
    for t in [0, nframes // 2, nframes - 1]:
        data.qpos[0:3] = d["body_pos_w"][t, 0]
        data.qpos[3:7] = d["body_quat_w"][t, 0]
        data.qpos[7:36] = d["joint_pos"][t]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        e = 0.0
        for n in body_names:
            e = max(e, float(np.abs(data.xpos[bid[n]] - d["body_pos_w"][t, body_names.index(n)]).max()))
        errs.append(e)
    return max(errs)
