"""镜像 defender 动作库 clip:右架 -> 左架(严格运动学镜像 + MuJoCo FK 数值验证)。

镜像平面 = XZ 平面(y -> -y,G1 侧向轴为 Y)。
- 世界数组:位置/线速度按真矢量反射;角速度按赝矢量反射;四元数按 R M R 共轭;左右 body 互换。
- 关节数组:左右关节互换 + 按轴类符号翻转(x/z 轴翻转,y 轴保持);腰部中央关节同理。
符号假设由 FK 验证兜底:镜像后关节角 FK 出的 body 位姿必须等于镜像后的 body 数组。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

# ---------- 四元数工具(wxyz) ----------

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
    s = np.sqrt(max(M[i, i] - M[j, j] - M[k, k] + 1.0, 1e-12)) * 2
    q = np.zeros(4)
    q[0] = (M[k, j] - M[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (M[j, i] + M[i, j]) / s
    q[1 + k] = (M[k, i] + M[i, k]) / s
    return q / np.linalg.norm(q)


REFL = np.diag([1.0, -1.0, 1.0])


def mirror_quat(q):
    """R M R 共轭:跨 XZ 平面镜像旋转。"""
    return mat_to_quat(REFL @ quat_to_mat(q) @ REFL)


# ---------- 左右配对 ----------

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


# mjcf 关节轴(来自 g1.xml):0=hip_pitch..按 npz joint_names 顺序
# FK 暴力验证(1024 组合,躯干+臂链位置误差 0.64mm)确定的符号表。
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


def mirror_clip(d):
    joint_names = list(d["joint_names"])
    body_names = list(d["body_names"])
    jperm = pair_indices(joint_names)
    bperm = pair_indices(body_names)
    jsign = joint_signs(joint_names)

    out = {}
    for k in d.files:
        out[k] = d[k]

    # 关节:换序 + 符号
    out["joint_pos"] = d["joint_pos"][:, jperm] * jsign
    out["joint_vel"] = d["joint_vel"][:, jperm] * jsign

    # body 世界数组:先左右互换,再逐帧反射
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
            ang[t, b] = -REFL @ d["body_ang_vel_w"][t, src]  # 赝矢量: det(R)R = -R
    out["body_pos_w"] = pos
    out["body_quat_w"] = quat
    out["body_lin_vel_w"] = lin
    out["body_ang_vel_w"] = ang

    meta = json.loads(str(d["clip_meta_json"]))
    meta["mirrored"] = True
    meta["mirror_of"] = meta["clip_id"]
    meta["clip_id"] = meta["clip_id"] + "_southpaw"
    out["clip_meta_json"] = json.dumps(meta)
    return out, jperm, jsign


# ---------- FK 验证 ----------

def fk_check(npz_path, xml_path, mirrored=False):
    """用 MuJoCo FK 验证 joint_pos+root 与 body 数组的一致性。返回最大位置误差(m)。"""
    import mujoco

    d = np.load(npz_path, allow_pickle=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    body_names = list(d["body_names"])
    # npz body -> mujoco body id 映射
    bid = {}
    for n in body_names:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        if b < 0:
            return None, f"body {n} not in xml"
        bid[n] = b
    pelvis = body_names[0]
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
    return max(errs), pelvis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dynlib_def 目录")
    ap.add_argument("--dst", required=True, help="输出 dynlib_def_left 目录")
    ap.add_argument("--xml", default="/data1/mono/things/combatbench/envs/g1/.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml")
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)

    # 1) 先验证原 clip 的 FK 管线正确性
    clips = sorted((src / "padded_clips").glob("*.npz"))
    print(f"[validate] 原 clip FK sanity: {clips[0].name}")
    err, info = fk_check(clips[0], args.xml)
    print(f"  max body pos err = {err:.5f} m (root={info})")
    if err is None or err > 0.02:
        print("FAIL: 原 clip FK 管线不一致,检查 ordering/root", file=sys.stderr)
        sys.exit(1)

    # 2) 逐 clip 镜像 + 验证
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for p in clips:
        d = np.load(p, allow_pickle=True)
        out, jperm, jsign = mirror_clip(d)
        outp = dst / "padded_clips" / p.name
        np.savez(outp, **{k: out[k] for k in out})
        err, _ = fk_check(outp, args.xml)
        status = "OK" if err is not None and err < 0.02 else "FAIL"
        print(f"  [{status}] {p.name}: mirrored FK err = {err:.5f} m" if err is not None else f"  [FAIL] {p.name}")
        if err is None or err >= 0.02:
            print(f"FK 验证失败: {p.name},符号表需要修正", file=sys.stderr)
            sys.exit(1)
    print(f"[done] 镜像库已生成: {dst}")


if __name__ == "__main__":
    main()
