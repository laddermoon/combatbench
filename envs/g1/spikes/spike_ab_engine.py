"""Spike A/B: MuJoCo Warp 引擎语义验证
A: 接触力数据可得性（伤害模型依赖）——contact 数组里有没有 per-contact force + geom 配对
B: 积分器阻尼语义——零重力速度注入是否单调耗散（对照 CPU MuJoCo 隐式阻尼行为）
运行: CUDA_VISIBLE_DEVICES=2 .venv/bin/python spikes/spike_ab_engine.py
"""
import numpy as np, mujoco, warp as wp
import mujoco_warp as mjw

G1 = ".venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
print("=== Spike B: 阻尼积分语义（零重力速度注入）===")
mjm = mujoco.MjModel.from_xml_path(G1)
mjm.opt.gravity[:] = 0.0
mjd = mujoco.MjData(mjm)
mjd.qpos[2] += 1.5  # 抬空
mujoco.mj_forward(mjm, mjd)

# CPU 对照: 注入 5 rad/s 到第一个关节 dof, 观测耗散曲线
nv = mjm.nv
inject_dof = 6  # 第一个关节 dof (freejoint 6 之后)
for tag, engine in [("CPU", None), ("WARP", None)]:
    pass

def dissipation_cpu():
    m2 = mujoco.MjModel.from_xml_path(G1)
    m2.opt.gravity[:] = 0.0
    d2 = mujoco.MjData(m2)
    d2.qpos[2] += 1.5
    d2.qvel[inject_dof] = 5.0
    mujoco.mj_forward(m2, d2)
    out = []
    for _ in range(200):
        mujoco.mj_step(m2, d2)
        out.append(float(d2.qvel[inject_dof]))
    return out

def dissipation_warp():
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=1)
    qvel = d.qvel.numpy().copy()
    qvel[0, inject_dof] = 5.0
    d.qvel = wp.array(qvel, dtype=wp.float32)
    mjw.forward(m, d)
    out = []
    for _ in range(200):
        mjw.step(m, d)
        out.append(float(d.qvel.numpy()[0, inject_dof]))
    return out

cpu_curve = dissipation_cpu()
print(f"CPU  qvel[::50]: {[round(cpu_curve[i],3) for i in range(0,200,50)]}")
try:
    warp_curve = dissipation_warp()
    print(f"WARP qvel[::50]: {[round(warp_curve[i],3) for i in range(0,200,50)]}")
    mono = all(abs(warp_curve[i+1]) <= abs(warp_curve[i]) + 0.3 for i in range(199))
    fin = np.isfinite(warp_curve).all()
    print(f"WARP 判定: 单调耗散={mono} 数值有限={fin} 终值={warp_curve[-1]:.4f}")
    div = max(abs(c-w) for c,w in zip(cpu_curve, warp_curve))
    print(f"CPU/WARP 曲线最大偏差: {div:.4f}")
except Exception as e:
    print(f"WARP 失败: {type(e).__name__}: {e}")

print("\n=== Spike A: 接触力数据可得性 ===")
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=1)
# 让它倒地产生接触
for _ in range(300):
    mjw.step(m, d)
print("nacon(活动接触数):", int(d.nacon.numpy()[0]) if hasattr(d.nacon,'numpy') else d.nacon)
# 接触数据结构里有什么
c = d.contact
print("contact 字段:", [f for f in dir(c) if not f.startswith('_')][:20])
if hasattr(c, 'force'):
    print("有 contact.force ✓")
if hasattr(c, 'geom'):
    print("有 contact.geom ✓")
if hasattr(d, 'cfrc_ext'):
    print("有 d.cfrc_ext ✓ shape:", d.cfrc_ext.shape)
