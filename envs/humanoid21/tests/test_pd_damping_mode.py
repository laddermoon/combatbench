#!/usr/bin/env python3
"""
pd_damping_mode 契约测试

背景：PD 阻尼项 -KD·qvel 经 ctrl 显式施加时，对 MuJoCo 积分器是纯显式欧拉，
小惯量关节处于 kd·dt/I 解析失稳区（见 envs/humanoid21/review.md）。
"implicit" 模式把 KD 覆盖写入 model.dof_damping 走隐式积分通道（无条件稳定），
ctrl 只留位置项；XML 残留 0.2/5 被动阻尼被覆盖，消除双重计数。

锁定性质：
1. implicit 接线：dof_damping 精确等于 KD（覆盖而非累加 XML 残留）；
2. implicit 控制律：目标位+纯速度下 ctrl 精确为零（无速度反馈残留）；
3. 高速自由摆动：implicit 速度平滑耗散（无逐步符号翻转振荡），
   explicit 呈现显式积分振荡签名（几乎每步反号）——作为行为对照记录。
"""

import sys
from pathlib import Path
import numpy as np
import mujoco

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from envs.humanoid21.simulator import Humanoid21Simulator
from envs.humanoid21.meta import Humanoid21Meta


def test_implicit_wiring():
    """dof_damping 覆盖写入精确等于 KD；默认 explicit 不改动模型原值。"""
    sim = Humanoid21Simulator(pd_damping_mode="implicit")
    for rid in ('robot_a', 'robot_b'):
        dofadr = sim._robot(rid)['qvel_indices']
        dd = sim.model.dof_damping[dofadr]
        assert np.array_equal(dd, Humanoid21Meta.KD.astype(np.float64)), \
            f"{rid}: dof_damping={dd[:4]}... != KD"
        # XML 残留值 5/0.2 不应残留在受控关节上
        assert not np.any(np.isclose(dd, 5.0)) and not np.any(np.isclose(dd, 0.2)), \
            f"{rid}: XML 残留阻尼未被覆盖"

    sim_exp = Humanoid21Simulator()  # explicit 默认: 不碰模型
    dofadr = sim_exp._robot('robot_a')['qvel_indices']
    assert sim_exp.model.dof_damping[dofadr[0]] in (5.0, 0.2), \
        "explicit 模式不应修改 XML 阻尼"
    print("PASS: implicit 接线 (dof_damping == KD, 残留已覆盖; explicit 不动模型)")


def test_implicit_ctrl_has_no_velocity_feedback():
    """目标位+纯速度: implicit ctrl 精确为零, explicit 非零 (对照)。"""
    ji = 6  # knee_right
    results = {}
    for mode in ("explicit", "implicit"):
        sim = Humanoid21Simulator(pd_damping_mode=mode)
        sim.reset(seed=0)
        cache = sim._robot('robot_a')
        qvi = cache['qvel_indices']
        sim.data.qvel[qvi[ji]] = 2.0
        mujoco.mj_forward(sim.model, sim.data)
        sim._data_cache.clear()
        sim._apply_pd_control()
        results[mode] = sim.data.ctrl[cache['actuator_ids'][ji]]

    assert abs(results["implicit"]) < 1e-9, \
        f"implicit ctrl 应精确为零, 实际 {results['implicit']}"
    assert abs(results["explicit"]) > 0.01, \
        f"explicit ctrl 应非零 (对照), 实际 {results['explicit']}"
    print(f"PASS: ctrl 速度反馈隔离 (implicit={results['implicit']:.2e}, "
          f"explicit={results['explicit']:.3f})")


def _free_swing(mode, inject_ji, inject_vel=5.0, steps=250):
    sim = Humanoid21Simulator(pd_damping_mode=mode)
    sim.model.opt.gravity[:] = 0.0
    sim.reset(seed=0)
    for rid in ('robot_a', 'robot_b'):
        adr = sim._robot(rid)['root_qpos_adr']
        sim.data.qpos[adr + 2] += 1.5
    sim.data.qvel[:] = 0.0
    qvi = sim._robot('robot_a')['qvel_indices']
    sim.data.qvel[qvi[inject_ji]] = inject_vel
    mujoco.mj_forward(sim.model, sim.data)
    sim._data_cache.clear()
    vhist = []
    for _ in range(steps):
        sim.physical_step()
        vhist.append(sim.data.qvel[qvi[inject_ji]])
    return np.array(vhist)


def test_implicit_free_swing_smooth_decay():
    """高速自由摆动 (零重力/抬空/注入 5 rad/s):
    implicit 应平滑耗散 —— 符号翻转极少、末速度接近零、数值有限。"""
    for ji, name in ((6, 'knee'), (8, 'ankle_x')):
        v = _free_swing("implicit", inject_ji=ji)
        assert np.isfinite(v).all(), f"{name}: implicit 出现非有限值"
        nonzero = v[v != 0]
        sign_flips = int(np.sum(np.diff(np.sign(nonzero)) != 0)) if len(nonzero) > 1 else 0
        assert sign_flips < 20, \
            f"{name}: implicit 符号翻转 {sign_flips} 次, 存在数值振荡"
        assert abs(v[-1]) < 0.05, \
            f"{name}: implicit 0.5s 后末速度 {abs(v[-1]):.4f}, 耗散不足"
        print(f"PASS: implicit {name} 平滑耗散 (翻转={sign_flips}, |v_end|={abs(v[-1]):.4f})")


def test_explicit_free_swing_oscillation_signature():
    """行为对照 (非契约, 记录显式积分的振荡签名):
    explicit 在相同工况下几乎每步反号 —— 若未来 explicit 行为改变需重新审视。"""
    v = _free_swing("explicit", inject_ji=6)
    nonzero = v[v != 0]
    sign_flips = int(np.sum(np.diff(np.sign(nonzero)) != 0)) if len(nonzero) > 1 else 0
    # 250 步中翻转 >100 次即"每步反号"振荡签名 (实测 238+)
    assert sign_flips > 100, \
        f"explicit 振荡签名消失 (翻转={sign_flips}) —— 行为改变, 需重新评估本测试"
    print(f"PASS(对照记录): explicit 振荡签名存在 (翻转={sign_flips}/250步)")


if __name__ == '__main__':
    test_implicit_wiring()
    test_implicit_ctrl_has_no_velocity_feedback()
    test_implicit_free_swing_smooth_decay()
    test_explicit_free_swing_oscillation_signature()
    print("\n全部测试通过")
