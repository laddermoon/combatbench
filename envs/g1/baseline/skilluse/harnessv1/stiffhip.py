"""stiffhip.py: 因果验证补丁——把 hip_pitch PD 增益从 40.2 改为 99.1(与 heft/sonic 训练 embodiment 一致)。

在创建 GraphHarness 之前 import 本模块即生效(monkeypatch G1_ARTICULATION.actuators)。
只改控制增益(kp/kd),不改 armature/effort_limit(那是物理硬件,tracker 无法"预期")。
对照: hip_pitch kp 40.2→99.1, kd 2.56→6.31(heft policy.json 的 hip 值)。
"""
import dataclasses

_patched = False


def apply():
    global _patched
    if _patched:
        return
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1c

    new_acts = []
    for a in g1c.G1_ARTICULATION.actuators:
        if '.*_hip_pitch_joint' in a.target_names_expr and abs(float(a.stiffness) - 40.18) < 1.0:
            # 7520_14 组:拆出 hip_pitch,剩余(hip_yaw, waist_yaw)保持 40.2
            rest = tuple(n for n in a.target_names_expr if n != '.*_hip_pitch_joint')
            new_acts.append(dataclasses.replace(a, target_names_expr=rest))
            hip = dataclasses.replace(a, target_names_expr=('.*_hip_pitch_joint',),
                                      stiffness=99.09842777666113, damping=6.3088018534966395)
            new_acts.append(hip)
        else:
            new_acts.append(a)
    g1c.G1_ARTICULATION.actuators = tuple(new_acts)
    # G1_ACTION_SCALE 在 import 时已算好;按新刚度重算 hip_pitch 项
    # (scale=0.25*effort/stiffness,影响动作归一化但 canonical 转换无损——仅为一致性重算)
    for a in new_acts:
        if '.*_hip_pitch_joint' in a.target_names_expr:
            e = float(a.effort_limit) if a.effort_limit is not None else 0.0
            if e > 0:
                g1c.G1_ACTION_SCALE['.*_hip_pitch_joint'] = 0.25 * e / float(a.stiffness)
    _patched = True
    print('[stiffhip] hip_pitch kp 40.2 -> 99.1, kd 2.56 -> 6.31 (both robots)', flush=True)
