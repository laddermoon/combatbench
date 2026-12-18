"""Verify foot-ground slide friction is 1.0 (CH-001) in both compiled environments.

Checks:
  1. Skill env and combat env: every foot collision geom (14 per robot) has
     slide friction == 1.0 after compilation (i.e. after mjlab applies the
     CollisionCfg regex override and the priority merge with the ground).
  2. condim is unchanged (3, no torsional friction introduced).
  3. Non-foot colliding geoms are not dragged to 1.0 (spot-check hand geoms).
  4. G1_FOOT_MU=0.6 subprocess restores the upstream 0.6 (rollback channel).

Usage:
  python tests/verify_foot_friction.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXPECTED = float(os.environ.get("G1_FOOT_MU", "1.0"))


def foot_friction_stats(mj: mujoco.MjModel) -> dict:
    foot, hand, other = [], [], []
    for g in range(mj.ngeom):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not (mj.geom_contype[g] or mj.geom_conaffinity[g]):
            continue
        entry = (name, float(mj.geom_friction[g][0]), int(mj.geom_condim[g]))
        if "foot" in name and "collision" in name:
            foot.append(entry)
        elif "hand_collision" in name:
            hand.append(entry)
        else:
            other.append(entry)
    return {"foot": foot, "hand": hand, "other": other}


def check_env(make_env, label: str, expected_foot_count: int) -> None:
    env = make_env(num_envs=1, device="cuda:0")
    mj = env.unwrapped.sim.mj_model
    stats = foot_friction_stats(mj)
    foot = stats["foot"]
    assert len(foot) == expected_foot_count, \
        f"[{label}] expect {expected_foot_count} foot collision geoms, got {len(foot)}"
    frictions = sorted(set(v for _, v, _ in foot))
    assert frictions == [EXPECTED], \
        f"[{label}] foot slide frictions {frictions} != [{EXPECTED}]"
    condims = sorted(set(c for _, _, c in foot))
    assert condims == [3], f"[{label}] foot condim {condims} != [3] (must stay torsion-free)"
    print(f"[{label}] {len(foot)} foot geoms all at slide friction {EXPECTED}, "
          f"condim=3 unchanged")
    env.close()


def check_isolation() -> None:
    """Only foot geoms may differ between mu=0.6 and mu=1.0 builds.

    The env var is read at robot-cfg construction time, so both variants can be
    compiled in one process by flipping os.environ in between.
    """
    from mjlab_skill.env import make_g1_skill_env

    def build(mu: str):
        os.environ["G1_FOOT_MU"] = mu
        env = make_g1_skill_env(num_envs=1, device="cuda:0")
        mj = env.unwrapped.sim.mj_model
        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(mj.ngeom)]
        frictions = np.array(mj.geom_friction[:, 0])
        condims = np.array(mj.geom_condim)
        env.close()
        return names, frictions, condims

    names, f06, c06 = build("0.6")
    _, f10, c10 = build("1.0")
    os.environ.pop("G1_FOOT_MU", None)
    diff_idx = np.nonzero(f06 != f10)[0]
    assert len(diff_idx) == 14, f"expect exactly 14 differing geoms, got {len(diff_idx)}"
    for g in diff_idx:
        assert "foot" in names[g] and "collision" in names[g], f"non-foot geom affected: {names[g]}"
    assert np.array_equal(c06, c10), "condim changed between builds"
    print("[isolation] mu=0.6 vs 1.0 builds differ in exactly the 14 foot geoms, nothing else")


def main() -> None:
    from mjlab_skill.env import make_g1_skill_env
    from mjlab_combat.env import make_g1_combat_env

    check_env(make_g1_skill_env, "skill", 14)
    check_env(make_g1_combat_env, "combat", 28)
    check_isolation()

    # rollback channel: subprocess with G1_FOOT_MU=0.6 must compile to 0.6
    child = (
        "import sys; sys.path.insert(0, '.');"
        "from mjlab_skill.env import make_g1_skill_env;"
        "import mujoco;"
        "env = make_g1_skill_env(num_envs=1, device='cuda:0');"
        "mj = env.unwrapped.sim.mj_model;"
        "vals = sorted(set(float(mj.geom_friction[g][0]) for g in range(mj.ngeom)"
        " if 'foot' in (mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or '')"
        " and 'collision' in (mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or '')));"
        "print('rollback frictions:', vals);"
        "assert vals == [0.6], vals;"
        "print('ROLLBACK OK')"
    )
    env_vars = dict(os.environ, G1_FOOT_MU="0.6")
    out = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parents[1]), env=env_vars, timeout=300,
    )
    assert "ROLLBACK OK" in out.stdout, \
        f"rollback subprocess failed:\nstdout: {out.stdout[-500:]}\nstderr: {out.stderr[-500:]}"
    print("[rollback] G1_FOOT_MU=0.6 subprocess compiles foot friction back to 0.6")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
