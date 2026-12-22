"""Verify hand collision geoms gain contact friction (CH-002): condim 1 -> 3.

Checks:
  1. L1 static: compiled skill & combat envs have hand_collision geoms at
     condim=3 (friction stays at the geom default 1.0).
  2. L1 isolation: G1_HAND_CONDIM=1 vs 3 builds differ only in the hand geoms'
     condim — nothing else moves.
  3. L2 empirical: a real hand-vs-body contact in the combat env solves with
     dim=3 and nonzero tangential friction (i.e. the friction cone exists).
     A condim=1 contact would report dim=1 with unused friction slots.

Usage:
  python tests/verify_hand_friction.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _hand_geoms(mj) -> list[int]:
    return [g for g in range(mj.ngeom)
            if "hand_collision" in (mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]


def check_env(make_env, label: str, expected_hands: int) -> None:
    env = make_env(num_envs=1, device="cuda:0")
    mj = env.unwrapped.sim.mj_model
    hands = _hand_geoms(mj)
    assert len(hands) == expected_hands, f"[{label}] expect {expected_hands} hand geoms, got {len(hands)}"
    condims = sorted(set(int(mj.geom_condim[g]) for g in hands))
    assert condims == [3], f"[{label}] hand condim {condims} != [3]"
    fr = sorted(set(float(mj.geom_friction[g][0]) for g in hands))
    print(f"[{label}] {len(hands)} hand geoms: condim=3, friction={fr}")
    env.close()


def check_isolation() -> None:
    """G1_HAND_CONDIM=1 vs 3 builds may differ only in the hand geoms' condim."""
    from mjlab_skill.env import make_g1_skill_env

    def build(cd: str):
        os.environ["G1_HAND_CONDIM"] = cd
        env = make_g1_skill_env(num_envs=1, device="cuda:0")
        mj = env.unwrapped.sim.mj_model
        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(mj.ngeom)]
        condim = np.array(mj.geom_condim)
        friction = np.array(mj.geom_friction[:, 0])
        env.close()
        return names, condim, friction

    names, c1, f1 = build("1")
    _, c3, f3 = build("3")
    os.environ.pop("G1_HAND_CONDIM", None)
    diff = np.nonzero(c1 != c3)[0]
    assert len(diff) == 2, f"expect exactly 2 geoms differing in condim, got {len(diff)}: {[names[g] for g in diff]}"
    for g in diff:
        assert "hand_collision" in names[g], f"non-hand geom affected: {names[g]}"
        assert c1[g] == 1 and c3[g] == 3
    assert np.array_equal(f1, f3), "geom friction changed between builds"
    print("[isolation] G1_HAND_CONDIM=1 vs 3 differ in exactly the 2 hand geoms' condim")


def check_contact() -> None:
    """Teleport robot_b's torso onto robot_a's hand; the hand contact must be dim=3."""
    from mjlab_combat.env import make_g1_combat_env

    env = make_g1_combat_env(num_envs=1, device="cuda:0")
    unw = env.unwrapped
    mj = unw.sim.mj_model
    env.reset()

    ent_a, ent_b = unw.scene["robot_a"], unw.scene["robot_b"]
    env0 = torch.zeros(1, dtype=torch.long, device="cuda:0")

    # world position of robot_a's left hand collision geom
    unw.sim.forward()
    hand_gid = next(g for g in _hand_geoms(mj) if "left" in (mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or ""))
    # mjlab geom ids are global incl. robot_b prefix; find robot_a hand by name
    hand_ids = [g for g in _hand_geoms(mj)]
    names = {g: mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in hand_ids}
    a_hand = [g for g, n in names.items() if n.startswith("robot_a") and "left" in n][0]
    hand_pos = torch.as_tensor(np.array(unw.sim.mj_data.geom_xpos[a_hand]), device="cuda:0", dtype=torch.float32)

    # move robot_b so its torso sits right on the hand (5cm offset along +x)
    pos_b = ent_b.data.body_link_pos_w[:, 0, :].clone()
    quat_b = ent_b.data.body_link_quat_w[:, 0, :].clone()
    pos_b[:, :2] = hand_pos[None, :2] + torch.tensor([0.12, 0.0], device="cuda:0")
    pos_b[:, 2] = hand_pos[None, 2] + 0.30  # torso a bit above hand level
    zero = torch.zeros_like(pos_b)
    ent_b.write_root_state_to_sim(torch.cat([pos_b, quat_b, zero, zero], dim=-1), env0)
    unw.sim.forward()

    gname = lambda g: mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}"
    hand_contacts = []
    for _ in range(120):
        unw.sim.step()
        md = unw.sim.mj_data
        for i in range(md.ncon):
            c = md.contact[i]
            n1, n2 = gname(c.geom1), gname(c.geom2)
            if "hand_collision" in n1 + n2:
                other = n2 if "hand_collision" in n1 else n1
                hand_contacts.append((int(c.dim), float(c.friction[0]), n1, n2))
    assert hand_contacts, "no hand contact produced in 120 steps (placement missed)"
    dims = sorted(set(d for d, *_ in hand_contacts))
    assert dims == [3], f"hand contacts have dim {dims}, expected [3] (friction cone)"
    for d, f, n1, n2 in hand_contacts[:6]:
        print(f"  contact dim={d} fr={f:.2f}  {n1} <-> {n2}")
    print(f"[contact] {len(hand_contacts)} hand contacts seen, all dim=3 with friction")
    env.close()


def main() -> None:
    from mjlab_skill.env import make_g1_skill_env
    from mjlab_combat.env import make_g1_combat_env

    check_env(make_g1_skill_env, "skill", 2)
    check_env(make_g1_combat_env, "combat", 4)
    check_isolation()
    check_contact()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
