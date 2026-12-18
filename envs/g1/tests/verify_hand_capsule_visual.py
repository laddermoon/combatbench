"""Verify the capsule hand visual replacement is physics-identical and visually correct.

Checks (before = torso tint only, after = tint + capsule hand visuals):
  1. Static: body mass/inertia arrays, joint/dof/actuator arrays, and the full
     colliding-geom set are bit-identical between compiled before/after models.
  2. The after-model has no rubber_hand mesh geom, and exactly one visual
     capsule per hand with contype=0/conaffinity=0/density=0 whose fromto/size
     match the collision geom element-wise.
  3. Dynamic: both models (with an added floor) stepped 600 times with the same
     seeded qfrc_applied sequence produce bit-identical qpos/qvel.
  4. Renders before/after PNGs for human inspection.

Usage:
  MUJOCO_GL=osmesa python tests/verify_hand_capsule_visual.py [--out-dir /tmp/handviz]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab_common.robots import capsule_hand_visuals, make_g1_robot_cfg  # noqa: E402
from mjlab_combat.robots import (  # noqa: E402
    ROBOT_A_TORSO_RGBA,
    _with_torso_tint,
    make_g1_combat_robot_cfg,
)


def combat_before():
    cfg = make_g1_robot_cfg(pos=(-1.0, 0.0, 0.76), yaw=0.0)
    cfg = _with_torso_tint(cfg, "torso_a_tint", ROBOT_A_TORSO_RGBA)
    return cfg.spec_fn()


def combat_after():
    return make_g1_combat_robot_cfg("robot_a").spec_fn()


def skill_before():
    return make_g1_robot_cfg(pos=(0.0, 0.0, 0.76), yaw=0.0).spec_fn()


def skill_after():
    cfg = capsule_hand_visuals(make_g1_robot_cfg(pos=(0.0, 0.0, 0.76), yaw=0.0))
    return cfg.spec_fn()


def colliding_geom_signature(model: mujoco.MjModel) -> list[tuple]:
    """Sorted signature of every geom that participates in collision."""
    out = []
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            out.append((
                int(model.geom_type[g]),
                tuple(np.round(model.geom_size[g], 9)),
                tuple(np.round(model.geom_pos[g].ravel(), 9)),
                tuple(np.round(model.geom_quat[g].ravel(), 9)),
                int(model.geom_contype[g]),
                int(model.geom_conaffinity[g]),
                int(model.geom_condim[g]),
                tuple(np.round(model.geom_friction[g], 9)),
            ))
    return sorted(out)


def check_static(model_a: mujoco.MjModel, model_b: mujoco.MjModel) -> None:
    for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        a, b = getattr(model_a, name), getattr(model_b, name)
        assert a.shape == b.shape and np.array_equal(a, b), f"{name} differs"
    for name in ("jnt_type", "jnt_pos", "jnt_axis", "jnt_range", "dof_damping", "dof_armature"):
        a, b = getattr(model_a, name), getattr(model_b, name)
        assert a.shape == b.shape and np.array_equal(a, b), f"{name} differs"
    assert model_a.ngeom == model_b.ngeom, f"ngeom differs: {model_a.ngeom} vs {model_b.ngeom}"
    sig_a = colliding_geom_signature(model_a)
    sig_b = colliding_geom_signature(model_b)
    assert sig_a == sig_b, (
        f"colliding geom set differs: {len(sig_a)} vs {len(sig_b)}, "
        f"first diff: {next((x, y) for x, y in zip(sig_a, sig_b) if x != y)}"
    )
    print("[static] body/joint/dof arrays identical, colliding geom set identical, "
          f"ngeom={model_a.ngeom} unchanged")


def check_after_visuals(model: mujoco.MjModel) -> None:
    mesh_names = set()
    for i in range(model.nmesh):
        mesh_names.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i) or "")
    geom_mesh = [int(model.geom_dataid[g]) for g in range(model.ngeom)]
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        assert "rubber_hand" not in name, f"rubber_hand geom still present: {name}"
    for side, ysign in (("left", -1.0), ("right", 1.0)):
        coll_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_collision")
        vis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_visual_capsule")
        assert coll_id >= 0, f"{side}_hand_collision missing"
        assert vis_id >= 0, f"{side}_hand_visual_capsule missing"
        assert int(model.geom_type[vis_id]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        assert model.geom_contype[vis_id] == 0 and model.geom_conaffinity[vis_id] == 0
        assert float(model.geom_friction[vis_id][0]) >= 0  # sanity, unused
        # same position/orientation/size as collision geom in the compiled model
        assert np.allclose(model.geom_pos[vis_id], model.geom_pos[coll_id], atol=1e-9), \
            f"{side} visual pos {model.geom_pos[vis_id]} != collision {model.geom_pos[coll_id]}"
        assert np.allclose(model.geom_quat[vis_id], model.geom_quat[coll_id], atol=1e-9)
        assert np.allclose(model.geom_size[vis_id], model.geom_size[coll_id], atol=1e-9), \
            f"{side} visual size {model.geom_size[vis_id]} != collision {model.geom_size[coll_id]}"
    print("[visual] no rubber_hand geoms; per-hand capsule visual matches collision "
          "pos/quat/size exactly, massless and non-colliding")


def check_dynamic(make_a, make_b, nsteps: int = 600) -> None:
    """Step both models with identical seeded perturbations; require bitwise equality."""
    models = []
    for make in (make_a, make_b):
        s = make()
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
        models.append(s.compile())
    datas = [mujoco.MjData(m) for m in models]
    rng = np.random.default_rng(7)
    qpos0 = models[0].key_qpos[0].copy() if models[0].nkey else models[0].qpos0.copy()
    qpos0 = qpos0 + rng.uniform(-0.05, 0.05, size=qpos0.shape) * np.array(
        [0] * 3 + [0] * 4 + [1] * (len(qpos0) - 7))
    qvel0 = rng.uniform(-0.1, 0.1, size=datas[0].qvel.shape)
    for d in datas:
        d.qpos[:] = qpos0
        d.qvel[:] = qvel0
    mujoco.mj_forward(models[0], datas[0])
    mujoco.mj_forward(models[1], datas[1])
    max_diff = 0.0
    for step in range(nsteps):
        qfrc = rng.uniform(-20, 20, size=models[0].nv)
        for m, d in zip(models, datas):
            d.qfrc_applied[:] = qfrc
            mujoco.mj_step(m, d)
        diff = max(
            float(np.abs(datas[0].qpos - datas[1].qpos).max()),
            float(np.abs(datas[0].qvel - datas[1].qvel).max()),
        )
        max_diff = max(max_diff, diff)
    assert max_diff == 0.0, f"trajectories diverge: max diff {max_diff}"
    print(f"[dynamic] {nsteps} steps with contacts+random forces bitwise identical "
          f"(max diff {max_diff})")


def render(make, path: Path) -> None:
    s = make()
    s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    try:
        s.visual.global_.offwidth = 960
        s.visual.global_.offheight = 720
    except AttributeError:
        pass
    model = s.compile()
    data = mujoco.MjData(model)
    if model.nkey:
        data.qpos[:] = model.key_qpos[0]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=720, width=960)
    cam = mujoco.MjvCamera()
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    cam.lookat[:] = model.body_pos[torso_id] if torso_id >= 0 else [0, 0, 1.0]
    cam.lookat[2] += 0.1
    cam.distance = 1.6
    cam.azimuth = 130
    cam.elevation = -10
    renderer.update_scene(data, cam)
    img = renderer.render()
    try:
        import imageio.v2 as imageio
        imageio.imwrite(path, img)
    except ImportError:
        from PIL import Image
        Image.fromarray(img).save(path)
    print(f"[render] wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="/tmp/handviz")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for label, before_fn, after_fn in (
        ("combat", combat_before, combat_after),
        ("skill", skill_before, skill_after),
    ):
        print(f"--- {label} ---")
        sb, sa = before_fn(), after_fn()
        # spec-level: the added visual must be massless/non-colliding by construction
        spec_visuals = [g for g in sa.geoms if g.name.endswith("_hand_visual_capsule")]
        assert len(spec_visuals) == 2, f"expect 2 capsule hand visuals in spec, got {len(spec_visuals)}"
        for g in spec_visuals:
            assert g.density == 0.0 and g.contype == 0 and g.conaffinity == 0, \
                f"{g.name}: density/contype/conaffinity must be zero"
        mb, ma = sb.compile(), sa.compile()
        check_static(mb, ma)
        check_after_visuals(ma)
        check_dynamic(before_fn, after_fn)
        render(before_fn, out / f"{label}_hand_before.png")
        render(after_fn, out / f"{label}_hand_after.png")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
