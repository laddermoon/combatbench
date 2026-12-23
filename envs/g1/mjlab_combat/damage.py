"""Per-substep combat damage accumulation from raw MuJoCo Warp contacts.

MJLab's high-level ContactSensor aggregates contacts by sensor slot. Combat damage
needs per-contact forces, so this sensor uses ``mjwarp.contact_force`` directly and
classifies contacts by explicit G1 collision-geom whitelists.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.sensor import Sensor, SensorCfg

INITIAL_HP = 100.0
MAX_DAMAGE_FORCE = 1200.0
FORCE_SCALE = 100.0
HEAD_WEIGHT = 3.0
TORSO_WEIGHT = 1.0

# Bitmask roles assigned to compiled model geoms.
ROLE_NONE = 0
ROLE_A_ATTACK = 1 << 0
ROLE_A_HEAD = 1 << 1
ROLE_A_TORSO = 1 << 2
ROLE_B_ATTACK = 1 << 3
ROLE_B_HEAD = 1 << 4
ROLE_B_TORSO = 1 << 5

_ATTACK_GEOMS = {
  "left_hand_collision",
  "right_hand_collision",
  *{
    f"{side}_foot{i}_collision"
    for side in ("left", "right")
    for i in range(1, 8)
  },
}
_HEAD_TARGET_GEOMS = {"head_collision"}
_TORSO_TARGET_GEOMS = {"torso_collision", "pelvis_collision"}


def _as_raw(obj):
  """Unwrap MJLab's WarpBridge if present."""
  return getattr(obj, "struct", obj)


@dataclass(kw_only=True)
class CombatDamageSensorCfg(SensorCfg):
  """Configuration for the combat damage accumulator."""

  name: str = "combat_damage"
  decimation: int = 4
  initial_hp: float = INITIAL_HP
  max_damage_force: float = MAX_DAMAGE_FORCE
  force_scale: float = FORCE_SCALE
  head_weight: float = HEAD_WEIGHT
  torso_weight: float = TORSO_WEIGHT

  def build(self) -> "CombatDamageSensor":
    return CombatDamageSensor(self)


class CombatDamageSensor(Sensor[dict[str, torch.Tensor]]):
  """Accumulate HP loss and hit statistics at every physics substep."""

  def __init__(self, cfg: CombatDamageSensorCfg) -> None:
    super().__init__()
    self.cfg = cfg

  def edit_spec(self, scene_spec: mujoco.MjSpec, entities) -> None:
    del scene_spec, entities  # Raw contacts need no MuJoCo sensor elements.

  def initialize(self, mj_model, model, data, device: str) -> None:
    self._mj_model = mj_model
    self._model = _as_raw(model)
    self._data = _as_raw(data)
    self._device = device

    ngeom = mj_model.ngeom
    roles = [0] * ngeom
    for geom_id in range(ngeom):
      full_name = mujoco.mj_id2name(
        mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
      ) or ""
      if "/" in full_name:
        entity_name, geom_name = full_name.split("/", 1)
      else:
        entity_name, geom_name = "", full_name
      if entity_name not in {"robot_a", "robot_b"}:
        continue
      is_a = entity_name == "robot_a"
      role = 0
      if geom_name in _ATTACK_GEOMS:
        role |= ROLE_A_ATTACK if is_a else ROLE_B_ATTACK
      if geom_name in _HEAD_TARGET_GEOMS:
        role |= ROLE_A_HEAD if is_a else ROLE_B_HEAD
      if geom_name in _TORSO_TARGET_GEOMS:
        role |= ROLE_A_TORSO if is_a else ROLE_B_TORSO
      roles[geom_id] = role

    self._roles = torch.tensor(roles, dtype=torch.int32, device=device)
    counts = {
      "a_attack": sum(bool(r & ROLE_A_ATTACK) for r in roles),
      "a_head": sum(bool(r & ROLE_A_HEAD) for r in roles),
      "a_torso": sum(bool(r & ROLE_A_TORSO) for r in roles),
      "b_attack": sum(bool(r & ROLE_B_ATTACK) for r in roles),
      "b_head": sum(bool(r & ROLE_B_HEAD) for r in roles),
      "b_torso": sum(bool(r & ROLE_B_TORSO) for r in roles),
    }
    expected = {"a_attack": 16, "a_head": 1, "a_torso": 2,
                "b_attack": 16, "b_head": 1, "b_torso": 2}
    if counts != expected:
      raise RuntimeError(f"Combat geom role mapping mismatch: {counts}, expected {expected}")

    # Warp contact arrays are flattened across worlds. nacon is the total number
    # of active contacts in that flattened array.
    self._ncon_alloc = int(self._data.contact.geom.shape[0])
    device_wp = wp.get_device(device)
    self._device_wp = device_wp
    with wp.ScopedDevice(device_wp):
      self._contact_ids_torch = torch.arange(
        self._ncon_alloc, dtype=torch.int32, device=device
      )
      self._contact_ids_wp = wp.from_torch(self._contact_ids_torch)
      self._contact_forces_wp = wp.zeros(
        self._ncon_alloc, dtype=wp.spatial_vector, device=device_wp
      )

    nworld = int(self._data.nworld)
    z = lambda: torch.zeros(nworld, dtype=torch.float32, device=device)
    self.hp_a = torch.full((nworld,), self.cfg.initial_hp, dtype=torch.float32, device=device)
    self.hp_b = torch.full((nworld,), self.cfg.initial_hp, dtype=torch.float32, device=device)
    self.damage_taken_a_total = z()
    self.damage_taken_b_total = z()
    self.damage_taken_a_step = z()
    self.damage_taken_b_step = z()
    self.hit_count_taken_a_step = z()
    self.hit_count_taken_b_step = z()
    self.hit_count_taken_a_total = z()
    self.hit_count_taken_b_total = z()
    self._substep_in_control = 0

  def reset(self, env_ids=None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self.hp_a[env_ids] = self.cfg.initial_hp
    self.hp_b[env_ids] = self.cfg.initial_hp
    for buf in (
      self.damage_taken_a_total,
      self.damage_taken_b_total,
      self.damage_taken_a_step,
      self.damage_taken_b_step,
      self.hit_count_taken_a_step,
      self.hit_count_taken_b_step,
      self.hit_count_taken_a_total,
      self.hit_count_taken_b_total,
    ):
      buf[env_ids] = 0.0
    self._substep_in_control = 0

  def update(self, dt: float) -> None:
    super().update(dt)
    if self._substep_in_control == 0:
      self.damage_taken_a_step.zero_()
      self.damage_taken_b_step.zero_()
      self.hit_count_taken_a_step.zero_()
      self.hit_count_taken_b_step.zero_()

    with wp.ScopedDevice(self._device_wp):
      mjwarp.contact_force(
        self._model,
        self._data,
        self._contact_ids_wp,
        False,
        self._contact_forces_wp,
      )
    forces = wp.to_torch(self._contact_forces_wp)[:, :3]
    force_mag = torch.linalg.norm(forces, dim=1)

    geom = wp.to_torch(self._data.contact.geom).long()
    worldid = wp.to_torch(self._data.contact.worldid).long()
    nacon = wp.to_torch(self._data.nacon).reshape(-1)[0]
    valid = self._contact_ids_torch < nacon
    safe_geom0 = torch.where(valid, geom[:, 0], torch.zeros_like(geom[:, 0]))
    safe_geom1 = torch.where(valid, geom[:, 1], torch.zeros_like(geom[:, 1]))

    role0 = self._roles[safe_geom0]
    role1 = self._roles[safe_geom1]

    a0 = (role0 & ROLE_A_ATTACK) != 0
    a1 = (role1 & ROLE_A_ATTACK) != 0
    b0 = (role0 & ROLE_B_ATTACK) != 0
    b1 = (role1 & ROLE_B_ATTACK) != 0
    ah0 = (role0 & ROLE_A_HEAD) != 0
    ah1 = (role1 & ROLE_A_HEAD) != 0
    at0 = (role0 & ROLE_A_TORSO) != 0
    at1 = (role1 & ROLE_A_TORSO) != 0
    bh0 = (role0 & ROLE_B_HEAD) != 0
    bh1 = (role1 & ROLE_B_HEAD) != 0
    bt0 = (role0 & ROLE_B_TORSO) != 0
    bt1 = (role1 & ROLE_B_TORSO) != 0

    # A attacks B: A hand/foot touches B head/torso. B attacks A is symmetric.
    hit_b = valid & ((a0 & (bh1 | bt1)) | (a1 & (bh0 | bt0)))
    hit_a = valid & ((b0 & (ah1 | at1)) | (b1 & (ah0 | at0)))
    head_hit_b = valid & ((a0 & bh1) | (a1 & bh0))
    head_hit_a = valid & ((b0 & ah1) | (b1 & ah0))

    capped = torch.clamp(force_mag, max=self.cfg.max_damage_force)
    base_damage = (capped / self.cfg.force_scale) ** 2 * dt
    weight_b = torch.where(head_hit_b, self.cfg.head_weight, self.cfg.torso_weight)
    weight_a = torch.where(head_hit_a, self.cfg.head_weight, self.cfg.torso_weight)
    dmg_b = torch.where(hit_b, base_damage * weight_b, torch.zeros_like(base_damage))
    dmg_a = torch.where(hit_a, base_damage * weight_a, torch.zeros_like(base_damage))

    # 零同步 scatter:全量 index_add,非命中项贡献精确 0.0/0(x+0.0 逐比特恒等,
    # 命中子集与原布尔索引版本同序,故结果逐比特一致);行索引先按 valid 重定向到 0,
    # 该行的零增量不改变任何语义。布尔掩码索引的 host sync 已消除。
    rows = torch.where(valid, worldid, torch.zeros_like(worldid))
    cnt_b = hit_b.to(dmg_b.dtype)
    cnt_a = hit_a.to(dmg_a.dtype)
    self.damage_taken_b_total.index_add_(0, rows, dmg_b)
    self.damage_taken_b_step.index_add_(0, rows, dmg_b)
    self.hp_b.index_add_(0, rows, -dmg_b)
    self.hit_count_taken_b_total.index_add_(0, rows, cnt_b)
    self.hit_count_taken_b_step.index_add_(0, rows, cnt_b)

    self.damage_taken_a_total.index_add_(0, rows, dmg_a)
    self.damage_taken_a_step.index_add_(0, rows, dmg_a)
    self.hp_a.index_add_(0, rows, -dmg_a)
    self.hit_count_taken_a_total.index_add_(0, rows, cnt_a)
    self.hit_count_taken_a_step.index_add_(0, rows, cnt_a)

    self.hp_a.clamp_(min=0.0)
    self.hp_b.clamp_(min=0.0)

    self._substep_in_control = (self._substep_in_control + 1) % self.cfg.decimation

  def _compute_data(self) -> dict[str, torch.Tensor]:
    return {
      "hp_a": self.hp_a.clone(),
      "hp_b": self.hp_b.clone(),
      "damage_taken_a_total": self.damage_taken_a_total.clone(),
      "damage_taken_b_total": self.damage_taken_b_total.clone(),
      "damage_taken_a_step": self.damage_taken_a_step.clone(),
      "damage_taken_b_step": self.damage_taken_b_step.clone(),
    }
