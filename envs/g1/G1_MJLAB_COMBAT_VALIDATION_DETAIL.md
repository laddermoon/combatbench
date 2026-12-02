# G1 MJLab Combat Validation Detail Log

> 日期：2026-12-02  
> 范围：`envs/g1` MJLab dual-G1 combat 最小实现  
> 本文件按时间顺序记录关键验证动作、原因和结果。

---

## [2026-12-02] Arena XML standalone compile

**Why:** 需要从 Humanoid21 `battle_circular_v2.xml` 拆出独立 fixed circular arena，并确保它可以作为 MJLab Entity spec 编译。

**Action:** 生成 `arena_circular.xml`，保留 ground/ceiling/24 wall planes，去除 humanoid bodies/actuators/textures，使用简单 rgba 颜色。

**Result:** MuJoCo standalone compile 通过；arena 包含 26 个静态 geoms。

---

## [2026-12-02] Dual-G1 scene construction

**Why:** 验证一个 MJLab scene 内可同时包含 fixed arena 与两个独立 G1 articulations。

**Action:** 实现 `mjlab_combat/scene_cfg.py` 和 `robots.py`；A spawn 在 `x=-1` 面向 `+x`，B spawn 在 `x=+1` 面向 `-x`。

**Result:** `ManagerBasedRlEnv` 构造成功；entities 为 `arena`、`robot_a`、`robot_b`；G1 joint ordering 与 action ordering 检查通过。

---

## [2026-12-02] Actor observation implementation

**Why:** 需要严格实现 `G1_OBSERVATION_V1.md` 的 152 维 actor observation。

**Action:** 实现 `actor_a_observation` / `actor_b_observation`；使用 pelvis/body ego frame、IMU-like base velocities、keypoint material point velocity、HP/time normalization。

**Result:** reset 后 `actor_a/actor_b` shape 均为 `(num_envs,152)`；初始 arena/opponent 几何断言通过；观测 finite。

---

## [2026-12-02] Per-contact damage implementation

**Why:** Humanoid21 伤害语义要求按 physics substep 积分，并按 attack/target geom pair 精确分类。

**Action:** 实现 `CombatDamageSensor`，直接用 `mjwarp.contact_force` 读取逐 contact force；建立 hands/feet/head/torso geom whitelist；每个 substep 更新 HP/damage/hit counters。

**Result:** 受控测试：
- hand-hand close-spawn contact：双方 damage 均为 0；
- hand-pelvis close-spawn contact：双方 HP 从 100 降到约 99.72；
- HP clamp 到非负；
- damage totals 保留累计伤害。

---

## [2026-12-02] KO/timeout termination wiring

**Why:** 比赛评测需要终端 winner/finish_reason，且 terminal extras 不能被 reset 覆盖。

**Action:** 实现 `ko` 和 `round_timeout` termination terms；每次 termination computation 都刷新 `extras["combat"]`。

**Result:** 强制 `hp_b=0` 后一步：`terminated=True`、`time_out=False`、`finish_reason_code=1`、`winner_code=1`。默认 `auto_reset=True` 时 extras 仍保留 terminal HP=0，返回 observation 为新 reset episode。

---

## [2026-12-02] Zero-policy full-round validation

**Why:** 用户验收标准要求至少零策略或随机策略能跑完一局并录制视频。

**Command:**

```bash
.venv/bin/python scripts/rollout_video.py \
  --policy zero --seed 1 \
  --out runs/validate_zero_seed1
```

**Result:**

```text
steps=1500
sim_time=30.0s
finish=timeout
winner=draw
HP=100/100
frames=1501
fps=50
throughput=35.04 env steps/s
all observations finite
video=runs/validate_zero_seed1/round.mp4
sha256=8d24ba33ba0f7a2b5a8e3c6e0346335a26948b2f32ed16e0a5be77b1b3a350d7
```

**Next step:** 视觉抽帧确认 arena/robots 渲染正确。

---

## [2026-12-02] Random-policy full-round validation

**Why:** 验证非零动作输入下整局仿真、action pipeline、接触求解和视频录制稳定。

**Command:**

```bash
.venv/bin/python scripts/rollout_video.py \
  --policy random --seed 2 \
  --out runs/validate_random_seed2
```

**Result:**

```text
steps=1500
sim_time=30.0s
finish=timeout
winner=draw
HP=100/100
frames=1501
fps=50
throughput=36.10 env steps/s
all observations finite
video=runs/validate_random_seed2/round.mp4
sha256=7de8ea60f359859aae5ccf06abd16c42cfbf133fe84bf040c3c7031d14274184
```

**Interpretation:** 随机动作未打出合法 hand/foot→head/torso 伤害是合理结果；该结果不替代伤害单元验证。视频帧确认机器人会在无主动力 feedback 的情况下倒地，v1 规则允许倒地后继续比赛。

---

## [2026-12-02] Parallel vectorization smoke and bugfix

**Why:** MJLab 的价值之一是并行战斗场；需要确认 `num_envs>1` 可 reset/step。

**Action:** 构造 `num_envs=4` 环境并执行 10 个零动作 steps。

**Initial result:** keypoint rotation 报 broadcasting error：`tensor a (4) vs tensor b (24)`。

**Fix:** 将 self root quaternion 显式 expand 为 `(num_envs,6,4)`，再对六个 keypoints 做 `quat_apply_inverse`。

**Final result:** `num_envs=4` 10 steps 成功，obs finite；随后把 `num_envs=2` regression check 固化进 `scripts/validate_env.py`，结果 `parallel_num_envs_2=pass`。

---

## [2026-12-02] Final contract validation

**Why:** 在修复 parallel broadcast、补充 HP clamp 和 hit-count extras 后，需要重新跑完整 contract validation。

**Command:**

```bash
.venv/bin/python scripts/validate_env.py \
  --out runs/contract_validation.json
```

**Result:** exit code 0，所有检查通过：

```text
reset_contract=pass
action_echo=pass
zero_action_20_steps=pass
hand_hand_no_damage=pass (0/0)
hand_pelvis_damage=pass (positive damage)
ko_termination=pass
parallel_num_envs_2=pass
```

---

## 当前遗留事项

1. `obs["critic"]` 仍是 v0 placeholder，不可作为 frozen contract。
2. 尚未实现 Humanoid21 `EnvRuntime`/`RoundRunner` adapter。
3. 尚未进行大规模 `num_envs` throughput benchmark；目前只做了 small-N smoke 和单环境 30s rollout。
4. rollout 视频 wall-time throughput 包含离线渲染开销，不代表纯物理 step throughput。
