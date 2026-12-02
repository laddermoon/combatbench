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

## [2026-12-02] External-policy evaluation adapter implementation

**Why:** 原环境只暴露 MJLab `ManagerBasedRlEnv`，外部比赛 policy 需要手动拼接 A/B action、控制 reset 并从 terminal extras 提取结果，容易出错。

**Action:** 新增 `mjlab_combat/evaluation.py` 和 `scripts/evaluate_round.py`。adapter 接收 callable 或实现 `act(obs)` 的 policy，向每个 policy 提供 `(152,)` observation，收集 `(29,)` action，按 A-first/B-second 拼成 `(1,58)`，强制 `num_envs=1` 和 `auto_reset=False`，返回 `RoundResult`，可选输出 MP4/per-step trace。

**Initial issue:** 第一版 `_policy_act` 固定调用 `act(obs, want_extra=False)`，过窄；`_policy_reset` 也只支持 keyword seed。

**Fix:** 改成调用 `act(obs)`，兼容返回 action 或 `(action, extra)`；reset 改为 positional seed。

**Smoke result:** zero/zero 5 steps 成功，HP 100/100，finish none/winner ongoing。

---

## [2026-12-02] CUDA device routing fix in damage sensor

**Why:** strike validation 和 benchmark 需要使用空闲 GPU（如 cuda:4），但非默认 device 曾触发 CUDA illegal memory access。

**Root cause:** `mjwarp.contact_force` kernel launch 没有显式 scoped 到 env 实际 Warp device；Warp arrays 虽已在正确 device 上创建，launch context 仍可能错误。

**Fix:** 在 `CombatDamageSensor.initialize` 保存 `wp.get_device(device)`，并在每次 `update` 中用 `wp.ScopedDevice` 包裹 `mjwarp.contact_force`。

**Result:** cuda:4 上 adapter smoke、scripted strike validation 和 parallel benchmark 均通过，无 CUDA error 700。

---

## [2026-12-02] Evaluation adapter full-round validation

**Why:** 需要验证 adapter 不只是 smoke step，而能正确跑完 30s round、识别 timeout 并提取 terminal combat extras。

**Command:**

```bash
.venv/bin/python scripts/evaluate_round.py \
  --policy-a zero --policy-b zero \
  --seed 3 --device cuda:4 \
  --max-steps 1500 \
  --out runs/eval_adapter_zero_seed3
```

**Result:**

```text
steps=1500
sim_time=30.0s
terminated=False
time_out=True
finish_reason=timeout
winner=robot_a
HP=99.9793/99.3583
damage_taken=0.0207/0.6417
throughput=88.63 env steps/s without rendering
all_obs_finite=True
```

**Interpretation:** zero policy 在该 seed 下并非 draw，因为倒地/缠抱接触仍可能形成合法 hand/foot→head/torso 伤害。v1 不区分主动攻击和被动碰撞。

---

## [2026-12-02] Scripted real-strike damage validation

**Why:** synthetic hand-pelvis overlap 只能验证分类/积分通路，不能证明动作驱动的挥拳可以在动力学中造成合法伤害。

**Action:** 新增 `ScriptedPunchPolicy` 和 `scripts/validate_strike.py`；controlled fixture 将双方面对面放到 0.65m，A 执行 windup→punch→retract primitive，B 执行 zero policy；同时跑 zero/zero negative control。

**Command:**

```bash
.venv/bin/python scripts/validate_strike.py \
  --device cuda:4 \
  --out runs/validate_strike \
  --video
```

**Result:**

```text
validation=pass
steps=100
first_damage_step=26
damage_taken_b=0.068123
damage_taken_a=0
hit_count_taken_b=116 contact-substeps
max_single_step_damage_b=0.013252
A-centric reward sum=0.068123
zero control damage=0/0
video=runs/validate_strike/strike.mp4
sha256=3e5058daa6a2d08662dc50d0545b434eace017184b1a9bc7c8d992e3f5dc2cf8
```

**Visual check:** `runs/validate_strike/contact_sheet.png` 显示近距离站姿、A 挥臂接触、后续失衡倒地。视频为 101 frames、50fps、960x544。

---

## [2026-12-02] Parallel throughput/contact stress benchmark

**Why:** 需要量化 MJLab dual-G1 combat 在 vectorized worlds 下的吞吐、显存和 contact capacity pressure。

**Action:** 新增 `scripts/benchmark_parallel.py`，测量 build/reset/timed step throughput、finite observation、nacon total/per-world contacts、HP/damage 范围和 device free-memory delta。

**Initial issues and fixes:**

1. `torch.cuda.reset_peak_memory_stats(torch.device(...))` 在当前 torch 版本报错，改为传 integer device index。
2. `wp.to_torch(env.sim.data.nacon)` 在 WarpBridge 对象上报 `torch.device has no attribute is_cpu`，改为 unwrap `.struct` 后读取 raw arrays。
3. timed loop 中每步 `.item()` 会强制 CUDA sync，改为 GPU boolean accumulation，loop 结束后同步一次。
4. contact capacity 语义容易误读；阅读 MuJoCo Warp `_resolve_batch_size` 后确认 `nconmax` 是 per-world 配置，会乘 `nworld`，总容量是 `nconmax*nworld`。benchmark 记录两者，不做运行时 resize。

**Command example:**

```bash
.venv/bin/python scripts/benchmark_parallel.py \
  --num-envs 256 --steps 100 --warmup-steps 20 \
  --device cuda:4 \
  --out runs/parallel_benchmark/result_n256.json
```

**Result table:**

| num_envs | control steps/s | env steps/s | physics steps/s | nacon max | per-world contact max | device delta MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.80 | 84.8 | 339.2 | 48 | 48 | 178 |
| 4 | 77.09 | 308.4 | 1233.5 | 129 | 44 | 178 |
| 16 | 62.63 | 1002.0 | 4008.1 | 431 | 44 | 178 |
| 64 | 63.94 | 4092.1 | 16368.5 | 1767 | 50 | 232 |
| 256 | 58.28 | 14919.2 | 59676.8 | 6624 | 51 | 304 |

**Interpretation:** random-policy stress 中 per-world contact max=51，低于配置容量 320 contacts/world，没有 contact-capacity 压力。throughput 随 `num_envs` 基本扩展；fixed per-control-step overhead 使 control-step rate 从 84.8/s 缓降到 58.3/s，但 env throughput 提升到约 14.9k env steps/s（约 59.7k physics steps/s）。

---

## [2026-12-02] Action clipping decision frozen

**Why:** 需要明确外部 policy 的 raw action 是否由 runner 进行 clip/tanh/squash。

**Decision:** v1 正式评测不做任何 action range transform：不 clip、不 tanh、不 squash。policy 输出的 finite raw action 原样进入 MJLab `JointPositionAction`；`last_applied_action` observation 因此等于实际送入环境的 raw action。

**Rationale:** 这与 MJLab G1 demo 默认行为一致。MJLab 虽然提供可选 `clip_actions` wrapper，但 G1 velocity/tracking demo 使用默认值 `None`，RSL-RL Gaussian policy 输出本身也不经过 tanh。

**Action:** 从 evaluation adapter 和 `evaluate_round.py` 中移除 action clipping 开关；adapter 只做 action shape 和 finite 校验。

**Caveat:** 异常幅度动作的 `last_applied_action` 观测只有该机器人自己能看到，但其物理效果可能通过接触影响对手。该结果被视为 policy 自身行为，而不是 runner 需要隐藏的 harness 漏洞。

---

## 当前遗留事项

1. `obs["critic"]` 仍是 v0 placeholder，不可作为 frozen contract。
2. 尚未实现 Humanoid21 `EnvRuntime`/`RoundRunner` adapter；当前只有 MJLab-native single-round evaluation adapter。
3. benchmark 只测 random-policy stress，不代表训练 rollout 中真实 policy inference throughput。
4. `device_free_delta_mib` 是空闲 GPU 上 free-memory 前后差估计，不是严格 per-process memory accounting。
