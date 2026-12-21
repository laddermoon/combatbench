# G1 MJLab Combat Environment 使用说明

> 状态：最小可运行比赛评测环境已实现并验证  
> 代码位置：`envs/g1/mjlab_combat/`  
> 数据接口：`DATASPEC.md`  
> actor 观测冻结规范：`G1_OBSERVATION_V1.md`

---

## 1. 环境内容

每个 vectorized world 是一场双人格斗：

```text
world
├── arena     fixed circular arena entity
├── robot_a   MJLab Unitree G1, 29 actuated joints
└── robot_b   MJLab Unitree G1, 29 actuated joints
```

物理/控制：

```text
physics: 200 Hz, dt=0.005
control: 50 Hz, decimation=4, dt=0.02
round:   30 s / 1500 control steps
HP:      100 / 100
```

底层动作是 `(num_envs, 58)` 拼接动作，`[0:29]` 控制 A，`[29:58]` 控制 B。

---

## 1.1 相关单机器人训练环境

如果需要训练基础运动技能，而不是进行 combat 评测，使用 `mjlab_skill`：

- 单机器人、无围栏、无对手、无 HP/damage；
- action/dynamics 与 combat 对齐；
- `obs["actor"]` 严格等于 combat actor v1 的前 97 维本体观测。

使用说明见 `G1_MJLAB_SKILL_ENV.md`，验证结果见 `G1_MJLAB_SKILL_VALIDATION_SUMMARY.md`。

---

## 2. Python 环境

使用项目内 venv：

```bash
cd /data1/mono/things/combatbench/envs/g1
.venv/bin/python --version
```

依赖组合已在 `spikes/INSTALL.md` 中记录。不要使用系统 python；MJLab/torch/warp 的版本组合对本机 CUDA 驱动敏感。

---

## 3. 最小使用示例

```python
import sys
sys.path.insert(0, "/data1/mono/things/combatbench/envs/g1")

import torch
from mjlab_combat import make_g1_combat_env

env = make_g1_combat_env(
    num_envs=1,
    device="cuda:0",
    seed=0,
    auto_reset=False,
)
obs, _ = env.reset()

action = torch.zeros((1, 58), device="cuda:0")
obs, reward, terminated, time_out, extras = env.step(action)

print(obs["actor_a"].shape)       # torch.Size([1, 152])
print(obs["actor_b"].shape)       # torch.Size([1, 152])
print(extras["combat"]["hp_a"])   # A HP
print(extras["combat"]["winner_code"])
```

比赛评测循环：

```python
obs, _ = env.reset()
while True:
    action_a = policy_a(obs["actor_a"])
    action_b = policy_b(obs["actor_b"])
    action = torch.cat([action_a, action_b], dim=-1)
    obs, reward, terminated, time_out, extras = env.step(action)
    if bool((terminated | time_out)[0]):
        combat = extras["combat"]
        print("winner:", combat["winner_code"])
        print("hp:", combat["hp_a"], combat["hp_b"])
        break
```

注意：当前 `make_g1_combat_env` 不是 CombatBench Humanoid21 `EnvRuntime` 插件接口；它是 MJLab `ManagerBasedRlEnv` 接口。G1 正式比赛使用新的 submission-aware `scripts/run_round.py` / `scripts/run_match.py`，用法见 `G1_SUBMISSION_RUNNERS.md`；不会实现 EnvRuntime adapter。下面介绍的 `run_g1_combat_round` 只是早期内部开发 adapter。


### 3.1 内部单局评测 adapter（非正式提交接口）

`run_g1_combat_round` 封装了 external policy A/B、action concat、terminal extras 和可选视频输出。policy 可以是 callable，也可以是实现 `act(obs)` 的对象；每个 policy 接收 shape `(152,)` 的 observation，返回 shape `(29,)` 的 action。

```python
from mjlab_combat.evaluation import run_g1_combat_round
from mjlab_combat.policies import ZeroPolicy

result = run_g1_combat_round(
    ZeroPolicy(),
    ZeroPolicy(),
    seed=3,
    device="cuda:4",
    max_steps=1500,
    video_path="runs/demo/round.mp4",
)
print(result.winner, result.hp_a, result.hp_b)
```

adapter 内部强制 `num_envs=1` 和 `auto_reset=False`，并返回 `RoundResult`，包含 steps、finish_reason、winner、HP、damage、hit_count、reward sum、obs finite 状态和可选 per-step trace。

命令行内置策略 smoke/demo：

```bash
.venv/bin/python scripts/evaluate_round.py \
  --policy-a zero --policy-b zero \
  --seed 3 --device cuda:4 \
  --max-steps 1500 \
  --out runs/eval_adapter_zero_seed3
```

已验证 zero/zero seed=3 full round：1500 steps、30s、`time_out=True`、`finish_reason=timeout`、`winner=robot_a`、HP A/B 约 99.979/99.358、obs finite。这里的非 draw 结果来自倒地缠抱/接触中发生的合法 hand/foot→head/torso 接触；v1 规则不区分主动攻击和被动碰撞。

---

## 3.1 开源可视化边界与 replay

当前开源环境只提供 **中性固定相机 debug video**。arena 已接入 floor/ceiling/wall 贴图以改善空间可读性，但墙面不包含 `powered by D-Robotics` 或平台官方转播包装。robot A/B 只有 torso shell 的暖红/冷蓝 tint，用于区分双方；这些改动均为 visual material，不改变 collision、mass、actuator 或 observation/action contract。

正式比赛数据与视频生产分层：

1. round/match runner 可写 `g1-combat-replay-v1` kinematic replay；
2. `scripts/render_replay_fixed.py` 可离线重放并用固定相机渲染；
3. 平台 broadcast camera、品牌贴图、HP overlay/scorebug 不属于仿真核心，应消费 replay 后在平台侧渲染。

---

## 4. 视频 rollout

零策略：

```bash
cd /data1/mono/things/combatbench/envs/g1
.venv/bin/python scripts/rollout_video.py \
  --policy zero --seed 1 \
  --out runs/validate_zero_seed1
```

随机策略：

```bash
.venv/bin/python scripts/rollout_video.py \
  --policy random --seed 2 \
  --out runs/validate_random_seed2
```

输出：

```text
round.mp4
round_summary.json
```

脚本默认录制 50 FPS、最多 1500 control steps。视频首帧包含 reset 初始帧，所以 30s round 通常写出 1501 frames，视频 metadata duration 约 30.02s。


## 4.1 真实打击 validation

受控近距离打击验证：

```bash
.venv/bin/python scripts/validate_strike.py \
  --device cuda:4 \
  --out runs/validate_strike \
  --video
```

该脚本将两台机器人临时放置到 0.65m 面对面距离，A 执行 `ScriptedPunchPolicy`，B 执行 zero policy。当前通过结果：

| 指标 | 值 |
|---|---:|
| separation | 0.65 m |
| steps | 100 |
| first damage step | 26 |
| damage taken by B | 0.068123 |
| damage taken by A | 0 |
| hit count taken by B | 116 contact-substeps |
| max single-step damage to B | 0.013252 |
| zero/zero control damage | 0 / 0 |
| validation | pass |

视频：`runs/validate_strike/strike.mp4`；抽帧拼图：`runs/validate_strike/contact_sheet.png`。

---

## 4.2 并行吞吐/contact stress benchmark

运行示例：

```bash
.venv/bin/python scripts/benchmark_parallel.py \
  --num-envs 64 --steps 100 --warmup-steps 20 \
  --device cuda:4 \
  --out runs/parallel_benchmark/result_n64.json
```

当前 cuda:4、random policy、100 timed steps 结果：

| num_envs | control steps/s | env steps/s | physics steps/s | nacon max | per-world contact max | device delta MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.80 | 84.8 | 339.2 | 48 | 48 | 178 |
| 4 | 77.09 | 308.4 | 1233.5 | 129 | 44 | 178 |
| 16 | 62.63 | 1002.0 | 4008.1 | 431 | 44 | 178 |
| 64 | 63.94 | 4092.1 | 16368.5 | 1767 | 50 | 232 |
| 256 | 58.28 | 14919.2 | 59676.8 | 6624 | 51 | 304 |

解释：

- 这里不含渲染；渲染会显著降低 wall-time throughput。
- control-step rate 在小/中规模下大致被 fixed per-step launch overhead 限制，因此 env throughput 随 `num_envs` 近似扩展。
- contact capacity 当前为 `nconmax=320` contacts/world；stress run 中 per-world contact max 为 51，未接近容量上限。
- `device delta MiB` 是在基本空闲 GPU 上用 `torch.cuda.mem_get_info` 前后差估计，包含 Warp/CUDA 分配但不是严格 per-process accounting。

---

## 5. Contract validation

运行：

```bash
cd /data1/mono/things/combatbench/envs/g1
.venv/bin/python scripts/validate_env.py \
  --out runs/contract_validation.json
```

覆盖检查：

1. reset 后 observation shape；
2. actor 观测 finite；
3. reset HP/time/action contract；
4. arena/opponent 初始相对几何；
5. A-first/B-second 动作路由和 last-action echo；
6. 零动作 20 步 smoke；
7. hand-hand 接触无伤害；
8. hand-pelvis 接触产生伤害；
9. KO termination 与 winner extras；
10. `num_envs=2` 并行 smoke。

---

## 6. 主要实现文件

| 文件 | 作用 |
|---|---|
| `mjlab_combat/env.py` | `make_g1_combat_env` 构造入口 |
| `mjlab_combat/env_cfg.py` | MJLab env config、动作/观测/奖励/终止组装 |
| `mjlab_combat/scene_cfg.py` | arena + dual G1 scene composition |
| `mjlab_combat/robots.py` | robot_a/robot_b spawn config |
| `mjlab_combat/observations.py` | frozen actor v1 + unfrozen critic v0 |
| `mjlab_combat/damage.py` | per-substep contact damage sensor |
| `mjlab_combat/rewards.py` | A-centric zero-sum HP damage reward |
| `mjlab_combat/terminations.py` | KO/timeout 和 combat extras |
| `mjlab_combat/evaluation.py` | 单局 external-policy evaluation adapter |
| `mjlab_combat/policies.py` | zero/random/scripted-punch demo policies |
| `arena_circular.xml` | Humanoid21 circular arena 几何 + 中性无品牌贴图 |
| `textures/` | 开源环境使用的中性 floor/ceiling/wall 视觉资产 |
| `mjlab_combat/replay.py` | `g1-combat-replay-v1` replay 写入/读取 |
| `scripts/render_replay_fixed.py` | replay 离线固定相机 debug renderer |
| `scripts/rollout_video.py` | 单局 rollout + MP4 录制 |
| `scripts/evaluate_round.py` | external-policy adapter CLI |
| `scripts/validate_strike.py` | 近距离脚本化打击 validation |
| `scripts/benchmark_parallel.py` | 并行吞吐/contact stress benchmark |
| `scripts/validate_env.py` | contract validation |

---

## 7. 评测使用注意事项

1. **用 extras 判胜负，不用 reward 判胜负。** reward 只是 A-centric step-level zero-sum damage signal。
2. **比赛评测建议 `auto_reset=False`。** 这样终端状态清晰可见，外层 runner 控制 reset。
3. **正式评测不 clip action。** adapter/runner 原样传递 policy 输出的 finite raw action；不做 clip/tanh/squash。
4. **actor observation 是 noise-free。** 不要误把 MJLab velocity training corruption 当作线上标准观测。
5. **critic 不冻结。** 线上提交不应依赖 `obs["critic"]`。
6. **hit_count 不是招式计数。** 它是 contact-substep 计数，持续接触会产生较大计数。

---

## 8. 当前已接受的物理/规则差异

相对 Humanoid21：

- physics 200Hz 而不是 500Hz；
- control 50Hz 而不是 20Hz；
- G1 29DOF position-PD，而不是 Humanoid21 21DOF 控制模型；
- 使用 G1 locomotion collision geometry，未做 combat-specific collision 重设计；
- 倒地不判负，地面战/缠抱允许；
- 无犯规和出界规则。

这些与 `MJLAB_COMBAT_DESIGN_PLAN.md` 的 v1 决策一致。

---

## 9. 环境变更记录

详见 `G1_ENV_CHANGES.md`(权威变更表)。

- **CH-001(2026-12-18 生效)**: 手部视觉替换为与碰撞胶囊逐参数一致的胶囊
  (纯视觉,物理逐位不变;拳头颜色与各自 torso tint 一致: A 红/B 蓝);
  脚底滑动摩擦 0.6 → 1.0(**物理变更**,前后伤害量级/对局结果/训练曲线不可直接比较,
  `G1_FOOT_MU=0.6` 可回退)。验证: `tests/verify_hand_capsule_visual.py`、
  `tests/verify_foot_friction.py`。
- **CH-002(2026-12-21 生效)**: 手部碰撞 condim 1→3,手-身体接触获得 μ=1.0 摩擦
  (**物理变更**,命中带切向拖拽、伤害读数上移,前后不可比;`G1_HAND_CONDIM=1` 可回退)。
  验证: `tests/verify_hand_friction.py`。
