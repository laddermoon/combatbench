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

注意：当前 `make_g1_combat_env` 不是 CombatBench Humanoid21 `EnvRuntime` 插件接口；它是 MJLab `ManagerBasedRlEnv` 接口。后续如要复用现有 `RoundRunner`/`MatchRunner`，需要单独写 adapter。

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
| `arena_circular.xml` | 从 Humanoid21 circular arena 拆出的固定场地 |
| `scripts/rollout_video.py` | 单局 rollout + MP4 录制 |
| `scripts/validate_env.py` | contract validation |

---

## 7. 评测使用注意事项

1. **用 extras 判胜负，不用 reward 判胜负。** reward 只是 A-centric step-level zero-sum damage signal。
2. **比赛评测建议 `auto_reset=False`。** 这样终端状态清晰可见，外层 runner 控制 reset。
3. **action 不在环境层 clip。** 若提交策略输出无界，adapter 必须明确自己的 clipping 规则。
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
