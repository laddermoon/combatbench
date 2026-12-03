# G1 Submission Runner Validation Summary

> 日期：2026-12-03  
> 对象：`mjlab_combat.submission`、`G1RoundRunner`、`G1MatchRunner`、`run_round.py`、`run_match.py`、三个参考 submissions。  
> 结论：当前实现通过本地 acceptance smoke、单 round 完整验证、6-round orchestration smoke、非法输出语义和 HP carry-over smoke。

原始运行输出位于 `envs/g1/runs/`，该目录按仓库规则不进 git。

---

## 1. Submission acceptance validation

命令形态：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/validate_submission.py \
  --submission <dir-or-zip> --out runs/submission_validation/<name>.json
```

| submission | batch smoke | determinism | row independence | row permutation | pass | B=256 mean infer |
|---|---|---|---|---|---|---:|
| `policy/g1/zero` directory | pass | pass | pass | pass | pass | ~0.004 ms |
| `policy/g1/random` directory | pass | pass | pass | pass | pass | ~0.717 ms |
| `policy/g1/scripted_punch` directory | pass | pass | pass | pass | pass | ~0.027 ms |
| packaged `zero_submission.zip` | pass | pass | pass | pass | pass | ~0.004 ms |

补充安全 smoke：包含 `../evil.txt` path traversal 的 zip 被拒绝。

重要实现细节：`policy/g1/random` 不使用共享 batch RNG。共享 RNG 的消费顺序会依赖 batch composition，导致 row independence/permutation 测试失败。当前实现使用 seed 初始化的 modular-arithmetic hash projection；它既保持行独立，又避免 floating-point matmul 因 batch size 改变 reduction order 而产生 bitwise mismatch。

---

## 2. 单 round 完整验证

命令：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/run_round.py \
  --submission-a /data1/mono/things/combatbench/policy/g1/zero \
  --submission-b /data1/mono/things/combatbench/policy/g1/zero \
  --seed 43 --device cuda:4 --video \
  --out runs/g1_round_zero_zero
```

结果：

| 指标 | 值 |
|---|---:|
| steps | 1500 |
| sim time | 30.0 s |
| finish_reason | timeout |
| winner | draw |
| HP A/B | 100 / 100 |
| policy faults | none |
| all_obs_finite | true |
| frames written | 1501 |
| wall time | ~77.6 s |
| env steps/s while rendering + host policy boundary | ~19.3 |

证据：

- `runs/g1_round_zero_zero/round_result.json`
- `runs/g1_round_zero_zero/round_trace.json`
- `runs/g1_round_zero_zero/round.mp4`
- `runs/g1_round_zero_zero/contact_sheet.png`

视频抽帧确认首帧两台 G1 站立，zero action 后倒地；这符合 zero policy 物理预期。

---

## 3. Match orchestration validation

短回合 6-round smoke（每 round 最多 50 control steps，用于验证多回合编排、视频目录和 seed 派生，不代表正式 30s round 时长）：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/run_match.py \
  --submission-a /data1/mono/things/combatbench/policy/g1/zero \
  --submission-b /data1/mono/things/combatbench/policy/g1/zero \
  --seed 45 --device cuda:5 \
  --total-rounds 6 --max-steps-per-round 50 --video \
  --out runs/g1_match_zero_zero_smoke
```

结果：

- `rounds_completed = 6/6`；
- 每 round 使用独立 `SeedSequence.spawn` 派生 seed；
- 每 round 都正确重新 reset；
- 6 个 round 视频均写出：`videos/round_1.mp4` … `round_6.mp4`；
- 未发生 KO，最终按 score 判定 draw；
- `match_result.json` schema 完整。

证据：

- `runs/g1_match_zero_zero_smoke/match_result.json`
- `runs/g1_match_zero_zero_smoke/videos/`

另做了 random-vs-zero 2-round smoke，验证 hash-random submission 可在 match runner 中连续跨 round 调用。

---

## 4. 非法输出与 HP carry-over smoke

本地脚本证据：`runs/g1_runner_semantics_test.log`

### 4.1 NaN action

构造直接返回 `(B,29)` NaN 的 policy，对阵 zero policy：

| 指标 | 结果 |
|---|---|
| steps | 0 |
| finish_reason | `policy_invalid_a` |
| winner | `robot_b` |
| `policy_fault_a` | present |
| `policy_fault_b` | null |

### 4.2 HP 初始化/carry-over 写回

使用 initial HP A=80、B=70 跑 2 steps zero/zero：

| 指标 | 结果 |
|---|---:|
| final hp_a | 80 |
| final hp_b | 70 |

这验证了 runner 在 round reset 后、第一次 inference 前写回 HP 的路径；actor observation 也会读取到写回后的 HP。

---

## 5. 当前未覆盖/限制

1. 尚未跑完整 6 × 30s 无剪辑正式 match；成本约数分钟。当前由“完整 30s round + 6-round orchestration smoke”组合覆盖主要链路。
2. 未做 parallel independent rounds/matches runner；policy contract 已经支持 B>1，但正式脚本目前 B=1。
3. 未做严格 damage-matrix match 级 KO 测试；环境级 KO termination 已在 combat env validation 中覆盖。
4. round runner 当前为了 terminal control flow 每步至少有 GPU同步；正式大批量评测前还应 profiling host/GPU boundary。

---

## 6. Neutral visuals 与 replay validation

### 6.1 中性贴图/torso tint

已验证 `arena_circular.xml` 可编译并可 offscreen render。`runs/neutral_visual/reset_frame.png` 中确认：

- floor/ceiling/wall 贴图可见；
- 墙面不包含 `powered by D-Robotics` 或其他品牌文字；
- robot A torso 为暖红钛色；
- robot B torso 为冷蓝钛色；
- 四肢/头部/collision 外观未做全身染色。

同一 env contract validation 仍通过：reset shapes、action echo、20-step finite、hand-hand no damage、hand-pelvis damage、KO termination、parallel `num_envs=2`。证据：`runs/neutral_visual/env_contract_validation.json`。

### 6.2 Round replay write/read/render

50-step zero/zero smoke：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/run_round.py \
  --submission-a /data1/mono/things/combatbench/policy/g1/zero \
  --submission-b /data1/mono/things/combatbench/policy/g1/zero \
  --seed 51 --device cuda:4 --max-steps 50 \
  --video --replay --out runs/replay_smoke
```

结果：

- `round_replay.npz` 写出；
- `root_pose_a/b`: `(51,7)`；
- `joint_pos_a/b`: `(51,29)`；
- `action_a/b`: `(50,29)`；
- HP/action/joint arrays finite；
- meta 包含 format version、dt、env/policy seeds、joint names、finish fields。

离线固定相机重渲染：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/render_replay_fixed.py \
  --replay runs/replay_smoke/round_replay.npz \
  --out runs/replay_smoke/replay_fixed.mp4 \
  --device cuda:4
```

结果：写出 51/51 frames。逐帧解码比较在线 fixed-camera `round.mp4` 与离线 `replay_fixed.mp4`：51/51 frames pixel-identical。这个验证说明 replay 中的 root pose + joint positions 已足以精确重建当前 visual kinematic state。

证据：`runs/replay_smoke/`。

### 6.3 Match replay integration

2-round、每 round 20-step zero/zero smoke：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/run_match.py \
  --submission-a /data1/mono/things/combatbench/policy/g1/zero \
  --submission-b /data1/mono/things/combatbench/policy/g1/zero \
  --seed 52 --device cuda:4 \
  --total-rounds 2 --max-steps-per-round 20 \
  --replay --out runs/replay_match_smoke
```

结果：

- `replays/round_1.npz` 与 `round_2.npz` 均写出；
- 每个 replay 为 `(21 states,20 actions)`；
- meta 中 round seed 独立，policy seed 为 match-level evaluation session seeds；
- initial HP 正确记录为 carry-over 输入。

证据：`runs/replay_match_smoke/`。
