# G1 提交物与比赛 Runner 使用说明

> 状态：G1-native submission loader、受理校验、单 round runner、match runner 已实现。  
> 本文档面向参赛提交物作者和评测脚本维护者。环境底层 contract 仍以 `DATASPEC.md` 与 `G1_OBSERVATION_V1.md` 为准。

---

## 1. 设计边界

这套 runner **不复用、也不对齐** Humanoid21 的 `EnvRuntime` / plugin runtime。它直接使用 MJLab `ManagerBasedRlEnv`：

```text
policy batch output A (B,29) ─┐
                              ├─ concat → env action (B,58)
policy batch output B (B,29) ─┘
```

当前正式脚本运行单场 round 时 B=1；但参赛策略始终通过批量接口被调用：

```python
action_batch = policy.infer_batch(obs_batch, reset_batch)
```

因此以后扩展为并行评测时不需要修改提交物接口。

可复用的 Humanoid21 资产只有两层：

- `policy.yaml` blueprint 的 YAML/`${DIR}`/`file:` 装载习惯；
- `MatchRunner` 的多回合比赛语义：HP carry-over、round reset、KO 提前结束、按 round wins 判定。

不迁移：

- `EnvRuntime`；
- observer/plugin 系统；
- Humanoid21 `Policy.act()` 协议；
- Humanoid21 RoundRunner/MatchRunner 实现代码。

### 可视化与转播边界

开源环境中的视频能力只定位为 **neutral fixed-camera debug video**：

- arena 使用无公司品牌文字的中性贴图；
- 不包含 `powered by D-Robotics` 等平台转播包装；
- robot A/B 只有 torso shell 的暖红/冷蓝视觉 tint，用于区分双方；
- 官方动态转播相机、品牌墙面、HP overlay/scorebug 等应在平台侧离线视频管线中实现，不属于仿真核心。

为支持“数据生成与转播渲染分离”，round/match runner 可以额外写出版本化 replay 文件。replay 记录 root pose、joint positions、HP/damage/action 与元数据，不记录渲染像素；同一份 replay 后续可被固定相机 debug renderer 或平台 broadcast renderer 重复消费。

---

## 2. 提交物格式

一个 submission 可以是 zip 或已解包目录。zip 根目录必须直接包含：

```text
policy.yaml
```

示例：

```yaml
version: 1
cls: "file:${DIR}/policy.py:MyCombatPolicy"
config:
  model_path: "${DIR}/model.pt"
```

策略类 duck-typing 接口：

```python
class MyCombatPolicy:
    def __init__(self, **config): ...

    def reset_seed(self, seed: int) -> None: ...

    def infer_batch(self, obs, reset):
        # obs:   np.float32, (B, 152)
        # reset: np.bool_,   (B,)
        # return np.float32, (B, 29)
        ...
```

硬性要求：

- 不继承 Humanoid21 `Policy`；
- 不要求实现 `act()`；
- 输出必须是 `numpy.ndarray`、`float32`、shape `(B,29)`、全部 finite；
- 平台不 clip、不 squash、不定义动作幅值硬上下界；
- 每一行只允许依赖该行自己的观测历史；
- 必须支持可变 batch size。

完整规范见：`SUBMISSION_CONTRACT.md`。

---

## 3. 参考提交物

当前仓库提供三个开发用 submissions：

| 路径 | 行为 | 用途 |
|---|---|---|
| `policy/g1/zero` | 全零动作 | runner smoke、最低 baseline |
| `policy/g1/random` | seed 可控 hash-random 动作 | seed/行独立/置换测试 |
| `policy/g1/scripted_punch` | 无状态脚本挥臂动作 | 视频与伤害链路 smoke |

其中 `random` 不是共享 RNG 顺序采样；它使用 `seed + 当前行 obs + reset 后 step index` 的确定性哈希生成伪随机动作。原因是共享 batch RNG 的消费顺序会依赖 batch 行数和行排列，违反行独立/置换测试。

---

## 4. 受理校验

命令：

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/validate_submission.py \
  --submission /data1/mono/things/combatbench/policy/g1/zero \
  --out runs/submission_validation/zero.json
```

zip 也同样支持：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/validate_submission.py \
  --submission /path/to/submission.zip
```

当前检查：

1. `policy.yaml` 是否存在并可解析；
2. zip 路径是否安全、是否存在 path traversal/symlink；
3. 解压后总大小是否不超过 256 MiB；
4. 是否含 `.so/.dll/.dylib/.exe`；
5. class 是否能装载并实例化；
6. `infer_batch`/`reset_seed` 是否存在；
7. B ∈ {1,7,256} smoke；
8. shape/dtype/finite；
9. deterministic test；
10. row independence；
11. synchronized row permutation；
12. B=256 informational inference-time benchmark。

注意：性能预算目前只是 informational，`SUBMISSION_CONTRACT.md` 中正式数值仍未冻结。

---

## 5. 打包提交物

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/package_submission.py \
  --dir /data1/mono/things/combatbench/policy/g1/zero \
  --out runs/submission_validation/zero_submission.zip
```

打包脚本会先做静态 packaging validation，再生成 zip。`__pycache__`、`.git`、`.pytest_cache`、`.pyc/.pyo` 会跳过。

---

## 6. 跑一局 round

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/run_round.py \
  --submission-a /data1/mono/things/combatbench/policy/g1/zero \
  --submission-b /data1/mono/things/combatbench/policy/g1/zero \
  --seed 43 \
  --device cuda:4 \
  --video \
  --replay \
  --out runs/g1_round_zero_zero
```

`--submission-*` 可以是 zip 或目录。

输出：

```text
round_result.json   # round summary
round_trace.json    # per-step HP/damage/reward trace
round.mp4           # --video 时输出：中性固定相机 debug video
round_replay.npz    # --replay 时输出：g1-combat-replay-v1
```

round runner 行为：

- 单 round 使用 B=1；
- 第一帧 `reset=True`；
- 后续 `reset=False`；
- `auto_reset=False`；
- 双方 action 拼接为 `(1,58)`；
- 每次 inference 后严格检查 shape/dtype/finite；
- 任意一方非法输出立即结束 round：
  - A 非法 → B 胜，`finish_reason=policy_invalid_a`；
  - B 非法 → A 胜，`finish_reason=policy_invalid_b`；
  - 双方同步非法 → draw，`finish_reason=both_policy_invalid`；
- terminal winner/HP/damage 从环境 combat extras 和 damage sensor 汇总。

seed 语义：

- CLI seed 是 round base seed；
- runner 用 `np.random.SeedSequence.spawn` 派生独立 env/policy child seeds；
- 不使用 arithmetic seed 派生。

---

## 7. 跑完整 match

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/run_match.py \
  --submission-a /path/to/submission_a.zip \
  --submission-b /path/to/submission_b.zip \
  --seed 42 \
  --device cuda:4 \
  --total-rounds 6 \
  --initial-health 100 \
  --video \
  --replay \
  --out runs/g1_match
```

输出：

```text
match_result.json
videos/round_1.mp4      # --video 时输出：中性固定相机 debug videos
...
videos/round_6.mp4
replays/round_1.npz     # --replay 时输出：每 round 一个 replay
...
replays/round_6.npz
```

match 语义：

- 默认 6 rounds；
- 双方 match 初始 HP = 100；
- HP 在 rounds 之间 carry-over；
- 每 round 位置、姿态、关节、速度完整 reset；
- `policy.reset_seed(seed)` 只在整个 match evaluation session 开始时调用一次；
- round 之间不重新 `reset_seed`；
- 每 round 第一帧通过 `reset=True` 清策略记忆；
- RNG 状态在同一 match 内跨 round 延续；
- 任意一方 HP ≤ 0，match 立即结束，KO winner 即 final winner；
- 未发生 match KO 时，按 round wins 判定 final winner，平 round 不计分；
- round base seeds 由 match seed 使用 `SeedSequence.spawn` 独立派生。

HP carry-over 实现方式：round reset 后、第一次 policy inference 前，runner 将 damage sensor 中 HP 写回为上一场结束 HP，并重新读取 observation。因此 actor observation 中的 `self_hp_norm/opponent_hp_norm` 与 round initial HP 一致。

---

## 8. Replay 格式与离线固定相机渲染

`--replay` 会写出 `g1-combat-replay-v1` `.npz`：

| array | shape | 含义 |
|---|---|---|
| `root_pose_a/b` | `(T+1,7)` | `x,y,z,qw,qx,qy,qz`，包含 reset 初始帧 |
| `joint_pos_a/b` | `(T+1,29)` | 每个 control-step 边界关节位置 |
| `action_a/b` | `(T,29)` | 原样 policy action，未 clip |
| `hp_a/b` | `(T+1,)` | HP trace，match 中包含 carry-over initial HP |
| `damage_taken_a/b` | `(T+1,)` | round 内累计伤害 |
| `terminated/time_out` | `(T,)` | 每步 terminal flags |
| `meta_json` | scalar | format version、dt、seed、joint names、winner 等元数据 |

该格式不存裸 MJLab `qpos` 索引布局，也不存像素，因此后续 renderer 不需要复算物理即可重建视觉状态。

离线固定相机 debug renderer：

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/render_replay_fixed.py \
  --replay runs/g1_round_zero_zero/round_replay.npz \
  --out runs/g1_round_zero_zero/replay_fixed.mp4 \
  --device cuda:4
```

这个脚本只用于验证 replay 和基础可视化；它不是平台转播渲染器，也不实现动态转播相机或品牌包装。

---

## 9. 结果字段

`round_result.json` 关键字段：

| 字段 | 含义 |
|---|---|
| `seed` / `env_seed` | round base seed / 派生 env seed |
| `steps` / `sim_time_s` | 执行 control steps / 仿真时间 |
| `finish_reason` | `ko` / `timeout` / `policy_invalid_a` / `policy_invalid_b` / `both_policy_invalid` / `none` |
| `winner` | `robot_a` / `robot_b` / `draw` / `ongoing` |
| `hp_a` / `hp_b` | round 结束 HP |
| `damage_taken_*` | 当前 round 内新增伤害总量 |
| `hit_count_taken_*` | 当前 round 内有效 contact-substep 计数 |
| `policy_fault_a/b` | policy 异常或非法输出；无故障为 null |
| `all_obs_finite` | observation finite 检查 |
| `replay_path` | replay 文件路径；未开启为 null |
| `frames_written` | 视频帧数 |
| `infer_time_ms_a/b` | 本场 round policy host-side inference 总耗时 |

`match_result.json` 额外包含：

- `round_results`；
- `rounds_completed`；
- `total_score`；
- `ko_winner`；
- `final_winner`；
- `policy_seed_a/b`。

---

## 10. 当前验证证据

以下证据文件由当前实现生成：

| 验证 | 证据 |
|---|---|
| zero directory submission acceptance | `runs/submission_validation/zero.json` |
| random directory submission acceptance | `runs/submission_validation/random.json` |
| scripted_punch directory submission acceptance | `runs/submission_validation/scripted_punch.json` |
| zero zip submission acceptance | `runs/submission_validation/zero_zip.json` |
| full zero/zero round result | `runs/g1_round_zero_zero/round_result.json` |
| full zero/zero round video | `runs/g1_round_zero_zero/round.mp4` |
| video contact sheet | `runs/g1_round_zero_zero/contact_sheet.png` |
| invalid NaN / HP carryover smoke | `runs/g1_runner_semantics_test.log` |
| 2-round match smoke | `runs/g1_match_smoke/match_result.json` |
| 6-round short match smoke | `runs/g1_match_zero_zero_smoke/match_result.json` |
| neutral visual reset frame | `runs/neutral_visual/reset_frame.png` |
| post-texture env contract validation | `runs/neutral_visual/env_contract_validation.json` |
| round replay smoke | `runs/replay_smoke/round_replay.npz` |
| replay offline fixed-camera comparison | `runs/replay_smoke/replay_fixed.mp4`（51/51 frames pixel-identical） |
| match replay integration smoke | `runs/replay_match_smoke/replays/` |

注意：`runs/` 默认不进 git，仅作为本地验证证据。

---

## 11. 当前限制

1. 正式 `run_round.py/run_match.py` 当前串行执行单场 round/match；批量并行评测接口已经体现在 policy contract 中，但 parallel evaluation runner 尚未实现。
2. runner 的 HP/damage 调试粒度是 control step，不是 physics substep。
3. `damage_taken_*` 是 round 内新增伤害，不包含 match 之前 carry-over 的历史伤害。
4. 当前 v1 是进程内执行，不是容器沙箱；禁止事项依赖评测机无网络、审查和追责。
5. B=1024 正式性能预算未冻结。
