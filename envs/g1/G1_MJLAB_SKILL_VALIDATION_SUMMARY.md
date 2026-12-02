# G1 MJLab Skill Validation Summary

> 日期：2026-12-02
> 结论：**单机器人 skill base env 已实现，并通过 contract、combat parity、并行吞吐和视频验收。**

---

## Part 1: The Correct Path

### 1. Contract validation

```bash
cd /data1/mono/things/combatbench/envs/g1
PYTHONPATH=$PWD .venv/bin/python scripts/validate_skill_env.py \
  --device cuda:4 \
  --out runs/skill_contract_validation.json
```

结果：

```json
{
  "reset_contract": "pass",
  "action_echo_and_zero_reward": "pass",
  "zero_action_20_steps": "pass",
  "combat_negative": "pass",
  "timeout_truncation": "pass",
  "parallel_num_envs_2": "pass"
}
```

证据：`runs/skill_contract_validation.json`
SHA256：`4ee30b3fb93cae6ac6c1d7833327cba27d430c6dbe7f5c0f94574222e6695071`

### 2. Combat parity validation

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/compare_skill_combat_parity.py \
  --device cuda:5 \
  --steps 40 \
  --out runs/skill_combat_parity.json
```

结果：

| 指标 | 值 |
|---|---:|
| initial observation max abs err | 0.0 |
| initial root pos max abs err | 0.0 |
| initial joint pos max abs err | 0.0 |
| 40-step max observation err | 0.0004636049 |
| 40-step max root pos err | 5.2154064e-07 |
| 40-step max joint pos err | 4.9620867e-06 |
| 40-step max joint vel err | 0.0004636049 |
| pass | true |

action audit 结果：

- target names exact equal；
- target ids exact equal；
- scale max abs err `0.0`；
- offset max abs err `0.0`；
- 两边均无 action clip；
- decimation、timestep、impratio 完全一致。

证据：`runs/skill_combat_parity.json`
SHA256：`72f3b070ee0609c3203f9b909d42ce659b56d5cfaaab561a6030dcbbadba7048`

同时重跑了 combat contract validation，确认共享 proprioception 提取没有破坏 combat contract：`runs/contract_validation_after_proprio_refactor.json`。

### 3. Parallel throughput/contact stress benchmark

```bash
for n in 1 64 256; do
  PYTHONPATH=$PWD .venv/bin/python scripts/benchmark_skill_parallel.py \
    --num-envs $n --steps 200 --warmup-steps 20 \
    --device cuda:4 --seed 7 --policy random \
    --out runs/skill_parallel_benchmark/result_n${n}.json
done
```

结果：

| num_envs | control steps/s | env steps/s | physics steps/s | nacon max | per-world contact max | device delta MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 260.61 | 260.6 | 1042.4 | 28 | 28 | 178 |
| 64 | 175.30 | 11219.2 | 44877.0 | 920 | 29 | 198 |
| 256 | 162.29 | 41545.9 | 166183.7 | 3408 | 31 | 230 |

结论：

- `num_envs=256` 约 41.5k env control steps/s；
- 约 166k physics steps/s；
- per-world contact max 31，远低于 160 capacity；
- observation 全程 finite；
- 结果是 random raw actions 下的 env stepping throughput，不包含真实 policy inference。

n256 证据：`runs/skill_parallel_benchmark/result_n256.json`
SHA256：`195bde2a1bdd35526d7877536fc1c87b7b711fe95fc68b952a601632db619181`

### 4. 单机器人演示视频

```bash
PYTHONPATH=$PWD .venv/bin/python scripts/skill_rollout_video.py \
  --device cuda:5 \
  --steps 150 \
  --policy punch \
  --out runs/skill_demo
```

结果：

| 指标 | 值 |
|---|---:|
| steps | 150 |
| sim time | 3.0 s |
| frames | 151 |
| fps | 50 |
| video size | 960x544 |
| reward sum | 0.0 |
| obs finite | true |
| throughput with rendering | 133.74 env steps/s |

视频：`runs/skill_demo/skill_demo.mp4`
SHA256：`961d42fa98b5f43db5be7801bdf96b7955d09563001e5079014e7f7076d0fadf`

抽帧拼图：`runs/skill_demo/contact_sheet.png`。已人工检查：单台 G1 在无围栏平地上从站姿执行脚本化挥臂动作，随后失去平衡倒地；环境和接触过程可见。

---

## Part 2: Pitfalls & Solutions

### Issue: `Scene` 没有 dict-like `.keys()`

- **Symptom:** validation 报 `AttributeError: 'Scene' object has no attribute 'keys'`。
- **Root cause:** MJLab `Scene` 提供 `entities` 和 `sensors` 两个独立 dict，不实现完整 mapping API。
- **Solution:** combat-negative check 使用 `set(env.scene.entities.keys()) | set(env.scene.sensors.keys())`。

### Issue: parity fixture 中 robot_b 放得太远导致 NaN

- **Symptom:** 初版把 robot_b 移到 `x=20`，combat observation 在第一步后出现 NaN。
- **Root cause:** robot_b 被放到 arena 外，和 wall/ceiling/arena 几何产生非预期穿透/接触。
- **Solution:** 改为把 robot_b 放在 arena 内 `x=2.4`，既远离 robot_a 又不会与 arena 边界异常穿插。

### Issue: timeout 时 `terminated=False`

- **Symptom:** synthetic timeout step 返回 `time_out=True` 但 `terminated=False`。
- **Root cause:** MJLab/Gymnasium 风格接口把 timeout 作为 truncation，不并入 termination boolean。
- **Solution:** validation 和调用方按 `terminated | time_out` 判断 episode 结束；文档明确说明这一点。

### Issue: H.264 输出高度为 544

- **Symptom:** 请求 960x540，实际视频 metadata 是 960x544。
- **Root cause:** encoder 对齐约束，与 combat validation 中已记录的问题相同。
- **Impact:** 不影响物理/视觉验收。

---

## 验收结论

| 验收项 | 结果 |
|---|---|
| `obs["actor"]` shape `(num_envs,97)` | pass |
| 97 维布局使用 combat 共享 helper | pass |
| action shape `(num_envs,29)` | pass |
| 无 opponent/wall/ceiling/HP/damage | pass |
| zero/random 至少 100 steps | pass |
| timeout truncation 正常 | pass |
| observation parity | pass |
| short-horizon dynamics parity | pass |
| `num_envs=2` smoke | pass |
| 单机器人演示视频 | pass |
| parallel throughput/contact stress | pass |

因此 `mjlab_skill` 满足 `G1_MJLAB_SKILL_ENV_DESIGN.md` 第 18 节最低验收标准，并额外完成 `num_envs=1/64/256` 并行 benchmark。
