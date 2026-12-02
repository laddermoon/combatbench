# G1 MJLab Combat Validation Summary

> 日期：2026-12-02  
> 结论：**通过当前最小比赛环境验收标准**  
> 标准：零策略或随机策略能够跑完一局比赛，并完成视频录制。

---

## Part 1: The Correct Path

### 1. 使用固定 venv

```bash
cd /data1/mono/things/combatbench/envs/g1
.venv/bin/python --version
```

不要使用系统 Python。已验证组合是 python3.11 + torch 2.8.0+cu126 + mujoco/mujoco_warp 3.11 + warp-lang 1.17。

### 2. 跑 contract validation

```bash
.venv/bin/python scripts/validate_env.py \
  --out runs/contract_validation.json
```

当前结果全部通过：

```json
{
  "reset_contract": "pass",
  "action_echo": "pass",
  "zero_action_20_steps": "pass",
  "hand_hand_no_damage": {"damage_taken_a": 0.0, "damage_taken_b": 0.0},
  "hand_pelvis_damage": "positive damage on both robots",
  "ko_termination": "pass",
  "parallel_num_envs_2": "pass"
}
```

### 3. 跑零策略整局视频

```bash
.venv/bin/python scripts/rollout_video.py \
  --policy zero --seed 1 \
  --out runs/validate_zero_seed1
```

实测结果：

| 指标 | 值 |
|---|---:|
| steps | 1500 |
| sim time | 30.0 s |
| finish | timeout |
| winner | draw |
| HP | A 100 / B 100 |
| frames | 1501 |
| video fps | 50 |
| video size | 960x544 |
| wall time | 42.81 s |
| throughput | 35.04 env steps/s |
| obs finite | actor_a/actor_b/critic all true |

视频：`runs/validate_zero_seed1/round.mp4`  
SHA256：`8d24ba33ba0f7a2b5a8e3c6e0346335a26948b2f32ed16e0a5be77b1b3a350d7`

### 4. 跑随机策略整局视频

```bash
.venv/bin/python scripts/rollout_video.py \
  --policy random --seed 2 \
  --out runs/validate_random_seed2
```

实测结果：

| 指标 | 值 |
|---|---:|
| steps | 1500 |
| sim time | 30.0 s |
| finish | timeout |
| winner | draw |
| HP | A 100 / B 100 |
| frames | 1501 |
| video fps | 50 |
| video size | 960x544 |
| wall time | 41.56 s |
| throughput | 36.10 env steps/s |
| obs finite | actor_a/actor_b/critic all true |

视频：`runs/validate_random_seed2/round.mp4`  
SHA256：`7de8ea60f359859aae5ccf06abd16c42cfbf133fe84bf040c3c7031d14274184`

### 5. 跑 evaluation adapter full-round validation

```bash
.venv/bin/python scripts/evaluate_round.py \
  --policy-a zero --policy-b zero \
  --seed 3 --device cuda:4 \
  --max-steps 1500 \
  --out runs/eval_adapter_zero_seed3
```

结果：

| 指标 | 值 |
|---|---:|
| steps | 1500 |
| sim time | 30.0 s |
| terminated | False |
| time_out | True |
| finish | timeout |
| winner | robot_a |
| HP | A 99.9793 / B 99.3583 |
| damage | A 0.0207 / B 0.6417 |
| wall time | 16.92 s |
| throughput without rendering | 88.63 env steps/s |
| obs finite | true |

这个 run 与 zero seed=1 的 draw 不矛盾：zero policy 没有主动平衡，倒地/缠抱中的合法 hand/foot→head/torso 接触也会产生伤害；v1 规则不区分主动攻击和被动碰撞。

### 6. 跑脚本化真实打击 validation

```bash
.venv/bin/python scripts/validate_strike.py \
  --device cuda:4 \
  --out runs/validate_strike \
  --video
```

结果：

| 指标 | 值 |
|---|---:|
| separation | 0.65 m |
| steps | 100 |
| first damage step | 26 |
| damage taken by B | 0.068123 |
| damage taken by A | 0 |
| hit count taken by B | 116 contact-substeps |
| max single-step damage to B | 0.013252 |
| A-centric reward sum | 0.068123 |
| zero/zero control damage | 0 / 0 |
| validation | pass |

视频：`runs/validate_strike/strike.mp4`

SHA256：`3e5058daa6a2d08662dc50d0545b434eace017184b1a9bc7c8d992e3f5dc2cf8`

抽帧拼图：`runs/validate_strike/contact_sheet.png`

### 7. 跑并行吞吐/contact stress benchmark

```bash
.venv/bin/python scripts/benchmark_parallel.py \
  --num-envs 256 --steps 100 --warmup-steps 20 \
  --device cuda:4 \
  --out runs/parallel_benchmark/result_n256.json
```

cuda:4、random policy、100 timed steps、无渲染结果：

| num_envs | control steps/s | env steps/s | physics steps/s | nacon max | per-world contact max | device delta MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84.80 | 84.8 | 339.2 | 48 | 48 | 178 |
| 4 | 77.09 | 308.4 | 1233.5 | 129 | 44 | 178 |
| 16 | 62.63 | 1002.0 | 4008.1 | 431 | 44 | 178 |
| 64 | 63.94 | 4092.1 | 16368.5 | 1767 | 50 | 232 |
| 256 | 58.28 | 14919.2 | 59676.8 | 6624 | 51 | 304 |

contact capacity 为 320 contacts/world，stress 中 per-world max 为 51，未接近上限。详细 JSON 在 `runs/parallel_benchmark/result_n*.json`。

### 8. 视频人工检查

已抽取视频帧做视觉检查：两台 G1 位于圆形 arena 内，渲染视角覆盖比赛区域。打击视频中可以清楚看到双方从近距离站姿接触、A 手臂挥向 B，到后续失衡倒地的过程。零动作和随机动作都会在无主动平衡反馈的情况下逐渐倒地；这不违反 v1 规则，因为 v1 不判倒地，episode 继续到 KO 或 timeout。

---

## Part 2: Pitfalls & Solutions

### Issue: MJLab ContactSensor 不适合直接实现逐 contact damage

- **Symptom:** 高层 ContactSensor 面向 sensor slot 聚合，难以精确表达“攻击 geom × 受击 geom”的逐 contact 分类。
- **Root cause:** Combat damage 需要每个 contact 的 geom pair、force 和 physics-substep 时间积分。
- **Solution:** 自定义 `CombatDamageSensor`，直接调用 `mjwarp.contact_force` 读取 per-contact force，并用显式 geom whitelist 分类。

### Issue: `num_envs>1` 时 opponent keypoint observation 广播失败

- **Symptom:** `num_envs=4` reset 报 `The size of tensor a (4) must match the size of tensor b (24)`。
- **Root cause:** `quat_apply_inverse` 会 flatten 输入；`(N,1,4)` quaternion 与 `(N,6,3)` keypoint vector 不能在 flatten 后正确广播。
- **Solution:** 将 self root quaternion 显式 expand 到 `(N,6,4)` 后再旋转 keypoint positions/velocities。
- **Regression test:** `validate_env.py` 现在包含 `parallel_num_envs_2`。

### Issue: 随机/零策略整局没有造成伤害

- **Symptom:** 两个 30s rollout 的 HP 都保持 100/100。
- **Root cause:** 零/随机动作不是有目的攻击；机器人倒地后多数接触是 hand-hand、foot-foot、body-ground、body-body 等非法伤害组合。
- **Why acceptable:** 验收标准是“跑完一局并录制视频”，不是必须造成伤害。伤害路径已由受控 synthetic tests 单独验证：hand-hand 无伤害，hand-pelvis 有伤害，KO termination 正常。

### Issue: 视频高度是 544 而不是请求的 540

- **Symptom:** MP4 metadata 显示 `960x544`。
- **Root cause:** H.264/encoder 对 frame 尺寸有偶数/对齐要求，imageio/ffmpeg 输出做了调整。
- **Impact:** 不影响验证；如需严格分辨率，后续可显式选择 960x540 并检查 encoder constraint，或改 1280x720。

### Issue: 根目录 `.gitignore` 会忽略 runs、mp4、json

- **Symptom:** 验证证据默认无法 `git add`。
- **Root cause:** 仓库约定大型训练产物不入库。
- **Solution:** 只对本次小型受控验证证据使用 `git add -f`；不批量加入 `runs/`。

### Issue: 非默认 CUDA device 上 damage sensor 触发 illegal memory access

- **Symptom:** 在 `cuda:4` 等非默认设备执行 damage sensor 时曾出现 CUDA error 700 级联失败。
- **Root cause:** `mjwarp.contact_force` launch 没有显式 scoped 到 env 实际 Warp device。
- **Solution:** 初始化和每次 update 都使用 `wp.ScopedDevice(wp.get_device(env.device))`；已在 cuda:4 的 strike/adapter/benchmark 中验证。

### Issue: WarpBridge `.nacon` 不能直接传给 `wp.to_torch`

- **Symptom:** parallel benchmark 中 `wp.to_torch(env.sim.data.nacon)` 报 `AttributeError: 'torch.device' object has no attribute 'is_cpu'`。
- **Root cause:** `env.sim.data` 有时是 MJLab WarpBridge 视图，而不是 raw struct；桥接对象上的字段不一定是 raw warp array。
- **Solution:** benchmark 使用 `getattr(env.sim.data, "struct", env.sim.data)` 后读取 raw contact arrays。

### Issue: benchmark 中每步 `.item()` 会污染 throughput

- **Symptom:** 初版 benchmark 在每个 control step 内对 obs finite 做 `.item()`。
- **Root cause:** `.item()` 强制 CUDA synchronization，固定开销会掩盖并行 scaling。
- **Solution:** timed loop 中累积 GPU boolean，loop 结束后只同步一次。


---

## 验收结论

| 验收项 | 结果 |
|---|---|
| 环境可构造/reset | pass |
| actor obs 152 维 | pass |
| action concat A-first 58 维 | pass |
| 零策略跑完 30s round | pass |
| 随机策略跑完 30s round | pass |
| 视频录制 | pass |
| obs 全程 finite | pass |
| damage positive/negative control | pass |
| KO termination | pass |
| timeout/draw 结果写入 extras | pass |
| `num_envs=2` smoke | pass |
| evaluation adapter full-round timeout extraction | pass |
| scripted strike damage validation | pass |
| parallel throughput/contact stress benchmark | pass |

因此，当前实现满足“用于比赛评测的仿真环境”的最小可运行标准，并进一步完成了：

1. 单局 external-policy evaluation adapter；
2. 脚本化真实打击伤害 validation 和视频证据；
3. `num_envs=1/4/16/64/256` 并行吞吐/contact stress benchmark。

下一步主要是冻结比赛 runner 的 action clipping/reset 规则，并在需要时实现 Humanoid21 `EnvRuntime`/`RoundRunner` 兼容 adapter。
