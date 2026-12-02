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

### 5. 视频人工检查

已抽取视频帧做视觉检查：两台 G1 位于圆形 arena 内，渲染视角覆盖比赛区域。零动作和随机动作都会在无主动平衡反馈的情况下逐渐倒地；这不违反 v1 规则，因为 v1 不判倒地，episode 继续到 KO 或 timeout。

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

因此，当前实现满足“用于比赛评测的仿真环境”的最小可运行标准。下一步不是继续改环境，而是写 evaluation/policy adapter，把现有 policy 接口或 Humanoid21 风格 runner 对接到 MJLab `ManagerBasedRlEnv`。
