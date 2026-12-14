# CombatBench G1 dense motion tracker 调研报告

日期：2026-12-14  
范围：只调研/下载/记录公开 tracker；不训练新 tracker，不改 `graph_harness.py` 主线。  
工作区：`/data1/dev/tracker_scout/`；下载权重清单见 `WEIGHTS_MANIFEST.md`。

## 0. 一句话结论

**推荐接入顺序：PinTracker-S → SONIC original → ScaleBFM-M → HEFT PMG → Humanoid-GPT Transformer216 → GRIT/MimicLite。** 其中 PinTracker-S 是第一优先，因为它是唯一明确“mjlab/MuJoCo Warp + G1 29DoF + 50Hz + dense tracking + 权重随仓库发布 + 接口接近现有 SuperMimic”的候选；SONIC/ScaleBFM/HEFT 是外部独立 benchmark 最强的备选，但适配层更复杂。HoloMotion/GMT/TWIST2 已有本地或公开资产，但证据不支持优先押注高动态踢腿。

## 1. 判定标准与证据等级

硬门槛按任务书解释为：

1. 必须是 dense motion tracking policy，不是 velocity-command locomotion、text/task controller 或 per-skill demo；
2. 必须能在 Unitree G1 29-DoF 上跑；23-DoF tracker 只能在“嵌入 29DoF 仿真并冻结手腕”的降级意义下算候选；
3. 必须有可获取权重，且能追溯到作者/明确复现来源；
4. mjlab/MuJoCo Warp 证据优先级最高；IsaacGym/IsaacLab-only 的权重即使开放也需要额外动力学验收；
5. 外部榜单只作先验，不代替 CombatBench 高动态踢腿实测。

本次发现两类高价值公开证据：

- **HumanTracker**：统一 MuJoCo/G1 tracker 评测，仓库 `/data1/dev/tracker_scout/repos/HumanTracker`，并带官方权重下载脚本和 SHA。
- **MotionChallenge model adapters**：每个模型仓库包含 `provenance.json`、`runtime.mjwarp.json`、`adapter.py`、`tensor_adapter.py`、observation parity/full rollout 证据，路径在 `/data1/dev/tracker_scout/repos/MotionChallenge-*`。这些是接口规格的最可靠来源。

## 2. 候选总表

| 排名/层级 | tracker | 权重状态 | 平台证据 | 外部高动态/覆盖先验 | 接入成本 | 结论 |
|---|---|---|---|---|---|---|
| 1 | PinTracker-S | 已下载，作者仓库直接发布 | **mjlab/MuJoCo Warp/G1 原生** | AMASS completion 96.2%，作者横向优于 SONIC completion | 低 | 第一优先 |
| 2 | SONIC original | 已下载官方 ONNX | MuJoCo/MJWarp 两套证据 | high-dynamic 强；SEED/LAFAN 均衡 | 中 | 第一梯队 |
| 3 | ScaleBFM-M | 已下载作者 checkpoint | MotionChallenge MJWarp parity | SEED completion 最高档；HumanTracker 总榜强 | 高 | 第一梯队但复杂 |
| 4 | HEFT PMG | 已下载作者两文件 ONNX | MotionChallenge MJWarp parity | LAFAN/高动态强 | 高 | 第一/第二梯队 |
| 5 | Humanoid-GPT Transformer216 | 已下载 | HumanTracker + MotionChallenge | HumanTracker high-dynamic 最强档，但 benchmark 间不稳定 | 中 | 高潜力实测项 |
| 6 | GRIT 99k | 已下载 | MotionChallenge MJWarp parity | LAFAN/SEED 均衡强，高动态中等 | 中 | 第二梯队上游 |
| 7 | MimicLite PPO | 已下载 | MotionChallenge MJWarp parity | LAFAN 最强档，高动态一般 | 中 | 强 small-policy 对照 |
| 8 | TeleopIT | 已下载 | MotionChallenge MJWarp parity | SEED completion 很高，高动态一般 | 中低 | 第二梯队 |
| 9 | ProtoMotions G1 BONES | 已下载 | 作者 MuJoCo deployment + MC | 官方可信但外部 LAFAN 弱 | 低 | correctness baseline |
| 10 | HoloMotion v1/v2 | 本地已有 v2 | 本地已集成 + MC adapter | 高踢已有退化证据；外部中等 | 最低 | 基线/对照 |
| 11 | MOSAIC GMT | 已下载 | MC adapter | SEED 中等、LAFAN 弱 | 中 | 第三梯队 |
| 12 | GMT | 已下载 | HumanTracker native | 23DoF、整体弱 | 中 | 降级候选/不优先 |
| 13 | TWIST/TWIST2 | 已下载 | HumanTracker + MC | LAFAN 很弱，teleop 导向 | 低 | 第三梯队 |
| 14 | UFO / PMT / BFM-Zero | UFO/PMT 已下载，BFM 未下载 | MC adapters | 中等或不突出 | 高 | 机制对照，暂不优先 |
| 15 | Any2Track / OmniXtreme / TextOp | 公开但未首批下载 | MC adapters | 外部结果差或协议排除 | 高 | 低优先级 |
| 淘汰 | UniTracker / ASAP / OmniH2O / ExBody / HuB / InternHumanoid / EGM / RoboStriker / PBHC | 无明确开放通用 tracker 权重或平台不符 | 多数 Isaac/真实机器人体系 | 高动态相关性不等于可接入 | 很高 | 不进本轮 |

## 3. 关键接口事实

### 3.1 “10 帧未来窗”不是通用接口

MotionChallenge runtime 证明各 tracker reference 语义差异很大：

- PinTracker：未来 `t+1..t+10`，每帧 67 维。
- SONIC original/v1.1：10 个 reference sample；官方 card 称 20ms spacing，但 MotionChallenge adapter pin 的采样间隔/字段必须以 parity 为准。low-latency 还存在“官方 4 帧”与 adapter 10-sample runtime 的口径差异，接入前必须用 adapter parity case 固定。
- GRIT：9 帧非均匀 `0,.04,.06,.10,.14,.16,.20,.24,.26s`。
- HEFT：13 帧非均匀，覆盖过去 `-0.32s` 到未来 `+0.12s`。
- MimicLite：8 帧 `-0.16,-.08,-.04,0,.02,.04,.06,.08s`。
- ProtoMotions：未来 `.02,.04,.08,.16s` 四帧。
- HoloMotion v1.4：`0..0.20s` 11 帧；v2：`0..0.10s` 6 帧。
- PMT：21 帧 `-0.2..+0.2s`。
- UFO：`.02,.04,.06,.08s`。
- TeleopIT/TWIST2 更偏当前帧/压缩 command，不是完整未来窗。

因此 `graph_harness.py` 的 `FUTURE=10` 不能直接套用到任何新 tracker；每个候选必须单独写 reference window builder。

### 3.2 输入/输出维度速查

| tracker | 输入 | 输出 |
|---|---|---|
| PinTracker-S | `hist (B,10,93)` + `goal (B,670)` | `(B,29)` residual position target |
| SONIC | encoder 1762/1751/1247 -> token64；decoder `[1,994]=64+10×93` | `[1,29]` |
| ScaleBFM-M | 多 buffer：root/body/joint/history/FK reference features + mode/offsets | 29 target + raw action |
| HEFT | 单 policy 1729 = context1 + motion_command114 + target_motion806 + proprio808 | `[1,29]` |
| Humanoid-GPT | MLP `[B,136]`；Transformer `[B,16,136]` | `[B,29]` |
| GRIT | `reference_context [B,9,70]` + `proprio_history [B,990]` | `[B,29]` |
| MimicLite | `policy [535]` + `command [304]` | `[29]` |
| TeleopIT | `obs [1,167]` + `obs_history [1,10,167]` | `[1,29]` |
| ProtoMotions | 8 个结构化输入；4 帧 future | joint targets + stiffness + damping |
| MOSAIC | `obs [1,770]` | `[1,29]` |
| TWIST2 | `input [B,1432]` | `[B,29]` |
| GMT | obs 约2154；23 维动作嵌入29DoF | 23，手腕冻结 |
| UFO | `actor_obs [B,721]` | 29 |
| PMT RGMT | actor obs 93 + history10 + command21 | 29 |

关节顺序、默认姿态、action scale、clip、kp/kd 全部不能复用；必须以各 `policy.json`/checkpoint metadata 为准。

## 4. 已备物料

第一阶段的约 779MB 权重已扩展为完整物料库：`/data1/dev/tracker_scout/materials/`，共 **263 个文件、21,408,552,810 bytes**（约 19.94 GiB），并且每个文件都在 `/data1/dev/tracker_scout/evidence/materials_complete_manifest.json` 中记录了实际 bytes 与 SHA-256。覆盖三个实施批次：PinTracker-S/L、SONIC original/v1.1/low-latency、ScaleBFM-M/XL、HEFT、Humanoid-GPT、GRIT、MimicLite、TeleopIT、ProtoMotions、HoloMotion v1.3.1–v2.0.0；另备齐 MOSAIC/GMT、TWIST1/2、BFM-Zero、UFO、PMT、Any2Track-v2、OmniXtreme、TextOp 等对照物料。

详细分组、关键 artifact、upstream 源码路径和第一轮下载 errata 见 `MATERIALS.md`。早期第一-pass 权重表仍在 `WEIGHTS_MANIFEST.md`，但后续接入应以 `MATERIALS.md` 与 machine-readable manifest 为准。

## 5. 推荐实施计划

### 第一批：最小风险拿到强基线

1. **PinTracker-S**：先接入。理由是接口和现有 harness 最近、平台完全一致、作者 AMASS completion 最强。验收前先跑静态 XML/skill rollout smoke，再进高动态踢腿。
2. **SONIC original**：第二接入。用 HumanTracker native runtime 和 MotionChallenge adapter 双证据互相校验；不要先接 low-latency/v1.1，避免变体噪声。
3. **ProtoMotions**：可用最少工作量建立“官方结构化接口 correctness baseline”，即使上限可能不高。

### 第二批：冲击高动态上限

4. **ScaleBFM-M**：复杂但外部 completion 最强；建议用 MotionChallenge adapter 直接移植，不从论文重写。
5. **HEFT**：高动态潜力强，重点验证非均匀过去/未来 reference 与 reset bootstrapping。
6. **Humanoid-GPT Transformer216**：外部 high-dynamic 最强但稳定性存疑；适合用来验证高踢上限。

### 第三批：多样性对照

7. GRIT、MimicLite、TeleopIT、HoloMotion v2/v1.5。若前两批已找到明显优胜者，这批可只选 1–2 个。

## 6. 淘汰/降级理由

- **GMT/TWIST2**：开放且能跑，但外部高动态/LAFAN 证据弱；GMT 还只是 23DoF，不满足完整 29DoF。
- **HoloMotion**：已有资产所以保留对照，但本地已有高动态退化现象，且外部成绩不领先。
- **MOSAIC/UFO/PMT/BFM-Zero**：开放但外部成绩或接口成本不支持优先。
- **Any2Track/OmniXtreme/TextOp**：虽开放权重，但 MotionChallenge 结果差、训练泄漏/协议问题或接口复杂，暂不投入。
- **UniTracker/ASAP/OmniH2O/ExBody/HuB/InternHumanoid/EGM/RoboStriker/PBHC**：未找到“开放通用 dense tracker 权重 + G1 29DoF + MuJoCo/mjlab 证据”的组合；高动态论文 demo 不等于可直接接入。

## 7. 风险与未决项

1. **license**：Apache/MIT 明确的候选较少；PinTracker、ScaleBFM、GRIT、MimicLite、BFM/UFO/PMT 等 license 不明或为 NOASSERTION，内部研究可用但再分发前必须确认。
2. **训练数据透明度**：SONIC/ScaleBFM/HGPT 等 claim 的大规模数据并不等于公开可审计数据；报告没有把这些 claim 当作完全可复现事实。
3. **外部榜单不可直接迁移**：HumanTracker 与 MotionChallenge 对 HGPT/GRIT/ProtoMotions 等排序差异很大，说明 termination、motion distribution、reference preprocessing 极敏感。
4. **动力学兼容仍需本地验收**：即使 MJWarp adapter 通过，也不代表与 CombatBench 当前 G1 XML/PD/接触模型一致；必须复用 `render_motion_tracking_xmlswap.py` 方法做 XML swap/ablation。
5. **高动态踢腿是最终判据**：所有外部 completion 都只作为先验；roundhouse/crescent/spinning/back kick 的本地结果才决定最终 tracker。

## 8. 单候选资料

各候选详细 profile 在同名子目录：

- `pintracker_s/PROFILE.md`
- `sonic/PROFILE.md`
- `scalebfm/PROFILE.md`
- `heft/PROFILE.md`
- `humanoid_gpt/PROFILE.md`
- `grit/PROFILE.md`
- `mimiclite/PROFILE.md`
- `teleopit/PROFILE.md`
- `protomotions/PROFILE.md`
- `holomotion/PROFILE.md`
- `mosaic/PROFILE.md`
- `gmt/PROFILE.md`
- `twist/PROFILE.md`
- `bfm_zero/PROFILE.md`
- `ufo/PROFILE.md`
- `pmt/PROFILE.md`
- `low_priority_open/PROFILE.md`
- `supermimic/PROFILE.md`
- `rejected_or_reproduction_only/PROFILE.md`
