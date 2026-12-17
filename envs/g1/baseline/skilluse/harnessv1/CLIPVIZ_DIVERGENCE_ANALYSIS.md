# CLIPVIZ 与旧 MotionChallenge 视频差异分析

日期：2026-12-17

本文回答：为什么旧 MotionChallenge/PinTracker 视频里看起来做得很好的动作，在 `CLIPVIZ_GENERATION.md` 链路生成的 Adapter 视频里会出现中途摔倒。

## 结论先行

这不是一个单一原因。当前证据支持如下判断：

1. **大部分直接视觉对比本身不成立**：新旧两批视频默认使用的不是同一套 clip 数据。37 个同名 clip 中，30 个姿态序列被明显修改，6 个是截短前缀，只有 1 个完全不变；另外旧库有 3 个 clip 被移除，新库新增 2 个 getup clip。因此很多“同一个动作以前能跟、现在摔”的比较，实际上是在跟不同的参考运动。
2. **harness 物理环境确实比 MotionChallenge eval 更难/不同**：当前 CombatBench harness 的脚部切向摩擦是 0.6，而 MotionChallenge 评测模型是 1.0；solver 参数也不同（harness `impratio=10, iterations=100, ls_iterations=50`，MotionChallenge 为 `impratio≈1, iterations=50, ls_iterations=20`）。此外 harness 使用固定 G1 actuator/PD，而 MotionChallenge tensor runtime 会按 tracker 输出或配置使用各自的 PD 语义。
3. **clipviz 评测脚本本身有两个已确认实现问题，已在本次修复**：
   - 初始 teleport 把库里的 root **COM 线速度**直接写成了 mjlab root **link-origin 速度**；
   - robot_b 虽然没有出现在最终画面里，但物理上一直存在，且原先可能离 robot_a 很近，造成“看不见的对手干扰”。
4. **现有的 `clipviz_ref` 结果不能直接作为 tracker 质量结论**：至少 `sonic-v1-1 / reverse_spin` 的旧录制显示摔倒，但在当前代码路径下多次复跑均稳定成功。这说明那批视频/录制很可能混有旧版本、执行上下文或不可复现 artifact，必须先重新生成再判断。
5. 仍有一个需要继续严格控制的疑点：参考 root linear velocity 的语义。库字段是 COM velocity，Adapter 桥接层会做 link velocity 转换；但 MotionChallenge Core 的参考构造使用离散有限差分 link velocity。二者在哲学上接近但不一定逐帧一致，可能影响依赖 reference velocity 的 tracker。这个点是“待定量验证”，目前不能把它当成已证实根因。

## 1. 新旧视频并不是同一套参考 clip

旧 MotionChallenge 视频使用：

`envs/g1/baseline/skilluse/data/frame_library_amass_rf/padded_clips`

新 clipviz 默认使用：

`envs/g1/baseline/skilluse/data/frame_library_v2`

尽管变量名叫 `AMASS_RF`，它当前实际指向 `frame_library_v2`。

逐文件比较结果：

| 类别 | 数量 |
|---|---:|
| 旧库 clip | 40 |
| 新库 clip | 39 |
| 同名重叠 | 37 |
| 完全不变 | 1 |
| 位置/姿态完全相同但截短 | 6 |
| 姿态序列明显修改 | 30 |

集合差异：

- 旧库独有：`accad_mawt_e19_dodge_left`, `accad_mawt_e21_duck_left`, `accad_mawt_e22_duck_right`
- 新库独有：`getup_prone_cmu_140_01`, `getup_supine_cmu_140_08`

修改最大的例子：

| clip | 旧长度→新长度 | joint 最大差(rad) |
|---|---:|---:|
| `accad_m2ma_kicks_g16_double_kick` | 204→134 | 2.292 |
| `accad_m2ma_kicks_g4_spinning_back_kick` | 144→114 | 1.998 |
| `accad_mawt_e13_block_right_high` | 159→94 | 1.887 |
| `accad_mawt_e11_block_left_high` | 139→99 | 1.800 |
| `accad_m2ma_punches_e15_body_jab_right` | 89→64 | 1.673 |

因此，对于这些 clip，“以前能跟、现在摔”首先不是 tracker regression 证据，而是参考运动已经变了。

## 2. harness 与 MotionChallenge 的物理/控制语义不同

已直接检查当前 runtime 编译模型：

- harness robot foot geom friction：`[0.6, 0.005, 0.0001]`
- harness solver：`impratio=10`, `iterations=100`, `ls_iterations=50`
- MotionChallenge 对照：脚部切向摩擦约 1.0，solver `impratio≈1`, `iterations=50`, `ls_iterations=20`

这些差异对高动态踢腿、转身、单脚支撑尤其敏感。也就是说，即使输入 clip 完全相同，harness 里的跟踪本来就比 MotionChallenge eval 更容易滑脚或失稳。

此外还有控制语义差异：

- MotionChallenge tensor runtime：adapter 输出完整关节目标/刚度/阻尼/前馈命令，由 Core 在每个 physics substep 外部施加；
- harness：adapter 只输出 canonical normalized action，实际力矩由 mjlab 编译的固定 G1 actuator 模型产生。

因此 harness 评测的是“CombatBench 固定执行动力学下的 tracker”，不是作者原评测动力学的完全复刻。

## 3. 已确认并修复的 clipviz 实现问题

### 3.1 初始 COM velocity 被写成 link velocity

原代码：

```python
ent.write_root_state_to_sim(torch.cat([pos, quat, lv, av], dim=-1), env0)
```

但库元数据说明 `body_lin_vel_w` 是 `body_com_lin_vel_w`；mjlab 的 `write_root_state_to_sim()` 期望的是 root link-origin velocity。正确写法是先写零速度 pose，再调用：

```python
ent.write_root_com_velocity_to_sim(torch.cat([lv, av], dim=-1), env0)
```

该问题已修复。它对 `reverse_spin` 首帧的速度修正量不算大，但这是明确语义错误，且在某些姿态/角速度下误差会变大。

### 3.2 robot_b 物理存在但画面不可见

clipviz 的离线渲染只回放 robot_a，因此视频里看不到 robot_b；但物理 rollout 中 robot_b 一直存在并跟踪 idle。原脚本没有把 robot_b 移开。

按原始 reset 序列估算，teleport 后 robot_a 与 robot_b 的初始 XY 距离：

- 11/39 个 clip 小于 1m；
- 2/39 个 clip 小于 0.5m。

这不证明每个摔倒都是 robot_b 碰撞导致；例如在 `sonic-v1-1 / reverse_spin` 的一次复现中，两者最小距离约 0.8m，并未直接接触。但这是明显评测 artifact：视频会隐藏真实干扰源。

当前修复：每次 rollout 前把 robot_b 放到 arena 内远离 robot_a 初始位置的一侧（半径约 2.6m），然后再锚定 idle。不能把它移出 arena，因为 arena 墙是无限 plane geom，移出会造成穿透/NaN。

## 4. 现有摔倒录制的不可复现性

重点对照案例：`sonic-v1-1 / accad_m2ma_kicks_g19_reverse_spin_cresent_left`。

旧 `clipviz_ref` 录制：

- pelvis z 最低约 `0.121m`，出现在 frame 94 附近，视觉上确实像摔倒。

但用当前代码路径复跑同一 tracker+clip：

- 修复前复跑：最低 z 约 `0.715m`，没有摔倒；
- 顺序跑前 4 个 kick clip 后进入该 clip：最低 z 约 `0.715m`；
- 5 张不同 GPU 上重复：最低 z 全部约 `0.715m`；
- 修复初始速度语义并移开 robot_b 后 smoke：130 帧，最低 z `0.716m`，最终 z `0.744m`；参考最低 z `0.720m`。

因此，至少这个案例里，现有 `clipviz_ref` 视频不能作为当前 adapter 失败证据。需要重新生成整套视频。

## 5. 对“为什么看起来差很多”的分解判断

### 对 `roundhouse_leading_right`、`double_kick` 等被修改 clip

首要解释是：**根本不是同一段参考运动**。这些 clip 的长度、关节轨迹、身体轨迹都有大差异，不需要额外引入 adapter bug 就能产生明显视觉差异。

### 对 `reverse_spin` 这类近似前缀 clip

当前证据不支持“adapter 标准件必然摔倒”。相反，当前复跑显示至少 `sonic-v1-1` 可以稳定完成。已有摔倒视频应先视为不可复现 artifact，重新生成后再判断。

### 对整套 tracker 的系统性难度变化

即使重新生成后仍可能比旧 MotionChallenge 视频差，这也可能是合理结果，因为 harness 的摩擦、solver、执行器语义都更难/不同。这不一定是 adapter 接错。

### 摩擦因果性的受控 A/B 证据

用 `holomotion-v1-5-0 / reverse_spin` 做了四次同 clip、同 tracker、同初始化对照，只切换脚部切向摩擦和初始速度写法：

| 变体 | pelvis min z | z<0.45 | mean joint err(rad) |
|---|---:|---:|---:|
| harness 默认摩擦 0.6 + 旧初始速度写法 | 0.125 | frame 70 起 | 0.242 |
| 摩擦 0.6 + COM velocity 修正 | 0.129 | frame 71 起 | 0.229 |
| 摩擦 1.0 + 旧初始速度写法 | 0.607 | 无 | 0.116 |
| 摩擦 1.0 + COM velocity 修正 | 0.620 | 无 | 0.115 |

这说明对 HoloMotion 的 `reverse_spin`，**脚部摩擦 0.6 vs 1.0 是主导因果因素**；初始 COM/link 速度 bug 是明确实现错误，但不是该案例摔倒的主因。

修复脚本后的整套录制也符合这个分解：

- `sonic-v1-1`：非 getup clip 中 z<0.45 的数量从旧录制的 3/37 降为 1/37；`reverse_spin` 从 0.121 恢复到 0.713，`double_kick` 从 0.095 恢复到 0.713，剩下主要失败仍是 `capoera`。
- `holomotion-v1-5-0`：非 getup clip 中 z<0.45 仍是 4/37；这更像 harness 摩擦/物理难度导致的真实退化，而不是隐形 robot_b 或初始速度 artifact。

注意 `capoera` 在旧 MotionChallenge 结果里本来就不是稳定成功案例，因此不能当 regression 证据。

### 单 clip 控制变量验证：`roundhouse_leading_right`（已更正）

针对用户指出的 `holomotion-v1-5-0 / accad_m2ma_kicks_g11_roundhouse_leading_right`，第一版旧库对照实验曾经得出“旧库不摔”的错误结论。更正原因不是 rollout 本身，而是评测脚本索引错误：

- `frame_library_amass_rf/clips_meta.json` 的顺序与 `padded_clips/manifest.json` / `anchor_info.json` 的 motion index 顺序不一致；
- 对这条 clip，`clips_meta` 中的序号是 25，而 motion library/anchor 表中的真实序号是 0；
- 旧版 `track_render_clips.py` 直接用 `enumerate(clips_meta)` 的序号当 motion index，导致实际跟踪了错误 clip。画面复查显示机器人没有执行 roundhouse，只是站着，因此“不摔”不能作为有效对照。

已修复 `track_render_clips.py`：现在按 clip 名通过 `padded_clips/manifest.json` 反查真实 motion index。frame_library_v2 的两个顺序本来就一致，所以既有 v2 视频不受这个 bug 影响。

数据对齐结果：v2 并不是重新 retarget 或数值损坏；它精确等于旧库 clip 的切片：

```text
frame_library_v2[0:109] == frame_library_amass_rf[30:139]
```

修正索引后的受控 rollout：

| 输入 clip | pelvis min z | z<0.45 起始帧 | 对齐到旧库帧号 |
|---|---:|---:|---:|
| v2 切片（109 帧） | 0.089 @ frame 69 | frame 52 | 82 |
| 旧库完整 clip（174 帧） | 0.087 @ frame 107 | frame 82 | 82 |

两者的失稳 onset 在同一个底层参考时刻（旧库 frame 82）。因此对这个案例，**摔倒不是 clip 裁剪差异导致的**；v2 只是把同一个失稳过程在时间上提前了 30 帧显示。

进一步摩擦 A/B（同一 v2 clip、同一 tracker）：

| 变体 | pelvis min z | z<0.45 | mean joint err(rad) |
|---|---:|---:|---:|
| harness 默认脚部摩擦 0.6 | 0.088 | frame 52 起 | 0.330 |
| 脚部摩擦改为 1.0 | 0.571 | 无 | 0.126 |

初始 COM velocity 修正对该案例结果几乎无影响。因此这条 `roundhouse_leading_right` 的主导解释是：**harness 脚部摩擦 0.6 与 MotionChallenge eval 的 1.0 差异导致高动态旋转踢失稳**，不是 clip 数据差异，也不是隐形 robot_b。

对照产物：

- 修正索引后的旧库完整 clip 新链路视频：`/data1/dev/tracker_scout/clipviz_oldlib/holomotion-v1-5-0/accad_m2ma_kicks_g11_roundhouse_leading_right.mp4`
- 对齐后的并排视频（左=旧库完整 rollout 平移到 v2 对应区间，右=v2 rollout；两者在对应时刻都倒地）：`/data1/dev/tracker_scout/clipviz_compare/holomotion_g11_oldlib_shifted_left_vs_v2_right_corrected.mp4`

## 6. 本次代码修复与验证

修改文件：

`envs/g1/baseline/skilluse/harnessv1/track_render_clips.py`

改动：

1. 初始 root velocity 改用 `write_root_com_velocity_to_sim()`；
2. robot_b 每 clip 移到远离 robot_a 的 arena 内侧位置；
3. 增加 `--clips` 过滤参数，便于单 clip 快速复现；
4. 修正文档字符串中“摔倒会终止录制”的错误表述——当前 report 的 `ok` 只表示录制/渲染完成，不代表跟踪成功。

验证：

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/data1/mono/things/combatbench MUJOCO_GL=osmesa \
  envs/g1/.venv/bin/python track_render_clips.py \
  --tracker sonic-v1-1 \
  --out-dir /data1/dev/tracker_scout/clipviz_smoke_fixed/sonic-v1-1 \
  --device cuda:0 \
  --clips accad_m2ma_kicks_g19_reverse_spin_cresent_left \
  --render-workers 1
```

结果：录制 130 帧并渲染成功；pelvis 最低 z `0.716m`，最终 z `0.744m`。

另外已用修复后的脚本完整重生成两个对照 tracker 的 39 条视频：

- `/data1/dev/tracker_scout/clipviz_fixed/sonic-v1-1/`
- `/data1/dev/tracker_scout/clipviz_fixed/holomotion-v1-5-0/`

非 getup clip 的 pelvis z 粗略扫描：

| tracker | 旧 clipviz_ref z<0.45 | 修复后 z<0.45 |
|---|---:|---:|
| `sonic-v1-1` | 3/37 | 1/37 |
| `holomotion-v1-5-0` | 4/37 | 4/37 |

这与本文结论一致：一部分“摔倒”是 clipviz 脚本/旧录制 artifact；另一部分（尤其 HoloMotion 的旋转踢）是 harness 摩擦等物理差异导致的真实难度上升。

## 7. 建议下一步

1. 用修复后的脚本重新生成整套 clipviz 视频，再开始人工视觉评估。
2. 若要严格比较“同一 tracker 在 MotionChallenge 与 harness 中的差异”，必须使用同一份 clip 数据，建议直接用旧 `frame_library_amass_rf/padded_clips` 构造 harness 对照库。
3. 把 report 从简单的 `ok` 升级为定量指标：min pelvis z、root error、joint error、是否在参考仍站立时跌到阈值以下。
4. 单独做 MC-compatible physics 对照（例如脚部摩擦 1.0），但要明确那不再是 CombatBench 标准 harness 动力学。
5. 继续核对 reference root linear velocity：COM/link 转换与 MotionChallenge 的有限差分 reference velocity 是否逐帧一致。
6. HumanoidGPT adapter 在 clipviz 中大量 error 是独立问题，不应与上述摔倒问题混在一起。
