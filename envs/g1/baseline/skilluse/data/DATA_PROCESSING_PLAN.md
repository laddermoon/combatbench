# 动作库 v4 数据处理方案（1024 锚点版）

## 1. 目标与总预算

| 项 | 值 |
|---|---|
| 动作空间（锚点总数） | **1024** |
| 锚点间距 | 5 帧（50fps 下 0.1s，即 macro 决策周期） |
| 总帧数预算 | 1024 × 5 = 5120 帧 = 102s |
| 非镜像数据预算 | 512 锚点 = 51.2s |
| 镜像 | 每个 clip 生成镜像版本，镜像计入 1024 总预算 |

**预算分配结论（已核算）**:
- 18 个非缓冲标注段合计 **442 锚点**（见第 3 节明细表）
- kangning-044 作为缓冲 clip，容量 = 512 − 442 = **70 锚点（7.0s）**
- 其标注段原长 8.59s（86 锚点），需削减 16 锚点
- 512 × 2（镜像）= **1024，恰好打满**

## 2. 数据源

| 数据 | 路径 | 说明 |
|---|---|---|
| 标注 | `skilluse/data/annotations.json` | 19 段，秒级 start/end，人工标注 |
| 运动数据 | `baseline/data/robostriker/motions_mjcf/boxing_20251226/kangning-XXX.npz` | **真正要切的数据**，50fps，keys: fps/joint_pos/joint_vel/body_pos_w/body_quat_w/body_lin_vel_w/body_ang_vel_w |
| 镜像运动数据 | 同目录 `kangning-XXX_mirror.npz` | 上游已生成，**无需自己做镜像变换** |
| 回放视频 | `baseline/data/robostriker/videos/boxing_20251226/kangning-XXX.mp4` | 仅用于人工核对内容，不参与数据切分 |

注意：标注的秒级时间对应**视频时间轴**，而视频与运动 npz 同 fps（50）同长——
已验证 kangning-001: 视频 22.7s = npz 1135 帧 / 50fps。**帧号换算直接 ×50**。

## 3. 切分规则

对每个标注段 `(start, end)`:

```
dur      = end - start                    # 秒
n_anchor = ceil(dur / 0.1)                # 锚点数,0.1s 倍数向上取整
n_frames = n_anchor × 5 + 9               # 截取帧数(+9 为尾部 padding)
f0       = round(start × 50)              # 起始帧
截取      = npz[f0 : f0 + n_frames]        # 对所有逐帧数组统一切片
```

+9 padding 的原因：tracker 需要 10 帧未来参考窗 + macro 播放 5 帧，
末 9 帧不能作为锚点只作 padding（与 v0-v3 一致）。

### 逐 clip 明细（已按规则计算）

| clip | start | end | dur | 锚点 | 帧数 | 截止帧校验 |
|---|---|---|---|---|---|---|
| kangning-001 | 4.09 | 5.88 | 1.79 | 18 | 99 | 需 ≤1135 ✓ |
| kangning-002 | 6.78 | 7.84 | 1.06 | 11 | 64 | ✓ |
| kangning-003 | 0.00 | 2.98 | 2.98 | 30 | 159 | ✓ |
| kangning-004 | 2.98 | 4.29 | 1.31 | 14 | 79 | ✓ |
| kangning-005 | 2.67 | 4.15 | 1.49 | 15 | 84 | ✓ |
| kangning-006 | 9.36 | 10.64 | 1.28 | 13 | 74 | ✓ |
| kangning-007 | 1.40 | 2.71 | 1.31 | 14 | 79 | ✓ |
| kangning-010 | 4.19 | 7.32 | 3.13 | 32 | 169 | ✓ |
| kangning-011 | 2.46 | 6.57 | 4.11 | 42 | 219 | ✓ |
| kangning-012 | 2.23 | 7.59 | 5.36 | 54 | 279 | ✓ |
| kangning-013 | 2.18 | 4.50 | 2.32 | 24 | 129 | ✓ |
| kangning-014 | 2.34 | 4.47 | 2.14 | 22 | 119 | ✓ |
| kangning-015 | 2.64 | 4.93 | 2.29 | 23 | 124 | ✓ |
| kangning-016 | 1.44 | 4.44 | 2.99 | 30 | 159 | ✓ |
| kangning-017 | 2.65 | 3.87 | 1.22 | 13 | 74 | ✓ |
| kangning-021 | 1.96 | 4.06 | 2.10 | 21 | 114 | ✓ |
| kangning-028 | 11.17 | 15.93 | 4.75 | 48 | 249 | ✓ |
| kangning-030 | 4.57 | 6.34 | 1.77 | 18 | 99 | ✓ |
| **kangning-044** | 8.49 | **15.49** | **7.00** | **70** | **359** | 缓冲,见第 4 节 |
| 合计 | | | | **512** | | |

## 4. kangning-044 缓冲处理

- 标注段 8.486–17.072s（86 锚点）超出容量 16 锚点
- 按 70 锚点截取 = 7.0s = 359 帧
- **默认方案：start 对齐**（8.486s 起，截到 15.49s）——标注起点通常是刻意选的动作起点
- 备选：end 对齐（10.07–17.07s）或人工重新指定子区间
- **待确认**：044 的内容是什么、砍头还是砍尾（或用标注工具再看一遍选 7s 最优子段）

## 5. 镜像规则

- 每个非镜像 clip 从 `kangning-XXX.npz` 切出后，用**相同帧区间**从 `kangning-XXX_mirror.npz` 再切一份
- 镜像 clip 继承相同锚点数/帧数，计入总预算
- 产出库中镜像成对命名：`<cat>_NNN` / `<cat>_NNN_mirror`（沿用 v0 惯例）
- 无需自行做左右对称变换——上游 mirror npz 已生成好

## 6. 类别标注

每段需要语义类别（16 类词表：idle / step_forward/back/left/right /
lead_straight/rear_straight/lead_hook/rear_hook/lead_uppercut/rear_uppercut /
turn_left/turn_right / duck/pull/weave 等，沿用现有词表）。
**当前 annotations.json 的 note 全为空——类别信息缺失，需要补标注或人工指定**。
这是开工前唯一的阻塞项。

## 7. 建库流水线（切分之后的步骤）

```
1. cut_clips.py        按本方案切 npz → clips/<cat>_NNN.npz + clips_mirror
2. build_frame_library_v4.py
   - padded_clips(沿用 v3 的 padding 逻辑)
   - frame_index.npz / library_meta.json / entry_frames.npy
3. build_macro_anchors.py   stride-5 锚点表 → anchor_info.json(应为 1024 个)
4. measure_macro_costs.py   重测 1024² 转移成本矩阵(单 GPU 几分钟)
5. 构建 macro 先验(行内重配: 顺播质量 4 : 跳跃总质量 1)
6. 冒烟视频验证
```

## 8. 验证清单

- [ ] 每 clip 帧数 = 锚点×5+9，末尾不超源视频长度
- [ ] 非镜像锚点合计 = 512，含镜像 = 1024
- [ ] 每个切出的 clip 渲染视频人工核对（与标注意图一致）
- [ ] 镜像 clip 与原版镜像对称（抽帧对比）
- [ ] 锚点表 continuation 覆盖率统计（clip 尾锚点无顺播是正常的）
- [ ] macro 成本矩阵顺播成本 p50 ≈ 0.016 量级（与 v3 一致则协议正确）

## 9. 待确认事项

1. **044 砍头还是砍尾**（默认砍尾=start 对齐）
2. **每段的语义类别**——annotations.json 无 note，需要补充
3. kangning-003 的 start=0.0：clip 从视频第 0 帧开始，首帧即接入点——确认无初始过渡态问题

---

## 10. 倒地起身 clips(getup,2026-12-15 入库)

### 来源

| 项 | 值 |
|---|---|
| 原始数据 | AMASS CMU 140 子集,`baseline/data/amass/motions_mjcf/amass_core_v1/cmu_140_01.npz`(俯卧起身)、`cmu_140_08.npz`(仰卧起身),50fps,mjlab_motion_npz_v1 schema |
| 内容核对视频 | `baseline/data/amass/videos/amass_core_v1/cmu_140_01.mp4` / `cmu_140_08.mp4` |
| 人工标定时间窗 | cmu_140_01:**1.5s–5s**(俯卧起身);cmu_140_08:**1.0s–5s**(仰卧起身)。标定方式:人工看回放视频确定,帧号 = 秒 × 50 |
| 截取验证 | 起点骨盆高度 0.11m/0.16m(贴地)→ 终点 0.74m/0.66m(站立),内容正确 |

### 处理:2x 时间加速(决策:采用加速版)

人工评审认为原速起身(3.5-4s)对格斗节奏太慢,做 2 倍加速:

- **时间轴**:隔帧抽样 `[::2]`,fps 保持 50 → 时长减半(俯卧 1.76s,仰卧 2.0s)
- **速度场**:`joint_vel / body_lin_vel_w / body_ang_vel_w` **×2**(时间压缩的物理一致性,速度信息不修正会导致参考运动失真)
- 产物:`baseline/data/amass/motions_mjcf/getup_candidates_v1_2x/getup_{prone,supine}_cmu_140_{01,08}.npz`
- (原速版保留在 `getup_candidates_v1/` 作对照,不入库)

### SuperMimic 跟踪验收(复现版 checkpoint,xmlswap=我们动力学的 G1 XML)

| clip | 原速 | 2x | 判定 |
|---|---|---|---|
| getup_prone(俯卧) | 0.788 | **0.662** | 可用(与 crawl 0.76 同档,地面动作本就是 tracker 弱项) |
| getup_supine(仰卧) | 0.478 | 0.432 | **不及格**,暂不入库或待换素材 |

跟踪视频:`/tmp/getup_clips/tracking_videos_2x/`(侧比,左实际右参考);渲染管线:
`combatbench-research/learn/reproduce/supermimic/scripts/render_motion_tracking_xmlswap.py`

### 备注

- 起身 clip 入库后,T2(倒地起身机制)的 harness 侧改动才可开工:倒地不再终结,进入起身流程
- 仰卧起身若需要,候选方向:(a) AMASS 其他仰卧起身素材重找;(b) 接受俯卧单侧起身(统一倒地姿态为俯卧);(c) 等 tracker 升级后再验
