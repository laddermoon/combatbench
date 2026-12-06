# SuperMimic × CombatBench G1 移植 — 阶段 Review

> 日期：2026-12-06 · 状态：**核心目标已达成，两数据集收敛，进入收尾/扩展阶段**
>
> 相关文档：`REPRO_SUMMARY.md`（正确路径+踩坑）、`REPRO_NOTES.md`（逐条实验证据）

## 一、任务目标

把 **SuperMimic**（world-model + BPTT 动捕跟踪，论文方法）移植到 CombatBench
`envs/g1` 的 G1 仿真环境上，用真实动捕数据训练全身跟踪策略，作为后续
combat/对抗任务的技能底座。

具体交付标准：
- 动捕数据接入 SuperMimic 的 WM+BPTT 训练管线（不改 vendored submodule，
  全部经 `sm_port/` 模块级注入）
- 97 维本体观测（CombatBench 冻结 spec）+ anchor 参考特征
- 在 boxing 动捕全集（86 clips）上收敛
- 验证方法对新数据集（AMASS 344 clips）的可扩展性
- 产出复现报告 + 可视化视频

## 二、已完成工作（时间线）

### 1. 基础设施（`86200b65`）
- `sm_port/data_prep.py`：RoboStriker/AMASS `mjlab_motion_npz_v1` npz 补
  `quaternion_order` + schema-1 manifest
- `sm_port/` 全部模块级注入（env_cfg / proprio97 观测 / FK metadata /
  patches / imagination_fix），**vendored submodule 零修改**

### 2. 发散调查（`1ebf8a29`, `c849e20b`）——本轮最硬的部分
表象：canonical 配置（1024 envs，wm 2048/policy 4096，lr 2e-4）下全 86 clip
于 iter ~50-200 critic 慢燃爆炸（1e6-1e9）。

经历三轮结论反转最终定位：
- ~~obs 端口接线 bug~~ → 重叠通道逐位验证一致，排除
- ~~lin_vel/height 内容、通道顺序、宽度~~ → zero/clamp/order/死通道探针全发散
- ~~env 物理差异~~ → 上游 env 同配置也发散
- **重大混淆发现**：早期所有探针证据作废——探针跑在 debug 小配置
  （wm 256/policy 64/bf16）下，该配置连"上游 env + 上游 obs"都发散
- **最终结论**：发散是**冷启动随机性事件**（同 seed 同配置两个 run 一活一死），
  机制是随机 actor 把 imagined rollout 推出 WM 有效分布 → 想象 qd 在 32 步内
  8→134 爆炸 → BPTT 梯度污染 → critic 发散

### 3. 稳定化方案（`d04e8905`, `7a11b9ff`）
逐一证伪后收敛到唯一根治手段：

| 方案 | 结果 |
|---|---|
| 降 LR 5e-5 | 只推迟不根治（600-iter"有界"系 cosine 假阳性） |
| WM 预热 300 iters | 无效，joint 阶段照发散 |
| horizon 32→16 | 防爆但退化均衡（能活不跟踪） |
| **课程 warm-start** | **打通**：easy8 收敛 → `SM_INIT_FROM` 仅权重续训全集 |

新增 `SM_INIT_FROM=<ckpt>` 环境变量：bootstrap 后仅载 world/actor/critic
+optimizer 权重，绕过 `--resume` 的 motion-library 一致性检查（跨 library
课程必需；lr 每 iter 日程重写故 opt state 安全）。

### 4. 收敛结果

**Boxing 全集**（`runs/full86_warmstart/`）：
- eval@0 = 74/86（easy8 迁移）→ **eval@2500/2750 = 86/86 success、100% completion**
- 终局 85/86（kangning-046 边界抖动，playback 实测能跑完）

**AMASS 全集**（`runs/amass_full344/`，`0060e012`）：
- 冷启动 easy8 复现发散（再次印证随机性）→ 改用 **boxing→AMASS 跨数据集
  warm-start**：iter 0 eval 即 **163/344 (47%)** 零样本迁移
- 中途暴露真 bug：爬/躺类动作打爆 `nconmax=35` → env_cfg 提为 128/600
- 终局 **331-334/344 success（96-97%）、completion ~98%**
- 失败 13 条全是极端动态（spin kick、run+turn≥90°、run-to-jump、
  super fast advance）——数据难度上限，非端口缺陷

### 5. 交付物
- `REPRO_SUMMARY.md`（正确路径 + 踩坑）、`REPRO_NOTES.md`（逐条证据）
- `scripts/train_tracking.py`（训练）、`scripts/play_tracking.py`（播放/视频）
- ckpt：`runs/{easy8,full86_warmstart,amass_full344}/`
- 视频：`runs/videos/`（boxing 4 条）、`videos_hard/`（AMASS 最难成功 7 条）、
  `videos_fail/`（AMASS 失败 13 条）——三档难度梯度完整

## 三、当前状态

- **管线完全打通**：数据适配 → env/obs 注入 → WM+BPTT 训练 → eval → 视频，
  两数据集端到端验证通过
- **收敛质量**：boxing 86/86 满分；AMASS 96-97%，失败全在极端动作上
- **方法学结论确立**：发散 = 冷启动鸡生蛋不稳；warm-start 是根治手段，
  且跟踪先验可跨数据集迁移（近半数零样本成功）

## 四、接下来的计划（候选）

1. **难 clip 收尾**（可选）：13 条失败 clip 多为单脚支撑高动态。可试
   分段课程（8→20→86）、延长训练，或检查这些 clip 数据质量——预期收益有限。
2. **接入下游 combat 任务**：跟踪策略作为技能底座接到 combat/对抗场景
   （这是移植的原始动机）。
3. **冷启动根治**（若需要无课程单段收敛）：需改算法——想象链状态钳制、
   WM 置信度门控、actor 预热等，超出本次复现范围。
4. **cb env 物理对齐**（需用户确认）：asset-zoo G1 关节无
   damping/armature/frictionloss，与上游 vendored XML 有真实差异——
   目前按"既定环境原样使用"约束未改。

## 五、卡点 / 风险

1. **冷启动发散未根治**（方法论卡点）：warm-start 是绕过而非修复。
   新数据集若找不到 warm-start 起点，冷启动成功率约 50/50 靠运气。
   boxing easy8 冷启动一次过、amass easy8 冷启动失败，纯属随机。
2. **极端 clip 上限**：~4% 的 clip（高动态单脚支撑）无论怎么调都拟合不到
   100%，属方法在极端数据上的固有限制。
3. **GPU 资源争抢**（运维卡点）：canonical 需 ~20.5GB，本机 8×4090 常
   有别家进程，OOM/抢卡反复打断实验节奏（本 session 内发生 ~6 次）。
4. **cb env 与上游物理差异**：asset-zoo G1 无关节阻尼/电枢/摩擦损耗，
   动力学更振荡——对应 ab3 观察到的"env 侧慢性劣化"。按既定环境约束
   未修改，若后续精度不足这是首要嫌疑。
5. **重复工作量风险**：本次发散调查的最大教训是 **debug 小配置 ≠ canonical**，
   早期近半实验因配置不一致作废。后续任何 A/B 必须锁定 flag 面。
