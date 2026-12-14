# Tracker 调研任务书:寻找可 benchmark 的候选 tracker

> 日期:2026-12-13 · 状态:待执行
> 读者:执行调研的 Agent。读完本文再动手,**重点读 §4 衔接要求**——
> 找回来的 tracker 如果接不上我们的管线,等于白找。

---

## 一、背景:我们在做什么

我们在构建 CombatBench 的 benchmark harness(见 `../BENCHMARK_HARNESS_PLAN_V1.md`):
G1 双机器人格斗,三层架构——

```
高层策略(选锚点动作)→ tracker(把锚点动作片段翻译成关节控制)→ mjlab 物理仿真
```

**tracker 在这个体系里是双重资产**:既是动作执行载体,又是训练时所见陪练质量的天花板
(你的 tracker 踢腿差,你的陪练踢出的就是劣质踢,主策略永远没见过高质量踢腿)。
因此我们要对候选 tracker 做 benchmark 对比,tracker 质量就是竞争力本身。

## 二、任务

调研并列出**所有可能候选的 humanoid 全身运动跟踪 tracker**,逐个核实是否满足 §3 的硬门槛,
产出对比表和可获取性结论。**优先开放权重**——自己复现是下策(我们已对 SuperMimic
做过一次复现,知道成本;只有训练特别便宜的才考虑复现)。

### 已有资产(不需要再找,作为对比基准)

| tracker | 状态 | 位置 |
|---|---|---|
| SuperMimic(复现版) | 已完整复现,129k clips,0.9532 normalized return,**已通过我们的动力学兼容性验证** | `/data1/mono/things/combatbench-research/learn/supermimic/logs/SuperMimic-GenCoord-G1/2026-12-11_20-19-29/` |
| SuperMimic(官方权重) | 官方是否公开发布过权重?**需要核实**——若有官方权重,值得也纳入对比 | 调研项 |
| HoloMotion V2 | 已有,之前做过评估(40/40 不摔倒,但高踢腿能力有限) | 本仓库已有集成 |

### 调研线索(不完整,需要自己补充搜索)

SONIC、UniTracker、ASAP、OmniH2O/ExBody 系、TWIST/KungfuBot 系、HuB、
RoboStriker(注意:IsaacLab 平台,见 §3)、GMT、以及 2025-2026 新出现的工作。
搜索渠道:GitHub、HuggingFace、arXiv、论文 project page。
**注意核实时效:权重发布状态随时间变化,以调研当时为准,文档里写明核实日期。**

## 三、硬门槛(不满足即淘汰,写明淘汰原因)

1. **平台:必须能在我们的仿真上跑——mjlab(MuJoCo Warp)+ Unitree G1 29-DoF。**
   - mjlab/MuJoCo 原生的:直接符合
   - **IsaacLab/IsaacGym 的:需要专门核实**——权重本身通常是框架无关的 state_dict,
     真正的问是:(a) 观测/动作接口能否在 MuJoCo 动力学下闭合(很多 tracker 对
     训练动力学过拟合,sim2sim 即崩);(b) 关节顺序/动作缩放/PD 参数能否对齐。
     核实方式不是看论文声称,而是找有没有第三方在 MuJoCo 部署成功的证据,
     或评估移植工作量。结论写清楚"可直接用/需移植验证/不可行"。
2. **权重开放**:HF/GitHub 可直接下载的 checkpoint。只开代码不开权重的标"需复现"，
   并估算其训练成本(GPU 时长)。
3. **输入模态**:必须是 dense motion tracking(参考运动片段 → 关节控制)。
   纯 velocity-command、纯任务策略(直接打拳的)不算 tracker,但可以在报告中
   备注为"非 tracker 类相关资产"。

## 四、衔接要求(最重要,避免接不上的核心)

### 4.1 我们的管线怎么消费 tracker

`../scripts/graph_harness.py` 的调用方式:

```
高层动作(锚点索引)→ 跳入动作库 clip 的某帧顺播
→ 每控制步(50Hz)给 tracker 喂:[10 帧参考窗(经锚定变换) + 103d 本体历史 + 6d anchor ori]
→ tracker 输出 29d 关节位置目标 → mjlab 物理步进(200Hz,decimation=4)
```

关键事实:

- **每个 tracker 的观测格式几乎必然不同**(参考窗长度、本体历史长度、特征构成、
  归一化方式)。衔接不是"换个 checkpoint 路径"——而是**为每个 tracker 写一个适配层**:
  参考窗构造 + 观测组装 + 动作后处理(缩放/偏置/PD)。
- 适配层写在 harness 侧(参考 `graph_harness.py` 现有 supermimic 适配),
  调研时**必须为每个候选 tracker 记录清楚其 obs/action 接口规格**(从官方代码
  配置里扒,精确到维度、顺序、单位、频率),否则回来后无法评估移植工作量。
- 动作库 clip 格式(NPZ,joint_pos/body_pos_w 等,50Hz)是我们统一的参考输入,
  tracker 适配层负责把它转成该 tracker 的参考格式。

### 4.2 验收协议(调研报告里为每个候选预填可行性)

一个 tracker 被采纳前必须通过的三级考试,调研时评估其**通过的把握**:

1. **动力学兼容测试(方法论已验证)**:`render_motion_tracking_xmlswap.py`
   (在 `/data1/mono/things/combatbench-research/learn/reproduce/supermimic/scripts/`）
   ——在他们自己的 env 里换我们的 G1 XML 跑标准技能,跟踪分数不掉即兼容。
   我们 mjlab 1.6 的 XML 与主流版本唯一的实质差异是**无踝关节耦合腱**,
   SuperMimic 复现版实测 9 技能差异 <±0.06,方法成熟可直接复用。
2. **技能覆盖测试**:拳(jab/hook/uppercut)+ 踢(front/roundhouse)+ 格挡 + 移动,
   side-by-side 视频 + normalized return,无 early termination。
   **高动态踢腿是已知的区分度项目**(roundhouse/crescent/spinning),
   HoloMotion 和 SuperMimic 都在这里有可见退化,新 tracker 重点看这个。
3. **harness 接入测试**:适配层写完后在 graph_harness 里单机器人顺播 clips,
   不摔倒、跟踪误差不离谱,才算衔接完成。

### 4.3 交付物清单(每个候选 tracker 一行一档)

```
trackers/<name>/
  PROFILE.md     — 接口规格(obs/action 维度/频率/归一化/关节顺序)、权重链接、
                   license、平台、训练数据规模、论文指标
  权重本地路径    — 下载后的 checkpoint(放 data/ 或注明位置)
```

总报告 `trackers/SCOUT_REPORT.md`:候选对比表(覆盖度/开放度/平台/移植工作量评估)、
推荐排序、淘汰名单及原因。**报告里禁止写"应该可以"——每个结论后面跟证据链接或实测记录。**

## 五、反目标(不要做)

- 不要复现训练任何 tracker(SuperMimic 复现是已完成的例外,不是先例)
- 不要修改 benchmark harness 主线的任何文件(`../scripts/`、`../runs/`)
- 不要下载超过 50GB 的数据集(trackers 只需要权重+代码,不需要训练数据)
- 不要轻信论文表格里的 tracking 分数——口径各不相同,只作为参考,
  一切结论以我们的验收协议实测为准

## 六、参考上下文

- benchmark harness 方案:`../BENCHMARK_HARNESS_PLAN_V1.md`
- 阶段性 review(含 tracker 定位):`../REVIEW.md`
- SuperMimic 完整复现报告(含管线细节/数据格式):
  `/data1/mono/things/combatbench-research/learn/reproduce/supermimic/REPRODUCTION_REPORT.md`
- 动力学兼容实验记录:见 supermimic xmlswap 脚本与 `results/amass_tracking_videos_ourxml/`
- 现有 harness:`../scripts/graph_harness.py`(tracker 适配的实例)
