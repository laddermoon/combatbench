# CombatBench Tracker 来源、团队背景与代表性调研

> 日期：2026-12-24  
> 范围：`eval_tracker_clips.py` 当前全量 elite benchmark 的 27 个 tracker 注册名。  
> 目标：回答“这些 tracker 从哪里来、背后是什么团队、在学界和行业有多少代表性与重要性”。  
> 结论性质：本文区分 **事实记录**、**公开材料推断** 和 **作者判断**；不要把后两者当成同行评审结论。

---

## 0. 一页结论

### 0.1 这不是 27 个独立方法，而是 18 个方法/项目家族的 27 个条目

当前 27 个注册名中：

- **HoloMotion** 占 6 个版本条目；
- **SONIC** 占 3 个版本条目；
- **Humanoid-GPT** 占 2 个模型条目；
- **PinTracker** 占 2 个尺寸条目；
- 其余 14 个家族各占 1 个条目。

按来源通道分：

1. **24 个条目**通过 MotionChallenge 独立模型包接入；MotionChallenge 记录上游作者权重 URL、SHA256、source commit 和 inference-parity 证据。
2. **2 个条目**（`pintracker-s/l`）不经过 MotionChallenge，直接按作者公开 checkpoint 封装。
3. **1 个条目**（`supermimic`）不是作者官方 checkpoint，而是本团队在 CombatBench 体系中按 UC Berkeley SuperMimic 方法完成的大规模复现训练产物。

### 0.2 阵容总体代表性很强，但有明确边界

这个 benchmark 覆盖了当前开源 humanoid whole-body motion tracking 生态中几类重要力量：

- **工业界头部平台/生态**：NVIDIA、Amazon FAR、Horizon Robotics；
- **产学研核心团队**：Galbot/清华/北大、CMU/Meta、UC Berkeley、Shanghai AI Lab、BAAI、BIGAI/Unitree、Tsinghua/RobotEra、HKUST/Mondo、Westlake/SII；
- **新锐开源机器人团队**：RoboParty；
- **个人/社区高质量工程成果**：PinTracker、GRIT。

因此，它足以代表 **2025–2026 年开源 G1 学习型全身 motion tracker 的主流技术谱系**，尤其是：

- model-free PPO/RL tracking；
- specialist→generalist distillation；
- transformer/MoE/large-scale behavior foundation model；
- unsupervised RL / forward-backward latent control；
- differentiable world model / analytic-gradient tracking；
- teleoperation-oriented tracker 与 residual adaptation；
- terrain/perception-aware tracking。

但它不代表以下领域：

- Figure、Tesla、Unitree 官方量产机器人内部的闭源控制栈；
- 非学习的传统 MPC/ZMP/whole-body QP 控制；
- 非 G1 或非 29-DoF 本体上的完整技术格局；
- manipulation-first VLA 的高层语义决策能力；
- 作者在真实机器人上的完整系统能力。当前评测是 **CombatBench standalone fixed-PD、50Hz、elite combat clips** 下的 motion tracking，不是上游论文完整 task suite。

### 0.3 最重要的解释性警告

1. **MotionChallenge 的 `official: false` 不表示权重是假的。** 它表示 MotionChallenge 模型包/评测适配层不是上游作者官方仓库本身；但 checkpoint-origin 记录通常验证了作者 release artifact 的完整 SHA256。
2. **方法名声不等于当前 checkpoint 的完整能力。** 例如 `heft` 是 G1 PMG checkpoint，不是论文 headline 的 L7 重载完整系统；`mosaic` 只含 GMT general tracker，不含 interface residual adaptor；`any2track-v2` 是 OpenTrack generalist v2 checkpoint，不应直接等同于完整 AnyAdapter 扰动适应系统。
3. **`supermimic` 是内部复现，不是 UC Berkeley 官方权重。** 它可以代表 SuperMimic 技术路线在本复现管线下的实力，但不能作为作者官方实现的严格复现分数。
4. **RGMT 的 checkpoint 来源尤其容易误读。** 当前 `pmt-rgmt` 使用 Mondo-Robotics/PMT 发布的 `rgmt_flat.pt`，该任务声称 paper-faithful RGMT deploy task；原始 RGMT 论文来自北京理工大学/人形机器人（上海）有限公司，但当前 artifact 是 PMT 体系中的实现与发布，不应直接当成 RGMT 论文作者官方 checkpoint。

---

## 1. 调研方法与证据等级

### 1.1 本地一手证据

本文先核对本机实际 benchmark 使用的 artifact，而非只看论文名字：

- adapter 注册表：`envs/g1/baseline/skilluse/trackers/TRACKER_ADAPTERS_STATUS.md`
- 物料清单：`envs/g1/baseline/skilluse/trackers/MATERIALS.md`
- MotionChallenge runtime：`/data1/dev/tracker_scout/repos/MotionChallenge-*/runtime.mjwarp.json`
- checkpoint 来源证据：`/data1/dev/tracker_scout/repos/MotionChallenge-*/validation/checkpoint-origin.json`
- 上游源码快照：`/data1/dev/tracker_scout/repos/upstream-*`
- SuperMimic 内部复现报告：`/data1/mono/things/combatbench-research/learn/reproduce/supermimic/REPRODUCTION_REPORT.md`

### 1.2 公开二手证据

公开网页用于确认论文、团队、发表渠道和项目定位。主要入口：

- [MotionChallenge Models](https://motionchallenge-project.github.io/motionchallenge/models/)
- [MotionChallenge Leaderboard](https://motionchallenge-project.github.io/motionchallenge/)
- 各论文 arXiv / project page / GitHub，见第 4 节逐项引用。

### 1.3 代表性评价维度

本文不用单一“强弱排名”评价代表性，而分五个维度：

| 维度 | 含义 |
|---|---|
| 学术权威性 | 是否有同行评审论文、知名会议/期刊、清晰方法贡献 |
| 行业重要性 | 是否来自头部机器人/AI 公司，或可能影响实际产品栈 |
| 开放可复现性 | 代码、权重、数据、部署契约是否开放且可验证 |
| 生态影响力 | 是否成为框架/benchmark/baseline，或被其他工作引用复用 |
| 当前 artifact 保真度 | 本地评测条目是否真的是作者原权重、完整系统或只是变体/复现 |

---

## 2. 当前 27 个条目的精确 artifact 映射

### 2.1 家族级映射

| benchmark 条目 | 实际上游 artifact | 直接来源/团队 | 关键保真度说明 |
|---|---|---|---|
| `sonic-original`, `sonic-low-latency`, `sonic-v1-1` | `nvidia/GEAR-SONIC` HF encoder/decoder ONNX | NVIDIA GEAR / NVlabs | 作者正式 release；三个变体对应 original、低延迟 lookahead、v1.1 heading-normalized controller |
| `protomotions` | `ProtoMotions/data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.onnx` | NVIDIA ProtoMotions | 作者 release 的 G1 BONES deploy tracker；ProtoMotions 本身是框架，不是单一算法名 |
| `holomotion` | HoloMotion **v1.4.0** `model_14000.onnx` | Horizon Robotics | 注册名省略版本，但实质是 v1.4.0 |
| `holomotion-v1-3-1` | v1.3.1 exported ONNX | Horizon Robotics | 作者 release |
| `holomotion-v1-3-2` | v1.3.2 exported ONNX | Horizon Robotics | 作者 release |
| `holomotion-v1-4-1` | v1.4.1 `model_16200.onnx` | Horizon Robotics | 作者 release |
| `holomotion-v1-5-0` | v1.5.0 `checkpoint_final.policy.pt` | Horizon Robotics | 原生作者 checkpoint；经本地转换/封装 |
| `holomotion-v2-0-0` | v2.0.0 `model_10500.onnx` | Horizon Robotics | 作者 release |
| `humanoid-gpt` | `pns_wo_priv264.onnx` | Galbot/Tsinghua 等 | 作者 release 的 264 配置 |
| `humanoid-gpt-transformer-216` | `pns_wo_priv216_trans.onnx` | Galbot/Tsinghua 等 | 作者 release 的 Transformer216 配置 |
| `any2track-v2` | OpenTrack `general_tracker_lafan1_v2/model.onnx` | Galbot/Tsinghua/PKU | 是 LAFAN1 generalist v2 student checkpoint；不要直接等同于完整 AnyAdapter 扰动系统 |
| `bfm-zero` | `model.safetensors` native checkpoint | CMU/Meta/Tsinghua | 作者 release native checkpoint；MotionChallenge 本地确定性导出/转换 |
| `scalebfm-m` | `humanoid_transformer_m/model_22200.pt` | Shanghai AI Lab/Galbot/多高校 | 作者 release 的 M 尺寸 checkpoint；XL 未在当前 benchmark |
| `mosaic` | `MOSAIC_Model/gmt.onnx` | BAAI/TUM/Tsinghua 等 | 只含 general motion tracker；不含 Noitom/PICO residual adaptor |
| `heft` | `sim2real/config/g1/ckpts/G1_PMG/policy.onnx(+data)` | Tsinghua/RobotEra/SQZ | G1 PMG checkpoint；不是 L7 重载 headline 完整配置 |
| `omnixtreme` | `base_policy_trt.onnx` + FK/residual artifacts | BIGAI/Unitree/多高校 | 作者 release checkpoint |
| `pmt-rgmt` | `rgmt_flat.pt` | Mondo Robotics/PMT | PMT 的 paper-faithful RGMT task checkpoint；原始 RGMT 论文团队是 BIT/Humanoid Robotics Shanghai，需注意归因边界 |
| `twist2` | `twist2_1017_20k.onnx` | Amazon FAR/Stanford/UCB/CMU 等 | 作者 release 的 TWIST2 controller checkpoint |
| `teleopit` | `track_g1.onnx` | Westlake/SII | base G1 tracker；未使用 neck-o6 变体 |
| `ufo` | `FBcprAuxModel.onnx` + backward encoder | RoboParty | 作者 release 的 FB-CPR-Aux G1 policy |
| `mimic-lite` | PPO release bundle checkpoint | RoboParty/EGalahad | 主线 PPO checkpoint；不是 ROA/v1.1 全部变体 |
| `grit` | `policy.onnx` v0.0.1 | GRIT/个人开源团队 | beta deployment checkpoint；训练与数据生成代码未公开 |
| `pintracker-s`, `pintracker-l` | `pintracker_g1_small_full.pt`, `pintracker_g1_big_full.pt` | Zihan Ding / PinTracker | 作者直接 release；不经过 MotionChallenge；S 为 8.9M，L 为 90M |
| `supermimic` | 内部复现训练 `actor.pt` | 方法源自 UC Berkeley SuperMimic；checkpoint 为本团队复现 | **非作者官方 checkpoint**；129,487 clip 公开重构集上 320k iterations 训练 |

### 2.2 变体关系

| 家族 | 当前条目 | 变体含义 |
|---|---|---|
| HoloMotion | 6 个 | 同一工业团队的连续版本线，反映训练数据、架构和版本迭代；适合做版本演化分析，但会让“独立方法数量”看起来虚高 |
| SONIC | 3 个 | 同一 NVIDIA foundation controller 的 original、low-latency、v1.1 变体，主要差异在 reference horizon/heading normalization/部署目标 |
| Humanoid-GPT | 2 个 | 同一论文/项目的 MLP264 与 Transformer216 结构变体，适合比较模型结构 |
| PinTracker | 2 个 | 同一方法的小/大模型容量对照；作者结论是小模型已接近大模型 |

---

## 3. 团队版图与技术谱系

### 3.1 按机构类型划分

| 类型 | 家族 | 代表性判断 |
|---|---|---|
| 全球头部科技公司/研究机构 | SONIC、ProtoMotions、TWIST2、BFM-Zero | 学术与工程资源最强，代表大规模训练、机器人 foundation model、开源基础设施方向 |
| 中国机器人/AI 产业团队 | HoloMotion、Galbot 系列、OmniXtreme、RobotEra/HEFT、Mondo/PMT、RoboParty | 覆盖中国 humanoid 产业最活跃的开源控制研究力量；与 G1 生态结合紧密 |
| 高校/公共研究院主导 | MOSAIC、ScaleBFM、SuperMimic 方法源头、RGMT 原始论文 | 代表方法创新和学术评价体系中的高水平工作 |
| 个人/社区工程 | PinTracker、GRIT | 不一定有论文背书，但对开源社区有实际价值，尤其适合作为低成本/高工程效率对照 |

### 3.2 按技术路线划分

| 技术路线 | 代表 tracker | 重要性 |
|---|---|---|
| 大规模 motion tracking foundation model | SONIC、HoloMotion、Humanoid-GPT、ScaleBFM | 当前最主流路线：用大规模人类运动数据获得通用低层运动先验 |
| 强化学习 general tracker / specialist-to-generalist | Any2Track、PinTracker、MimicLite、HEFT、MOSAIC | 更接近可部署 low-level controller，强调闭环鲁棒性和 teleoperation |
| 行为 foundation model / latent prompt | BFM-Zero、ScaleBFM、UFO | 试图把 motion、goal、reward 统一进可提示 latent space，是超越单一 tracking 的方向 |
| 世界模型/解析梯度 | SuperMimic、HoloMotion-2 部分路线 | 代表对 model-free PPO 高样本成本的根本性挑战 |
| 遥操作数据系统 | TWIST2、TeleopIT、MOSAIC、HEFT、GRIT | motion tracker 是数据收集和人形机器人操作接口的底层执行器 |
| 感知/地形适应 | PMT/RGMT、OmniXtreme、Any2Track | 面向真实环境扰动、地形和高动态运动，是从“跟踪得像”走向“真实可用”的关键 |

---

## 4. 各方法/团队详表

### 4.1 SONIC original / low-latency / v1.1 — NVIDIA GEAR

- **来源**：[NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)、[GEAR-SONIC project](https://nvlabs.github.io/GEAR-SONIC/)、[arXiv:2511.07820](https://arxiv.org/abs/2511.07820)。
- **团队**：NVIDIA GEAR。作者列表包括 Zhengyi Luo、Ye Yuan、Tingwu Wang、Chenran Li、Fernando Castañeda、Jim Fan、Yuke Zhu 等；论文版本已进入 **Science Robotics 2026**。
- **核心定位**：把 motion tracking 当作 scalable pretraining task，用 100M+ frames、700h mocap、21k GPU hours 训练通用 humanoid behavior foundation model。
- **当前 artifact**：`nvidia/GEAR-SONIC` Hugging Face 的 encoder/decoder ONNX。original、low-latency、v1.1 分别对应不同 reference lookahead 和 heading normalization 设计。
- **代表性评价**：**行业标杆级**。它不仅是一个 tracker，也是 NVIDIA GR00T/VLA/teleoperation 栈的低层控制接口。对本 benchmark 的重要性类似“工业界 foundation controller reference”。
- **边界**：SONIC 论文结果使用作者训练/评测环境；当前 CombatBench 是不同 PD、物理资产和 elite combat clips，分数不可直接和论文数字比较。

### 4.2 ProtoMotions — NVIDIA 开源 humanoid learning 框架

- **来源**：[NVlabs/ProtoMotions](https://github.com/NVlabs/ProtoMotions)、[文档](https://nvlabs.github.io/ProtoMotions/)。
- **团队**：NVIDIA，和 MaskedMimic、ASE、Metatron 等 simulated humanoid/robot learning 工作同处一个生态。
- **核心定位**：GPU-accelerated simulation and learning framework，不是单一论文算法。它提供训练、评测、retargeting、deployment、sim2sim 基础设施。
- **当前 artifact**：`g1-bones-deploy/compiled_models/unified_pipeline.onnx`。
- **代表性评价**：**基础设施层面非常重要**。ProtoMotions 的学术影响不只是某个 checkpoint，而是把 DeepMimic/AMP/ASE/MaskedMimic 等谱系工程化、模块化并开放给社区。
- **边界**：当前条目只是 released G1 BONES tracker，不代表 MaskedMimic、Metatron 或 ProtoMotions 全部能力。

### 4.3 HoloMotion 系列 — Horizon Robotics

- **来源**：[HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)、[项目页](https://horizonrobotics.github.io/robot_lab/holomotion/)、[HoloMotion-1 report](https://arxiv.org/abs/2605.15336)、[HoloMotion-2 report](https://arxiv.org/abs/2611.41643)。
- **团队**：Horizon Robotics（地平线机器人）内部机器人团队。HoloMotion-1 作者全部署名 Horizon Robotics。
- **核心定位**：工业级 humanoid motion foundation model。v1 强调 2000+ 小时 video-derived hybrid corpus、sparse MoE Transformer、KV-cache real-time inference；v2 进一步走向 generative command-following 和 differentiable world model post-training。
- **当前 artifact**：v1.3.1/v1.3.2/v1.4.0/v1.4.1/v1.5.0/v2.0.0 六个版本。
- **代表性评价**：**中国工业界开放 humanoid control 模型中最重要的一支队伍之一**。其意义在于把互联网视频重建动作、工业级部署约束和大模型架构系统性结合起来。
- **边界**：HoloMotion 技术报告不是传统同行评审论文；但开放权重、连续版本迭代和 MotionChallenge  submission 增强了可验证性。当前 6 个条目会让总榜中“Horizon 系”权重偏高，分析时应按家族去重。

### 4.4 Humanoid-GPT — Galbot / Tsinghua / PKU / SJTU 等

- **来源**：[GalaxyGeneralRobotics/Humanoid-GPT](https://github.com/GalaxyGeneralRobotics/Humanoid-GPT)、[项目页](https://qizekun.github.io/Humanoid-GPT/)、[arXiv:2606.03985](https://arxiv.org/abs/2606.03985)。
- **团队**：Tsinghua University、Galbot、Shanghai Jiao Tong University、Peking University、Shanghai Qi Zhi Institute 等。通讯作者包括 He Wang、Li Yi。
- **核心定位**：GPT-style causal Transformer，用约 2B-frame retargeted corpus 做 zero-shot whole-body motion tracking。
- **当前 artifact**：`pns_wo_priv264.onnx` 与 `pns_wo_priv216_trans.onnx`。
- **代表性评价**：**学术与产业结合的代表性非常强**。CVPR 2026 论文，且 Galbot 是中国具身智能重要公司之一；它代表“结构 scale + 数据 scale”的 Transformer tracker 路线。
- **边界**：当前 benchmark 已证明其 virtual reference-stream clock 对推理结果有强影响；因此评测结果高度依赖 adapter 是否正确实现流式 reference 语义。

### 4.5 Any2Track / OpenTrack — Galbot / Tsinghua / PKU

- **来源**：[GalaxyGeneralRobotics/OpenTrack](https://github.com/GalaxyGeneralRobotics/OpenTrack)、[Any2Track project](https://zzk273.github.io/Any2Track/)、[arXiv:2509.13833](https://arxiv.org/abs/2509.13833)。
- **团队**：Tsinghua University、Peking University、Galbot、Shanghai Qi Zhi Institute。
- **核心定位**：Any2Track 论文提出 AnyTracker + AnyAdapter 两阶段框架，目标是在地形、外力、payload 等真实扰动下跟踪任意运动。OpenTrack 是其开源训练/部署代码体系。
- **当前 artifact**：OpenTrack 的 `general_tracker_lafan1_v2/model.onnx`，即 LAFAN1 generalist v2 student checkpoint。
- **代表性评价**：**开源工程与学术价值都很高**。它代表 specialist teacher→generalist student distillation、online adaptation、真实扰动适应方向，且 ICRA 2026 接受。
- **边界**：当前 benchmark 用的是 generalist v2 tracker，不是完整 AnyAdapter disturbance adaptation 系统。因此在无扰动 standalone tracking 中，它仍然有意义，但不能检验其核心“any disturbances”卖点。

### 4.6 BFM-Zero — CMU / Meta / Tsinghua

- **来源**：[LeCAR-Lab/BFM-Zero](https://github.com/LeCAR-Lab/BFM-Zero)、[项目页](https://lecar-lab.github.io/BFM-Zero/)、[ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/80b677bb4d17f77220be88e1d1fdebde-Abstract-Conference.html)、[arXiv:2511.04131](https://arxiv.org/abs/2511.04131)。
- **团队**：Carnegie Mellon University、Meta、IIIS Tsinghua；Guanya Shi、Matteo Pirotta 等参与。
- **核心定位**：用 unsupervised RL / Forward-Backward model 学习可提示的行为 foundation model，把 motion、goal、reward 嵌入共同 latent space。
- **当前 artifact**：作者 native `model.safetensors`，经 MotionChallenge 确定性导出/转换。
- **代表性评价**：**学术前沿性极高**。它不是单纯 tracking policy，而是 humanoid behavioral foundation model 方向的代表作；ICLR 2026 说明其学术认可度。
- **边界**：zero-shot motion tracking 只是 BFM-Zero 的一种 inference mode；本 benchmark 没有评估 reward inference、goal reaching、few-shot adaptation 等更重要能力。

### 4.7 ScaleBFM-M — Shanghai AI Lab / Galbot / 多高校

- **来源**：[zengweishuai/ScaleBFM](https://github.com/zengweishuai/ScaleBFM)、[项目页](https://scalebfm.github.io/)、[arXiv:2607.15163](https://arxiv.org/abs/2607.15163)。
- **团队**：The Chinese University of Hong Kong、Shanghai Jiao Tong University、Zhejiang University、Peking University、Tsinghua University、Galbot、Shanghai Artificial Intelligence Laboratory。
- **核心定位**：研究 behavior foundation model 的 scaling：学习范式、行为数据、模型架构三者协同 scale，覆盖 locomotion、manipulation、loco-manipulation。
- **当前 artifact**：`humanoid_transformer_m/model_22200.pt`。
- **代表性评价**：**学术阵容豪华、方向重要**。它代表中国人形 behavior foundation model 的大规模联合研究力量。
- **边界**：目前主要是 technical report/preprint；M 尺寸只是 scale family 的中等配置，不能代表 XL 或未开放完整系统。

### 4.8 MOSAIC — BAAI / TUM / Tsinghua / Nanjing / IO-AI

- **来源**：[BAAI-Humanoid/MOSAIC](https://github.com/BAAI-Humanoid/MOSAIC)、[项目页](https://baai-humanoid.github.io/MOSAIC/)、[arXiv:2602.08594](https://arxiv.org/abs/2602.08594)。
- **团队**：Beijing Academy of Artificial Intelligence、Technical University of Munich、Tsinghua University、Nanjing University、IO-AI.TECH。
- **核心定位**：面向真实长时间遥操作的 generalist tracker + rapid residual adaptation。重点不是单纯仿真 tracking，而是 interface-specific noise/latency/dynamics gap。
- **当前 artifact**：`gmt.onnx`，即 MOSAIC 的 general motion tracking policy。注意这里的 **GMT 是 MOSAIC 内部 general motion tracker 的缩写**，不是 UCSD/SFU 那篇独立 GMT 论文的官方 checkpoint。
- **代表性评价**：**系统价值高**。它代表从仿真高分 tracker 走向真实 teleoperation 的关键工程问题。
- **边界**：当前 artifact 不包含 `pico_teleop.onnx` / `noitom_teleop.onnx` residual adaptor，因此只评测 MOSAIC 的 general tracker 部分。

### 4.9 HEFT — Tsinghua / RobotEra / Shanghai Qizhi

- **来源**：[Axellwppr/motion_tracking](https://github.com/Axellwppr/motion_tracking)、[HEFT project](https://heft.axell.top/)、[arXiv:2607.02332](https://arxiv.org/abs/2607.02332)。
- **团队**：Tsinghua University、RobotEra、Shanghai Qizhi Institute。
- **核心定位**：重型载荷 full-size humanoid teleoperation；核心是 Privileged Motion Guidance（用 clean reconstructed reference 指导 noisy deployable reference）和 Windowed Payload Curriculum。
- **当前 artifact**：`G1_PMG` checkpoint。
- **代表性评价**：**应用问题非常重要**：真实遥操作输入噪声和 payload interaction 是 humanoid 落地的核心瓶颈。CoRL 2026 接收增强学术认可度。
- **边界**：论文 headline 是 L7 175cm/65kg 平台上 24kg payload；当前 artifact 是 G1 PMG，不包含完整 L7 重载验证含义。

### 4.10 OmniXtreme — BIGAI / Unitree / 多高校

- **来源**：[Perkins729/OmniXtreme](https://github.com/Perkins729/OmniXtreme)、[项目页](https://extreme-humanoid.github.io/)、[arXiv:2602.23843](https://arxiv.org/abs/2602.23843)。
- **团队**：Beijing Institute for General Artificial Intelligence、BIGAI-Unitree Joint Laboratory、Shanghai Jiao Tong University、USTC、Unitree Robotics、HUST、BIT 等。
- **核心定位**：高动态 humanoid motion tracking 的统一 policy framework，目标是突破 generality barrier。
- **当前 artifact**：`base_policy_trt.onnx` + FK/residual 相关 artifact。
- **代表性评价**：**高动态方向代表性强**。BIGAI 与 Unitree 联合意味着它贴近真实机器人平台和高动态能力边界；RSS 2026 进一步增强学术认可。
- **边界**：当前评测动作主要是 combat elite clips，和部分高动态跑酷/杂技分布不同，不能完整代表其高动态覆盖能力。

### 4.11 PMT-RGMT — Mondo Robotics / HKUST 等；原始 RGMT 方法源自 BIT/Humanoid Robotics Shanghai

- **来源**：[Mondo-Robotics/PMT](https://github.com/Mondo-Robotics/PMT)、[Perceptive BFM project](https://acodedog.github.io/perceptive-bfm/)、[arXiv:2606.08059](https://arxiv.org/abs/2606.08059)、RGMT 原始论文 [arXiv:2601.23080](https://arxiv.org/abs/2601.23080)。
- **团队**：PMT/Perceptive BFM 侧是 Mondo Robotics、HKUST(GZ)、HKUST、USTC、Nanjing University；RGMT 原始论文侧是 Beijing Institute of Technology 与 Humanoid Robotics (Shanghai) Co., Ltd.。
- **核心定位**：PMT 是一个 config-driven motion tracking/perceptive control research codebase，覆盖 DeepMimic-style imitation、vision/terrain perception、cross-embodiment、adversarial imitation、teacher→distill→finetune 等任务。Perceptive BFM 强调 terrain-aware adaptation。
- **当前 artifact**：`checkpoints/pretrained/rgmt_flat.pt`，任务说明为 paper-faithful RGMT deploy task。
- **代表性评价**：**研究集成价值高、方向重要**。它把 tracker 从平地 dense reference 扩展到 terrain/perception，是走向真实环境必需的一步。
- **边界**：当前条目不是完整 perceptive terrain-aware checkpoint，而是 RGMT flat Transformer tracker。并且归因必须小心：artifact 由 PMT 体系发布，不能直接当作 RGMT 原论文作者官方实现。

### 4.12 TWIST2 — Amazon FAR / Stanford / UC Berkeley / CMU / USC

- **来源**：[amazon-far/TWIST2](https://github.com/amazon-far/TWIST2)、[项目页](https://yanjieze.com/TWIST2)、[arXiv:2511.02832](https://arxiv.org/abs/2511.02832)。
- **团队**：Amazon FAR、Stanford、USC、UC Berkeley、CMU。作者包括 Yanjie Ze、Angjoo Kanazawa、Rocky Duan、Pieter Abbeel、Guanya Shi、Jiajun Wu、C. Karen Liu 等。
- **核心定位**：portable、mocap-free、whole-body humanoid teleoperation/data collection system；强调全身控制、低成本颈部主动视觉和高效数据采集。
- **当前 artifact**：`twist2_1017_20k.onnx` controller checkpoint。
- **代表性评价**：**行业和学术双重高代表性**。ICRA 2026 oral selected；Amazon FAR 与多位顶尖机器人学习研究者的组合使其成为 humanoid data-collection 方向标杆之一。
- **边界**：TWIST2 的系统价值远大于 tracker checkpoint 本身；本 benchmark 只测低层 tracking，不测数据采集效率、主动视觉、dexterous hand 或 visuomotor policy。

### 4.13 TeleopIT — Westlake University / Shanghai Innovation Institute

- **来源**：[BotRunner64/Teleopit](https://github.com/BotRunner64/Teleopit)、[项目页](https://botrunner64.github.io/teleopit-page/)、[arXiv:2608.01834](https://arxiv.org/abs/2608.01834)。
- **团队**：Westlake University、Shanghai Innovation Institute。第一作者 Bingqian Wu。
- **核心定位**：full-embodiment teleoperation system，统一 body、hand、head signals，支持 active vision、dexterous hands 和真实机器人数据采集。
- **当前 artifact**：`track_g1.onnx` base tracker。
- **代表性评价**：**系统工程价值高**。它代表高校团队把全身追踪、手部 retargeting、数据采集和 VLA 训练打通的方向。
- **边界**：当前只评测 base whole-body tracker，不包含 neck/head/active vision/hand 部分。

### 4.14 UFO — RoboParty Lab

- **来源**：[Roboparty/UFO](https://github.com/Roboparty/UFO)、[项目页](https://roboparty.github.io/UFO/)。
- **团队**：RoboParty Lab，上海萝博派对科技有限公司旗下前沿算法实验室。公司定位是全栈开源人形机器人平台。
- **核心定位**：unsupervised RL humanoid control framework，支持 FB/TeCH、跨机器人、多数据集训练、tracking/reward/goal inference。
- **当前 artifact**：`FBcprAuxModel.onnx` + backward encoder。
- **代表性评价**：**开源生态意义大于传统学术背书**。UFO 把 BFM-Zero 类方法训练成本降到 6–8 小时量级，并强调开放复现和多平台适配；对中国开源人形机器人生态有实际推动作用。
- **边界**：目前主要是技术报告/开源项目，不是高规格同行评审论文。其代表性应理解为新兴开源工程力量，而不是成熟学术权威。

### 4.15 MimicLite — RoboParty / EGalahad

- **来源**：[EGalahad/mimic-lite](https://github.com/EGalahad/mimic-lite)、[Roboparty/MimicLite](https://github.com/Roboparty/MimicLite)、[technical report PDF](https://lab.roboparty.com/documents/mimiclite/mimiclite-technical-report.pdf)。
- **团队**：RoboParty Lab；核心作者 Haoyang Weng（公开主页显示清华姚班背景、曾在 LeCAR Lab intern）。
- **核心定位**：通过系统级优化，让 general humanoid tracker 能在约 3 小时、8×4090 上训练完成，同时保持 competitive tracking quality。
- **当前 artifact**：主线 PPO checkpoint；不是全部 ROA/v1.1 变体。
- **代表性评价**：**低成本复现和工程迭代价值高**。它不是最大学术品牌，但很适合作为“算力效率优先”的对照。
- **边界**：技术报告/开源项目层级，学术权威性弱于 ICLR/CoRL/CVPR/Science Robotics 工作。

### 4.16 PinTracker-S/L — Zihan Ding 个人/独立研究 artifact

- **来源**：[quantumiracle/PinTracker](https://github.com/quantumiracle/PinTracker)、[项目页](https://quantumiracle.github.io/PinTracker/)。
- **团队/作者背景**：公开个人主页显示作者 Zihan Ding 为 Princeton ECE PhD、现任 ByteDance Seed research scientist；PinTracker 仓库本身没有机构 consortium 署名，应按个人/独立开放研究成果理解。
- **核心定位**：用 SuperMimic model-based recipe，在约 1600 小时互联网视频提取并重定向到 G1 的运动数据上训练。S 为 8.9M 参数，L 为 90M 参数。
- **当前 artifact**：作者 repo 内的 `pintracker_g1_small_full.pt` 和 release 的 `pintracker_g1_big_full.pt`。
- **代表性评价**：**独立研究成果中非常值得关注**。它直接挑战“只有大公司/大算力才能做通用 tracker”的假设，并公开了与 SONIC 的同环境 AMASS 对照。
- **边界**：不是同行评审论文，训练数据来自互联网视频重建，质量/许可/分布和 optical mocap 不同；作者自称 completion 更强但 pose accuracy 不一定优于 SONIC。

### 4.17 GRIT — 个人/社区开源 deployment tracker

- **来源**：[mrzuang/GRIT_teleop_deploy](https://github.com/mrzuang/GRIT_teleop_deploy)。
- **团队**：公开仓库主要维护者为 `mrzuang`/Johnney，另有少量贡献者；未看到明确高校或公司署名。
- **核心定位**：GRIT v0.0.1 的 Unitree G1 deployment stack，包含 ONNX policy、50Hz runtime、MuJoCo sim2sim、PICO retargeting、Unitree SDK2 bridge。
- **当前 artifact**：`sim2real/checkpoints/policy.onnx`。
- **代表性评价**：**工程实用价值有，但学术/机构代表性弱**。它反映开源社区快速集成真实部署链路的能力，也被 PartiGen 等工作用作下游执行 tracker。
- **边界**：训练与数据生成代码未公开；作者说明 beta 模型只用 10+ 小时开源数据训练。因此它更适合作为 deployment-oriented community baseline，不应当与 NVIDIA/Horizon/CVPR/ICLR 工作等同权重解读。

### 4.18 SuperMimic — UC Berkeley 方法源头；当前为内部复现 checkpoint

- **方法来源**：[HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)、[项目页](https://supermimic.github.io/)、[arXiv:2610.28480](https://arxiv.org/abs/2610.28480)。
- **原论文团队**：UC Berkeley / Hybrid Robotics。作者包括 Qiayuan Liao、Yiyang Shao、Junfeng Long、Kevin Zakka、Roberto Horowitz、Pieter Abbeel、Koushil Sreenath。
- **核心定位**：用一个 differentiable world model amortize 全部 motion tracking 学习，通过短 imagined rollout 的 analytic gradients 大幅降低训练 compute。论文报告相对传统 model-free 方法有数量级级 GPU-hour 优势。
- **当前 artifact**：**本团队内部复现** `actor.pt`。复现使用公开信息重构的 129,487 clips，约 320k env iterations、13.1 亿 env steps；Appendix-F-style evaluator 下 20/129,487 failures、mean normalized return 0.953211。
- **代表性评价**：**方法层面学术重要性极高，可能是本阵容中算法意义最强之一**；它代表从 brute-force model-free RL 转向 differentiable world model/analytic gradient 的路线。
- **边界**：当前 benchmark 条目不是 UC Berkeley 作者官方 checkpoint，也不是作者内部 evaluator 的严格复现。因此结果应表述为“本团队 SuperMimic 复现实现的表现”，不能用来否定或验证作者论文数字。

---

## 5. 学术与行业代表性分级（作者判断）

> 这一节是综合判断，不是事实本身。分级依据包括：论文 venue、团队影响力、开源完整性、生态采用度、是否代表关键技术路线。

### 5.1 第一梯队：领域标杆或方向定义者

| 家族 | 判断 |
|---|---|
| SONIC | 行业标杆。NVIDIA 大规模 humanoid behavior foundation model，兼具 Science Robotics 论文、开放权重、GR00T/VLA 生态接口 |
| ProtoMotions | 基础设施标杆。不是单算法，但对 humanoid learning 社区影响深远 |
| Humanoid-GPT | 学术与产业结合标杆。CVPR 2026，代表 billion-frame + Transformer 的结构/数据 scaling 路线 |
| BFM-Zero | 学术前沿标杆。ICLR 2026，代表 promptable behavioral foundation model / unsupervised RL 路线 |
| SuperMimic | 算法思想标杆。differentiable world model + analytic gradients 可能改变 tracker 训练成本结构；但当前 artifact 是内部复现 |
| HoloMotion | 中国工业开放模型标杆。连续版本、混合视频数据、大模型架构和真实部署链路都很完整 |

### 5.2 第二梯队：重要研究方向的代表性工作

| 家族 | 判断 |
|---|---|
| Any2Track/OpenTrack | disturbance adaptation 与 specialist→generalist 开源路线代表 |
| ScaleBFM | 大规模 multi-institution behavior foundation model scaling 代表 |
| MOSAIC | sim2real interface adaptation / long-horizon teleoperation 代表 |
| HEFT | noisy VR reference + payload/full-size teleoperation 代表 |
| OmniXtreme | high-dynamic generality 代表 |
| TWIST2 | humanoid data-collection/teleoperation system 代表 |
| PMT/RGMT | terrain/perception-aware tracking 方向代表，但 artifact 归因需谨慎 |
| TeleopIT | full-embodiment teleoperation 和手部/头部协同数据采集代表 |

### 5.3 第三梯队：新兴开源/社区工程对照

| 家族 | 判断 |
|---|---|
| UFO | 新兴开源 unsupervised RL framework，工程民主化价值高 |
| MimicLite | 低算力训练效率对照，适合衡量工程优化收益 |
| PinTracker | 高质量独立研究 artifact，适合作为数据规模/模型规模反例对照 |
| GRIT | 社区 deployment baseline，实用但不具备同等学术权威性 |

### 5.4 为什么不能只用“名气”解释 benchmark 排名

当前 CombatBench elite benchmark 测的是非常具体的任务：

- 29 个 combat-oriented elite clips；
- 50Hz standalone rollout；
- CombatBench fixed-PD 执行动力学；
- 从第 0 帧精确初始化；
- 无外力、地形、payload、视觉、手部、teleoperation latency；
- 主要评价 dense reference motion tracking。

因此：

- TWIST2/TeleopIT 的系统优势无法充分体现；
- BFM-Zero/UFO 的 promptable/reward/goal inference 能力无法体现；
- Any2Track 的 disturbance adaptation 无法体现；
- PMT 的 terrain/perception 能力无法体现；
- HEFT 的 payload 能力无法体现；
- GRIT/MimicLite/PinTracker 这类纯 tracker 反而更“对题”。

换句话说，本 benchmark 的排名是 **低层 dense motion tracking 在 combat clips 上的表现**，不是“团队整体实力排名”。

---

## 6. 对当前 benchmark 阵容的总体评价

### 6.1 覆盖得好的方面

1. **技术路线覆盖广泛**：PPO、MoE/Transformer、world model、FB latent、distillation、teleop adaptation、perception-aware tracking 都有代表。
2. **机构覆盖很强**：NVIDIA、Amazon、Horizon、Galbot、CMU/Meta、UC Berkeley、BAAI、BIGAI、Shanghai AI Lab、清华/北大/上交/港科大/西湖等均在阵容或方法源头中出现。
3. **开放程度高**：多数 checkpoint 有作者 release URL 和 SHA256，能追溯到具体 artifact。
4. **有版本演化维度**：HoloMotion/SONIC/Humanoid-GPT/PinTracker 的多变体可用于分析架构、规模和版本迭代。
5. **兼顾学术与工程**：既有 Science Robotics/ICLR/CVPR/CoRL/ICRA/RSS 工作，也有实际可部署的开源工程。

### 6.2 主要偏差与缺口

1. **明显偏向 2025–2026 中国/美国开源 G1 生态**。这不是坏事，但不是全球 humanoid control 全貌。
2. **传统控制和非学习方法缺失**。没有 MPC、whole-body QP、ZMP、operational-space control 等非学习 baseline。
3. **闭源商业系统缺失**。Figure、Tesla、Unitree 官方内部控制器、Agility、Boston Dynamics 等无法纳入。
4. **机器人形态单一**。全部是 G1 29DoF tracker 或适配到 G1 的 checkpoint。
5. **任务定义单一**。只测 dense reference tracking，不测语义任务、loco-manipulation、contact-rich manipulation、perception/terrain、payload、多智能体 combat adaptation。
6. **部分 artifact 不是完整系统**。HEFT/MOSAIC/Any2Track/TWIST2/TeleopIT 等尤其明显。
7. **HoloMotion 与 SONIC 多版本会造成家族权重偏高**。若做方法学统计，应按家族去重或另报 family-level summary。

### 6.3 本阵容最适合回答的问题

- 在同一 G1/PD/physics/reference contract 下，不同开源 tracker 的 dense tracking 能力如何？
- 大模型/大数据/世界模型/低成本工程路线在 combat-like 高动态 clips 上是否真的有优势？
- 哪些 tracker 更适合作为 CombatBench 技能学习、对抗训练或下游 policy 的 low-level controller？
- 版本迭代（HoloMotion、SONIC、Humanoid-GPT）是否在我们关心分布上带来实际收益？

### 6.4 本阵容不适合回答的问题

- 哪个团队的真实机器人系统整体最强；
- 哪个 tracker 在地形、外力、payload、VR latency 下最强；
- 哪个方法最适合 dexterous loco-manipulation 或 VLA data collection；
- 哪个团队拥有最强闭源产品技术；
- 论文声称的 upstream benchmark 数字能否直接复现。

---

## 7. 后续建议

### 7.1 报告和分析时的规范写法

建议在正式报告中使用如下表述：

- 对 24 个 MotionChallenge 条目：  
  “作者 release checkpoint，经 MotionChallenge adapter/bridge 接入；权重来源 SHA256 已核验。”
- 对 PinTracker：  
  “作者公开发布 checkpoint，CombatBench 直接封装。”
- 对 SuperMimic：  
  “UC Berkeley SuperMimic 方法的本团队复现 checkpoint，非作者官方 checkpoint。”
- 对 PMT-RGMT：  
  “PMT 发布的 paper-faithful RGMT task checkpoint；原始 RGMT 方法来自 BIT/Humanoid Robotics Shanghai，artifact 归因需分开写。”

### 7.2 若要做更公平的学术分析

建议额外生成三张表：

1. **entry-level**：当前 27 entries，适合工程诊断；
2. **family-level**：18 families，HoloMotion/SONIC/Humanoid-GPT/PinTracker 合并，适合方法比较；
3. **capability-stratified**：纯 dense tracking、disturbance adaptation、teleop system、latent BFM、world model 分组，避免跨能力误比较。

### 7.3 若要进一步增强代表性

可考虑未来增补四类对照：

1. **经典/非学习控制 baseline**：哪怕是简化 MPC 或 reference playback+PD 对照，用于界定学习 tracker 的实际增益；
2. **上游官方 evaluator 数字对齐表**：MotionChallenge、HumanTracker、作者自报 AMASS/LAFAN/BONES-SEED 结果，与 CombatBench elite 结果并列；
3. **真实部署能力矩阵**：是否有 real-robot demo、是否开源 deployment、是否有 latency/noise robustness；
4. **许可与数据合规矩阵**：尤其是互联网视频重建数据、gated BONES-SEED、非商用 license、权重再分发限制。

---

## 8. 核心参考链接

### Benchmark / artifact provenance

- MotionChallenge leaderboard: <https://motionchallenge-project.github.io/motionchallenge/>
- MotionChallenge models: <https://motionchallenge-project.github.io/motionchallenge/models/>
- MotionChallenge Core: <https://github.com/MotionChallenge-Project/MotionChallenge-Core>

### 主要论文/项目

- SONIC: <https://arxiv.org/abs/2511.07820> · <https://nvlabs.github.io/GEAR-SONIC/>
- ProtoMotions: <https://github.com/NVlabs/ProtoMotions> · <https://nvlabs.github.io/ProtoMotions/>
- HoloMotion: <https://github.com/HorizonRobotics/HoloMotion> · <https://arxiv.org/abs/2605.15336> · <https://arxiv.org/abs/2611.41643>
- Humanoid-GPT: <https://arxiv.org/abs/2606.03985> · <https://qizekun.github.io/Humanoid-GPT/>
- Any2Track/OpenTrack: <https://arxiv.org/abs/2509.13833> · <https://github.com/GalaxyGeneralRobotics/OpenTrack>
- BFM-Zero: <https://arxiv.org/abs/2511.04131> · <https://lecar-lab.github.io/BFM-Zero/>
- ScaleBFM: <https://arxiv.org/abs/2607.15163> · <https://scalebfm.github.io/>
- MOSAIC: <https://arxiv.org/abs/2602.08594> · <https://baai-humanoid.github.io/MOSAIC/>
- HEFT: <https://arxiv.org/abs/2607.02332> · <https://heft.axell.top/>
- OmniXtreme: <https://arxiv.org/abs/2602.23843> · <https://extreme-humanoid.github.io/>
- PMT/Perceptive BFM: <https://arxiv.org/abs/2606.08059> · <https://acodedog.github.io/perceptive-bfm/>
- RGMT: <https://arxiv.org/abs/2601.23080>
- TWIST2: <https://arxiv.org/abs/2511.02832> · <https://yanjieze.com/TWIST2>
- TeleopIT: <https://arxiv.org/abs/2608.01834> · <https://botrunner64.github.io/teleopit-page/>
- UFO: <https://roboparty.github.io/UFO/> · <https://github.com/Roboparty/UFO>
- MimicLite: <https://github.com/Roboparty/MimicLite> · <https://github.com/EGalahad/mimic-lite>
- PinTracker: <https://quantumiracle.github.io/PinTracker/> · <https://github.com/quantumiracle/PinTracker>
- GRIT: <https://github.com/mrzuang/GRIT_teleop_deploy>
- SuperMimic: <https://arxiv.org/abs/2610.28480> · <https://supermimic.github.io/>

