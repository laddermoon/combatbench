# SONIC original / SONIC low-latency / SONIC v1.1

## 结论

**第一梯队，推荐紧随 PinTracker 接入 original；low-latency 作为响应性变体对照。** SONIC 是 NVIDIA 官方开放的大规模 humanoid behavior foundation model，权重、部署代码、ONNX 与 PyTorch checkpoint 均公开；MotionChallenge 已给出 MJWarp/G1 的逐 observation parity 与完整 rollout 证据。

## 权重与许可

- 上游部署仓库：<https://github.com/NVlabs/GR00T-WholeBodyControl>；HF：<https://huggingface.co/nvidia/GEAR-SONIC>。
- license：HF 标注 **NVIDIA Open Model License**；代码仓库 license 检测为 NOASSERTION，需要按 NVIDIA 条款审查再分发。
- 本地权重：
  - original encoder/decoder：`/data1/dev/tracker_scout/weights/humantracker_verified/sonic/model_encoder.onnx`、`model_decoder.onnx`
  - v1.1 encoder/decoder：`/data1/dev/tracker_scout/weights/humantracker_verified/sonic_v1_1/model_encoder.onnx`、`model_decoder.onnx`
  - low-latency encoder/decoder：`/data1/dev/tracker_scout/weights/sonic_low_latency/model_encoder.onnx`、`model_decoder.onnx`
  - SHA-256 见 `../WEIGHTS_MANIFEST.md`，与 HumanTracker/MotionChallenge pin 值一致。

## 平台与公开 benchmark 证据

- HumanTracker native backend `sonic`：MuJoCo G1，encoder/decoder ONNX。证据：`/data1/dev/tracker_scout/repos/HumanTracker/src/humantracker/eval/native/sonic/`。
- MotionChallenge 三个 adapter 均为 MJWarp、20ms control、joint-PD。证据：`/data1/dev/tracker_scout/repos/MotionChallenge-sonic-original/adapter.py`、`tensor_adapter.py`、`provenance.json`。
- HumanTracker highly-dynamic 子集：original/v1.1/low-latency HumanScore 约 40.7/38.8/36.0，success 约 83.6%/84.7%/81.3%（外部 benchmark，不等于本任务）。
- MotionChallenge SEED 通过数：original 129,239；low-latency 129,190；v1.1 128,886（/129,561）；LAFAN 分别约 28/26/25/40。LAFAN/SEED 结果受 termination 和数据重叠影响，只作参考。

## 训练数据与论文指标

- 论文/项目：GEAR-SONIC, arXiv:2511.07820；核心 claim 是用大规模 human motion 训练统一 motion tracking foundation model，数据规模百 million frames / 数百小时级，训练消耗约 21k GPU hours。
- 公开数据并不等于训练全集；SEED/BONES 只是相关公开子集/评测集。报告中不能把 SEED 表现当作完全 unseen-motion generalization。

## 精确接口

证据：`/data1/dev/tracker_scout/repos/MotionChallenge-sonic-original/adapter.py`、`sonic_torch.py`、ONNX shape 实测 `/data1/dev/tracker_scout/weights`。

共同部分：

- 输出：29 维 action，作为 PD position target 的 residual；`target = default + action_scale * action`；无 action clip；PD gains 从 `policy.json` 读取。
- decoder ONNX 输入 `[1,994]` = 64 维 motion token + 930 维本体历史。
- 本体历史：10 帧，每帧 `[omega(3), q-q_default(29), qd(29), previous raw action(29), gravity(3)]`；total 10×93=930。
- reference encoder 产生 64D token；未用模态字段置零。

变体差异：

| variant | encoder input | reference 语义 |
|---|---:|---|
| original | `[1,1762]` | 10 个 reference sample；MotionChallenge pin 的 spacing 为 0.1s 级，orientation frame `body` |
| v1.1 | `[1,1751]` | 10 个 reference sample；orientation frame `heading`，训练中加入 wrist pose augmentation |
| low-latency | `[1,1247]` | 官方 HF card 写 4 帧 ×20ms；MotionChallenge runtime 为 10 个 sample、20ms spacing。存在发布配置/adapter 语义差异，接入前必须以 adapter parity 为准复现，不得只按 HF 文档猜 |

reference encoder 有效字段（original adapter）：10 帧 joint pos/vel flatten 到 `[4:584]`，root orientation 6D flatten 到 `[601:661]`；其余 token/mocap/VR modality 置零。v1.1/low-latency 不能机械套用 original 的字段偏移，必须以各自 `sonic_torch.py`/author config 为准。


## CombatBench / graph_harness 衔接判断

- 控制侧必须按本 profile 的关节顺序、`default_joint_pos`、action scale/clip 与 PD 参数独立实现适配层；不能复用当前 SuperMimic 常量。
- 本 harness 在仿真中能提供根位置、根速度、全身 FK 与参考速度，因此 MotionChallenge 为“无全局位置/线速度”协议做的删减不构成阻塞；真正成本是复刻作者的观测、history、reset padding 与参考锚定语义。
- 该结论只是接入可行性排序，不代表已通过 CombatBench 验收；高动态踢腿必须实测。


## 接入成本与验收假设

- 成本中等：两段网络 + 大 history + 多模态 encoder 填零，但已有两份独立实现可交叉核对。
- 预期优势：训练规模大、公开权重最可信、已有大量部署证据。
- 主要风险：AMASS/PinTracker 作者横向评测中 completion 低于 PinTracker；高动态踢腿是否强必须本地测，不能仅看 teleop demo。
