# G1 tracker 物料集中清单

本文档记录 2026-12-15 在 GPU 服务器上集中备齐的 tracker 物料。它是 `SCOUT_REPORT.md` 的物料附录；候选排序、接口规格和淘汰理由仍以总报告与各 `PROFILE.md` 为准。

## 位置与校验

- 物料根目录：`/data1/dev/tracker_scout/materials/`
- 上游源码快照：`/data1/dev/tracker_scout/repos/upstream-*`
- 机器可读完整 manifest：`/data1/dev/tracker_scout/evidence/materials_complete_manifest.json`
- 物料规模：**263 个文件，21,408,552,810 bytes**（约 19.94 GiB；`du -sh` 显示 20G）
- 校验状态：manifest 中每个文件都记录了实际 `bytes` 与 SHA-256；本次集中化结束时没有残留 `.part` 文件，也没有仍在运行的下载进程。
- 去重方式：相同文件优先 hardlink；因此同一 inode 可能在多个目录出现，不会额外消耗等量磁盘。

> 注意：这里的“已备齐”表示公开权重、作者配置、部署辅助文件和上游源码已在本地集中并做字节级哈希记录；不表示每个 checkpoint 都已通过 CombatBench runtime inference 验收。

## 三个实施批次的覆盖情况

### 第一批：低风险强基线

| 候选 | 已备物料 |
|---|---|
| PinTracker-S/L | `materials/pintracker/pintracker_g1_small_full.pt`（35,497,721 B，SHA `034f723d…`）与 `pintracker_g1_big_full.pt`（360,157,177 B，SHA `811ea2f3…`）；上游源码在 `repos/upstream-PinTracker` |
| SONIC original / low-latency / v1.1 | 三个变体的 encoder/decoder ONNX、作者 PyTorch `last.pt`、`config.yaml`、`model_config.yaml`、`observation_config.yaml`；另有 G1 29DoF MJCF 与 release observation configs 在 `materials/sonic-original/support/`；上游源码在 `repos/upstream-GR00T-WholeBodyControl` |
| ProtoMotions | `materials/protomotions/checkpoints/policy.onnx`（22,606,590 B，SHA `a59baa3e…`）；上游源码在 `repos/upstream-ProtoMotions` |

### 第二批：冲击高动态上限

| 候选 | 已备物料 |
|---|---|
| ScaleBFM-M | 原始 `model_22200.pt`、Linux TensorRT `model_22200_tensorrt.pt`、metadata、mode table、作者 `humanoid_transformer.py`、export/check script、`g1_29dof.xml` |
| ScaleBFM-XL | 原始 XL `model_22200.pt`（239,257,015 B，SHA `8a7be519…`）、Linux TensorRT artifact、metadata、mode table、共享源码/XML |
| HEFT PMG | 作者两文件 ONNX：`policy.onnx` + `policy.onnx.data`；`sim2real` 分支的 G1 controller/tracking/bridge/retarget configs、G1 XML 与示例 motion `.npz` 已复制到 `materials/heft/support/`；上游主分支与 `sim2real` 分支分别在 `repos/upstream-HEFT*` |
| Humanoid-GPT | MLP264、MLP216、Transformer216 三个开放 ONNX；关键 G1 MJCF 在 `materials/humanoid-gpt/support/`；上游源码在 `repos/upstream-Humanoid-GPT` |

### 第三批：多样性对照

| 候选 | 已备物料 |
|---|---|
| GRIT | `policy.onnx`（9,441,300 B，SHA `39d573e9…`）、`policy.json`、作者 checkpoints README、G1 controller/tracking/retarget configs、G1 XML 与示例 motions |
| MimicLite | PPO、ROA、v1.1 `g1_20261013` 三套发布包；包含 `checkpoint.pt`/`finetune.pt`、`policy.onnx`、`policy.yaml`、训练配置、runtime source、acceptance/validation 文件和作者 SHA256SUMS |
| TeleopIT | base 与 neck-o6 的 `.pt`/`.onnx`，以及作者 `robot_assets.tar.gz`、`sample_bvh.tar.gz`、`gmr_assets.tar.gz` |
| HoloMotion | v1.3.1、v1.3.2、v1.4.0、v1.4.1、v2.0.0 deployment ONNX + 对应 config；v1.5.0 原生 `checkpoint_final.policy.pt`、deployment `exported/policy.onnx`、`exported/manifest.json` + 作者 SHA256SUMS；上游源码在 `repos/upstream-HoloMotion` |

## 额外低优先级/对照物料

以下不属于前三批主线，但也已集中，便于后续对照或复查：

- MOSAIC/GMT：`mosaic/checkpoints/gmt.onnx`、`gmt/pretrained.pt`、GMT G1 XML
- TWIST1/2：TWIST1 PyTorch checkpoint、TWIST2 20k/25k ONNX
- BFM-Zero：3.39GB native safetensors checkpoint、作者 exported ONNX、LAFAN reference data、tracking/goal/reward inference latent `.pkl`
- UFO：deployment ONNX、backward encoder、deploy/meta/training configs，以及 627MB native safetensors checkpoint
- PMT：RGMT、flat、streaming、uniform、adaptive、add、BPO 七个变体 checkpoint
- Any2Track-v2、OmniXtreme、TextOp：公开 ONNX/checkpoint 已按 MotionChallenge 可用形态保存

## 组级文件统计

| group | files | size |
|---|---:|---:|
| any2track-v2 | 1 | 8.2 MiB |
| bfm-zero | 9 | 3759.7 MiB |
| gmt | 2 | 7.9 MiB |
| grit | 55 | 44.3 MiB |
| heft | 73 | 134.2 MiB |
| holomotion | 3 | 1564.4 MiB |
| holomotion-v1-3-1 | 2 | 1563.1 MiB |
| holomotion-v1-3-2 | 2 | 1564.4 MiB |
| holomotion-v1-4-1 | 3 | 1564.4 MiB |
| holomotion-v1-5-0 | 4 | 3130.4 MiB |
| holomotion-v2-0-0 | 3 | 1571.6 MiB |
| humanoid-gpt | 5 | 22.4 MiB |
| humanoid-gpt-transformer-216 | 1 | 41.0 MiB |
| mimic-lite | 22 | 175.8 MiB |
| mosaic | 1 | 9.6 MiB |
| omnixtreme | 3 | 100.6 MiB |
| pintracker | 2 | 377.3 MiB |
| pmt-adaptive | 1 | 7.2 MiB |
| pmt-add | 1 | 28.9 MiB |
| pmt-bpo | 1 | 7.2 MiB |
| pmt-flat | 1 | 7.2 MiB |
| pmt-rgmt | 1 | 12.2 MiB |
| pmt-streaming | 1 | 7.2 MiB |
| pmt-uniform | 1 | 7.2 MiB |
| protomotions | 1 | 21.6 MiB |
| scalebfm-m | 9 | 91.8 MiB |
| scalebfm-xl | 7 | 287.1 MiB |
| sonic-low-latency | 6 | 1259.9 MiB |
| sonic-original | 11 | 534.5 MiB |
| sonic-v1-1 | 6 | 1276.3 MiB |
| teleopit | 7 | 573.5 MiB |
| textop | 1 | 13.4 MiB |
| twist1 | 1 | 4.2 MiB |
| twist2 | 2 | 6.1 MiB |
| ufo | 14 | 632.1 MiB |

## 已修正的第一轮下载问题

第一轮批量 materialize 曾出现 3 个 bad item，现已逐项处理：

1. **SONIC original observation config 404**：原路径错误；已改从 HF revision 根目录下载 `observation_config.yaml`，当前存在于 `materials/sonic-original/author/observation_config.yaml`。
2. **HoloMotion v1.5 config 404**：v1.5.0 HF 目录本身没有单独 `config.yaml`。已下载作者 `SHA256SUMS`、原生 `checkpoint_final.policy.pt`、deployment `exported/policy.onnx` 与 `exported/manifest.json`；相关 SHA-256 已与作者校验值核对一致。
3. **ScaleBFM-XL hash mismatch**：第一轮误把 HF/Xet etag 当 artifact SHA-256。已重新下载并以本地实际 SHA-256 `8a7be5191de8bbcd…` 记录；完整值见 machine-readable manifest。

## Smoke verification

除逐文件 SHA-256 外，还做了轻量结构验证，结果保存在 `/data1/dev/tracker_scout/evidence/materials_smoke_verification.json` / `.log`：

- **31/31 passed**。
- 关键 ONNX 均可被 `onnx.load` 解析，包括 SONIC 三变体、HEFT external-data ONNX、Humanoid-GPT、GRIT、MimicLite、TeleopIT、ProtoMotions、UFO、BFM-Zero exported ONNX、HoloMotion v1.5 exported ONNX 等。
- BFM-Zero 与 UFO native safetensors 均可打开并读取 tensor 索引。
- PinTracker-S 与 ScaleBFM-M PyTorch checkpoint 均可在 CPU 上 `torch.load`。
- MimicLite v1.1 的 raw `finetune.pt` 依赖上游 `active_adaptation`/`tensordict` 环境，未把它作为结构验证失败项；其 deployment `policy.onnx` 已通过解析验证。

## 使用注意

1. 不要把 `materials/` 直接提交进 git；它是本地大文件物料库。
2. 接入时仍必须以各 `PROFILE.md` 的精确 obs/action、joint order、`default_joint_pos`、action scale/clip 与 PD 参数为准。
3. HoloMotion v1.5 与 BFM-Zero 虽已有原生 checkpoint/exported artifact，但要在 CombatBench 使用仍需按各自 adapter/export 流程验证输入输出语义。
4. 多数上游 license 仍不是明确 Apache/MIT；内部研究评估可以使用，对外再分发前必须重新审查。
