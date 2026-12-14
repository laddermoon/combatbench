# 已下载 tracker 权重清单

> **状态说明：本文件是第一阶段权重下载清单。** 后续已完成三批物料集中化；最新权威索引见 `MATERIALS.md`，完整逐文件 SHA-256 manifest 在 GPU 服务器 `/data1/dev/tracker_scout/evidence/materials_complete_manifest.json`，物料根目录为 `/data1/dev/tracker_scout/materials/`。

根目录：`/data1/dev/tracker_scout/weights`（scratch workspace，不进 git）

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `/data1/dev/tracker_scout/weights/grit/policy_99k.onnx` | 9441300 | `39d573e970b7088275ed68ec8a9597fa9c402d98d5ad211991db7d8d0f5a82b9` |
| `/data1/dev/tracker_scout/weights/heft/policy.onnx` | 76926 | `932993adb4843da401cf9c8da29b844f94aa0e5868d37a08d3ba823a175801c3` |
| `/data1/dev/tracker_scout/weights/heft/policy.onnx.data` | 24317952 | `5944d6186d77f92522980d1cdc65a9a13f9aab9ca34cf049de20337d7a801742` |
| `/data1/dev/tracker_scout/weights/humanoid_gpt/pns_wo_priv216_trans.onnx` | 42977083 | `82313c76869ca796395abf80ee4288cced424d25087e74e32f9ec739ff59c853` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/gmt/pretrained.pt` | 8291216 | `bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/hgpt/pns_wo_priv216.onnx` | 11688332 | `1ca1f475dc647afb736f4cdbd55d45103c36b7f5059d830b05d6aef3a5fc3a1e` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/hgpt/pns_wo_priv264.onnx` | 11675419 | `bbaac94ba08d30bd96879e0c5878d60a38180f1cb819a9336cc6b56d49f333f9` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/sonic/model_decoder.onnx` | 40900688 | `c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/sonic/model_encoder.onnx` | 50100513 | `013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/sonic_v1_1/model_decoder.onnx` | 149778638 | `34bae8570d4a4421a5391a5c2befd745d4a02d182ec539e5f9da44c091c67509` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/sonic_v1_1/model_encoder.onnx` | 50117796 | `fb97de22819b2057b41459802128d91723d91a25f0ad73e7bfc41a9cf8365bae` |
| `/data1/dev/tracker_scout/weights/humantracker_verified/twist2/twist2_1017_25k.onnx` | 3184908 | `126ab9089b6ca0be8b6582fc9ef17b0b6c6d6577378f9324a2e10d580fe48f2e` |
| `/data1/dev/tracker_scout/weights/mimiclite/ppo_policy.onnx` | 12027363 | `031b8d67557795d86e4ed3f30e7a707414534feba65f330c64f1b07a1f5c7a0b` |
| `/data1/dev/tracker_scout/weights/mosaic/gmt.onnx` | 10020730 | `d6e124126a1b3e4fd3cc75e820fc0a4e170aa66ab297290fa1a3f1495fa07f3d` |
| `/data1/dev/tracker_scout/weights/pintracker/pintracker_g1_small_full.pt` | 35497721 | `034f723de19dc5108f7d5b40090d6ce3bad6b138e686a0222567d21940c88189` |
| `/data1/dev/tracker_scout/weights/pmt/rgmt_flat.pt` | 12801983 | `38e8070882d9e397a4850a7b76337fb9260155f6dcc1887759db070f2c014f12` |
| `/data1/dev/tracker_scout/weights/protomotions/g1_bones_unified_pipeline.onnx` | 22606590 | `a59baa3e04a951e5cf0b4cc68f24ebaafa9272714226618b99a5017dfc805b4c` |
| `/data1/dev/tracker_scout/weights/scalebfm/humanoid_transformer_m_model_22200.pt` | 72856655 | `88d5a79946c03ed25503f48b2af71d16290844ef066ca9b6c8fa8dc3837422e3` |
| `/data1/dev/tracker_scout/weights/sonic_low_latency/model_decoder.onnx` | 149763762 | `c4ac2e74045e7cbfb568f15e6bf47ea7ce023df7a94322af50be223e0a628bab` |
| `/data1/dev/tracker_scout/weights/sonic_low_latency/model_encoder.onnx` | 45933505 | `60be43157f57d812f38bdbb740a5de5d5d070e8840d9edc16f02a91a6d06255b` |
| `/data1/dev/tracker_scout/weights/teleopit/track_g1.onnx` | 14077633 | `1ebd341d9193e1c49a986450f6043ba1a9473ad46636ce0bcb1c7755c856e0de` |
| `/data1/dev/tracker_scout/weights/twist2/twist2_1017_20k.onnx` | 3184908 | `2d1fb3a31e4e967f70ecfefc3ad1e7b2ac491677068b89f60b565a94e7735061` |
| `/data1/dev/tracker_scout/weights/ufo/FBcprAuxModel.onnx` | 34502485 | `fe58bf17427679a0f0a22ad5f05d7579373a365936154770f31e815e8f0e4ad7` |

说明：SHA-256 均在上游声明值存在时逐项校验；`pintracker` 从上游 Git 仓库权重复制，哈希与 README 声明一致。HoloMotion v2 的本地既有资产位于 `envs/g1/baseline/holoboxing/submission/assets/lower.onnx`，未重复下载。
