# Tracker 标准件接入状态

> 日期：2026-12-15
> 接口：`harnessv1/tracker_base.py` v0.2.1
> 验证：`harnessv1/smoke_tracker_adapters.py`

## 使用方式

```python
from graph_harness import GraphHarness

h = GraphHarness(
    num_envs=16,
    device='cuda:0',
    tracker='sonic-original',   # 见下方注册名
    lib='.../data/frame_library_amass_rf',
)
```

所有标准件都遵守同一契约：`act()` 返回 `(n,29)` canonical normalized action，
harness 内部执行 `pd_target = default_joint_pos + action_scale * action`。
调用侧不需要知道 tracker 的关节顺序、action scale、参考窗宽度或历史长度。

## 已注册标准件

| 注册名 | 实现路径 | 实现方式 |
|---|---|---|
| `gencoord` | `trackers/supermimic/adapter.py` | 原生 harness 同约定样板 |
| `pintracker-s` | `trackers/pintracker/adapter.py` | PinTracker 作者接口直接封装 |
| `pintracker-l` | `trackers/pintracker/adapter.py` | PinTracker 作者接口直接封装 |
| `sonic-original` | `trackers/sonic_original/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `sonic-low-latency` | `trackers/sonic_low_latency/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `sonic-v1-1` | `trackers/sonic_v1_1/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `scalebfm-m` | `trackers/scalebfm_m/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `heft` | `trackers/heft/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `humanoid-gpt` | `trackers/humanoid_gpt/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `humanoid-gpt-transformer-216` | `trackers/humanoid_gpt_transformer_216/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `grit` | `trackers/grit/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `mimic-lite` | `trackers/mimic_lite/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `protomotions` | `trackers/protomotions/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion` | `trackers/holomotion/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion-v1-3-1` | `trackers/holomotion_v1_3_1/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion-v1-3-2` | `trackers/holomotion_v1_3_2/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion-v1-4-1` | `trackers/holomotion_v1_4_1/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion-v1-5-0` | `trackers/holomotion_v1_5_0/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `holomotion-v2-0-0` | `trackers/holomotion_v2_0_0/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `mosaic` | `trackers/mosaic/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `twist2` | `trackers/twist2/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `bfm-zero` | `trackers/bfm_zero/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `ufo` | `trackers/ufo/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `pmt-rgmt` | `trackers/pmt_rgmt/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `any2track-v2` | `trackers/any2track_v2/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `omnixtreme` | `trackers/omnixtreme/adapter.py` | MotionChallenge tensor adapter 桥接 |
| `teleopit` | `trackers/teleopit/adapter.py` | MotionChallenge tensor adapter 桥接 |

合计：**27 个注册名**，其中 26 个是非 GenCoord 外部 tracker/变体。

## 公共桥接层

MotionChallenge 系列共用：

- `harnessv1/mc_tensor_adapter.py`

它负责：

1. 从 pinned MotionChallenge repo 读取 `runtime.mjwarp.json`；
2. 按 runtime 自动推导 50Hz 整数 `ReferenceSpec`；
3. 使用本地物料 manifest + conversion cache 加载已校验转换权重；
4. 构造 MotionChallenge `state/reference` tensor contract；
5. 把 adapter 输出的绝对关节目标转换为 CombatBench canonical action；
6. 为 robot_a/robot_b 维护两套独立历史状态；
7. 清理不同 MotionChallenge repo 之间同名 Python module 的 `sys.modules` 冲突；
8. 将 AMASS npz 的 root COM velocity 转换为 MotionChallenge 需要的 root link-origin velocity。

PinTracker 不属于 MotionChallenge，使用：

- `trackers/pintracker/pintracker_impl.py`
- `trackers/pintracker/adapter.py`

## 已做验证

命令：

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv1
PYTHONPATH=. /data1/mono/things/combatbench/envs/g1/.venv/bin/python \
  smoke_tracker_adapters.py --skip-gencoord
```

2026-12-15 实测结果：

- **26/26 非 GenCoord adapter 通过 contract smoke**
- 每个 adapter 均验证：
  - 可注册、可构造；
  - robot_a/robot_b 两侧均输出 `(1,29)` finite action；
  - 可进入 `macro_step()` 完整环境步进；
- 另验证 `sonic-original` 与 `mimic-lite` 可在同一 Python 进程同时实例化并推理，未发生 MotionChallenge repo 同名模块串扰。

注意：contract smoke 只证明“标准件可装载、接口形状正确、能驱动环境步进”，
**不是 xmlswap 跟踪质量验收，也不是 trainable 性能分级**。质量门禁仍需按
`TRACKER_ADAPTER_GUIDE.md` 四级流程逐 tracker 补做。

## 外部资产位置

默认路径可用环境变量覆盖：

| 用途 | 默认 | 环境变量 |
|---|---|---|
| tracker scout 根目录 | `/data1/dev/tracker_scout` | `TRACKER_SCOUT_ROOT` |
| MotionChallenge Core py311 | `$TRACKER_SCOUT_ROOT/MotionChallenge-Core-py311/src` | `MOTION_CHALLENGE_CORE_SRC` |
| conversion cache | `$TRACKER_SCOUT_ROOT/mc_cache` | `MOTION_CHALLENGE_CACHE` |
| materials manifest | `$TRACKER_SCOUT_ROOT/evidence/materials_complete_manifest.json` | `TRACKER_MATERIALS_MANIFEST` |
| 单 tracker repo override | `$TRACKER_SCOUT_ROOT/repos/<repo>` | `MC_ROOT_<TRACKER_NAME>` |

## 当前未覆盖的 checkpoint/variant

以下物料已下载，但上游目前没有可直接复用的 MotionChallenge parity tensor adapter，
或接口还需要额外定制，因此本次没有伪装成“已标准件化”：

- ScaleBFM-XL（已有 ScaleBFM-M 标准件）
- PMT 非 RGMT 变体（已有 PMT-RGMT 标准件）
- Humanoid-GPT MLP216 等非 MotionChallenge 变体（已有 MLP264 与 Transformer216）
- MimicLite ROA / v1.1 等变体（已有 MimicLite 主 checkpoint）
- TeleopIT neck-o6 变体（已有 TeleopIT base）
- TextOp（文本条件接口超出当前纯 motion-tracking adapter contract）

这些属于后续增量工作，不影响当前 27 个注册标准件的使用。

## 固定 PD 语义提醒

所有 tracker 都是在 **CombatBench fixed-PD 执行动力学** 下运行。
MotionChallenge adapter 输出的 per-joint kp/kd 不进入 harness；只使用其 position target。
因此后续 xmlswap 分数应解释为“CombatBench 标准化执行条件下的 tracker 表现”，
不是作者原始环境中的完全等价复现。
