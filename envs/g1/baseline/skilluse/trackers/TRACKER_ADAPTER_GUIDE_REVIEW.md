# TRACKER_ADAPTER_GUIDE 审阅意见与接口修正建议

> 审阅对象：`trackers/TRACKER_ADAPTER_GUIDE.md`、`skilluse/TRACKER_INTERFACE_DESIGN.md`、`harnessv1/tracker_base.py`
>
> 结论：**总体抽象方向是对的，但当前版本还不能直接按文档批量封装 tracker。** 需要先修正下面列出的接口语义问题，否则第一批适配器很可能系统性接错。

## 1. 总体判断

`ReferenceSpec + RawRefWindow + MotionTrackerAdapter` 的方向合理：

- Harness 统一提供参考原料窗，tracker 自己完成特征工程，这是正确分层。
- 整数帧偏移列表可以覆盖 GRIT 的非均匀窗、HEFT/MimicLite 的过去帧、ProtoMotions 的稀疏未来窗。
- RawRefWindow 带世界系 body/joint 原始数据和 anchor 参数，比只给 root/joint 更通用。
- 不让 harness 感知每个 tracker 的网络结构和历史长度，也是正确目标。

但目前文档和代码在 **动作语义、构造参数、历史初始化、适用范围** 上有硬冲突。建议先修订为 interface v0.2，再开始批量封装。

---

## 2. 必须修正的问题

### P0-1：`act()` 返回值语义写错

`TRACKER_ADAPTER_GUIDE.md` 和 `tracker_base.py` 目前写的是：

> `act()` 返回 `(n,29)` PD 位置目标，harness 关节顺序+量纲，直接拼进 `env.step`

这不是当前 harness 的真实语义。

实际 `mjlab_combat` 环境的 action term 是：

```python
JointPositionActionCfg(
  scale=G1_ACTION_SCALE,
  use_default_offset=True,
)
```

也就是说 `env.step(joint_action)` 接收的是 **canonical normalized action** `a`，环境内部再计算：

```python
pd_target = default_joint_pos + G1_ACTION_SCALE * a
```

现有 `GenCoordAdapter.act()` 也是直接返回网络输出 action，而不是弧度制绝对 PD target。若新 adapter 按文档返回“绝对 PD 位置目标”，会被 mjlab 再乘 scale、再加 default，动作必然错误。

**建议修正契约：**

```python
def act(entity, window, rb) -> torch.Tensor:
    """Return canonical normalized action a, shape (n,29).

    Harness semantics:
        pd_target = harness_default_q + harness_action_scale * a

    The adapter must convert tracker-native outputs into this canonical form.
    """
```

适配器内部若得到 tracker-native 绝对关节目标 `q_des`，必须转成：

```python
a = (q_des - harness_default_q) / harness_action_scale
```

若 tracker-native 输出本身也是 normalized residual，也不能直接复用，除非它的 scale/default 与 harness 完全一致；否则仍要先还原成 `q_des` 再重新归一化。

---

### P0-2：接口没有把 harness action metadata 传给 adapter

当前实现：

```python
MotionTrackerAdapter.__init__(checkpoint, device, num_envs)
```

但适配器要完成动作语义转换，至少需要：

- harness 关节顺序 `joint_names`
- harness `default_joint_pos`
- harness `action_scale`
- tracker 自己的关节顺序/default/action scale
- tracker 输出类型：normalized residual / absolute joint target / reference residual

这些不能靠硬编码或猜测。

**建议增加显式 ActionSpec/IOSpec：**

```python
@dataclass
class HarnessActionSpec:
    joint_names: tuple[str, ...]          # harness/library 顺序
    default_joint_pos: torch.Tensor       # (29,)
    action_scale: torch.Tensor            # (29,)

class MotionTrackerAdapter:
    def __init__(
        self,
        checkpoint: str | None,
        device: str,
        num_envs: int,
        action_spec: HarnessActionSpec,
    ):
        ...
```

`GraphHarness` 构造 adapter 时传入统一 spec。这样每个 adapter 可以在初始化时：

1. 按名字构造 library/harness joint order ↔ tracker joint order 的置换；
2. 预计算 tracker default/scale → harness canonical normalized action 的转换系数；
3. 对外输出永远统一为 harness canonical action。

---

### P0-3：`reset()` 不能正确初始化多步历史

文档建议 reset 时清历史，但没有说明首帧历史如何构造。对 PinTracker 这类 tracker，`hist=(B,10,93)` 的初始值通常应当是 **reset 后当前观测重复 10 次**，而不是全零。

全零历史是分布外输入，可能导致：

- 起步抖动；
- 高动态动作前几十毫秒失败；
- xmlswap 分数偏低但原因被误判为权重/动力学问题。

当前接口：

```python
def reset(env_ids, rb=None)
```

没有 entity/window，无法立刻构造真实首帧历史。

**建议规定 lazy bootstrap 模式：**

```python
def reset(env_ids, rb=None):
    # 只标记 hist_len=0 / hidden_state_invalid=True，不填零当真实历史

def act(...):
    # 第一次 act 时，用当前观测重复填满历史，再正常 roll
```

或者修改接口，让 reset 接收首帧 entity snapshot：

```python
def reset(env_ids, rb=None, entity=None):
    ...
```

二选一即可，但文档必须明确。个人更建议 lazy bootstrap，改动最小。

---

### P1-4：23/29 DoF、关节顺序和输出补齐规则还没有可执行标准

文档提醒“不要假设关节顺序”，这是对的，但接口没有提供可靠执行机制。

需要明确：

- 哪个顺序是对外 canonical order：建议永远使用 harness/library `joint_names` 顺序；
- adapter 内部如何读取 tracker metadata 中的顺序；
- 23-DoF tracker 输出如何补到 29 维；
- 补齐后如何映射到 canonical normalized action，而不是直接写弧度。

特别是 GMT/23-DoF 类 tracker，如果手腕保持 default pose，最终也不是简单把 6 维填 0，因为 harness canonical action 中 0 的含义是 `default + scale*0`，这刚好是 default；但前提是已经完成 normalized-action 语义修正，否则很容易接错。

---

### P1-5：adapter 能力差异需要显式分层

当前指南隐含假设所有 tracker 都是：

```text
参考窗 + 单帧/短历史 proprio -> 固定增益 PD 目标
```

但实际候选中还有：

- recurrent/latent hidden state；
- encoder/decoder 两段式推理；
- 多尺度或结构化 buffer；
- reference privileged feature；
- stiffness/damping 额外输出；
- text/command 条件；
- 大模型/高推理成本模型。

建议接口文档把能力分层写清楚：

```python
class TrackerCapabilities:
    fixed_pd_only: bool
    trainable_in_harness: bool
    eval_only: bool
    requires_hidden_state: bool
    requires_reference_body_features: bool
    requires_text_or_command: bool
```

至少要在登记表中增加：

- `trainable`：性能达标，可用于大规模 PPO；
- `eval-only`：可用于对照/蒸馏/视频评估，但不建议直接训练；
- `blocked`：接口缺失，不能接入。

---

### P1-6：`不超过 GenCoord 2x` 的硬性能门禁不合理

这个要求作为训练级 adapter 的目标合理，但不应作为所有 adapter 的硬性验收条件。

Transformer/HoloMotion/ScaleBFM 这类模型很可能超过 2x，但仍有价值：

- 高动态对照；
- 作为 teacher 蒸馏；
- 离线生成数据；
- 小规模 fine-tune/eval。

建议拆成两个指标：

1. ** correctness gate**：形状、finite、历史 reset、单 clip/xmlswap 跟踪质量；
2. **training cost gate**：单步耗时、吞吐、memory，用于判断是否标记 `trainable`。

---

### P1-7：“每个 tracker 都封装”的范围需要重新定义

如果“每个 tracker”指已经跑过视频的 26 个 checkpoint/variant，成本会非常高，而且大量是重复变体，不利于快速回答核心问题：**哪个 tracker 架构最值得接入 harness 训练？**

建议第一阶段只封装 8 个代表性架构：

1. PinTracker-S
2. SONIC original
3. ProtoMotions
4. ScaleBFM-M
5. HEFT
6. Humanoid-GPT Transformer216
7. GRIT
8. MimicLite

同族变体通过 checkpoint/config 切换复用 adapter，而不是每个 variant 写一个新文件。

---

## 3. 建议的 interface v0.2 草案

```python
@dataclass
class HarnessActionSpec:
    joint_names: tuple[str, ...]
    default_joint_pos: torch.Tensor  # (29,), harness/library joint order
    action_scale: torch.Tensor       # (29,), harness/library joint order

@dataclass
class ReferenceSpec:
    offsets: tuple[int, ...]         # 50fps library frame offsets
    clamp_tail: bool = True

class MotionTrackerAdapter:
    name: str
    ref_spec: ReferenceSpec
    proprio_history_len: int = 1
    trainable: bool = False

    def __init__(
        self,
        checkpoint: str | None,
        device: str,
        num_envs: int,
        action_spec: HarnessActionSpec,
    ):
        ...

    def reset(self, env_ids: torch.Tensor, rb: int | None = None):
        """Mark per-env adapter state invalid/empty.

        Stateful adapters should lazily bootstrap from the first post-reset
        observation inside act(), unless the interface is extended to pass
        reset observations here.
        """

    def act(self, entity, window: RawRefWindow, rb: int) -> torch.Tensor:
        """Return canonical normalized action a, shape (n,29).

        Harness will execute:
            pd_target = action_spec.default_joint_pos + action_spec.action_scale * a
        """
```

Adapter 内部统一职责：

```text
tracker-native output
  -> tracker-native absolute q_des (rad, tracker joint order)
  -> harness/library joint order
  -> canonical normalized action:
       a = (q_des - harness_default_q) / harness_action_scale
```

---

## 4. 修订后的验收建议

每个 adapter 至少分四关：

### 4.1 静态 contract test

- `act()` 输出 shape `(n,29)`；
- dtype/device 正确；
- 全部 finite；
- reset 后首批历史不含上一 episode 泄漏；
- 用构造的 static reference + static entity 检查输出不爆炸。

### 4.2 动作语义 test

构造简单场景验证：

- 当 tracker 输出等于 tracker default pose 时，最终 harness PD target 是否等于预期；
- 单关节扰动是否映射到正确 harness joint；
- 关节顺序 permutation 是否逐名字验证。

### 4.3 单 clip/xmlswap 跟踪质量

沿用指南里的 front_kick / roundhouse 门禁，但必须先保证动作语义 test 通过，否则分数没有诊断意义。

### 4.4 性能分级

记录：

- 单 `act()` 平均耗时；
- 1024 envs 下估算吞吐；
- 显存占用；
- 结论标记：`trainable` / `eval-only`。

---

## 5. 建议修改 `TRACKER_ADAPTER_GUIDE.md` 的最小清单

1. 把所有“返回 PD 位置目标”改成“返回 harness canonical normalized action”。
2. 在接口里加入 `HarnessActionSpec` 并说明由 `GraphHarness` 构造时传入。
3. 明确 lazy history bootstrap 或修改 reset 接口。
4. 删除/弱化“不能超过 GenCoord 2x”的硬门禁，改为 trainable 分级标准。
5. 把第一阶段目标改成 8 个代表 tracker 架构，而非 26 个 checkpoint variants。
6. 增加动作语义 test，优先级放在 xmlswap 前。
7. 对每个 tracker 的 adapter 表中增加：
   - tracker-native output semantics；
   - tracker joint order source；
   - tracker default pose source；
   - tracker action scale source；
   - 是否 trainable。

---

## 6. 最终建议

不要直接按当前 guide 批量开工。先完成 interface v0.2 修订，并用 PinTracker-S 做第一个端到端样板：

- PinTracker-S 输入/输出语义清楚；
- 权重和作者代码完整；
- 之前已在本地 mjlab evaluator 跑通 padded clips；
- 最适合验证 action normalization、history bootstrap、joint permutation 这三个关键机制。

PinTracker-S 若能在 harness 内通过 contract test + xmlswap + 高动态四连，再按同一模板推广到 SONIC/GRIT/HEFT 等，会安全得多。
