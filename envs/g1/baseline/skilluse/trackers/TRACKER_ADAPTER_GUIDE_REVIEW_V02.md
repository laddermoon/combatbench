# Tracker 接口 v0.2 二审意见

> 审阅对象：`trackers/TRACKER_ADAPTER_GUIDE.md` v0.2、`harnessv1/tracker_base.py`、`harnessv1/graph_harness.py`、`TRACKER_INTERFACE_DESIGN.md`
>
> 结论：**v0.2 已正确解决上一轮最核心的动作语义问题，GenCoord 单帧路径在当前工作区可跑通；但仍不能直接进入批量封装。** 目前还有 3 个实施级 blocker（history indexing、adapter 同目录 import、body 原料语义）和若干文档/接口一致性问题。

## 0. 已验证通过的部分

以下是在当前工作区实证通过的：

1. `scan_tracker_adapters()` 能扫描到 `trackers/supermimic/adapter.py` 并注册 `gencoord`。
2. `GraphHarness(tracker='gencoord', lib=frame_library_amass_rf)` 可构造。
3. `reset() / reset_macro() / macro_step()` 可跑通。
4. `action_spec.action_scale.shape == (29,)`，`default_joint_pos.shape == (29,)`。
5. 当前 G1 上三者 joint order 相同：
   `entity.data joint order == action target order == library joint order`。
6. `action_scale` 确实是逐关节非均匀值，v0.2 强调这一点是正确的。

因此，问题不是方向错误，而是 v0.2 实现/文档还有若干会在第一批 stateful tracker 上立刻暴露的坑。

---

## 1. P0：`hist_push()` 索引进程错误，所有历史 tracker 都会崩

位置：`harnessv1/tracker_base.py` 当前实现：

```python
h[valid] = torch.roll(h[valid], -1, dims=1)
h[valid, :, -1] = obs_frame[valid]
```

其中 `h` 形状是 `(n, H, D)`：

- `h[valid, :, -1]` 的形状是 `(n_valid, H)`
- `obs_frame[valid]` 的形状是 `(n_valid, D)`

两者形状不匹配。实际最小复现结果：

```text
RuntimeError: shape mismatch: value tensor of shape [4, 5]
cannot be broadcast to indexing result of shape [4, 3]
```

这意味着 PinTracker、SONIC、GRIT、Humanoid-GPT 等所有需要 proprio history 的 adapter 都无法使用基类历史机制。

### 建议修复

最小修复：

```python
h[valid, -1, :] = obs_frame[valid]
```

更稳妥、可读性更好的写法：

```python
if valid.any():
    hv = torch.roll(h[valid], -1, dims=1)
    hv[:, -1] = obs_frame[valid]
    h[valid] = hv
```

### 验收要求

必须加一个无仿真依赖的单元 smoke：

```python
t._init_history(hist_dim)
h1 = t.hist_push(0, obs0)
assert h1.shape == (n, H, hist_dim)
assert torch.allclose(h1[:, 0], obs0)  # lazy bootstrap 首帧复制
h2 = t.hist_push(0, obs1)
assert torch.allclose(h2[:, -1], obs1)
assert torch.allclose(h2[:, -2], obs0)
```

---

## 2. P0：`scan_tracker_adapters()` 不能支持“同目录普通 import”

指南要求封装代码放在 `trackers/<name>/`，并说：

> tracker 相关的辅助模块也放在你自己的目录，随 adapter.py 一起被 importlib 装载（同目录普通 import 即可）。

但当前实现使用：

```python
spec = importlib.util.spec_from_file_location(modname, adp)
spec.loader.exec_module(mod)
```

这种方式**不会**把 `trackers/<name>/` 加入 `sys.path`。因此如果：

```text
trackers/pintracker/
├── adapter.py
└── pintracker_features.py
```

并且 `adapter.py` 中写：

```python
import pintracker_features
```

实际会报：

```text
ModuleNotFoundError: No module named 'pintracker_features'
```

我用 `/tmp` 最小复现验证过这一点。

### 建议修复

在装载时临时加入 adapter 所在目录：

```python
sys.path.insert(0, str(adp.parent))
try:
    spec.loader.exec_module(mod)
finally:
    sys.path.remove(str(adp.parent))
```

注意：如果多个 tracker 都有 `utils.py` 这类同名 helper，可能产生 `sys.modules` 冲突。更稳的长期方案是把每个 tracker 目录作为 package 加载，或强制 helper 文件带 tracker 前缀。

无论选哪种方案，指南必须改成真实可执行的 import 规则。

---

## 3. P0/P1：`RawRefWindow` 不是全量 body，且缺少 `body_names` 元数据

指南 v0.2 声称原料携带“body+joint 全量运动学”，但实际不是。

`MotionGraphLibrary` 初始化 MotionLibrary 时固定传入 `TRACKED_BODIES`，当前只有 14 个 body：

```python
('pelvis',
 'left_hip_roll_link', 'left_knee_link', 'left_ankle_roll_link',
 'right_hip_roll_link', 'right_knee_link', 'right_ankle_roll_link',
 'torso_link',
 'left_shoulder_roll_link', 'left_elbow_link', 'left_wrist_yaw_link',
 'right_shoulder_roll_link', 'right_elbow_link', 'right_wrist_yaw_link')
```

同时，`RawRefWindow` 只有 tensor，没有告诉 adapter：

- `NB` 维有哪些 body；
- body 的顺序是什么；
- 数据是 link origin 还是 body COM；
- 线速度/角速度 semantics 是什么。

这会让 adapter 只能硬编码甚至猜 body index，违背“按 metadata 实证”的原则。

### 至少必须做

把 body 元数据加入接口，例如：

```python
@dataclass
class RawRefWindow:
    frames: dict[str, torch.Tensor]
    body_names: tuple[str, ...]
    anchor_yaw: torch.Tensor
    anchor_xy: torch.Tensor
```

或者放入更通用的 interface spec。

同时文档必须改成：

> 当前原料提供固定 14 个 tracked bodies，顺序见 `window.body_names`

不要再说“全量 body”。

### 更通用的版本

让 adapter 声明：

```python
required_body_names: tuple[str, ...]
```

harness 在构造/装载时检查：

```python
missing = set(adapter.required_body_names) - set(window.body_names)
if missing:
    raise ValueError(...)
```

如果希望真正支持任意 tracker，MotionLibrary 的 body 集合不能永远硬编码为当前 `TRACKED_BODIES`。可以考虑：

1. adapter 声明所需 body，harness 取 union；
2. 或提供 full-body 库构建选项；
3. 或明确要求 adapter 用 root+joint 自行 FK，并提供统一 FK 工具。

---

## 4. P1：`TRACKER_INTERFACE_DESIGN.md` 仍是旧 v0.1，和 v0.2 指南冲突

`TRACKER_ADAPTER_GUIDE.md` 开头要求读者先读 `../TRACKER_INTERFACE_DESIGN.md`，但后者仍写着 v0.1 状态，并保留旧语义：

```python
actions[:, rb] = gencoord.act(...)  # → (n, 29) PD 目标
```

这与 v0.2 的核心契约“返回 canonical normalized action”直接冲突。

### 建议

二选一：

1. 把 `TRACKER_INTERFACE_DESIGN.md` 更新到 v0.2；
2. 或在文件开头明确标注：

```text
本文已被 v0.2 取代，仅保留历史设计讨论。
动作语义和接口定义以 TRACKER_ADAPTER_GUIDE.md / harnessv1/tracker_base.py 为准。
```

---

## 5. P1：当前 git HEAD 不是可复现状态

当前工作区里 `tracker_base.py` 和 `graph_harness.py` 仍有未提交修改。更严重的是，当前 HEAD 中：

- `gencoord_adapter.py` 已被移动到 `trackers/supermimic/adapter.py`
- 但 `graph_harness.py` 仍 import 旧路径 `gencoord_adapter`
- `scan_tracker_adapters()` 的关键修改还在工作区未提交

因此当前 HEAD 本身是坏状态；只有这份工作区能跑。

### 建议

先提交一个专门 fix commit，至少包含：

- `graph_harness.py` 不再 import 旧 `gencoord_adapter`
- `tracker_base.py` 的扫描注册机制
- `hist_push()` bug fix
- adapter 同目录 import fix

否则后续 adapter 开发者 checkout 仓库后会从一个不可运行状态开始。

---

## 6. P1/P2：ENTITY 顺序概念仍然不够严谨

v0.2 文档把 `joint_names_entity` 同时描述为：

1. `env.step` action target 顺序；
2. `entity.data.joint_pos` 的顺序。

当前 G1 上它们确实相同，我实测为 `True`。但概念上这是两个不同顺序：

- action target order：action term 的 target 顺序；
- entity data order：`entity.data.joint_pos` 的存储顺序。

如果未来 actuator 配置、joint subset、23DoF 变体或 action remap 改变，两者可能不同。

### 建议

至少加一个构造时断言：

```python
assert tuple(ent.joint_names) == action_spec.joint_names_entity
```

或者更明确地把 spec 拆成：

```python
joint_names_action_target
joint_names_entity_data
joint_names_library
```

当前 G1 不变，但接口语义会更准确。

---

## 7. P1：fixed-PD 限制不只是 ProtoMotions 的问题

指南目前主要把 stiffness/damping 问题写在 ProtoMotions 上，但实际上多个 tracker 都有自己训练时使用的 PD/impedance 参数。例如 SONIC/ScaleBFM 的 MotionChallenge adapter 都会携带或输出 per-joint stiffness/damping。

当前 Combat Harness 使用固定 mjlab G1 PD 参数。`to_canonical()` 可以解决：

```text
tracker-native q_des → harness canonical normalized action
```

但不能解决：

```text
tracker-native kp/kd/impedance → harness fixed PD
```

因此所有接入后的 tracker 严格来说都是：

> 在 CombatBench fixed-PD 执行动力学下的 tracker 版本

而不是作者原环境的完全等价版本。

### 建议

在指南中单独增加一节“执行动力学差异”：

- 明确 harness 固定 PD 是 benchmark 条件；
- 每个 adapter 登记表记录作者原始 kp/kd 是否与 harness 一致；
- 若差异大，xmlswap 退化不能归因于 tracker 权重本身；
- 若未来要精确比较，需要 environment 支持 per-tracker actuator config 或可变 PD。

---

## 8. P2：若干小的不一致/残留

### 8.1 指南开头和 §5 的范围表述冲突

开头仍写：

> 范围收缩为 8 个代表架构

但 §5 又强调接口面向任意 tracker、候选表不是范围限制。

建议改成：

> 接口不限定候选范围；工程上建议先用 8 个代表架构验证。

### 8.2 `ReferenceSpec.clamp_tail` 没有被实现

`build_raw_ref_window()` 当前总是 clamp，`clamp_tail=False` 没有效果。要么实现，要么删除该字段，避免虚假声明。

### 8.3 `HarnessActionSpec` 提取依赖私有字段

当前使用 `term._target_names` / `term._scale`。在现有 mjlab 版本能工作，但更稳妥的是使用公开属性：

```python
term.target_names
term.scale
term.offset
```

尤其 `offset` 应直接从 action term 取，而不是手工从 entity default 重排一遍。当前结果正确，但直接取更贴近真实语义。

### 8.4 `torch.roll` 每步分配

`hist_push()` 每步 roll 会产生额外 tensor 分配。正确性优先，性能后续可优化为环形缓冲。不是 blocker。

---

## 9. 建议的下一步顺序

在进入批量封装前，建议按这个顺序处理：

1. 修 `hist_push()` indexing bug，并加无仿真单元 smoke。
2. 修 adapter 同目录 import 机制。
3. 明确并暴露 `body_names`；决定固定 14 bodies 还是 adapter-declared required bodies。
4. 提交当前未提交的 scan/register/graph_harness 修改，使 HEAD 可复现。
5. 更新或标记废弃 `TRACKER_INTERFACE_DESIGN.md`。
6. 再用 PinTracker-S 做第一个 stateful 样板。

完成 1-3 后，接口基本可以开始接 PinTracker；完成 4-5 后，其他 Agent 才能可靠复现开发环境。

