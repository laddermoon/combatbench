# Tracker 统一接入接口设计稿(历史文档)

> ⚠️ **本文已被 v0.2 取代,仅保留历史设计讨论。**
> 动作语义(canonical normalized action)与接口定义以
> `trackers/TRACKER_ADAPTER_GUIDE.md` + `harnessv1/tracker_base.py` 为准。
> 本文中"返回 (n,29) PD 位置目标"等表述是 v0.1 旧语义,不要遵循。

> 目标:每接入一个新 tracker,只需写一个适配器文件实现本接口,即可被 Harness 直接使用,
> 不改 `graph_harness.py` 的任何逻辑。依据:trackers/SCOUT_REPORT.md §3 的接口事实。
> 状态:**设计稿 v0.1,待审**——审过后才动手实现。

## 1. 现状与问题

Harness 现在消费 tracker 的方式(每个 50Hz 控制步、批量 n envs、逐机器人调用):

```python
ref = graph_lib.get_future_strided(motion_id, frame_id, rb, horizon=10, stride=5, lead=0)
actions[:, rb] = gencoord.act(env.scene[which], ref)   # → (n, 29) PD 目标
```

问题:这套调用把 GenCoord 的接口语义**写死**进了 harness——

- 参考窗 = 未来 10 帧、均匀 stride 5。但调研证明这不是通用接口:GRIT 要 9 帧非均匀
  `0,.04,.06,...,.26s`;HEFT 要 13 帧含**过去** `-0.32s..+0.12s`;MimicLite 8 帧 `-0.16..+.08s`;
  ProtoMotions 只要 4 帧未来 `.02,.04,.08,.16s`
- 每帧特征构成、坐标锚定方式逐 tracker 不同(67d/70d/93d/640d,有的根相对、有的世界系)
- 本体观测:有的要单帧,有的要 10 步历史(PinTracker hist (B,10,93)、GRIT proprio_history 990d)
- 输出:29d PD 目标为主,但 ProtoMotions 还输出 stiffness/damping;GMT 只有 23 DoF(手腕冻结)
- 关节顺序/默认姿态/action scale/clip 全部不能复用,逐 tracker 各异

## 2. 设计原则

1. **Harness 零感知**:harness 不知道也不关心 tracker 的参考窗形状、历史长度、网络结构。
   它只做两件事:喂"原料"(库原始帧 + 仿真实体),收"成品"(29d PD 目标)。
2. **原料统一、加工自治**:所有 tracker 消费同样的原料——世界系原始运动帧(npz 字段直出)
   和 mjlab entity 快照。特征工程(锚定变换/坐标系/归一化)全部在适配器内部完成。
3. **声明式参考窗**:适配器用整数帧偏移列表声明需要哪些参考帧,harness 一次性 gather,
   成本与现在完全相同(单次索引,无额外同步)。
4. **状态显式化**:历史缓冲由适配器自己持有,按 env 索引管理;harness 只在 reset 时通知。
5. **纯 torch 推理、零额外依赖**:权重格式不一(torch pt/ONNX),适配器内部统一转 torch;
   严禁引入 mjlab 之外的仿真环境依赖(参考 gencoord_tracker.py 的移植先例)。

## 3. 接口定义

```python
# tracker_base.py(新建,放 harnessv1/ 或 skilluse/tracker_iface/)
from dataclasses import dataclass
import torch

@dataclass
class ReferenceSpec:
    """适配器声明的参考窗需求。harness 据此从动作库 gather 原始帧。"""
    offsets: tuple[int, ...]   # 相对当前帧的偏移(50fps 库帧单位),可负(过去)可正(未来)
                               # 例: GenCoord = (0,5,10,...,45); HEFT = (-16,...+6); ProtoMotions = (1,2,4,8)
    clamp_tail: bool = True    # 越界帧钳到 clip 末帧(沿用 padding 语义)

@dataclass
class RawRefWindow:
    """harness gather 后交给适配器的原料。全部世界系、库原始数据、未做任何锚定变换。"""
    root_pos: torch.Tensor      # (n, W, 3)   W=len(offsets)
    root_quat: torch.Tensor     # (n, W, 4)   wxyz
    root_linvel: torch.Tensor   # (n, W, 3)
    root_angvel: torch.Tensor   # (n, W, 3)
    joint_pos: torch.Tensor     # (n, W, 29)  库关节顺序(=npz 顺序,harness 常量)
    joint_vel: torch.Tensor     # (n, W, 29)
    body_pos: torch.Tensor      # (n, W, NB, 3)  关键 body(手/脚/头/骨盆)世界位置 —— 可裁剪
    # + 重新锚定所需的锚点信息:harness 跳转时以机器人当前 xy/yaw 重定参考系,
    #   这个变换参数由 harness 随帧一起给出(见 §4 讨论点)
    anchor_xy: torch.Tensor     # (n, 2)
    anchor_yaw: torch.Tensor    # (n,)

class MotionTrackerAdapter:
    """每个 tracker 一个子类。实例在 harness 启动时构造一次,两机器人共用(批量推理)。"""

    # ---- 元信息(类属性或构造后立即可查)----
    ref_spec: ReferenceSpec
    proprio_history_len: int      # 需要的本体观测历史步数(1=单帧;PinTracker=10)
    num_output_joints: int = 29   # GMT=23 → 适配器内部补齐冻结关节,对外仍 29

    def __init__(self, checkpoint: str, device: str, lib_joint_names: list[str]):
        """加载权重、构建网络。lib_joint_names 用于适配器内部做关节顺序映射。"""

    def reset(self, env_ids: torch.Tensor):
        """harness 在 episode reset / 随机状态初始化后调用。适配器清空这些 env 的历史缓冲。"""

    def act(self, entity, ref: RawRefWindow, rb: int) -> torch.Tensor:
        """主推推断语。
        entity: mjlab entity 句柄(robot_a 或 robot_b)——适配器自取本体观测
        ref:    原始参考窗原料
        rb:     0/1(哪台机器人;适配器若分角色维护历史缓冲需要)
        返回:   (n, 29) PD 位置目标,harness 关节顺序+量纲,可直接拼进 env.step
        """
```

## 4. Harness 侧改动(一次性,此后冻结)

```
1. graph_lib 新增通用 gather:按 (motion_id, frame_id + offsets) 索引出原始帧,
   钳位语义同现有 padding;输出 RawRefWindow。一次索引完成,成本不变。
2. macro_step 内层循环:
     ref = build_raw_ref_window(rb, tracker.ref_spec)     # 替代 get_future_strided
     actions[:, rb] = tracker.act(entity, ref, rb)        # 替代 gencoord.act
3. reset/apply_random_init 末尾:tracker.reset(env_ids)
4. GraphHarness(tracker='pintracker') 等按名装载:适配器注册表
   TRACKERS = {'gencoord': GenCoordAdapter, 'pintracker': PinTrackerAdapter, ...}
```

## 5. 适配器内部职责清单(以 PinTracker-S 为例)

```
□ 参考窗原料 (n,W,·) → hist (n,10,93) + goal (n,670):坐标锚定/特征拼接/归一化
□ 本体观测:entity.data 读取 → tracker 格式的 proprio,维护 10 步循环历史
□ 关节顺序映射:库顺序 ↔ tracker 顺序(构造时按名字算一次置换索引)
□ 输出后处理:residual → 绝对 PD 目标;action scale/clip;默认姿态叠加
□ 权重加载:ONNX → torch(若需要)或直接用 checkpoint 结构
□ history 缓冲 reset 实现
```

## 6. 关键设计决策点(审的时候重点看这几个)

**D1. 锚定变换放哪一侧?** 现在的机制:锚点跳转时参考系重定到机器人当前 xy/yaw,
所有参考帧是相对该锚系表达的。两个选项——
  (a) harness 在 gather 时就完成锚定变换(输出已是锚系坐标),适配器拿到的就是相对量。
      优点:适配器简单;缺点:锚系概念泄漏进通用接口,且有的 tracker 可能要世界系原料再做自己的变换
  (b) gather 输出世界系原料 + 锚定参数(anchor_xy/anchor_yaw),变换由适配器做。
      优点:原料语义干净、最大灵活性;缺点:每个适配器都要写一遍变换(可放基类工具函数)
  **我倾向 (b) + 在基类提供 `world_to_anchor()` 工具函数**,适配器一行调用。

**D2. body_pos 要不要进原料?** 有的 tracker(SONIC/ScaleBFM)参考特征含手脚等关键 body
位置/速度,不只是 root+joint。库 npz 里有没有现成 body 字段需要确认(成本:若需 FK 重算
则每步多一次开销)。**建议:v1 接口先带 body_pos 字段,若库没有则由 build 时 FK 预计算
进库(离线成本,运行时零开销)。**

**D3. 双机器人调用合并?** 现接口逐机器人调用(两次前向)。其实两次调用在 python 层串行,
对小网络无所谓;若要省一次 kernel launch 可让 act 支持合并批。**建议保持逐机器人**,
与现状一致,简单。

**D4. 23-DoF tracker(GMT)?** 适配器内部把 29d 目标中手腕 6 关节替换为默认姿态/保持当前,
对外仍是 29d。接口层不做特殊处理。

**D5. ProtoMotions 的 stiffness/damping 额外输出?** harness 的 PD 是固定增益,吃不进
变增益。**v1 接口不支持**,这类 tracker 接入时降级为固定增益近似(或放弃)——先记录不解决。

**D6. 性能验证**:适配器 act 必须是纯 GPU 批量推理,禁止 .item()/cpu 往返。
接入验收时测 1024 envs 的单步耗时,对比 gencoord 基线(现 ~1.3s/update 量级)。

## 7. 接入流程(每个新 tracker)

```
1. 复制 adapter_template.py 重写名类
2. 按 §5 清单逐项实现(参考 gencoord_tracker.py 的成熟先例)
3. 单 clip 验收:render_motion_tracking_xmlswap 同协议,跟踪质量分达标
   (门禁:对比已知基线 front_kick 0.864/roundhouse 0.686 不退化超 0.05)
4. 注册进 TRACKERS,GraphHarness(tracker='xxx') 即可用
5. 高动态踢腿终极判据:roundhouse/crescent/spinning/back kick 本地实测
```

## 8. 推荐接入顺序(沿用调研结论)

PinTracker-S → SONIC original → ProtoMotions(correctness baseline)→ ScaleBFM-M → HEFT → HGPT
每接入一个就跑 §7-3/5 验收,数据积累后自然淘汰弱者。
