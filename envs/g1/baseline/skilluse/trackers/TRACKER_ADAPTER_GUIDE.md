# Tracker 封装指南——如何把任意 tracker 接入 Combat Harness

> 读者:负责封装各 tracker 的 Agent。
> 前置:已读 `SCOUT_REPORT.md`(候选排序+接口事实)和 `../TRACKER_INTERFACE_DESIGN.md`(设计决策)。
> 目标:每个 tracker 写一个适配器文件,实现 `MotionTrackerAdapter` 接口,即可被 Harness 直接使用。
> 接口实现已完成并零回归验证(GenCoord diff=0.0),本文是逐 tracker 的实施手册。

## 0. 速览:你要做什么

```
对每个 tracker(按 §6 顺序):
  1. 在 harnessv1/ 新建 <name>_adapter.py(照抄 gencoord_adapter.py 结构)
  2. 实现三件套:ref_spec 声明 / reset() / act()
  3. register_tracker 注册
  4. 跑 §5 验收三关:静态 smoke → 单 clip xmlswap 跟踪质量 → 高动态踢腿
  5. 在本文件 §7 登记表里记录结果
不需要改 graph_harness.py 的任何代码——接口已冻结。
```

## 1. 接口契约(harnessv1/tracker_base.py)

### 1.1 Harness 提供什么

每个 50Hz 控制步、对每台机器人分别调用一次:

```python
window = graph_lib.build_raw_ref_window(motion_id, frame_id, rb, adapter.ref_spec)
actions = adapter.act(entity, window, rb)   # → (n_envs, 29) torch.Tensor, CUDA
```

- `entity`: mjlab entity 句柄(`env.scene['robot_a'|'robot_b']`)。本体观测从这里取,
  常用字段:`entity.data.root_link_pos_w / root_link_quat_w / root_link_lin_vel_w /
  root_link_ang_vel_w / joint_pos / joint_vel / body_link_pos_w` 等,全部 (n, ·) CUDA 批量。
  参考 `gencoord_tracker.py::gencoord_rep_state` 的取法。
- `rb`: 0=robot_a, 1=robot_b。若你的历史缓冲按机器人分开,用它索引。
- 返回:`(n, 29)` PD 位置目标,**harness 关节顺序**(=库 npz 的 joint_names 顺序)。
  会直接拼进 `env.step`,无需也不许再做缩放以外的变换。

### 1.2 RawRefWindow(原料)

```python
window.frames: dict,库原始世界系数据,键:
  'body_pos_w'      (n, W, NB, 3)   关键 body 世界位置,body 0 = 骨盆
  'body_quat_w'     (n, W, NB, 4)   wxyz 四元数
  'body_lin_vel_w'  (n, W, NB, 3)
  'body_ang_vel_w'  (n, W, NB, 3)
  'joint_pos'       (n, W, 29)      库关节顺序
  'joint_vel'       (n, W, 29)
  W = len(ref_spec.offsets),按 offsets 顺序排列
window.anchor_yaw:  (n,)     锚定偏航
window.anchor_xy:   (n, 2)   锚定 xy 偏移
```

**锚定变换**:绝大多数 tracker 的参考特征应该在"锚系"表达(参考动作随机器人当前位置/朝向
重定,这是 harness 的战斗机制——动作是相对执行的,不是世界绝对位置重播)。
你的 act() 第一行通常是:

```python
ref = self.anchored_frames(window)   # 世界系原料 → 锚系(与 harness 内部完全同数学)
```

如果你的 tracker 需要世界系原料做别的变换,直接用 `window.frames` + `window.anchor_*` 自行处理。

### 1.3 ReferenceSpec(声明参考窗)

```python
ref_spec = ReferenceSpec(offsets=(0, 5, 10, ..., 45))   # 相对当前帧的整数偏移,50fps 库帧
```

- 正数=未来,负数=过去,0=当前帧。帧单位:库是 50fps,所以 0.1s = 5 帧。
- **非均匀/含过去的窗直接写偏移列表**,例:
  - GRIT `0,.04,.06,.10,.14,.16,.20,.24,.26s` → `(0,2,3,5,7,8,10,12,13)`
  - HEFT `-0.32..+0.12s` 13 帧 → `(-16,...+6)` 按论文/adapter 的精确时刻换算
  - MimicLite `-0.16..+.08s` 8 帧 → `(-8,-4,-2,0,1,2,3,4)`
  - ProtoMotions `.02,.04,.08,.16s` → `(1,2,4,8)`
- ⚠️ **秒→帧换算用四舍五入,并在注释里写明换算依据**(源文档给的是秒)。
- 越界钳位:harness 自动把越界索引钳到 [0, clip末帧]。过去帧越界=重复第0帧,
  未来帧越界=重复末帧(padding 区是真实延续帧,语义安全)。
- ⚠️ **SCOUT_REPORT §3.1 的帧数/间隔必须以各仓库 adapter parity 证据为准**,
  论文叙述和实际 adapter 常有出入(如 SONIC low-latency 4帧 vs 10-sample 口径差异)。

### 1.4 reset()

```python
def reset(self, env_ids: torch.Tensor, rb: int | None = None):
```

harness 在 episode reset/随机状态初始化后调用。若你的 tracker 需要多步历史
(proprio_history_len > 1),在这里把这些 env 的历史缓冲清零/重填。
单帧 tracker(GenCoord)直接空实现。rb=None 表示两台都复位。

**历史缓冲管理建议模式**:

```python
def __init__(self, ...):
    if self.proprio_history_len > 1:
        self.hist = torch.zeros(2, num_envs, self.proprio_history_len, HIST_DIM, device=device)
        self.hist_len = torch.zeros(2, num_envs, dtype=torch.long, device=device)
# act() 里:写入当前帧 → roll 或环形索引;reset() 里 hist[:, env_ids] = 0
```

### 1.5 性能硬要求

- act() 必须纯 GPU 批量推理:**禁止 .item()/.cpu()/python 循环逐 env**
- 参考基线:GenCoord 在 1024 envs 下 PPO 迭代 ~1.3s/update;你的适配器单步耗时
  不能超过其 2 倍,否则训练成本爆炸。验收时实测。
- 权重若是 ONNX:转 torch(用 onnx2torch 或手写结构+权重搬运,参考
  gencoord_tracker.py 的纯 torch 移植先例)。**禁止在 harness 进程里 import onnxruntime
  CUDA 提供方之外的依赖**;更禁止引入第二个仿真环境。

## 2. 模板:照抄这个结构

```python
# pintracker_adapter.py
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker

@register_tracker
class PinTrackerAdapter(MotionTrackerAdapter):
    name = 'pintracker'
    ref_spec = ReferenceSpec(offsets=(1,2,3,4,5,6,7,8,9,10))  # 未来 t+1..t+10(按实际 parity)
    proprio_history_len = 10

    def __init__(self, checkpoint, device, num_envs):
        super().__init__(checkpoint, device, num_envs)
        # 1. 加载权重/构建网络
        # 2. 预计算关节顺序置换索引:库顺序 → tracker 顺序(按名字匹配,构造时算一次)
        # 3. 历史缓冲(proprio_history_len>1 时)

    def reset(self, env_ids, rb=None):
        # 清历史
        pass

    def act(self, entity, window, rb):
        ref = self.anchored_frames(window)
        # 1. 参考窗原料 → tracker 的 goal/command 格式(锚定/坐标系/归一化)
        # 2. entity → tracker 的 proprio 格式(+历史拼接)
        # 3. 前向推理
        # 4. 输出后处理:residual→绝对目标 / action scale / 关节逆置换 → (n,29)
        return actions
```

关节顺序映射的可靠做法:

```python
LIB_JOINTS = [...]  # 从任一库 npz 的 joint_names 读,harness 常量
TRACKER_JOINTS = [...]  # 从 checkpoint metadata/policy.json 读
perm = torch.tensor([TRACKER_JOINTS.index(j) for j in LIB_JOINTS])  # 库→tracker
inv_perm = torch.argsort(perm)  # 输出时 tracker→库
```

**千万不要假设顺序一致**——每个 tracker 的关节顺序都要从它的 metadata 实证。

## 3. 调试与验收

### 3.1 静态 smoke(几分钟)

```python
# 在 harnessv1/ 下
h = GraphHarness(num_envs=4, device='cuda:0', tracker='<your_name>', lib=AMASS_RF)
h.reset(); h.reset_macro()
for _ in range(5): h.macro_step(torch.randint(0,656,(4,),device='cuda:0'), ...)
# 不崩、输出 finite、形状 (n,29) 即过
```

### 3.2 单 clip xmlswap 跟踪质量(接入门禁)

用 `trackers/supermimic/validate_gencoord_harness.py` 和
`../../learn/reproduce/robostriker` 或 harnessv1 的 render_motion_tracking_xmlswap 同协议:
tracker 在 harness XML 动力学下跟踪参考动作,逐 clip 出 norm_return。

- 门禁参照:front_kick 0.864 / roundhouse 0.686(GenCoord 复现基线)
- 退化不超过 0.05 算通过;不达标记录原因(接口错/动力学敏感/权重问题)

### 3.3 高动态踢腿终判(最终标准)

roundhouse / crescent_kick / spinning_back_kick / back_kick 四个 clip 的本地实测
跟踪质量。这是唯一最终判据,外部榜单 completion 只是先验(SCOUT_REPORT §7-5)。

### 3.4 harness 内对比实验(可选但有价值)

同种子短训(200 updates smoke scale)对比 GenCoord baseline 的 reward 曲线形态,
或在评估协议下替换 tracker 对比 meta 表现。

## 4. 物料与证据位置

```
权重:        /data1/dev/tracker_scout/materials/  (~20GiB,逐文件 SHA 在
             /data1/dev/tracker_scout/evidence/materials_complete_manifest.json)
接口证据:    /data1/dev/tracker_scout/repos/MotionChallenge-*/  各模型的
             adapter.py / tensor_adapter.py / provenance.json / runtime.mjwarp.json
             ← 参考窗规格/输入维度/关节顺序的最可靠来源,优于论文
分组清单:    trackers/MATERIALS.md
候选详情:    trackers/<name>/PROFILE.md
```

## 5. 接入顺序与逐候选要点(沿用 SCOUT_REPORT §5)

| 序 | tracker | ref 窗声明(帧@50fps) | 输入特征 | 关键坑 |
|---|---|---|---|---|
| 1 | PinTracker-S | 未来 t+1..t+10 → `(1..10)` | hist (B,10,93) + goal (B,670) | mjlab 原生最接近,第一优先;proprio 要 10 步历史 |
| 2 | SONIC original | 10 samples,spacing 以 adapter parity 为准 | encoder/decoder 两段 | 不要先碰 low-latency/v1.1 变体 |
| 3 | ProtoMotions | `(1,2,4,8)` | 8 个结构化输入 | 输出含 stiffness/damping——**降级为固定增益**,只取 position target |
| 4 | ScaleBFM-M | 多 buffer 结构化 | FK reference features | 最复杂,直接移植 MotionChallenge adapter 不重写 |
| 5 | HEFT | 13 帧含过去 `(-16..+6)` | 单 policy 1729d | 过去帧越界钳位语义要验证 |
| 6 | Humanoid-GPT | Transformer `[B,16,136]` | 序列输入 | 外部最强但稳定性存疑 |
| 7 | GRIT | `(0,2,3,5,7,8,10,12,13)` | ref_ctx (B,9,70) + proprio 990 | 非均匀窗 |
| 8 | MimicLite | `(-8,-4,-2,0,1,2,3,4)` | policy 535 + command 304 | small-policy 对照 |

每接一个就跑 §3 验收。**前两批若出现明显优胜者,后面的可以只选 1-2 个做对照。**

## 6. 常见坑(血泪清单)

1. **关节顺序**:不要假设,从 metadata 实证。Gen1 错误曾浪费一整天。
2. **四元数顺序**:harness/库统一 wxyz;部分 tracker 用 xyzw——逐字段核对。
3. **residual vs 绝对输出**:多数 tracker 输出相对默认姿态的残差,要加回 default pose
   (从它自己的 policy.json 读,不要用我们的)。
4. **action scale/clip**:逐 tracker 不同,从 checkpoint metadata 读。
5. **锚定变换漏做/双做**:参考特征必须在锚系;但若 tracker 内部还做自己的根相对化,
   那是独立的另一层变换,不冲突——两层都要。
6. **历史缓冲污染**:reset 不清历史 = 跨 episode 泄漏,训练会出诡异现象。
7. **50Hz 假设**:库是 50fps;tracker 若原生 30/60Hz 训练,参考窗偏移要按它的
   原生控制频率语义换算后,再映射到 50fps 库帧(写清换算注释)。
8. **23-DoF(GMT)**:输出 23 维,适配器内部补手腕 6 关节为默认姿态,对外仍 (n,29)。

## 7. 接入登记表(完成后填写)

| tracker | smoke | xmlswap 质量 | 高动态四连 | 单步耗时vs gencoord | 结论 |
|---|---|---|---|---|---|
| gencoord(参照) | ✓ | front_kick 0.864/roundhouse 0.686 | 已过 | 1.0x | 现役基线 |
| pintracker | | | | | |
| sonic | | | | | |
| protomotions | | | | | |
| scalebfm | | | | | |
| heft | | | | | |
| humanoid_gpt | | | | | |
| grit | | | | | |
| mimiclite | | | | | |
