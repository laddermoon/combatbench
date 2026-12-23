# Tracker 封装指南 v0.2——如何把任意 tracker 接入 Combat Harness

> 读者:负责封装各 tracker 的 Agent。
> 前置:已读 `SCOUT_REPORT.md` 和 `../TRACKER_INTERFACE_DESIGN.md`。
> v0.2 修订:吸收了 TRACKER_ADAPTER_GUIDE_REVIEW.md 的全部 P0/P1 意见——
> **动作语义修正为 canonical normalized action、引入 HarnessActionSpec、
> lazy history bootstrap、性能门禁改分级、接口不限候选范围(工程建议先用代表架构验证)**。
> 接口已实现并零回归验证(GenCoord diff=0.0,v0.2 重构后 smoke 通过)。

## 0. 速览:你要做什么

```
对每个 tracker(按 §5 的 8 个代表架构顺序;同族变体复用 adapter,只换 checkpoint):
  1. 在 trackers/<name>/ 你自己的目录下新建 adapter.py
     (参照样板 trackers/gencoord/adapter.py —— 研发性 toy tracker 的完整封装)
  2. 实现三件套:ref_spec 声明 / act() / 需要时重写 reset()
  3. 文件里用 @register_tracker 装饰即完成注册,无需任何额外接线——
     harness 装载 tracker 时自动扫描 trackers/*/adapter.py 触发注册
     (scan_tracker_adapters,幂等)。GraphHarness(tracker='<你的名字>') 即可用
  4. 过 §3 四级验收(顺序不能跳:contract → 动作语义 → xmlswap → 性能分级)
  5. 在 §7 登记表记录结果
不需要改 graph_harness.py 或 harnessv1/ 的任何文件——
**封装代码一律不进 harness 主目录**,全部住在 trackers/<name>/ 下。
harnessv1/ 已在 sys.path(各入口脚本保证),adapter.py 里直接
`from tracker_base import ...` / `import gencoord_tracker` 均可解析。
tracker 相关的辅助模块(特征工程/网络定义/权重搬运脚本)也放在你自己的目录,
随 adapter.py 一起被 importlib 装载(同目录普通 import 即可)。
**两条硬规则**:① adapter.py 顶层只允许轻量 import,重型依赖/权重加载必须放进
`__init__()`(scan 会导入所有 adapter,顶层重依赖会拖垮全部 tracker);② helper
文件名必须带 tracker 前缀(如 `pintracker_impl.py`),禁止 `utils.py`/`helpers.py`
这类裸通用名——Python `sys.modules` 按模块名全局去重,同名 helper 会静默串实现。
```

## 1. 接口契约(harnessv1/tracker_base.py,v0.2)

### 1.1 act() 返回值——canonical normalized action(最重要的契约)

```python
def act(self, entity, window, rb) -> torch.Tensor:   # → (n, 29)
```

返回的是 **canonical normalized action `a`**,不是弧度制 PD 目标!
harness 的 env.step 内部执行:

```python
pd_target = default_joint_pos + action_scale * a
```

**转换链**(你的 adapter 内部职责):

```
tracker-native 输出(各种格式)
  → tracker 自身的弧度制 q_des(tracker 关节顺序)
  → 按名字置换到 entity 顺序
  → a = (q_des - default_joint_pos) / action_scale     # 用 self.to_canonical(q_des)
```

⚠️ 即使 tracker 输出也是 normalized residual,**也不能直接复用**——除非它的
scale/default/顺序与 harness 完全一致(GenCoord 是唯一的这种特例,同 mjlab 训练约定,
已被零回归验证)。其余一律先还原成 q_des 再重新归一化。

### 1.2 两种关节顺序(极易混淆)

```
ENTITY 顺序:  action_spec.joint_names_entity —— act() 输出必须是这个顺序
              (权威来源 = env 动作项 target 顺序,已从 env 实证提取)
LIBRARY 顺序: action_spec.joint_names_library —— RawRefWindow 里 joint_pos/vel 的顺序
```

当前 v2 库两者恰好相同(29/29 位置一致),**但不要依赖这个巧合**——
tracker 自身顺序通常和两者都不同,置换必须按名字计算:

```python
perm = self.joint_perm(src_names, dst_names)   # 基类工具,dst[i] = src[perm[i]]
```

### 1.3 HarnessActionSpec(构造时注入,禁止硬编码)

```python
self.action_spec.joint_names_entity   # (29,) entity/target 顺序
self.action_spec.joint_names_library  # (29,) 库顺序
self.action_spec.default_joint_pos    # (29,) entity 顺序,弧度 —— 注意是逐关节实测值
self.action_spec.action_scale         # (29,) entity 顺序 —— 逐关节不同!(非均匀标量)
```

### 1.4 RawRefWindow(原料,同 v0.1)

`window.frames` 键:body_pos_w (n,W,NB,3) / body_quat_w (n,W,NB,4) wxyz /
body_lin_vel_w / body_ang_vel_w / joint_pos / joint_vel (n,W,29,**LIBRARY 顺序**),
全部库原始世界系。`window.anchor_yaw/anchor_xy` 锚定参数。

**body 原料范围(重要,不要假设"全量")**:NB 当前固定为 14 个 tracked bodies——
`window.body_names` 给出逐维名字顺序( pelvic/双腿髋膝踝/torso/双肩肘腕 ),
**按名字索引,禁止硬编码下标**。这 14 个覆盖了绝大多数 tracker 的参考特征需求
(root/四肢末端/ torso)。若你的 tracker 需要集合之外的 body(如 hand/foot 细分 link):
在适配器里声明 `required_body_names: tuple[str,...]` —— harness 装载时会校验
`set(required) - set(window.body_names)` 非空即报错;真缺货是接口扩展问题
(库构建加 body 或 full-body 选项),提出来,不要硬凑或静默降级。
绝大多数 tracker 第一行:`ref = self.anchored_frames(window)`(世界系→锚系)。

### 1.5 ReferenceSpec(声明参考窗)

整数帧偏移(50fps 库帧),可负可正可非均匀。越界自动钳位。
⚠️ 帧数/间隔**以各仓库 MotionChallenge adapter parity 证据为准**,不以论文叙述为准。
⚠️ tracker 若原生非 50Hz 训练,先按它的原生语义理解偏移,再换算到 50fps 库帧,写注释。

#### 1.5.1 MotionChallenge tensor adapter 的 virtual-stream 时间契约

对 `MotionChallengeTensorAdapter` 一族,reference/state 时间**不是原始 clip 的绝对时间**,
而是 adapter 自己维护的 tracker-local virtual stream time:每次成功 `act()` 后前进一个
50Hz 控制步;physical/tracker reset 时归零,graph jump 不归零。重复参考帧表示虚拟流中的
有效静止参考,**不表达 native MotionChallenge 的 endpoint-invalid 语义**。因此
`requested_time_s == source_time_s` 是有意设计;adapter 不得依赖 clip endpoint、motion id
或 harness 全局帧号。该时间用 float64 由整数 sample index 构造,保证相邻控制步的
future/current key 可以精确对齐。

#### 1.5.2 reference velocity schema contract

`RawRefWindow.frames['body_lin_vel_w']` 必须是 `mjlab_motion_npz_v2` 的
单 body COM 世界系线速度;adapter 不得假设它是 raw MuJoCo `cvel`、link-origin
velocity 或 whole-body COM velocity。baseline loader 会拒绝 legacy
`mjlab_motion_npz_v1`;如果 adapter 需要 link-origin velocity,必须像
`mc_tensor_adapter` 一样显式执行 body-COM → link-origin 刚体变换,并证明该变换
与 MuJoCo Jacobian 一致。

### 1.6 历史管理:lazy bootstrap(v0.2 新增,基类已实现)

```python
# __init__:self._init_history(hist_dim)         # 分配缓冲 (2,nenv,H,hist_dim)
# act():   hist = self.hist_push(rb, obs_frame)  # 返回 (n,H,hist_dim) 时间升序
# reset(): 基类默认实现已处理(标记失效)——子类有额外 hidden state 才需重写
```

**禁止零填充当真实历史**(OOD 输入)。基类的 lazy bootstrap:reset 后首次 push 时
自动用当前观测复制填满整个历史窗,此后正常滚动。reset 接口不需要首帧观测。

### 1.7 性能要求(分级制,非硬门禁)

- 纯 GPU 批量推理的铁律不变:禁止 .item()/.cpu()/逐 env python 循环
- **不再设"2x GenCoord"硬门禁**。改为两级评定:
  - `trainable`:1024 envs 训练成本可接受(参照:GenCoord ~1.3s/update 量级,2x 以内)
  - `eval-only`:超出但仍可用于对照/teacher 蒸馏/离线数据/视频评估
  - 大模型(ScaleBFM/HoloMotion/Transformer 类)预期落 eval-only,这是正常结果不是失败

## 2. 模板

```python
# trackers/pintracker_s/adapter.py
from tracker_base import MotionTrackerAdapter, RawRefWindow, ReferenceSpec, register_tracker

@register_tracker
class PinTrackerAdapter(MotionTrackerAdapter):
    name = 'pintracker'
    ref_spec = ReferenceSpec(offsets=(1,2,3,4,5,6,7,8,9,10))  # 以 adapter parity 为准
    proprio_history_len = 10

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        self._init_history(HIST_DIM)
        # 加载权重;按名字预计算 tracker→entity 置换 self.perm(用 self.joint_perm)
        # 从 checkpoint metadata 读 tracker 自己的 default/scale(还原 q_des 用)

    def act(self, entity, window, rb):
        ref = self.anchored_frames(window)
        # 1. 参考窗 → goal 格式(tracker 的特征工程)
        # 2. entity → proprio 格式;hist = self.hist_push(rb, proprio_frame)
        # 3. 前向 → tracker-native 输出
        # 4. 还原 q_des(tracker顺序) → perm 置换到 entity 顺序
        # 5. return self.to_canonical(q_des_entity)
```

## 3. 验收四级(顺序不能跳)

### 3.1 静态 contract test
形状 (n,29)/dtype/device/finite;reset 后首批历史无跨 episode 泄漏
(验证方法:reset 后连续 act 两步,检查 hist[:, :, :-1] 等于首帧复制而非零);
静态输入不爆炸。

### 3.2 动作语义 test(v0.2 新增,最高优先级)
```
□ tracker 输出恰好 = 其 default pose 时,harness 最终 pd_target 符合预期
  (即 canonical a 中对应维度 ≈ (tracker_default - harness_default)/scale)
□ 单关节扰动映射到正确的 harness joint(逐名字抽查 3-5 个关节)
□ joint_perm 用 print 核对过至少一次,不是盲信
```
**此关不过,xmlswap 分数没有诊断意义。**

### 3.3 单 clip xmlswap 跟踪质量
门禁参照 GenCoord:front_kick 0.864 / roundhouse 0.686,退化不超 0.05。

### 3.4 性能分级
记录单 act() 耗时/1024 envs 吞吐估计/显存 → 标记 trainable 或 eval-only。

## 4. 物料与证据位置

```
权重:     /data1/dev/tracker_scout/materials/(~20GiB,SHA 清单在 evidence/)
接口证据: /data1/dev/tracker_scout/repos/MotionChallenge-*/
          adapter.py / tensor_adapter.py / provenance.json —— 最可靠,优于论文
候选详情: trackers/<name>/PROFILE.md
封装样板: trackers/gencoord/ —— 标准目录形式:
  adapter.py        接口适配层(ref_spec/act/注册/checkpoint默认值声明)
  gencoord_impl.py  推理引擎(网络定义+特征工程+权重加载,纯torch自包含)
注意:checkpoint 默认值由 adapter 自己声明,harness 不感知任何具体 tracker 的路径
```

## 5. 接口的通用性承诺 + 候选参考信息

**本接口面向任意 tracker,不是为某几个候选定制的。** 判定标准只有一条:
只要一个 tracker 的适配器实现了 §1 契约(声明 ref_spec、act 返回 canonical
normalized action、正确管理历史),它就能被 harness 装载使用——不需要 harness
侧做任何改动,不需要它出现在本文档的任何列表里。SCOUT 调研覆盖的、没覆盖的、
未来新发布的 tracker,一视同仁。

接口通用性由三个设计保证:

```
1. 参考窗:任意整数帧偏移组合(过去/未来/非均匀/稀疏)都能用 ReferenceSpec 声明
2. 原料:   RawRefWindow 携带世界系 body+joint 全量运动学,不做任何预设裁剪——
           特征工程完全在适配器内,接口不限制你算什么特征
3. 历史:   基类 lazy-bootstrap 缓冲支持任意长度/任意维度的 proprio 历史;
           recurrent hidden state 等额外状态由适配器自管,reset 语义已定义
```

如果一个 tracker 的特征需求**真的超出**接口原料范围(例如需要接触力参考、
高度场地形),那说明原料需要扩展——这是接口版本演进问题,提出来,不要绕开接口
私改 harness。

### 已知候选的参考信息(仅是 SCOUT 调研的优先级提示,不是范围限制)

| tracker | ref 窗(帧@50fps,需以 parity 实证) | 输出语义(需实证) | 关键坑 |
|---|---|---|---|
| PinTracker-S | `(1..10)` | residual,29d | 推荐第一样板:验证 normalization/bootstrap/perm 三机制 |
| SONIC original | 10 samples,parity 为准 | [1,29] | encoder/decoder 两段;同族变体复用 adapter |
| ProtoMotions | `(1,2,4,8)` | joint targets+stiffness+damping | **变增益降级**:只取 position target |
| ScaleBFM-M | 多 buffer 结构化 | 29 target+raw | 直接移植 MC adapter |
| HEFT | 13 帧 `(-16..+6)` | [1,29] | 过去帧越界钳位语义验证 |
| Humanoid-GPT | Transformer [B,16,136] | [B,29] | 序列历史用 _init_history |
| GRIT | `(0,2,3,5,7,8,10,12,13)` | [B,29] | 非均匀窗+990d proprio |
| MimicLite | `(-8,-4,-2,0,1,2,3,4)` | [29] | small-policy 对照 |
| GMT | 23-DoF,obs 2154d | 23(手腕冻结) | 补齐方式见 §6-8 |
| 其他/未来任意 tracker | 按各自 parity 实证 | 按各自 metadata | 接口不变 |

注:表内"推荐第一样板"等只是工程顺序建议。你可以用任何 tracker 做第一个——
验收标准(§3)对每个 tracker 完全相同。

## 5.5 执行动力学差异(所有 tracker 共有的系统性偏移)

harness 使用**固定 mjlab G1 PD 参数**——这是 benchmark 条件,不是 bug。
但多数 tracker 在原环境训练时携带自己的 kp/kd/impedance 设定(SONIC/ScaleBFM/
ProtoMotions 都有)。`to_canonical()` 解决的是动作量纲转换,**不能**解决:

```
tracker-native kp/kd → harness fixed PD   (动力学层面不可转换)
```

因此严格说,每个接入的 tracker 都是"CombatBench fixed-PD 执行动力学下的版本",
不是作者原环境的完全等价版。后果与对策:

```
□ xmlswap 退化不能全部归因于 tracker 权重/接口错误——动力学失配是系统性成分
□ 登记表增加一行:作者原始 PD 设定与 harness 差异程度(若 metadata 可得)
□ 跨 tracker 比较仍然公平(同一固定动力学)——这正是 benchmark 的意义
□ 若未来需要精确复现作者环境,需要 env 支持 per-tracker actuator config(接口演进项)
```

## 6. 常见坑(血泪清单)

1. **动作语义**:返回 canonical normalized action,不是弧度目标(v0.2 第一要务)
2. **scale 非均匀**:harness 的 action_scale 逐关节不同(实测 0.35~0.55 不等),
   不能用标量近似
3. **关节顺序**:entity/library/tracker 三种顺序,全部按名字置换,禁止假设
4. **四元数 wxyz**:harness/库统一 wxyz;tracker 若 xyzw 逐字段核对
5. **residual→absolute**:用 tracker 自己的 default(policy.json),不用我们的
6. **锚定变换漏做/双做**:harness 锚系变换与 tracker 内部根相对化是两层,都要
7. **历史污染**:用基类 lazy bootstrap;自管 hidden state 的 reset 必须调 super()
8. **23-DoF 补齐(GMT)**:canonical 语义下补 0 = default pose,正是所要;
   但前提是先完成 normalized 转换,顺序不能反
9. **50Hz 假设**:tracker 原生控制频率不同时,参考窗偏移先按原生语义再换算

## 7. 接入登记表(开放式——每完成一个就加一行,不限于表中预设)

| tracker | contract | 动作语义 | xmlswap | 高动态四连 | 性能分级 | 结论 |
|---|---|---|---|---|---|---|
| gencoord(参照) | ✓ | ✓(同约定特例) | 0.864/0.686 | 已过 | trainable | 现役基线 |
| 27 个已注册标准件 | ✓ contract smoke | 待逐个做语义抽查 | 待补 | 待补 | 暂按 eval-only/未分级 | 见 `TRACKER_ADAPTERS_STATUS.md` |
| (在此追加) | | | | | | |
