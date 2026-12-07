# CPose 作为稀疏轨迹表示的系统评估

> 评估对象：`point5/CPose.md` + `point5/cpose.py` + Humanoid21 适配实现。
> 评估问题：CPose 能否作为 SparseTrackGenerator / SparseMotionTracker 的稀疏表示。

## 0. 总结结论

**CPose 是一个有潜力的“高层姿态/规划 IR”，但按当前定义，不适合作为完整的稀疏运动追踪/生成表示。**

更准确地说：

```text
作为 combat posture / planning IR：有潜力，7.5/10
作为跨机器人姿态压缩语义：有潜力，但尚未充分验证，6/10
作为 sparse motion tracking reference：当前不足，4/10
作为 diffusion motion generator 的输出空间：当前不足，4/10
经过定向扩展后作为主稀疏表示：可以到 7-8/10
```

核心原因不是 CPose 不紧凑，而是它缺失的恰好是 tracking 最关键的维度：

1. **脚朝向/踝策略**；
2. **髋自旋/腿内部冗余**；
3. **接触与支撑语义**；
4. **速度/动态信息**；
5. **连续、无奇异、学习友好的旋转表示**；
6. **明确的 pelvis/trajectory 帧语义**。

如果目标只是“给高层规划器一个直观、低维、机器人无关的姿态接口”，CPose 已经很有价值。
如果目标是“生成多样、动态、可执行的全身轨迹”，CPose 目前瓶颈太窄。

---

## 1. CPose 当前到底是什么

CPose 的纯形状部分：

```text
4 条肢端局部向量：4 × 3 = 12
torso_pry：3
合计：15 维
```

如果带上 Location：

```text
pelvis_pry：3
pelvis_pos：3
总计最多：21 维
```

它是一个**低维、局部系、归一化、语义化**的姿态表示：

- 手 = 手球心−肩旋转中心，在 torso 系；
- 踝 = 踝心−髋旋转中心，在 pelvis 系；
- 向量长度除以 LMax，模长即伸展度；
- torso/pelvis 用 pitch-roll-yaw 表达；
- 不显式表达脚朝向、髋自旋、头部姿态。

Humanoid21 当前适配的关键事实：

- `torso_pry` 与 abdomen 三关节 1:1；
- `hip_x` 固定为 0；
- 踝关节固定为弹簧中心；
- 四肢端点用闭式 IK 解释；
- roundtrip 测试显式要求 `hip_x=0`，说明当前适配并不覆盖完整 Pose 空间。

Humanoid21 完整静态 Pose 大致是：

```text
21 qpos + 6 root = 27 维
```

当前 CPose 最多 21 维，而且因为适配先验，实际覆盖的是一个受限子流形。缺失的主要是：

```text
左右髋自旋：2 维
左右踝两自由度：4 维
```

这不是小问题，因为这些自由度直接影响：

- 脚步朝向；
- 支撑形态；
- 膝盖/脚尖方向；
- 站距与扭矩分配；
- 转身、侧移、格斗站姿；
- 接触稳定性。

---

## 2. CPose 的主要优点

### 2.1 非常紧凑、直观

相比 dense joint space 或全 keypoint pose，CPose 很低维，而且每个维度有清晰语义：

- 前后/左右/上下方向；
- 伸展程度；
- 躯干倾斜；
- pelvis 位姿。

这对高层规划非常友好，特别适合 combat posture 这种需要可读、可编辑、可组合的表示。

### 2.2 身体局部系，天然有 frame invariance

手在 torso 系、腿在 pelvis 系，避免直接依赖世界坐标。相比 P5 的世界/统一帧 landmark，CPose 更像内在姿态语言。

这对泛化有好处：

- 机器人朝哪里、站在哪里，不改变局部姿态形状；
- 高层姿态动作可以更容易跨场景复用。

### 2.3 LMax 归一化有跨形态潜力

把端点向量除以肢体最大长度，使表示不直接依赖绝对腿长/臂长。
这是比普通 keypoint Cartesian position 更机器人无关的一点。

### 2.4 方向 + 伸展度比单纯端点位置更适合规划

它不是只说“手在哪里”，而是说：

```text
手相对肩朝哪里伸、伸多长
腿相对髋朝哪里伸、伸多长
```

这对战斗、站姿、准备动作等高层语义确实直观。

### 2.5 协议/适配分离是正确架构

CPose 协议只定义语义，机械解释交给具体机器人适配器。这是对的。
问题不在于这个架构，而在于当前协议遗漏了太多影响执行的变量。

---

## 3. CPose 的核心缺陷

### 3.1 信息瓶颈：缺失自由度不是边角料，而是 tracking 关键自由度

Humanoid21 当前适配已经明确：

```text
hip_x = 0
ankle = 弹簧中心
```

这意味着 CPose 实际不能控制：

- 髋自旋；
- 脚尖方向；
- 踝关节姿态；
- 脚底朝向；
- 接触细节。

这些对普通姿态展示可能可以接受，但对 locomotion/tracking 很关键。

尤其是：

```text
脚朝向 + 接触时序 + 支撑几何
```

是决定 tracking error 和动态可行性的核心变量。

### 3.2 稀疏表示欠定，tracker 必须补全

同一个 CPose 可以对应很多 dense whole-body pose。
这本身不是致命问题，但意味着：

```text
generator 能控制的只是 CPose 覆盖的维度；
tracker prior 控制剩下所有维度。
```

如果目标是高层 sparse control，这可以接受。
但如果目标是生成多样、动态、风格丰富的全身动作，那么 generator 对以下维度没有控制权：

- 脚如何落地；
- 膝/脚尖朝向；
- 腿内部姿态；
- 踝策略；
- 支撑转换；
- 某些 style 细节。

于是生成器能控制的多样性会被限制在 endpoint/body posture 层面。

一句话：

> CPose 可以控制“姿态轮廓”，但很难控制“动力学细节”。

### 3.3 旋转使用 Euler pry，不利于学习和生成

`pry` 的表达有经典问题：

- 角度 wrap discontinuity；
- gimbal lock；
- 多分支等价；
- pitch 接近 ±π/2 时 yaw/roll 退化。

CPose 文档也明确把机械解释交给适配器，这增加了跨机器人语义不确定性。

对扩散生成器尤其不友好，因为 diffusion/flow 更喜欢连续、无跳变的表示。外部竞品普遍使用：

- quaternion；
- continuous 6D rotation representation；
- rotation matrix latent。

### 3.4 pelvis_pos / trajectory 帧语义不够明确

文档说 Location 语义由持有方约定，纯形状可省略。
这对静态姿态 IR 可以接受，但对轨迹生成不够。

训练生成器时必须知道：

- 位置在哪个帧；
- 是否相对首帧 pelvis；
- z 是否绝对高度；
- yaw 是否 canonicalized；
- 跨 chunk 怎么拼接；
- pelvis_pos 与脚接触/地面关系如何约束。

否则不同数据样本的坐标语义不一致，模型会学到错误分布。

### 3.5 缺少速度/动态信息

CPoseClip 是姿态序列，理论上 dense sampling 可以隐含速度，但这有两个问题：

1. 生成误差会被差分放大；
2. 接触切换和冲击不能仅靠位置序列稳定推断。

如果作为生成器输出空间，最好显式加入：

- pelvis linear/angular velocity；
- limb endpoint velocity；
- contact/phase；
- 或至少使用 history + future window 输入 tracker。

AnyBody 使用约 0.5 秒 history/future window，正是因为稀疏 keypoint 位置本身缺少速度信息。

### 3.6 LMax 归一化不等于可达性

`|v|<=1` 只是长度上界，不代表该方向/长度组合真实可达。真实可达域还受：

- 关节限位；
- 髋/肩几何；
- 自碰撞；
- 躯干姿态；
- 关节耦合；
- 接触约束；

影响。

因此 CPose 的合法空间是单位球/球壳附近的一片规则区域，但实际机器人可达流形更复杂。generator 很容易生成“协议合法但机器人不可达”的样本。

### 3.7 IK 分支与 temporal consistency 问题

CPose 不表达 limb 内部冗余，适配器必须选择 IK 分支。即使 CPose 连续变化，dense joint solution 也可能出现：

- 分支跳变；
- 膝/肘方向跳变；
- 局部速度不连续。

外部系统通常用前一时刻 IK solution 初始化，或显式加入 knee/elbow keypoint/swivel angle 来解决。CPose 当前没有这层机制。

---

## 4. 与外部稀疏表示竞品对比

### 4.1 BifrostUMI / HumanoidUMI：最强的直接竞品

BifrostUMI 使用五个关键点：

```text
pelvis + left/right TCP + left/right foot
```

每个关键点是 **6DoF pose**：

```text
3D translation + continuous 6D rotation
```

默认每步约：

```text
5 × 9 + 2 gripper = 47 维
```

并且：

- 未来轨迹以 receding-horizon action chunk 输出；
- 所有关键点在 query-time pelvis frame 中表达；
- 相对当前 keypoint pose 预测未来变化；
- 需要时可加入左右膝盖变成 7-keypoint；
- retargeting/IK 第一阶段优先 foot support 和 orientation consistency；
- IK 用前一帧解初始化以保持 temporal consistency。

对比 CPose：

| 维度 | CPose | BifrostUMI |
|---|---|---|
| 表示对象 | 肢端局部向量 + pelvis/torso | pelvis/手/脚关键点 6DoF pose |
| 脚朝向 | 不表达 | 表达 |
| 手朝向 | 不表达 | 表达 |
| 旋转表示 | Euler pry | continuous 6D rotation |
| 帧定义 | 局部系，但 Location 语义开放 | query-time pelvis frame，明确 |
| 时序动态 | CPoseClip 隐含 | horizon chunk 显式 |
| 膝/肘冗余 | 不表达 | 可加 knee keypoints |
| 机器人无关性 | 通过 LMax 更强 | 通过 retargeting/缩放解决 |
| 可解释性 | 很强 | 中等 |
| 适配复杂系统 | 适合姿态 IR | 更适合 executable whole-body control |

结论：

> BifrostUMI 的表示在“可执行控制”上明显强于 CPose；CPose 在“紧凑、可读、姿态语义”上更有特色。

### 4.2 HOVER：原子通道 + mask，而不是固定稀疏姿态

HOVER 不固定一种稀疏表示，而是统一多类命令：

- keypoint position tracking；
- local joint angle tracking；
- root velocity/height/orientation；
- mask 选择 active command subset。

对比 CPose：

- HOVER 更像 command algebra：任意通道可开关；
- CPose 更像固定 semantic compression。

HOVER 的优势是灵活和 atomicity；CPose 的优势是紧凑和可读。
但从 sparse tracker 角度看，HOVER 更适合作为工业界成熟接口，因为它能把缺失信息当作 mask，而不是假装不存在。

### 4.3 AnyBody：稀疏 keypoint + 时间窗 + latent motor prior

AnyBody 支持任意 keypoint subset，但关键点是：

- 每个 keypoint token 叠加约 0.5 秒 history/future；
- 用 privileged teacher 学 latent motion prior；
- keypoint encoder 对齐到这个 latent。

这给 CPose 的启示是：

> 稀疏点本身信息不够，稀疏表示必须配合时间上下文和强 motor prior。

如果只把 CPose 当每帧静态 command，而没有 temporal context/latent prior，控制能力会弱很多。

### 4.4 OmniH2O / HumanPlus / TWIST：稀疏输入能工作，但靠 tracker prior 补全

这些系统证明稀疏输入不是不能工作。头、手、少量关键点就可以驱动全身。

但它们能工作是因为：

- teacher/student tracker 很强；
- 训练数据提供 dense whole-body prior；
- sparse input 只是 control interface，不是完整 motion representation。

这对 CPose 同样成立：

> CPose 可以作为 sparse interface，但不能把它当作完整运动状态。缺失维度必须由 tracker prior 显式承担。

### 4.5 Dense tracking / BeyondMimic：高动态 tracking 的金标准仍然更密

BeyondMimic 类 motion tracking 使用 generalized positions/velocities 或目标 body poses/twists，并通过 anchor body 表达全局/局部关系。

这说明：

> 对高动态、精确 motion tracking，dense dynamic reference 仍然显著强于稀疏姿态接口。

CPose 更适合高层控制，不适合替代 dense reference 做精确动作复刻。

---

## 5. CPose 在目标系统中的适配度

针对你提出的系统：

```text
SparseTrackGenerator → SparseMotionTracker
StyleScoreModel / TrackerErrorModel 约束生成
```

CPose 的作用需要重新定位。

### 5.1 如果 CPose 是唯一 generator 输出空间

不推荐。

原因：

- generator 无法控制脚朝向/接触/髋自旋；
- 生成的动作 diversity 被限制在 endpoint/posture 层；
- TrackerErrorModel 会面对高 aleatoric uncertainty，因为同一 CPose 对应多种 dense execution；
- StyleScoreModel 很难从 CPose 判断完整 style。

### 5.2 如果 CPose 是高层控制接口，tracker 负责补全

可以接受。

这种情况下系统语义变成：

```text
generator 控制高层姿态轮廓
tracker/motor prior 控制动力学细节
```

这是一种合理分工。但要注意：

- StyleScoreModel 最好评价 tracker rollout，而不是 CPose 本身；
- TrackerErrorModel 必须输出 uncertainty；
- generator 的多样性指标不能只看 dense motion，因为 dense variation 可能主要来自 tracker prior，而非 generator。

### 5.3 如果目标是 combat posture planning

CPose 很合适。

战斗中的很多高层姿态确实可以用：

- 手伸的方向/程度；
- 腿伸的方向/程度；
- 躯干倾斜；
- pelvis 位姿；

来表达。对于这种用途，CPose 的直观性就是优势。

---

## 6. 若要把 CPose 变成可用的稀疏 tracking/generation 表示，需要怎么升级

建议不要推翻 CPose，而是分层：

```text
CPose-core：当前姿态 IR，保留紧凑直观优点
CPose-T：面向 tracking/generation 的扩展版
```

### 6.1 必改 1：旋转改成连续表示

把 `pry` 替换为：

- continuous 6D rotation，或
- quaternion + hemisphere canonicalization。

至少需要：

```text
pelvis_rot6
torso_rel_rot6
```

否则 diffusion/generator 会遇到不连续性和奇异点。

### 6.2 必改 2：明确轨迹帧语义

推荐参考 BifrostUMI：

```text
所有 future keypoints/poses 表达在 query-time pelvis frame
```

或者至少明确：

- z 是否地面绝对高度；
- yaw 是否 canonicalized；
- pelvis_pos 是否相对首帧；
- chunk 间如何拼接。

没有这个，轨迹数据无法稳定训练。

### 6.3 必改 3：加入脚朝向/接触信息

最低限度：

```text
每只脚 foot forward direction + contact flag/probability
```

更标准的是：

```text
foot_rot6 + contact
```

如果只能加一个变量，优先加脚朝向；它直接影响支撑和落地。

### 6.4 必改 4：加入 temporal/dynamic 信息

有几种选择：

- generator 输出 dense horizon chunk；
- tracker 输入 history+future window；
- CPose 每帧显式带 endpoint/pelvis velocity；
- 加 contact phase 变量。

最低要求是：SparseMotionTracker 不能只看瞬时 CPose。

### 6.5 建议加入膝/肘或 swivel 冗余变量

最少加：

```text
左右膝方向/位置或 hip_spin 角度
```

更完整可以加：

```text
left/right knee keypoint
left/right elbow keypoint
```

这会显著降低 IK 分支跳变和姿态歧义。BifrostUMI 在需要大量屈膝时使用 7-keypoint 版本，正说明这个问题真实存在。

### 6.6 加入 support/contact mask

即使只是：

```text
left_contact, right_contact ∈ {0,1} 或概率
```

也会大幅降低 tracker 推断负担。

更强的是 support mode：

```text
double / left / right / flight / unknown
```

### 6.7 保留 CPose-core 的直观肢向量

不需要放弃“方向+伸展度”。它可以作为 CPose-T 的一部分。这个设计本身是有价值的。

---

## 7. 一个可能的 CPose-T 形态

一个面向生成/追踪的每帧表示可能长这样：

```text
pelvis_pos_rel          3
pelvis_rot6             6
pelvis_linvel           3
torso_rel_rot6          6
left/right_hand_vec     6
left/right_ankle_vec    6
left/right_foot_rot6    12
left/right_contact      2
leg_swivel或knee辅助     2-6
可选 elbow/knee keypoints  0-12
```

总计大约 40-60 维/帧。

这比当前 CPose 大很多，但仍然比 dense state-action/reference 小，而且外部实践证明这种规模是 diffusion policy 可处理的。

关键不是越小越好，而是：

```text
小到去掉无关自由度
但不能小到把决定可执行性的自由度也去掉
```

当前 CPose 的问题就是“稀疏过头”。

---

## 8. 决策矩阵

| 用途 | 是否推荐当前 CPose | 判断 |
|---|---:|---|
| Combat 高层姿态/手势/架势 IR | 推荐 | 紧凑、直观、可组合 |
| 静态姿态重建/近似 IK | 可用 | 缺失自由度由先验补全 |
| 精确 dense motion replay | 不推荐 | 信息不足，非单射 |
| sparse locomotion tracking command | 暂不推荐单独使用 | 缺脚朝向/接触/动态 |
| diffusion generator 输出空间 | 暂不推荐单独使用 | Euler/帧语义/欠定问题 |
| tracker prior 强、只需高层 posture control | 可用 | tracker 补全细节 |
| 跨机器人抽象 | 有潜力但未验证 | 需要 adapter benchmark |
| whole-body manipulation | 不推荐当前版本 | 手/脚 6DoF 不足 |

---

## 9. 需要做的验证实验

在决定采用前，建议做五组实验。

### 9.1 Coverage / reconstruction test

采样大量 Humanoid21 Pose 或 mocap-like pose：

```text
Pose → CPose → infer Pose
```

测量：

- keypoint error；
- joint error；
- foot orientation error；
- pelvis/CoM error；
- contact geometry error。

特别注意 hip_x 非零和 ankle 非零样本。当前测试将它们排除了，恰恰遗漏了最重要的问题。

### 9.2 Ambiguity test

对同一 CPose，枚举/采样多个 dense Pose 预像，测量：

- foot orientation variance；
- hip spin variance；
- CoM variance；
- support polygon variance；
- tracker outcome variance。

如果这个 variance 大，TrackerErrorModel 就必须建模 uncertainty。

### 9.3 Temporal continuity test

连续 CPoseClip → cpose_to_pose，检查：

- joint velocity 是否跳变；
- IK 分支是否切换；
- foot orientation 是否突变；
- action target 是否不连续。

### 9.4 Reachability test

随机采样协议合法 CPose，统计：

- IK violation；
- joint-limit violation；
- self-collision；
- foot penetration；
- tracker rollout success。

这会告诉你“协议合法空间”和“物理可执行空间”的差距。

### 9.5 Baseline comparison

至少比较四种表示：

1. 当前 CPose；
2. P5；
3. BifrostUMI-like 5-keypoint 6DoF；
4. HOVER-like mask command。

比较指标：

- sparse tracker success；
- tracking error；
- ambiguity/outcome variance；
- generator sample feasibility；
- style preservation；
- downstream task controllability。

---

## 10. 最终建议

### 如果问题是：“CPose 有没有价值？”

有，而且价值很清晰：

> **它是一个紧凑、直观、身体局部系、跨形态潜力强的姿态规划 IR。**

尤其适合 CombatBench 这种需要高层 posture / fighting stance / action primitive 表达的场景。

### 如果问题是：“当前 CPose 能不能直接作为 SparseTrackGenerator 的稀疏轨迹表示？”

不建议。

因为它作为 tracking/generation 表示时缺失的是最关键的执行变量：

```text
脚朝向、接触、髋自旋、速度、连续旋转、明确帧语义
```

### 如果问题是：“CPose 能不能演进成一个强稀疏表示？”

可以，而且方向很明确：

> 保留“方向+伸展度”的核心思想，吸收 BifrostUMI/HOVER/AnyBody 的设计：连续旋转、pelvis-frame horizon、foot orientation/contact、temporal context、必要的关键点/冗余通道。

最推荐的路线是：

```text
CPose-core 继续作为高层姿态 IR
另起 CPose-T 作为 tracking/generation sparse command
二者保持可转换，但不要强行让 CPose-core 同时承担所有职责
```

一句话总结：

> **CPose 当前是一个很好的“姿态语言”，但还不是一个足够好的“可执行运动语言”。它可以成为稀疏表示的基础，但不能以当前形态单独承担生成-追踪闭环的接口。**
