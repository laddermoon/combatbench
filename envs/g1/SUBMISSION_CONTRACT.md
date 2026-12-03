# CombatBench G1 提交契约 v1（草案）

> 本文件定义参赛者向平台提交对抗策略的**唯一合法格式**。
> 设计原则：契约能窄则窄；凡是本文件未明确允许的，一律视为不支持。
>
> 格式：**批量版 PolicyBlueprint**。选择理由：G1 观测契约
> （`G1_OBSERVATION_V1.md`，frozen）明确**环境不做 history stacking**，
> 记忆/状态必须由策略侧维护；而无状态模型格式无法表达策略侧状态。
> 本契约复用 `envs/framework/policy.py` 的 blueprint 装载机制
> （`cls` + `config` + `${DIR}`），但**接口是全新的批量推理协议**，
> 与内部单 env `Policy.act()` 无关，不要混用。

## 1. 提交物结构

```
submission.zip
├── policy.yaml       # PolicyBlueprint：cls + config（唯一入口）
├── *.py / *.pt / …   # 源代码、权重与其他资产（任意布局）
```

- `policy.yaml` 示例：

```yaml
version: 1
cls: "file:${DIR}/policy.py:MyCombatPolicy"
config:
  model_path: "${DIR}/model.pt"
```

- 允许任意 Python 源代码与权重文件；`cls` 必须解析为一个实现了
  §2 接口的类。
- 禁止文件类型：可执行二进制、`.so`/`.dll` 原生库（含依赖的
  预编译二进制须申报，契约冻结时给出明确规则）。
- zip 总大小 ≤ 256 MB（暂定）。

## 2. 策略接口（核心契约）

```python
class Policy:  # 不要求继承任何基类，duck-typing
    def __init__(self, **config): ...
        # config 来自 policy.yaml。构造函数内完成权重加载与初始化。

    def infer_batch(self, obs, reset):
        """
        obs:   numpy float32, shape (B, 152)   —— g1-combat-actor-obs-v1
        reset: numpy bool,   shape (B,)
               reset[i]=True 表示第 i 行【刚刚开始了新 episode】，
               本次传入的 obs[i] 是该新 episode 的第一帧观测；
               策略必须在此刻清空该行的全部内部状态（记忆、
               帧堆叠缓冲、循环隐状态等）。
        返回:  numpy float32, shape (B, 29)，第 i 行是第 i 行的动作。
        """

    def reset_seed(self, seed: int) -> None: ...
        # 每次独立评测会话开始时由平台调用一次。一次单 round
        # 评测或一次完整多 round match 都算一个独立评测会话。
        # match 内多个 round 不重新调用本方法；round 边界只通过
        # infer_batch 的 reset 标志清除策略记忆。策略的一切随机性
        # （采样噪声、随机 dropout 等）必须由该 seed 导出。
        # 纯确定性策略可实现为空操作。
```

**强制语义：**

1. **行独立**：第 i 行的输出只允许依赖第 i 行的观测历史。禁止跨行
   聚合信息（如跨行 batch 统计量）。评测中每一行是一场独立比赛。
2. **批量通用**：必须对任意 B（1 到评测上限，暂定 1024）正确工作，
   禁止假设固定 batch 大小。
3. **确定性**：同一 seed + 同一输入序列 → 同一输出序列。
4. **自维护状态**：帧堆叠、循环隐状态、事件记忆等全部由策略内部维护，
   平台只保证 reset 标志的正确传递。
5. 接口数据边界为 **numpy + host 内存**；策略内部可以用 CUDA，
   自行搬运。此约束是为将来容器化沙箱保留的序列化友好边界。

## 3. 环境契约引用（已冻结，不在本文重复定义）

| 项 | 值 / 出处 |
|---|---|
| 观测 | `g1-combat-actor-obs-v1`，152 维，见 `G1_OBSERVATION_V1.md` |
| 动作维度 | 29 / robot，见 `G1_OBSERVATION_V1.md` §2 |
| 控制频率 | **50 Hz**（control dt 0.02s），见 `DATASPEC.md` §2 |
| 回合时长 | 30 s |
| 初始 HP | 100 |

观测/动作/赛制的任何语义变化通过升级版本号体现；`policy.yaml` 的
`config` 不承载版本声明，**版本匹配由平台按当前赛季契约强制校验**
（校验方式：评测环境即契约本身——接口不符在受理校验阶段暴露）。


非法输出的 round 语义：

- 一方输出非法：该 round 立即结束，另一方获胜；
- 双方同一步输出非法：该 round 判 draw；
- 不再继续物理仿真；
- round result 中记录 `policy_fault_a` / `policy_fault_b`。

Match 语义：

- 默认 6 rounds；
- 双方 match 初始 HP 为 100；
- HP 在 rounds 之间 carry-over；
- 每 round 机器人位置、姿态、关节和速度完全 reset；
- 任一方 HP 达到 0 时 match 立即结束；
- 未发生 match KO 时，按 round wins 判定 final winner，平局 wins 不计入任一方。

---

## 4. 运行环境

- 平台固定一套评测 Python 环境（torch / numpy 等版本钉死，清单随
  契约冻结公布）。提交必须在该环境内原样运行，**不允许安装额外依赖**；
  确需额外纯 Python 依赖的，源码随 zip 自带。
- 平台提供模板仓库与导出 skill：扁平 torch/jax 模型（无自定义记忆）
  应达到"填空式"提交——模板内置帧堆叠等常见记忆机制的参考实现。
- v1 为**进程内执行、无容器沙箱**。这是有意识的阶段性取舍
  （初期小规模社区），不是最终形态；容器化沙箱是既定演进方向。
  因此 §5 禁令在 v1 依靠"无网络评测机 + 代码审查权 + 事后追责"执行。

## 5. 禁止事项（违反即取消成绩）

| 事项 | 说明 |
|---|---|
| 任何网络/外部 API 调用 | **永久禁止**。评测环境无网络 |
| 读取评测系统内部状态 | 只允许消费 `infer_batch` 传入的 obs |
| 跨行信息利用 | 见 §2 行独立语义 |
| 假设 batch=1 / 固定 batch | 受理校验会测多种 B |
| 文件系统越权 | 只读 zip 自带目录，禁止写其他路径 |
| 输出 NaN/Inf | 该局该方直接判负（fail loud） |
| 输出 shape/dtype 错误 | 与输出 NaN/Inf 同级，按非法输出处理 |
| 动作幅值 | 平台**不 clip、不 squash、不定义硬上下界**；finite raw action 原样进入环境 |

## 6. 受理校验（提交即自动执行，任一失败即拒收）

1. **结构校验**：`policy.yaml` 存在且可解析，无禁止文件类型，大小合规。
2. **装载校验**：blueprint 在平台评测环境中可实例化。
3. **接口校验**：`infer_batch` 签名、返回形状/dtype 正确。
4. **数值冒烟**：随机观测批量前向，输出 finite。
5. **确定性测试**：同 seed 两次运行相同输入序列，输出逐位一致。
6. **状态隔离测试**：同一目标行分别在单独 batch 和带有干扰行的
   batch 中输入相同观测/reset 序列，目标行输出必须逐位一致；交错
   reset 不得影响其他行，reset 后不得有旧状态残留。
7. **行置换测试**：在同一同步点上同时置换 obs 行与 reset 行，
   输出行必须按同一置换对应一致。该测试比较的是逻辑行，而不是
   物理 batch index；不要求在任意时刻重排已有内部状态后仍保持
   同一物理 index 的历史含义。
8. **批量通用测试**：B ∈ {1, 7, 256}（暂定）均正确。
9. **性能基准**：`infer_batch` 耗时在预算内（预算随契约冻结公布，
   参考锚点：B=1024 单步 ≤ 5 ms on 4090，含 host 边界传输）。

## 7. v1 明确不支持 / 演进方向

| 事项 | 状态 |
|---|---|
| ONNX / TorchScript 等模型工件格式 | 不需要——模型以任意方式嵌在策略代码内 |
| 容器化沙箱 | 既定演进方向，v1 不实现 |
| 单 env `Policy.act()` 协议 | 与提交契约无关，属内部开发工具 |
| 外部 API / 网络 | 永久禁止，无例外通道（表演赛另行隔离） |

## 8. 开放问题（契约冻结前必须关闭）

1. 评测 Python 环境的精确依赖清单。
2. 推理耗时预算与 batch 上限的具体数字（依赖受理管线实测）。
3. 预编译二进制的申报/白名单规则。
4. 模板仓库与导出 skill 的形态（建议随第一个自家 baseline 的
   提交流程 dogfood 产出）。
