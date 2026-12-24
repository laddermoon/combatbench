# V3.1 实施方案(Review 稿)

> 约束红线:**不破坏 V3.0 可用性**——EXP005/006 在跑、联赛设施是在役资产。
> 本文档是与 V31_DESIGN.md(v3.0) 配套的工程实施计划,Review 通过后按 WBS 执行。

## 1. 兼容性原则(红线展开)

| # | 原则 | 机制 |
|---|---|---|
| C1 | 纯增量优先:新代码进 `v31/` 子目录,不动 V3.0 文件 | 目录隔离 |
| C2 | 必须改共享文件时,只允许向后兼容修改(新增可选参数/新函数,不改默认行为、不改既有签名语义) | 代码评审逐条核 |
| C3 | 合并门槛:现有 26+ 测试全绿(test_league_env/test_league_pool/test_v3_foundation/test_strike_scoring/test_sensor_nosync_equiv 等) | 每个 WBS 节点跑全量 |
| C4 | 在跑训练(EXP005/006)不受任何影响:不改它们依赖的 dynlib 缓存/spec/tracker 桥接层行为 | 冻结期清单 |
| C5 | 已提交的 train_probe.py `--init-from` 改动(工作区未提交)是 V3.1 需要的原语且向后兼容,先行提交 | W0 |
| C6 | 磁盘 93%:代际 checkpoint 每细胞 ~1-2GB 预估,run 目录结构即含清理纪律;无科学价值的中间 ckpt 不保留 | §5 |

## 2. 复用资产盘点(已核实接口)

| 资产 | 状态 | V3.1 用法 |
|---|---|---|
| `train_probe.py` | 在役,接口核实:`--probe-role/--frozen-policy/--init-from/--num-updates/--num-envs` | 单边训练原语:D0/A_r/D_r/A_final 各阶段全是它的调用 |
| probeA/D ext800 方法学 | EXP001 验证 | 冻结对手装配/续训/平台判读 |
| `eval_v3.py` + symlink 装配法 | 在役 | 终代 income_vector 逐 defender 测量 |
| `league_pool.py` VersionPool/PFSPSampler | 在役 | 多对手装载与采样机制的参考实现(见 G1) |
| `tracker_focus.json` | 在役 v2 | tracker 细胞输入 |
| sweep 调度器模式 | 在役(atkscan) | 跨细胞并行(生产期) |

## 3. 缺口分析(真正的工程量)

**G1(最大项):多对手 mixture 训练。** train_probe 只支持单冻结对手;A_r/A_final 需要
对 {D0..D_r} 按 income 反比加权采样。方案:新增 `train_probe_pool.py`——
以 train_probe 为骨架,对手侧改为版本池装载(参考 league_envs 的池化机制),
env 级分配对手(每 env 固定一只或按 episode 轮换,实现时定),权重静态初始化 +
按阶段内在线 contact/income 统计周期性重算(简化版 Ledger,不需要 league 的完整设施)。
**明确否决**时间切片近似(轮替训练):遗忘严重,不是真 mixture。
验收:3 对手池 smoke,采样分布与权重配置一致(对照 test_league_pool 的断言方式)。

**G2:随机 attacker 资产。** D0 bootstrap 需要"随机 attacker"冻结 policy。
方案:脚本生成——动作空间均匀/低幅噪声采样的轻量 policy 类,序列化为与
final_policy.pt 相同接口的工件。验收:D0 训练 100upd 后 defender 站立/逼近行为
可见(短视频人工确认一次,此后免验)。

**G3:非对称拓扑参数化。** defender 的"macro 步数更小、env 数更大"需要 probe 训练
暴露 batch-shape 参数。现状核实后处理:若 train_probe 已有则直接用,没有则加
可选参数(C2 合规)。具体数值不定死,protocol.yaml 占位,标定实验填。

**G4:run 状态机。** 单细胞 7+ 段训练串行,必须支持断点续跑:run 目录内 `state.json`
记录已完成阶段,驱动器幂等重入。模式照抄 atkscan 调度器的重入设计。

## 4. WBS(执行顺序即依赖序)

```
W0  前置(0.5h,不占GPU)
    - 提交 train_probe --init-from;跑全量测试立基线绿
    - 冻结期清单核对:EXP005/006 依赖文件列表登记,实施期间禁触
W1  train_probe_pool.py(核心,含单测)          验证:G1 验收
W2  随机 attacker 生成器 + D0 smoke             验证:G2 验收
W3  v31_assay.py 驱动器(状态机+代际落盘)         验证:K=1 微预算(20upd/段)全链路通
W4  eval+json 发射器(income_vector/min/aux)     验证:schema 校验 + 与手工 eval 对数一致
W5  非对称拓扑参数化                            验证:defender 侧异形批量 smoke 不崩
W6  端到端 smoke:K=1,B=50upd/段,roundhouse×supermimic
    验证:JSON 完整、代际 ckpt 齐、income_vector 非退化
W7  calibrate.py + protocol.yaml               验证:标定实验可启动
```

W1-W5 纯 CPU/轻 GPU 开发,与 EXP005 在跑训练零冲突;W6 起需要 1-2 张卡零星时段。

## 5. 工程细节决定(已拍板,实施时照做)

1. **目录**:`harnessv3/v31/{v31_assay,train_probe_pool,random_attacker,emit_result,calibrate}.py + protocol.yaml`;
2. **代际落盘**:`runs/v31_<tracker>_<skill>_s<seed>/{D0..DK,A1..AK,Afinal}/final_policy.pt`
   + 每代 `meta.json`(训练预算/对手配置/曲线摘要),中间 model_*.pt 逐 update 存档**不保留**
   (磁盘红线,曲线从 tensorboard 摘要提取关键点后弃);
3. **protocol_hash**:sha256(protocol.yaml 规范化内容 + 计分表文件 hash + 代码 commit),写入每份结果 JSON;
4. **eval 复用**:终代评估 = 对 D0..DK 逐个 symlink 装配 + eval_v3,串行(K+1 ≤ 5 个,每个 ~5min);
5. **不变更** strike_parts/league_pool/graph_harness 任何行为;mc_tensor_adapter 时钟修复在役不动。

## 6. 风险与应对(实施层,设计层风险见 DESIGN §8)

| # | 风险 | 应对 |
|---|---|---|
| E1 | train_probe 骨架与池化改造的耦合度未知(可能 env 装配处假设单对手) | W1 先花 1h 读码做可行性确认,若侵入性大则改为独立实现 rollout 装配,C1 不破 |
| E2 | EXP005/006 完成后 GPU 交接窗口期的调度冲突 | W6 前不与生产训练抢卡;smoke 用单卡碎片时间 |
| E3 | 磁盘爆(93%) | W0 先清 smoke/bench 旧 run(清单在 TrainArtifacts.md,~8 个),每细胞预算 2GB 上限写入驱动器 |
| E4 | 段间 checkpoint 接口语义漂移(warm init 的 obs/normalizer 状态) | W3 smoke 用 probeA 续训产物做对照,收入曲线连续性人工核验一次 |

## 7. 完成定义(DoD)

- W0-W7 全绿,26+ 既有测试零回归;
- roundhouse×supermimic 微预算端到端 JSON 产出且数值非退化;
- V3.0 路径实证无损:用现有 run root 重跑一次 canonical eval,数值与归档一致;
- 标定实验就绪待 GPU。
