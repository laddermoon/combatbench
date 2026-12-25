# V3.1 Assay 实现说明(Reviewer 引导)

> 读者:评审者。本文档是代码评审入口,按"设计语义 → 代码映射 → 验证证据 → 已知边界"组织。
> 配套文档:`../V31_DESIGN.md`(设计协议 v3.0,**语义权威**)、`../V31_IMPLEMENTATION.md`(WBS 与兼容性红线)。
> 若代码与本文档冲突,以代码为准并修正本文档;若代码与设计冲突,设计为准、代码为 bug。

## 1. 一句话架构

对 (tracker, skill) 细胞,`v31_assay.py` 驱动一场**固定预算的交替对抗(IBR)**:
defender 逐代封堵、attacker 逐代反制,终代 attacker 对**全部历史 defender** 逐一评估,
主指标 = income 向量的 **min**。产出 = 代际 checkpoint 谱系 + result.json。无共享标尺资产,
跨细胞可比性完全由协议逐比特一致保证(protocol.yaml)。

## 2. 文件地图(全部为新增,V3.0 文件零行为变更)

```
v31/
  v31_assay.py         驱动器:阶段状态机(D0→[A_r,D_r]×K→Afinal→eval×(K+1)→json),幂等重入
  train_probe_pool.py  核心原语:单 learner vs 多冻结对手池,inv_income 加权采样
  random_attacker_gen.py  D0 bootstrap 对手:结构拷贝+权重重随机化的噪声 policy
  cell_launcher.py     生产装配:per-tracker run root 组装 + 单细胞启动
  calibrate.py         标定实验驱动(地基/预算/噪声三合一,生产前使用)
  protocol.yaml        协议固定件(用户拍板定稿 v31-final1)
  README.md            本文档
```

修改的既有文件(均向后兼容,仅加可选参数):
- `../train_probe.py`:新增 `--init-from`(续训)、`--num-steps`(非对称拓扑)。默认行为不变。

## 3. 关键机制与代码位置(评审重点)

### 3.1 多对手池 = version_pool 装载 + `_sample_keys` 钩子(train_probe_pool.py)
`LeagueCombatVecEnv` 的冻结语义天然是池化的:V3.0 probe 的单对手只是池退化情形。
本脚本装载 N 个冻结 actor(key=`(opp_seat,100+i)`),用闭包替换 `env._sample_keys` 实现加权采样。
**评审点**:此钩子是否线程/语义安全,取决于 league_envs 内部对 `_sample_keys` 的唯一调用点
(`_reassign_opponents`)——已核实无其他调用。

### 3.2 inv_income 加权(设计 §2.1 的 mixture 稀释补丁)
w_i ∝ 1/(income_rate_i + eps),混 uniform_floor 均匀下限。
在线收入归因:monkeypatch `env.step`(实例级,不改类),按 `_last_scorer_out` 的
**对象 identity** 去重(process_macro 每 macro 新建 dict,identity 变化即新 macro),
按 `env.opp_assign` 归属对手 key。**评审点**:identity 去重依赖 scorer 每 macro 新建对象
的契约,若未来 scorer 改为复用 buffer 会静默失效——这是全实现最脆弱的一处隐式依赖,
防御成本高于收益,接受并在此显式登记。

### 3.3 非对称拓扑(用户拍板)
attacker 16steps×2048envs/update,defender 8×2048。经 `--num-steps` 透传进
`make_cfg(num_steps=)`(train_league_specialist 原生支持)。defender 视野短的理论依据
与 EXP002 实测证据见设计文档 §2.2。

### 3.4 终指标(设计 §1)
`income_min = min over D0..D_K 的 canonical eval income/min`。
income_vector 全量公开:对老 defender 异常高分 = attacker 遗忘漏洞的实证,不隐藏。

### 3.5 细胞装配(cell_launcher.py)
跨细胞唯一变量 = attacker tracker。装配 = 符号链接 skill 基线 run root 全部内容 +
league_config.json 深拷贝改写 `trackers.attacker`(name+checkpoint 取自 tracker_focus.json)。
**评审点**:symlink 共享 dynlib/spec 保证技能侧契约逐比特一致;config 深拷贝而非链接
是刻意的(每细胞 tracker 不同)。

## 4. 验证证据(已执行)

| 验证 | 结果 |
|---|---|
| 既有 26+ 测试基线(league_pool/league_env/atom_table/strike_scoring/v3_foundation/sensor_nosync) | 全绿零回归 |
| train_probe_pool 冒烟(2upd/64env,双对手池) | 通过:inv_income 归因工作,rates 按 key 正确挂账 |
| v31_assay 端到端(K=1,全微预算) | 通过:状态机走完 D0→A1→D1→Afinal→eval_D0→eval_D1,result.json schema 完整 |
| 跨 skill 混池 | 维度 mismatch 直接报错(天然防错,非 bug) |

未验证(生产风险所在):
- 真实预算长程稳定性(8 代 × 数百 upd 的状态机长跑、磁盘、内存)——首波生产即实证;
- eval 数值非退化(微预算下 income=0 是预期,真实预算下才有信号)。

## 5. 已知边界与开放问题(评审应挑战处)

1. **attacker 初始化口径**:当前全细胞 warm init 自 skill 基线的 supermimic attacker
   (强起点,保证 100upd 预算内有意义),而非 tracker 裸先验冷启动。
   指标语义 = "tracker 替换效应"而非"从零建设能力"。**已上报用户待裁决,未写入设计文档**;
2. **identity 去重的隐式契约**(§3.2);
3. roundhouse dynlib 已于 2026-12-25 重建为 v3dynlib/2 新数据版(repad 后):
   leading_right 新 dynlib=35ebbd7d…,left=02a1e3e5…,run root league_config
   已同步重指向;旧版 747419b5(93b46682 数据)按字节级复现恢复留档。
4. defender 的 num_steps=8 与 EXP002"截断伤 attacker"结论表面冲突——不冲突:
   截断效应是 attacker 侧现象(atom 信用分配),defender 逐步决策无 atom 结构;
5. 成本:单细胞 ~3-4 GPU·h,全矩阵(26×4) ~350-400 GPU·h。用户已拍板接受。

## 6. 评审建议路径

```
1. V31_DESIGN.md §1-2   语义与协议(10 min)
2. v31_assay.py         状态机逻辑(15 min,~200 行,直白)
3. train_probe_pool.py  核心原语(20 min,重点 §3.1/3.2 两个评审点)
4. train_probe.py diff  确认向后兼容(2 min)
5. 本文档 §4-5          核对验证证据与边界声明的诚实度
```
