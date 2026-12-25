# V32 生产流水线规划:输入、产出与阶段划分

> 状态:**待审阅**。本文盘点四层测量体系从头走通所需的全部输入资产、
> 每阶段的产出物、以及阶段间的依赖关系,作为开工前的对齐底稿。
> 概念依据:`SKILL_ADAPTER.md` / `DEFENDER.md` / `META_POLICY.md`;
> 本文是工程规划,不重复概念论证。
>
> **重要前提:本文反映 2026-12-26 的真实现状**——阶段 1 已完成,
> 阶段 2 已在生产中(约 18 tracker × 4 skill),不是从零开始的计划。

## 0. 总览

```
                 ┌─────────────────────── 输入资产 ───────────────────────┐
                 │  tracker 注册表(28) │ skill 基线(4+7) │ 动作库(已建) │
                 └──────────────────────────────────────────────────────┘
                                      │
 阶段1  靶子池训练 ──────────────▶ 产物A: 16 靶子(8右+8左)         [已完成]
                                      │
 阶段2  SkillAdapter 生产 ──────▶ 产物B: per细胞 adapter + trainlog  [进行中]
              │                  产物C: ★冻结adapter池(阶段3/4的仪器)
              └─▶ 统计产品1: 攻击维度榜单(tracker × skill 矩阵)
                                      │
 阶段3  Defender 生产 ─────────▶ 产物D: per tracker defender
              └─▶ 统计产品2: 防守维度榜单
                                      │
 阶段4  MetaPolicy 生产 ───────▶ 产物E: per tracker meta policy
              └─▶ 统计产品3: 综合榜单 + 分层诊断报告
                                      │
 阶段5  (可选)交叉终审 ─────────▶ meta vs meta 锦标赛
```

## 1. 命名裁决建议:target(靶子)

第 3 层概念文档已确立 "Defender" 专指防守原子能力,当前代码中 `def_*` 命名的
靶子必须改口。建议:**target / 靶子**,代码产物 `targets/tgt_00..07` +
`tgt_left_00..07`。理由:target 准确(它是被打击对象);dummy 隐含"不动"
(它会动会面向),sparring 隐含"对练"(它不还手)。重命名成本现在极低
(改目录名 + 池加载路径),越晚越贵。**待裁决**。

## 2. 输入资产盘点

### 2.1 Tracker 注册表(已有,需裁剪决策)

`tracker_focus.json` 登记 **28 个 tracker**(27 有 tracking eval,cordev 无;
gencoord 为玩具不参与):

| family | 成员数 | 成员 |
|---|---|---|
| holomotion | 7 | holomotion, v1-3-1/3-2/4-1/5-0, v2-0-0 |
| sonic | 3 | original, low-latency, v1-1 |
| pintracker | 2 | s, l |
| 其余各 1 | 16 | any2track-v2, bfm-zero, cordev, grit, heft, humanoid-gpt(+transformer-216), mimic-lite, mosaic, omnixtreme, pmt-rgmt, protomotions, scalebfm-m, supermimic, teleopit, twist2, ufo |

**决策点**:全量 28(同族多版本是家族内纵向对比的免费数据)还是裁剪
代表subset(省算力)。阶段 2 实测单细胞 ~33min/卡,全量成本可承受(见 §7)。

### 2.2 Skill 套件(已有 4,可扩 7)

当前生产用 4 技能(左右架各有覆盖,拳踢各二):

| skill | cat | dynlib anchors | 基线 run root |
|---|---|---|---|
| cross_left | punch/cross | 250 | `runs/cross_formal_v1` |
| jab_right | punch/jab | 250 | `runs/skill_p_e2_jab_right` |
| roundhouse_leading_right | kick/roundhouse | 253 | `runs/roundhouse_formal_v3_2gpu` |
| roundhouse_left | kick/roundhouse | 254 | `runs/skill_k_g8_roundhouse_left` |

另有 7 个技能基线 run root 可扩(front_kick/sidekick/back_kick/push_kick/
double_kick/hook×2/backfist/body_jab),扩容每个技能 = +28 细胞。**决策点**:
首批定稿 4 个打穿全管线,扩容留到阶段 3 之后(池构成即冻结,后扩技能
不影响已冻结池,只影响榜单覆盖面)。

### 2.3 动作库与低层固定件(已就绪)

- `dynlib_def`(右架)+ `dynlib_def_left`(镜像):14 clip/195 锚点,无攻击/起身;
- supermimic checkpoint:靶子低层 + 托管期统一 embodiment 固定件;
- harnessv3 运行时:graph_harness/league_envs/atom_table/strike_scoring 全继承。

### 2.4 算力

8×4090。阶段 2 实测单细胞 **~33min/卡**(6.62s/upd × 300upd,2048×16 拓扑)。

## 3. 阶段 1:靶子池 ✅ 已完成

| | 内容 |
|---|---|
| 输入 | dynlib_def/left、supermimic、train_defender.py(奖励仅 朝向+不摔倒,对手为随机 actor) |
| 产物 | **16 靶子**:def_00..07(右)+ def_left_00..07(左),163obs/195choices,final_policy.pt 格式 |
| 质检产物 | 行为视频(video_defender.py) |
| 现状 | 已完成,待重命名;镜像库 FK 验证 ≤1e-5m |

**遗留核对**:质检指标(面向保持率/倒地率)未见量化记录,建议补一轮
量化验收再冻结入档——靶子是全部后续测量的仪器底座。

## 4. 阶段 2:SkillAdapter 生产 🔵 进行中

| | 内容 |
|---|---|
| 输入 | 靶子池(阶段1)、tracker 注册表、skill 基线 run root ×4、v32_train_attacker.py + v32_scheduler.py |
| 单细胞产物 | `attacker/final_policy.pt`、probe_meta.json、train.log、逐 50upd checkpoint |
| **聚合产物 C** | ★**冻结 adapter 池**(阶段 3/4 的仪器):池清单 manifest(adapter 路径 + tracker 绑定 + skill + 训练协议指纹),一经冻结永不更新 |
| 统计产品 1 | **攻击维度榜单**(见 §4.1) |
| 现状 | ~18 tracker × 4 skill 已训,eval/榜单/视频脚本已存在(eval_bootstrip.py、rank_*.py、ranking_xleft.json);另有 `__olddef` 平行系列(旧靶池对照) |

### 4.1 统计产品 1:攻击维度榜单

| 交付物 | 内容 |
|---|---|
| per-cell 指标 json | income_per_min、hit_rate、exec_per_min、attacker_falls、tier 分布(对靶池逐个分账 + 汇总) |
| 榜单报告 | tracker × skill 矩阵表;同 skill 跨 tracker 排名(主用途);同 tracker 跨 skill 谱(次用途);附学习曲线形态(300upd 是否充分) |

### 4.2 开工前必须核实的两件事(P0)

1. **训练日志 rates 全 0 异常**:首波细胞 train.log 末尾 `rates={...全0}`,
   但 eval income 非零(supermimic cross_left ~105、teleopit ~135、
   twist2/ufo ~75)——要么在线归因链路断了(identity 去重失效),
   要么训练计分与 eval 计分口径不一。uniform 采样下不阻塞训练,
   但**信号求真必须先弄清**;
2. **eval 对手与训练对手的一致性**:eval 文件名是 `vs_bootdef0..7`(8 个),
   训练池是 16(8右+8左)——bootdef 究竟指哪一组?若 eval 对手 ≠ 训练池,
   榜单口径与协议声明不符,跨 tracker 可比性的根基受损。

## 5. 阶段 3:Defender 生产 ⚪ 未开工

| | 内容 |
|---|---|
| 输入 | ★冻结 adapter 池(产物C)、托管靶子策略(决策点:用哪一个靶子)、tracker 注册表、defender 动作库 |
| 单细胞产物 | per tracker `defender/final_policy.pt` + train.log(每 tracker 一个 defender,跨 skill 通用) |
| 统计产品 2 | **防守维度榜单**(见 §5.2) |

### 5.1 工程新增量(本阶段的主要成本在工程而非算力)

| # | 新机制 | 说明 |
|---|---|---|
| E1 | 对手实例 tracker 异构装载 | 池内 adapter 各带自己的低层 tracker,逐实例绑定(阶段 4 复用) |
| E2 | 回合内 tracker 热切换 | 托管(SuperMimic)↔ 窗口(被测 tracker)双层同步切换;观测历史重建策略(零填/重放/影子运行) |
| E3 | 接管触发器 | 监听 attacker 原子段锁定/解锁,定义链式攻击、中断等边界情形 |
| E4 | 奖励改线 | 纯零和取反、零 shaping(已裁决);窗口后归责方案 A/B/C 待裁决 |
| E5 | 防守指标分解 | 闪避/格挡/干扰的自动判定口径(接触对象×时序) |

### 5.2 统计产品 2:防守维度榜单

| 交付物 | 内容 |
|---|---|
| per-tracker 指标 json | damage_allowed_per_min、防守率(对无防守基线,基线借阶段 2 eval 零成本测)、按 attacker 逐个分账 |
| 榜单报告 | tracker 防守排名 + 风格画像(闪避/格挡/干扰占比)+ 与攻击维度榜单的联合作图(二维 embodiment 画像) |

## 6. 阶段 4:MetaPolicy 生产 ⚪ 未开工

| | 内容 |
|---|---|
| 输入 | per tracker:全部 SkillAdapter(4 个)+ Defender(1 个);对手池(同产物C);奖励 shaping 裁决(开放) |
| 单细胞产物 | per tracker `meta/final_policy.pt` + train.log |
| 统计产品 3 | **综合榜单**(见 §6.2) |

### 6.1 工程新增量

| # | 新机制 |
|---|---|
| E6 | 半马尔可夫决策运行时:自由态 macro 元策略决策(换/留 adapter、启用 defender),锁定期挂起 |
| E7 | 组件切换运行时:adapter↔adapter↔defender 的控制权交接(锚点语言统一,复用 E2 的热切换经验——注意本层整机单 tracker,无需切低层) |
| E8 | 元策略 obs 设计:对手状态/组件可用性/决策记忆 |

### 6.2 统计产品 3:综合榜单 + 分层诊断报告

| 交付物 | 内容 |
|---|---|
| per-tracker 指标 json | 池上 income/hit/被命中/倒地 全口径;组件使用分布(在场时间占比、出手选择、trading vs 防守) |
| 综合榜单 | tracker 综合排名(主指标 = 池上零和表现) |
| ★分层诊断报告 | 三层成绩单联合:原子弱 vs 组合弱的归因分解(§META_POLICY 2.3),是每个 tracker 的最终体检报告 |

## 7. 成本估算(实测地基)

| 阶段 | 单细胞成本 | 细胞数(28T×4S) | 总算力 | 8卡墙钟 |
|---|---|---|---|---|
| 2 adapter | ~0.55 GPU·h(实测33min) | 112 | ~62 GPU·h | ~8h(已部分完成) |
| 3 defender | 未知,量级同(数百upd) | 28 | ~15-30 GPU·h | 2-4h(工程先行) |
| 4 meta | 未知,预期更低(决策稀疏) | 28 | ~10-20 GPU·h | 1-3h |
| eval/榜单 | 每细胞 ~2min×8-16 对局 | — | ~10-20 GPU·h | 穿插 |

## 8. 决策点清单(请审阅裁决)

| # | 决策点 | 建议 | 阻塞 |
|---|---|---|---|
| D1 | 靶子命名 target/靶子,tgt_* 重命名 | 同意即执行 | 无 |
| D2 | tracker 矩阵:全量 28 vs 裁剪 | 全量(成本可承受,家族内对照免费) | 阶段2收尾 |
| D3 | skill 套件:首批 4 打穿,阶段 3 后再议扩容 | 同意 | 池冻结时点 |
| D4 | 每细胞 seed 数:先单 seed 打穿,复制品噪声检验用 2-3 tracker 抽查 | 同意(噪声定量不可省) | 榜单解读 |
| D5 | 托管靶子用哪一个(def_00?固定公示) | 任意但须固定入指纹 | 阶段3开工 |
| D6 | 窗口后归责方案 A/B/C(我倾向 A) | 见 DEFENDER.md §3.5 | 阶段3开工 |
| D7 | 元策略奖励 shaping 取舍 | 初稿沿用轻 shaping,见 META_POLICY §3.4 | 阶段4开工 |
| D8 | 靶子池质检补量化验收 | 同意(便宜) | 无,尽早 |
| D9 | P0 核实:rates=0 异常 + eval/训练池一致性 | 必须先弄清(§4.2) | 榜单可信度 |

## 9. 阶段间依赖与关键路径

```
关键路径: P0核实(§4.2) → 阶段2收尾+榜单 → 池冻结(产物C) → E1/E2工程 → 阶段3 → 阶段4
可并行:   靶子重命名/质检(D1/D8)与上述一切并行;
         E6/E7/E8(阶段4工程)可在阶段3工程收尾后立刻接续,不等阶段3训练
```
