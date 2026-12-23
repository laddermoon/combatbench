# 训练产物总账(Train Artifacts Inventory)

> 用途:盘点所有已完成训练的可复用资产。每个产物都是潜在的跨实验比较材料——
> final policy 可直接进 eval/交叉矩阵,代际快照可做演化分析/谱系研究,
> probe 冻结对手可做标准参照。路径根: `/data1/dev/combatbench_v3/runs/`(下文省略)。
> 更新日期: 2026-12-23。

## 产物结构说明(所有 league run 通用)

```
<run>/
├── attacker/
│   ├── final_policy.pt      # gen16 最终策略(attacker 侧主产物)
│   ├── gen01..gen16/        # 每代快照: ckpt.pt + stats.json(谱系材料)
│   └── events.*             # tensorboard(逐 update reward/指标)
├── defender/                # 同上(defender 侧主产物)
├── sync/gen00..gen15/       # PFSP 版本池(双方共同的对手谱系)
├── league_config.json       # 完整超参+tracker checkpoint hash(可复现)
├── skill_spec.yaml          # 技能 spec 副本
└── eval/eval_stats.json     # canonical eval(若已跑)+ video30/seat00.mp4
```

probe run 结构不同: `final_policy.pt` + `model_{0,50,...,N}.pt` 逐 50updt checkpoint
+ `probe_meta.json`(冻结对手路径/init 方式/seed)。

## 一、roundhouse 主谱系(supermimic×supermimic,seed 0,协议差异见 EXP002)

| run | 配置 | 状态 | 产物要点 |
|---|---|---|---|
| roundhouse_formal_v1 | 旧码(有sync)单卡 | ✅ | 历史基线,inc 22.4;eval+video30 齐 |
| roundhouse_formal_v2_nosync | 零同步单卡 | ✅ | inc 24.9;**probe 实验的冻结对手来源**;eval+video30 齐 |
| roundhouse_formal_v3_2gpu | 零同步分卡,**EXP002 基线** | ✅ | inc 22.3;交叉矩阵的 base 攻/防来源;eval+video30 齐 |
| roundhouse_g32u25 | 32×25 G/U 实验 | ✅ | co-adaptation 退化样本(自配对 29.4 假象);视频四方齐 |
| roundhouse_s8e2048 | 8×2048 批量构成 | ✅ | defender 泛化增强证据;eval+video30 齐 |
| roundhouse_s8e4096 | 8×4096 批量构成 | ✅ | 防守效应单调梯度最高点(−10.1) |

## 二、tracker 对照(EXP003,roundhouse,协议同基线)

| run | attacker | defender | income | 产物要点 |
|---|---|---|---|---|
| roundhouse_heftatk_v1 | heft | supermimic | 39.5 | **最强攻击者**: torso138/head1/中距踢法 |
| roundhouse_pinatk_v1 | pintracker-l | supermimic | 4.1 | 崩盘样本: hit 0.26 踢不准 |
| roundhouse_heftdef_v1 | supermimic | heft | 13.8 | **最强防守者**: 同距离压制,距离管理 |
| roundhouse_pindef_v1 | supermimic | pintracker-l | 39.2 | 最弱防守: 被 hit 0.996 屠杀 |

## 三、exploitability probes(EXP001,基线 v2 gen16 finals,seed 1)

| run | 角色 | 轮数 | 产物 |
|---|---|---|---|
| probeA_warm_v2 | attacker 榨 defender | 291 | attacker→inc 27.5 |
| probeD_warm_v2 | defender 压 attacker | 291 | defender→inc 20.1 |
| probeA_ext800 | probeA 续训 | +509(合800) | **攻击天花板实证 inc 27.3** |
| probeD_ext800 | probeD 续训 | +509(合800) | **防守压制极限 inc 9.38,hit 0.446** |

probe evalroot(probeA/D_evalroot, probeA/D_ext800_evalroot):符号链接装配根,
含 eval_stats+video30。**probeD_ext800 的 defender 是当前最强防守 policy,
probeA_ext800 的 attacker 是最强攻击 policy(对 supermimic 对手)**——
做标准参照/压力测试对手有长期价值。

## 四、拳法 assay(EXP004)

| run | skill | 产物要点 |
|---|---|---|
| cross_formal_v1 | cross_left(L_HAND) | ✅ 16/16 训练完成但**计分失灵**(300macro 仅 6 命中);数据是计分标定的负样本,不是攻击能力证据 |

## 五、EXP005 全 tracker 扫描(进行中)

`atkscan_<tracker>/` × 25: attacker=X defender=supermimic。
进度: `/data1/dev/combatbench_v3/sweep/status.json`。
完成后此表需回填。

## 六、交叉装配根(纯符号链接,无新训练)

`xbase_atk_s8def` `xs8_atk_basedef` `xbase_atk_gdef` `xg_atk_basedef`
`xbase_atk_s4096def` `xs4096_atk_basedef` ——各含 eval_stats.json;
g32u25 四方含 video30。**装配法可复制**:混合 symlink 任意 attacker×defender
+ 任一方 league_config.json/skill_spec.yaml 即可跑交叉 eval,成本 ~5min。

## 七、烟雾/基准 run(无科学价值,可清理)

roundhouse_smoke / roundhouse_auditfix_smoke(×2) / roundhouse_finalcheck_smoke /
roundhouse_pintracker_smoke / n5_validation_smoke / bench_oldsync / bench_nosync。
磁盘 93% 占用,如需空间这些优先(每个 ~0.5-1G)。

## 跨实验复用速查

| 需求 | 用哪个 |
|---|---|
| 标准 attacker 参照(supermimic 系) | roundhouse_formal_v3_2gpu/attacker/final_policy.pt |
| 标准 defender 参照 | 同上 defender/ |
| 最强攻击压力测试 | probeA_ext800/final_policy.pt 或 roundhouse_heftatk_v1/attacker/ |
| 最强防守压力测试 | probeD_ext800/final_policy.pt(距离管理型)或 roundhouse_heftdef_v1/defender/(姿态封堵型) |
| 退化/过拟合负样本 | roundhouse_g32u25(双方) |
| 高质量踢法样本 | roundhouse_heftatk_v1/attacker/(torso/head 命中,中距) |
| 谱系演化分析 | 任意 league run 的 gen01-16 ckpt + sync/ 版本池 |
| probe 续训起点 | probe*/model_*.pt 逐 50updt checkpoint |
