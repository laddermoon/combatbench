# SMP Implementation Detail Log

## [2026-12-05 08:55] 任务澄清与初始决策

**Why:** 用户先后澄清任务不是 ASE/MSE，而是 SMP；随后接受分析中给出的默认技术决策。

**Action:**
- 阅读 `baseline/smp/bootstrip.md`、RoboStriker 数据 README、G1 skill env 文档、MimicKit SMP 文档与实现。
- 确认 SMP 两阶段结构：离线 TinyMDM prior + frozen-prior SDS reward PPO。
- 确认 actor 使用 97 维本体观测，RSI 先 smoke，GSI 为最终目标。

**Result:** 技术方向冻结；目录已由 `msp` 正名为 `smp`，bootstrip 内容已写为 SMP。

**Next step:** 建立工程骨架和文档。

## [2026-12-05 09:00] 工程骨架与设计 contract

**Why:** 先冻结 module layout、motion format、feature dimension 和验收层级，避免实现中口径漂移。

**Command:**
```bash
mkdir -p baseline/smp/smp/tinymdm baseline/smp/scripts baseline/smp/configs
# 新增 DESIGN.md / SMP_IMPLEMENTATION_DETAIL.md / .gitignore / package __init__.py
```

**Result:** 待验证并提交。

**Next step:** 实现 npz -> MimicKit motion frame 转换和 FK parity validation。
