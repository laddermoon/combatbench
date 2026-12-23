# EXP003: Tracker 灵敏度实验——assay 指标对运动先验质量的响应验证

## 动机与目的

assay 的根本合法性问题是:**指标向量是否能区分能力不同的政策**。
如果换用运动先验质量显著不同的 tracker,headline 指标(income/exec/hit/core)
毫无变化,说明测量仪器是钝的,所有基于它的结论都不可信。

本实验在 roundhouse 基线(supermimic×supermimic, 16gen×50upd, 16×1024, seed 0)
上做单变量替换,构成 3×2 的 tracker 对照矩阵(缺一格可选):

| defender \ attacker | supermimic | pintracker-l | heft |
|---|---|---|---|
| supermimic | ✅ 基线(v3_2gpu) | roundhouse_pinatk_v1 | roundhouse_heftatk_v1 |
| pintracker-l | roundhouse_pindef_v1 | — | — |
| heft | roundhouse_heftdef_v1 | — | — |

tracker 能力先验(按公开 benchmark/PROFILE 证据): supermimic < pintracker-l < heft。
heft: MotionChallenge LAFAN 强、HumanTracker high-dynamic HumanScore~35.5(见
trackers/heft/PROFILE.md);pintracker-l 为 PinTracker 大模型变体。

## 科学问题

1. **攻击侧灵敏度(本实验核心)**: attacker tracker 升级后 income/exec/core
   是否单调响应? 若 heft/pintracker attacker 收入显著高于 supermimic,
   证明指标对攻击运动能力有判别效度;若无响应,说明瓶颈不在运动先验
   (在技能结构/对手/计分),这本身也是重要结论;
2. **防守侧灵敏度(已在跑)**: heftdef/pindef 两条线测 defender 先验对
   denial 上限与均衡形态的影响(贴靠 vs 距离管理);
3. 交叉格(可选后续): pin×pin / heft×heft 对称对,看 tracker 同质升级
   对均衡形态的净效应。

## 预测与判读框架(先验登记,防止事后合理化)

- 若指标有灵敏度: heftatk/pinatk 的 income 应**高于**基线 22.3(更好的
  运动能力→更完整的发力→更高质量命中),且 hit/core_share 升、d_mean 可能变
  (更好的 tracker 能维持更优发力距离);
- 注意零和盲: income 变化也可能来自"对手相对变弱"的错觉——但本实验
  defender 固定为 supermimic 基线对,双方 tracker 不对称已是设计的一部分,
  解读的是"assay 读数对 attacker 能力的响应",不是博弈值;
- 交叉矩阵法(EXP002 方法论)仍适用: 将 heftatk 的 attacker 与 base defender
  交叉,可分离"攻击变强"与"互适假象";
- 噪声标尺: 同协议重复 income ∈ [22.3, 24.9],超出此范围才可解读。

## 启动方式(复现)

```bash
cd /data1/mono/things/combatbench/envs/g1/baseline/skilluse/harnessv3
SKILL=/data1/dev/combatbench_v3/runs/roundhouse_formal_v3_2gpu/skill_spec.yaml
HEFTCK=/data1/dev/tracker_scout/mc_cache/original/192aaacc49ce066b85bdc9822bc35eca9ae21b8efc8371c089f7bc0077a86791/policy.onnx

# attacker=heft (heft 需显式 checkpoint,静态解析不支持 ONNX 拼装权重)
bash train_v3.sh --skill $SKILL --run-root /data1/dev/combatbench_v3/runs/roundhouse_heftatk_v1 \
  --gpus 0,1 --seed 0 --atk-tracker heft --atk-checkpoint $HEFTCK

# attacker=pintracker-l (静态可解析,无需显式 checkpoint)
bash train_v3.sh --skill $SKILL --run-root /data1/dev/combatbench_v3/runs/roundhouse_pinatk_v1 \
  --gpus 5,6 --seed 0 --atk-tracker pintracker-l

# 已在跑的 defender 侧(参照)
bash train_v3.sh --skill $SKILL --run-root /data1/dev/combatbench_v3/runs/roundhouse_heftdef_v1 \
  --gpus 0,1 --seed 0 --def-tracker heft --def-checkpoint $HEFTCK   # 已完成
bash train_v3.sh --skill $SKILL --run-root /data1/dev/combatbench_v3/runs/roundhouse_pindef_v1 \
  --gpus 3,4 --seed 0 --def-tracker pintracker-l                    # 进行中
```

统一协议: 16gen×50upd, 16macro×1024env, seed 0, roundhouse_leading_right,
未指定一侧 tracker 保持 supermimic。预计墙钟 ~55-60min/run(分卡独占)。

## 结果查看方式

训练完成后(检查 `<run>/attacker/final_policy.pt` 存在):

```bash
cd /data1/mono/things/combatbench
CUDA_VISIBLE_DEVICES=<空闲卡> PYTHONPATH=envs/g1/baseline/skilluse/harnessv3 \
  envs/g1/.venv/bin/python -B envs/g1/baseline/skilluse/harnessv3/eval_v3.py \
  --mode stats --run-root /data1/dev/combatbench_v3/runs/<run> \
  --nenv 16 --macros 300 --device cuda:0 \
  --out /data1/dev/combatbench_v3/runs/<run>/eval/eval_stats.json
```

判读顺序:
1. 自查 income 与基线 22.3 的差是否超噪声(±2.6);
2. 超噪声则跑交叉(装配法见 EXP002): `<atktracker>_atk × base_def` 已有自配对一半,
   只需补 `base_atk × <atktracker>_def`……注意 attacker 替换实验里 defender 仍是
   supermimic 共同进化产物,交叉重点是 attacker 侧迁移性:
   heftatk 的 attacker vs v3_2gpu 的 defender;
3. 视频对照: `--mode video --nenv 4 --macros 300 --out <run>/eval/video30`,
   重点看发力动作完整度(踢腿是否更舒展/更快)与距离选择;
4. 填下方结果表。

## 结果记录(待填)

| run | income/min | exec/min | hit_rate | core_share | d_mean | 状态 |
|---|---|---|---|---|---|---|
| 基线 v3_2gpu | 22.3 | 20.2 | 0.954 | 0.109 | 0.674 | ✅ |
| roundhouse_heftatk_v1 | **39.5** | 27.1 | 0.909 | **0.457** | **0.842** | ✅ eval 完成 |
| roundhouse_pinatk_v1 | **4.1** | 27.4 | **0.260** | 0.000 | 0.736 | ✅ eval 完成 |
| roundhouse_heftdef_v1 | **13.8** | 15.6 | 0.810 | 0.145 | 0.674 | ✅ eval 完成 |
| roundhouse_pindef_v1 | **39.2** | 33.6 | **0.996** | 0.074 | 0.706 | ✅ eval 完成 |

## 首批数据判读(2024-12-23)

**heftdef(防守侧首个证据,自配对读数,交叉验证待补)**:
income 13.8 vs 基线 22.3(−38%,远超噪声带),且 **d_mean 与基线完全相同
(0.674)**——heft defender 不靠贴得更近,而是在同等距离上防得更好,
是运动先验质量(反应速度/封堵姿态精度)的直接体现。若交叉矩阵确认,
assay 对 defender 能力的判别效度即成立。hit 0.81(vs 0.954)与
core_share 0.145(vs 0.109)同向支持"防守质量提升"解读。

## 结果判读(2024-12-23,自配对读数,交叉验证待补)

**核心答案: assay 判别效度成立,且是定性级响应。**

1. heft attacker(+77%): 不只是分数差异而是**格斗形态相变**——
   core_share 0.457(4×基线)、torso 命中 138(vs 33)、d_mean 0.842 中远距离作战、
   史上首次 head hit。对比基线 clinch 蹭踢,heft 打的是舒展的中距 roundhouse;
2. pintracker-l **双侧崩盘**: 攻击 hit 0.26 挥空,防守被 hit 0.996/mid×334 屠杀。
   外部 benchmark 先验在 combat 高动态跟踪上不成立(边界声明的预判兑现)——
   pintracker 运动先验覆盖不了对抗性踢腿执行;
3. 能力排序(自配对): 防守 heft>>supermimic>>pin; 攻击 heft>>supermimic>>pin;
4. **方法论推论: tracker 是当前 assay 最大单一能力变量(±80%),
   比批量构成/预算拓扑影响大一个数量级——assay 横向比较必须锁死 tracker,
   否则 tracker 差异淹没一切协议变量**;
5. 待办: 交叉矩阵分解(heftatk 高收入中多少来自攻击强 vs 互适)、
   heftatk 视频验证踢法形态、pintracker 崩盘的根因诊断(跟踪误差 vs 接口语义)。

## 完整数据附录(2024-12-23 收割)

训练墙钟(16gen×50upd,分卡独占): heftatk 3362s/learner(4.20s/iter),
pinatk 3508s(4.39), pindef 3519s(4.40), heftdef 3272s(4.09)——
tracker 替换对墙钟影响 ±7% 内,与基线 4.36 同量级。

eval 详表(canonical nenv16×300macro):

| run | income | exec | hit | miss | core | d_mean | tier(shin/mid/torso/head) | pass(foot/shin) |
|---|---|---|---|---|---|---|---|---|
| 基线 v3_2gpu | 22.3 | 20.2 | 0.954 | 0.046 | 0.109 | 0.674 | 98/173/33/0 | — |
| heftatk | 39.5 | 27.1 | 0.909 | 0.091 | 0.457 | 0.842 | 2/163/138/1 | 0.994/0.775 |
| pinatk | 4.1 | 27.4 | 0.260 | 0.740 | 0.000 | 0.736 | 30/25/0/0 | 0.937/0.709 |
| heftdef | 13.8 | 15.6 | 0.810 | 0.190 | 0.145 | 0.674 | 60/93/26/0 | 0.999/0.789 |
| pindef | 39.2 | 33.6 | 0.996 | 0.004 | 0.074 | 0.706 | 30/334/29/0 | 0.997/0.866 |

细节观察:
- heftatk tier 结构反转(shin2→torso138,首次 head×1): 发力点从蹭小腿变为
  躯干中段+上段,是踢法形态相变的定量指纹;
- pinatk miss 0.74 且 pass_rate shin 0.709: 不是不出腿而是踢不中/踢无力,
  排除"接口坏死"可能,倾向运动先验覆盖不足;
- pindef 被 hit 0.996/mid×334: defender 几乎不躲不挡,与 pinatk 同因
  (tracker 跟不上对抗运动)一致;
- heftdef pass_rate 与基线相当但 hit 仅 0.81: 防守生效在"让攻击踢空"
  而非"硬抗",与 d_mean 不变佐证同一机制(位置/姿态而非贴靠)。

## 边界

- tracker 替换同时改变了低层控制接口语义(观测/动作空间适配),行为差异
  是"运动先验+控制接口"的混合效应,不能完全归因于先验质量;
- 单 seed;heft/pintracker 的 benchmark 证据来自外部任务,在 CombatBench
  高动态 roundhouse 跟踪上的实际能力未独立验收——若某 tracker 根本跟不住
  roundhouse 参考,attacker 会退化而非增强,这也是灵敏度证据(反向)。
