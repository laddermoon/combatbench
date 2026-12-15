# Benchmark Harness V1 固化方案:从 Tracker 到主策略的端到端流水线

> 版本:v1 冻结(2026-12-15) · 状态:已全流程验证
> 验证产物:spec_v2(21 专员)+ meta_spec_v1(元组合主策略,vs 专员池胜率 56%,场均输出 0.69)
> 已知改进项(T1 防守移动硬约束 / T2 倒地起身 / T3 技能整段执行)不在本版内,见 BENCHMARK_HARNESS_PLAN_V1.md §9

## 0. 总览

```
输入: 一个 tracker(运动跟踪策略 checkpoint)
输出: 主策略(元组合架构:21 选 1 元路由 + 冻结专员执行)

阶段0  tracker 接入与验证        (~半天,一次性)
阶段1  21 专员训练               (~2.3h,6 卡并行)
阶段2  元组合主策略训练          (~45min,单卡)
阶段3  评估验收 + 视频           (~30min)
```

设计要点回顾:主策略采用**元组合**而非端到端。端到端已在 v1 实验中证伪——
1044 锚点动作空间 × 0.1s 自由重决策下,攻击动作从未完整执行(伤害输出为 0,
对照实验见 runs/main_v2 vs runs/meta_spec_v1)。元组合把"技能执行"外包给专员,
元策略只学"何时用哪招",绕开碎片化解。

## 1. 阶段0:Tracker 接入(每个新 tracker 必做)

### 1.1 硬性前置

1. tracker 必须能在 **mjlab(MuJoCo Warp)+ G1 29-DoF** 闭环运行
2. 动力学兼容性验证:用 xmlswap 方法(在他们 env 里换我们的 G1 XML)跑标准技能,
   拳/踢/格挡跟踪质量不掉即为兼容。方法论与实例:
   `combatbench-research/learn/reproduce/supermimic/scripts/render_motion_tracking_xmlswap.py`
   (实测踝耦合腱有无对拳/格挡影响 <±0.005,踢腿 -0.035 内)
3. 技能覆盖验收:至少覆盖 拳(jab/hook)/踢(front/roundhouse)/格挡/移动 无 early termination;
   **高动态踢腿是区分度项目**,ground 动作是已知弱项(起身俯卧 2x 只有 0.66)

### 1.2 接入点

`scripts/graph_harness.py` 是 tracker 的宿主:macro 决策(0.1s)→ 锚点 clip 顺播 →
每控制步(50Hz)构造该 tracker 的观测(参考窗+本体历史)→ 输出 29d 关节目标。
**每个 tracker 观测格式不同,必须在 harness 里写适配层**(参考现有 supermimic 适配)。
记录接口规格:观测维度/参考窗长度/本体历史/动作缩放/PD。

## 2. 动作库(固定,与 tracker 无关)

`data/frame_library_amass_rf/`:40 clips(movement 8 / defense 12 / kicks 10 / punches 10),
右前架单面无镜像,1044 锚点(5 帧间距)。构建方案见 `data/DATA_PROCESSING_PLAN.md`。
**竞赛语义下动作库是标准件,所有参赛者共用;tracker 差异体现在执行质量上。**

## 3. 阶段1:专员训练(21 进程,~2.3h)

### 3.1 角色定义(掩码机制)

```
专员 0-19: 攻击专员 = 全部移动 + 固定 1 个攻击 clip 的锚点
专员 20:   防守专员 = 全部移动 + 全部防守 clips
实现:     共享 1044 锚点空间,actor 输出层前加合法动作掩码(-1e9 logit 偏置)
          掩码表生成: scripts/specialist_common.py build_masks()
```

### 3.2 编排与奖励

```
对手配比: 攻击专员 70% 打防守专员 + 30% 打其他攻击专员;防守专员均匀打全部攻击专员
同步:     每 100 update 快照交换(diversity_sync)
奖励:     w_hit=100(伤害差) - w_face×面向带外偏离 - w_dist×距离超程 - 倒地罚
          面向豁免带: 对手在右前方 30°~90° 扇区(右前架语义)
          防守专员 w_dist=0.2(10 倍,逼它留在打击圈),攻击专员 w_dist=0.02
          d_free=0.7m 全局
预算:     2000 update/专员(经阶梯赛验证的性价比拐点内)
```

### 3.3 启动

```bash
cd envs/g1/baseline/skilluse/scripts
bash launch_specialists.sh runs/spec_vN 2000
# 21 进程自动分配到 GPU2-7,同卡错峰 60s,全程 ~2.3h
```

### 3.4 验收门(不过门不进入阶段2)

```bash
# 6 路并行,每路 3-4 席
python specialist_eval.py --run-root runs/spec_vN --seats 0,1,2,3 --device cuda:0
```

判据(v2 实测参照):平均伤害输出 ≥0.4;零伤害专员 ≤8/20(弱招式存在是允许的,
按竞赛哲学那是 tracker 天花板);防守者不被碾压、无龟缩 cheese。
行为视频:viz_specialist.py 逐席位渲染,人工抽查 3-5 场。
**红方=攻击者 robot_a,蓝方=防守者 robot_b(颜色约定已实测验证)。**

## 4. 阶段2:元组合主策略训练(单进程,~45min)

```bash
CUDA_VISIBLE_DEVICES=2 python train_meta_spec.py \
  --run-dir runs/meta_spec_vN --num-envs 1024 --device cuda:0 \
  --total-updates 2000 --p-defender 0.4
```

机制:

```
元动作: 21 维 categorical,commit=1 每 macro(0.1s)重选
执行:   被选专员 masked actor 对当前观测 stochastic 推理出锚点
对手:   21 冻结专员池,防守者 40% 加权(进攻课程需要沙袋,与端到端版变量受控)
        ——注意对手推理必须走带掩码的 stochastic forward,不能裸 logits 采样
        (泄漏实测仅 0.05% 但卫生成本为零)
```

冒烟验证判据:初始熵 ≈ ln(21) = 3.04。

## 5. 阶段3:评估与产出

```bash
python meta_spec_eval.py --seats 0,1,2,3 --device cuda:0 --out-prefix out
# 逐一对阵 21 专员,各 24 局:net/W-L-D/dealt/taken/dist/切换率/持续时长
```

v1 实测基准线(供后续版本对照):

```
胜率 56%(W281/L74/D149),场均输出 0.689,被击 0.456,平均 net +0.232
全胜: roundhouse/push/front/capoeira/hook#15/defender
败北: jab×2/spin_back/roundhouse#9(最强攻击专员,合理的输法)
切换率 0.52-0.90,平均持续 1.1-1.9 macro —— 碎片化明显但强度已现,
技能使用集中于 jab(28.8%),踢腿库基本闲置 = T3 的 upside 空间
```

产出物:`runs/meta_spec_vN/final_policy.pt`(actor+critic)+ 冻结专员目录 `runs/spec_vN/`。
部署时需要:元 actor + 21 专员 actor + 掩码表,推理路径同训练。

## 6. 端到端成本核算(单 tracker 一轮)

| 阶段 | 时长 | 资源 |
|---|---|---|
| tracker 接入验证 | ~半天一次性 | 1 卡 |
| 专员训练 | ~2.3h | 6 卡 |
| 元训练 | ~45min | 1 卡 |
| 评估+视频 | ~30min | 6 卡并行 |
| **合计** | **~4h** | |

## 7. 已知边界(v1 不含)

- T1:防守者仍有快速移动,靠奖励而非机制约束留在圈内
- T2:倒地即终结,无起身(getup clips 已备好,跟踪验收俯卧 2x=0.66 可入库)
- T3:技能整段执行(入口限定+不可中断)——预期显著提升踢腿利用率,是 v2 最大 upside
- 泛化:主策略对冻结池内对手有针对性,对陌生对手(如 div4 风格)表现未测,
  作为 benchmark 这是可接受的(各家同流程),作为"最强格斗智能"不是终点
