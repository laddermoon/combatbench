# Controller-under-Combat PoC Results

## 直接结论：这把尺子有没有信号？

**有排序信号，但未达到本 PoC 最严格的 CI 非重叠门槛。** 两个独立 seed 的 modal ordering 一致，且 C-weak 通常排在 C0 之后；但是 bootstrap marginal CI 仍重叠，说明在当前伤害规则、回合噪声和样本量下联赛胜负对 controller degradation 的分辨率有限。robustness card 的区分度强于联赛胜负。这个结果应被视为“有信号但不够强”，而不是无条件通过。机制上，480 个 cross-pair 回合中 KO 数为 0，绝大多数回合以接近满血的微小 HP 差或平局结束；主 seed 的 C0-vs-C-weak 直接对阵甚至接近五五开（24-20-16），与 replay audit 一致地指向同一原因——C-weak 因延迟/噪声频繁倒地后仍能通过地面接触得分，而规则既不惩罚倒地也不要求站立状态计分。换言之，在当前伤害规则下，联赛胜负对“跟踪质量劣化”的分辨率被规则漏洞系统性压缩；robustness card（T1 最大可靠冲量 30 vs 10 N·s、T2 伤害 0.045/0.094 vs 0.576）才是本 PoC 中真正有区分度的信号。

## 固定实验合约与脚本参数

- Env：未修改 `mjlab_combat` contract；200 Hz physics / 50 Hz control / 30 s round；raw action `(q_target-default)/scale`，无 clip/tanh/squash。
- Script primitives：`guard`, `advance`, `retreat`, `jab`, `cross`，配置在 `configs/primitives.yaml`；攻击阈值 `attack_range_m=0.85`，出拳后 retreat，clip 开始时重新锚定到当前 root XY 并朝向对手。
- League：3 个控制器；cross-controller pair 各 60 rounds，交替站位；self-play 参照完成前 20 rounds/pair，满足联赛参照要求但不计入 BT strength/bootstrap（对称结果不提供相对强度信息）。
- C-weak：C0 + 2 control steps（40 ms）状态延迟 + 动作高斯噪声 σ=0.01。σ 标定依据：σ=0.05 的 T4 表现为 noise-dominated flailing（64.4 hits、damage≈1.0）；σ=0.01 下 admission 仍 only 2/10、mean completion≈0.388（说明 40ms delay 本身已造成跟踪劣化），正式 T4 降至 22.8 hits、damage≈0.290，明显低于 σ=0.05 的 noise-dominated flailing，更接近“稳定性变差”而非随机攻击增强。

## A1/A2 准入门：本环境跟踪

| controller | clips | success | mean completion | min completion | mean joint err rad | mean root err m | gate |
|---|---:|---:|---:|---:|---:|---:|---|
| c0 | 10 | 10 | 0.999 | 0.998 | 0.092 | 0.270 | PASS |
| c1 | 10 | 10 | 0.999 | 0.998 | 0.083 | 0.222 | PASS |
| cweak | 10 | 2 | 0.388 | 0.078 | 0.179 | 0.319 | FAIL |

C0/C1 通过 completion≥0.8 准入门；C-weak 故意失败，符合有效性对照设计。初始 `kangning-008` 长达 1544 帧，超过固定 30 s round，会造成非控制器原因 timeout，因此准入集使用不超过 round 长度的 `kangning-013` 替代。

## 联赛排名（Bradley-Terry + bootstrap）

### seed 20261207 / league_main

| player | BT strength | bootstrap 95% CI |
|---|---:|---:|
| C0 | 0.5058 | [0.3816, 0.6372] |
| C1 | 3.9629 | [2.8785, 6.0943] |
| C-weak | 0.4989 | [0.3676, 0.6568] |

Direct pair outcomes (controller wins, draws):

| pair | result |
|---|---|
| C0 vs C1 | C0: 5, C1: 55 |
| C0 vs C-weak | C-weak: 20, C0: 24, draw: 16 |
| C1 vs C-weak | C-weak: 6, C1: 49, draw: 5 |

Most frequent bootstrap orders:

- C1 > C0 > C-weak: 0.526
- C1 > C-weak > C0: 0.474

### seed 31415926 / league_seed2

| player | BT strength | bootstrap 95% CI |
|---|---:|---:|
| C0 | 0.6376 | [0.5020, 0.7839] |
| C1 | 3.5099 | [2.5713, 5.2317] |
| C-weak | 0.4469 | [0.3344, 0.5736] |

Direct pair outcomes (controller wins, draws):

| pair | result |
|---|---|
| C0 vs C1 | C0: 5, C1: 54, draw: 1 |
| C0 vs C-weak | C-weak: 10, C0: 28, draw: 22 |
| C1 vs C-weak | C-weak: 8, C1: 47, draw: 5 |

Most frequent bootstrap orders:

- C1 > C0 > C-weak: 0.974
- C1 > C-weak > C0: 0.026

## A3 有效性检验

- 主 seed：C-weak CI upper=0.6568 < C0 CI lower=0.3816，非重叠 = **FAIL**。
- 主 seed 最可能排序：C1 > C0 > C-weak，概率 0.526。
- 独立 seed 最可能排序：C1 > C0 > C-weak，概率 0.974。
- 独立 seed：C-weak CI upper=0.5736 < C0 CI lower=0.5020，非重叠 = **FAIL**。
- 两组 seed 排序一致 = **PASS**。

## A4 T1-T4 robustness cards

T1 是标准化躯干冲量；T2 使用固定 C0 标准 attacker，受测控制器执行 advance 参考以避免完美护架把所有接触都挡在攻击 geom 上；T3 测刺拳中途切换护架后的腕部回位；T4 是 passive zero-action 假人打靶。

| controller | T1 max reliable impulse N·s | T1 survival | T2 mean damage | T2 falls | T3 return s | T3 success | T4 hit rate | T4 mean damage | T4 hit hand speed m/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c0 | 30.0 | 1.00 | 0.045 | 0 | 0.060 | 1.00 | 1.00 | 0.024 | 1.39 |
| c1 | 30.0 | 1.00 | 0.094 | 0 | 0.080 | 1.00 | 1.00 | 0.049 | 1.65 |
| cweak | 10.0 | 0.46 | 0.576 | 8 | 0.100 | 1.00 | 1.00 | 0.290 | 3.04 |

T1 已显示明显区分：C0/C1 与 C-weak 的最大可靠冲量不同。其余指标用于描述行为，不应过度解释小样本差异。

## 外部控制器原生复现与迁移说明

MotionChallenge adapter 自带 hash-pinned LAFAN evidence（`validation/lafan-evaluation.json`）：40 clips 中 24 success、macro completion 0.782、full joint MAE 0.174 rad、prefix joint MAE 0.099 rad；artifact 自身注明独立 CPU trace recomputation passed，但仍要求 separate clean rerun。尝试在本机 clean rerun 时，官方 runtime 的 pinned `torch==2.14.1+cu130`/`cuda-toolkit 13` 与当前 NVIDIA driver（550.163.01 / CUDA 12.4）不兼容，且 benchmark 强制 CUDA；CombatBench torch 2.8 环境又被 protocol engine-version gate 拒绝。因此本 PoC 不能把“本机原生 clean rerun”标记为完成；已完成的是同 sha256 ONNX 权重的本地转换、adapter 原生证据核对及 CombatBench 内迁移准入。这是基础设施/版本迁移限制，不是控制器失败证据。

许可证也需裁决：adapter repository 为 Apache-2.0，但 Hugging Face `HorizonRobotics/HoloMotion_models` 元数据在下载时显示 `cc-by-nc-sa-4.0`。在正式分发/商业使用前必须确认权重许可证。

## A6 可视化

- 正式 league 视频：`runs/league_main/pair_*/videos/round_000.mp4` 与 `round_001.mp4`（两局交换站位）。
- 推力测试单控制器视频：`runs/robustness_{c0,c1,cweak}/videos/t1_push_forward_20_trial0.mp4`。
- 每对控制器 side-swap 并排面板：`runs/video_panels/combat_{c0_vs_c1,c0_vs_cweak,c1_vs_cweak}_sideswap_round000_001.mp4`；推力面板：`runs/video_panels/push_test_c0_c1_cweak_20ns.mp4`。

## 复现

```bash
cd /data1/mono/things/combatbench
bash locomotioncontrol/reproduce.sh
```

大文件均在 gitignored 的 `locomotioncontrol/runs/` 下。

## 成为正式平台入口最大的三个障碍

1. **原生环境与执行器语义迁移**：外部 tracker 常假设自己的 PD/仿真资产/观测契约；combat executor 是否允许控制器声明 kp/kd 需要平台规则裁决。
2. **可复现性与独立样本**：当前 env reset 无随机化，回合间差异主要来自 GPU 数值非确定性、站位交换和 C-weak 噪声；正式平台需要 env 合约内定义的初始状态扰动或更多独立条件。
3. **打击/倒地/伤害规则标定**：当前 HP 伤害很小，KO 只由 HP<=0 触发，timeout 不惩罚倒地。replay audit 中 σ=0.01 C-weak 在 c0-vs-cweak round000/001 分别有 81%/94% 时间 root height<0.45m，却仍可通过地面/缠斗接触获得 hits，甚至赢下小 HP 差回合；护架 geom 接触不计分也会影响 T2 设计。我们 pilot 过“对手相对变低则 advance/press”的脚本修正，但它把双方拖入更多 ground contact、hit count 升至数百且胜负不稳定，因此没有采用。正式平台需要明确倒地惩罚、有效打击、格挡和 ground-contact 规则。

## 其他 caveats

- PoC harness 按任务许可读取内部仿真状态构造各控制器观测，不是正式提交契约。
- bootstrap 以 round 为重采样单位；如果底层物理非确定性不足，置信区间会偏乐观。
- C1 的强势结果不应直接解释为原生质量强于 C0，因为二者训练分布、参考迁移和资产 FK 均不同；应解释为在这套固定迁移合约下的 combat-tracking 表现更强。
