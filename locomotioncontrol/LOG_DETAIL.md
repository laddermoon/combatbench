# Controller-under-Combat PoC DETAIL Log

## [2026-12-07 11:35] 读取任务书与环境文档

**Why:** 按任务书要求，先加载根 CLAUDE、combatbench CLAUDE、`envs/g1/DATASPEC.md`、`envs/g1/G1_MJLAB_COMBAT_ENV.md`，确认硬约束和验收标准。

**Result:**
- 固定环境：`envs/g1/mjlab_combat`，200Hz physics / 50Hz control / 30s round / HP-damage contract。
- 动作 contract：每个机器人 29 维 raw joint-position action，`use_default_offset=True`，正式 runner 不 clip。
- combat actor observation 前 97 维与 G1 proprio spec 相同，这为 harness 从仿真内部状态构造控制器私有观测提供了锚点。
- 大文件放 `locomotioncontrol/runs/`，不进 git。

**Next step:** 盘点 C0 SuperMimic checkpoint、动作数据、外部 MotionChallenge/HoloMotion adapter。

## [2026-12-07 11:45] 盘点 C0 与动作库

**Why:** C0 是锚点控制器，必须先弄清 checkpoint 输入格式和 robostriker 数据形态。

**Command:**
```bash
ls envs/g1/baseline/supermimic/runs/full86_warmstart
cat envs/g1/baseline/supermimic/runs/full86_warmstart/config.json
cat envs/g1/baseline/data/robostriker/README.md
```

**Result:**
- C0 checkpoint：`envs/g1/baseline/supermimic/runs/full86_warmstart/policy_best.pt`，best eval 86/86 success、completion 100%。
- C0 actor 输入：`history(10,103)` + `future_reference`；103 = combat 97 维 proprio + 6 维 `motion_anchor_ori_b`。
- reference schema：`root_joint_73_v1`，10 future frames × 73 = 730。
- RoboStriker 数据：`boxing_20251226` 86 个 50Hz MJCF-order clips，包含 root/body/joint pos/vel，适合转换成统一参考动作流。
- 动作 clip 名称无语义标签；需要基于运动学特征切分/选择 guard、advance、retreat、jab、cross 等短 clip。

**Next step:** 调研并下载 MotionChallenge HoloMotion v2.0.0 adapter，确认许可证、checkpoint、输入 contract。

## [2026-12-07 11:55] 外部控制器线索

**Why:** A1 要求至少一个外部开源控制器；任务书优先 HoloMotion v2.0.0 + MotionChallenge adapter。

**Result:**
- 找到官方 adapter：`https://github.com/MotionChallenge-Project/MotionChallenge-holomotion-v2-0-0`。
- MotionChallenge 页面给出 checkpoint SHA256：`b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86`。
- 重要许可证风险：adapter 代码为 Apache-2.0，但 HuggingFace `HorizonRobotics/HoloMotion_models` 标注 `cc-by-nc-sa-4.0`；不能按任务书中“整体 Apache-2.0”处理，RESULTS 需明确记录并只内部评测/不分发模型权重，除非用户另行裁决。
- HoloMotion v2.0.0 官方 release 还支持 HoloBoxing，但本 PoC 只使用 dense tracking 控制器，不使用高层拳击策略。

**Next step:** clone adapter 到本地外部目录，阅读 runtime/admission contract，设计 harness 接口。

## [2025-12-07 12:05] 准入评测第一轮与鲁棒性 harness

**Why:** 验证 C0/C1/C-weak 在统一 combat env 中的迁移后跟踪质量，并补齐 T1-T4 测试骨架。

**Result:** 10 条初始准入 clip 中，C0/C1 均达到 mean completion 0.996、success 9/10；唯一失败 kangning-008 实际因 clip 长 1544 帧超过 30s round timeout，而非摔倒。C-weak mean completion 0.572、success 5/10，显示延迟+噪声劣化有效。发现准入 clip 选择需排除超过 1500 控制步的 clip，已将 kangning-008 替换为 kangning-013，准备复跑。T1-T4 runner 初版已实现并进入 smoke 调试。

## [2025-12-07 12:35] 战术脚本修正与有效接触确认

**Why:** 初版联赛 1500 步全部 HP=100 draw，transition 显示距离从 2m 增至 4m，说明原 advance/retreat 切片不符合战术方向，脚本没有有效交战。

**Action:** 扫描拳击 corpus 中 root-yaw 坐标系下的平移与手腕速度，替换 advance=`kangning-041[860,920)`、retreat=`kangning-025[715,775)`、jab=`kangning-022[900,950)`；状态机改为距离大于 attack range 时持续 advance，并把 attack range 从 1.15m 改为 0.85m。

**Result:** `smoke_tactics_v5` 出现正常 advance→jab/cross→retreat 循环，500 步内 hit_count_taken_b=14、damage_taken_b=0.014。伤害很小但非零，证明接触/伤害链路可用。已启动正式 league_main 与三控制器 T1-T4 robustness。

## [2026-12-07 12:08] 正式实验后台状态

**Why:** 保留续作状态，避免上下文压缩丢失。

**Running/artifacts:** 正式联赛命令正在后台 shell `league_main2` 运行，输出 `locomotioncontrol/runs/league_main.log`，目标 3 controllers × unordered pairs × 20 rounds。T1-T4 robustness 三控制器正在后台 shell `robustness_all` 运行，输出 `runs/robustness_{c0,c1,cweak}.log/json`。修正后 admission 已完成：C0/C1 使用 kangning-013 替代超时的 kangning-008；Cweak mean completion 0.387、success 2/10，验证劣化显著。`smoke_tactics_v5` 确认 500 步 14 hits、damage 0.014。下一步：等待后台任务完成；运行 `locomotioncontrol/scripts/generate_results.py`；检查 BT CI/A3；补 RESULTS；git 只提交 locomotioncontrol 相关文件。

## [2026-12-07 16:55] 联赛统计修正、T2/T4 修正与 seed2 重跑

**Why:** 完成 A3 的独立 seed  ordering-stability 要求，并修复 robustness 中无区分度/无命中的实现问题。

**Action:** (1) BT 统计排除 self-play（自对局只作 sanity check，因为胜负对称、不提供相对强度信息），重新聚合 league_main；(2) T2 改为固定 C0 attacker + 受测控制器执行 advance 参考（guard 会把打击挡在 attack geom 上导致所有控制器 0 hit）；(3) T4 改为受测控制器跑正式 league script 攻击 passive zero-action 假人，并补充首命中手腕速度；(4) T1 增加 20 N·s forward canonical push 视频；(5) 启动 seed=31415926 的第二个 120-round league。

**Result:** league_main 修正后 BT strength C1=5.491、C0=0.586、C-weak=0.311；bootstrap order C1>C0>C-weak 概率 0.965；但后续复核发现 marginal 95% CI 仍轻微重叠（C0 lower 0.351 < C-weak upper 0.511），严格 A3 non-overlap 尚未通过。direct outcomes：C1 vs C0 19-0-1；C0 vs C-weak 12-3-5；C1 vs C-weak 16-1-3。T4 probe 中 C1 hit_rate=1、17 hits；T2 advance receiver probe 中 C1 9 hits。正式 robustness 与 seed2 正在后台运行。

## [2026-12-07 17:12] C-weak 噪声标定复核与 σ=0.01 正式化

**Why:** σ=0.05 的 T4 打靶出现 noise-dominated flailing：mean 64.4 hits / damage≈1.0，远高于 C0/C1；这会污染 A3，因为劣化对照可能通过随机动作获得攻击收益，而不是单纯“跟踪/稳定性变差”。

**Action:** 对比 σ=0.05 与 σ=0.01 准入及 T4 probe。σ=0.01 下 admission 仍 only 2/10 success、mean completion 0.3876（与 σ=0.05 的 2/10、0.3875 基本相同），说明 40ms 状态延迟本身已足以造成准入失败；但 T4 probe 从 64.4 hits/damage≈1.0 降至 14.4 hits/damage≈0.045，攻击行为不再由注入噪声主导。因此将正式 C-weak 标定为 delay=2 control steps + σ=0.01，并把旧 σ=0.05  league/admission/robustness/video artifacts 移到 `runs/archive_sigma005/` 作敏感性存档。

**Result:** 已启动正式 σ=0.01 的两个独立 seed league（各 20 rounds/pair 起步）和 C-weak robustness 重跑。之前为 σ=0.05 准备的 round-extension watcher 已停止，避免混入错误标定的数据。

## [2026-12-07 17:10] robustness 配置接线与视频面板修正

**Why:** 任务书要求 T1-T4 档位、方向、次数固定写入配置；之前 `configs/robustness.yaml` 虽存在但 runner 主要使用硬编码默认值。A6 也要求每对控制器至少一段并排视频。

**Action:** `harness/robustness.py` 现在实际读取 `configs/robustness.yaml` 并传入 T1 magnitude/direction/impulse step/survival threshold、T2 separation、T3 switch/return threshold、T4 separation；`make_video_panels.py` 新增每个跨控制器 pair 的 round000+round001 side-swap hstack 面板。

**Result:** Python compile 通过。已生成 `combat_c0_vs_c1_sideswap_round000_001.mp4`、`combat_c0_vs_cweak_sideswap_round000_001.mp4`、`combat_c1_vs_cweak_sideswap_round000_001.mp4` 和三控制器 push-test panel；正式 σ=0.01 联赛完成后会重新生成对应面板。

## [2026-12-07 17:35] 发现倒地/地面挥击规则漏洞并设计 grounded-press 修正

**Why:** σ=0.01 seed 试运行中，C-weak 在 c0-vs-cweak round000/001 的 root 高度长期低于 0.45m（round000 81% 时间、round001 94% 时间），但 round000 仍以 18:1 hit count 小胜 C0。原因是 env contract 只按 HP 判定胜负，timeout 不惩罚倒地；站立机器人按原脚本出拳/后撤时会弯腰进入缠斗，倒地机器人仍可能用 attack geoms 碰到 torso/head。这会把“稳定性差”错误转化为随机攻击收益，直接威胁 A3 可信度。

**Action:** 做了小样本 pilot（仅用于冻结最终脚本，不并入正式结果）：单纯调整 attack_range 到 0.75/1.0/1.15 不能解决；在脚本中若对手相对己方低超过阈值则持续 advance/press，而不是弯腰 punch-retreat，第一轮可把倒地方 HP 打到 92.15 而站立方约 100，说明该规则能显著惩罚倒地。最终决定采用相对高度条件 `self_root_z - opponent_root_z > 0.25m`；该条件只读对手相对 root position，不读 HP，双方脚本完全一致，且不修改 env/damage/KO contract。

**Result:** `ScriptConfig.grounded_opponent_delta_m=0.25` 成为正式 frozen script 参数。正在完成的 σ=0.01 no-press league 只作为规则漏洞对照存档；正式联赛将用 frozen grounded-press script 从零重跑两个 seed × 40 rounds/pair。后续不再根据联赛结果调整脚本或 C-weak 参数。

## [2026-12-07 17:45] grounded-press pilot 完整结果复核后弃用

**Why:** 前一条日志只基于首轮正面结果；继续看 4-round pilot 后发现该规则并不稳定地有利于站立控制器。absolute-height≈0.45 probe 中 C0 仅 1/4 获胜，且地面缠斗 hit count 上升到数百次，双方伤害都被放大；absolute-height≈0.60 probe 中 C0 3/4，但胜负差极端且受站位/混沌影响。该规则本质上是让双方进入更多 ground contact，可能进一步钻 damage 规则空子，而不是干净地惩罚倒地。

**Action:** 立即将正式 script 恢复为 `grounded_opponent_delta_m=0.0`（禁用），不根据这些 pilot 继续调参。保留代码开关仅作未来研究；正式 RESULTS 将明确记录 no-press 规则下的倒地/地面挥击漏洞。若 A3 在 frozen script + frozen C-weak 下失败，就按 negative result 诚实报告，而不是继续调规则直到显著。

**Result:** 当前 σ=0.01 no-press first-20 league 不受此开关影响（进程在开关引入前启动），将继续作为正式第一轮；随后按预先设定的 40 rounds/pair 补 rounds 20-39。

## [2026-12-07 17:55] 样本量 power 复核：cross-pair 扩展到 60 rounds

**Why:** frozen script + frozen C-weak 的 first-20 cross-pair pilot 显示 modal ordering 已在两个 seed 均为 C1>C0>C-weak，但 C0/C-weak log-strength-ratio bootstrap SE 约 0.34-0.39、mean 约 0.40-0.44；按正态近似，即使 40 rounds/pair 也只能勉强达到 ratio-level 显著，难以满足任务书更严格的 marginal CI non-overlap。继续只跑 40 很可能统计功效不足。

**Action:** 在看到任何 extension round 结果之前，把最终设计预先扩大为：first 20 rounds/pair 含 self-play reference；rounds 20-59 只扩展 cross-controller pairs（self-play 已满足参照要求且不进入 BT/bootstrap）。因此最终 cross-pair 为 60 rounds/pair，self-play 为 20 rounds/pair。`reproduce.sh`、`configs/experiment.yaml` 已同步；runner 增加 `--cross-only` 仅用于 extension batch。该决定是 power-based sample-size decision，不是看到显著性后 optional stopping。

**Result:** 当前 first-20 league 已保留；rounds20-39 与 rounds40-59 作为两个独立 batch 并行运行，之后按 round_index merge 并用 stratified bootstrap 重新统计。后续不再改变脚本、C-weak 或统计方法。

## [2026-12-07 19:30] 60-round 联赛完成、最终统计与 A3 结论

**Why:** 四个 extension batch（main/seed2 × offset20/40）全部完成，cross-pair 达到预定的 60 rounds/pair，需要最终统计并锁定结论。

**Action:** 把 `league_{main,seed2}_b40` 的 per-round JSON 合并进 canonical league 目录（文件名按 round_index 不冲突），用 `scripts/recompute_league_stats.py` 从 per-round 文件重建 summary（bootstrap=1000），再用 `generate_results.py` 重新生成 RESULTS.md。

**Result:** 每 seed 240 rounds（cross 60×3 + self 20×3）。

- league_main：C0 0.506 [0.382, 0.637]，C1 3.96 [2.878, 6.094]，C-weak 0.499 [0.368, 0.657]。C0/C-weak CI 完全重叠；direct C0-vs-C-weak = 24-20-16 接近五五开；modal ordering C1>C0>C-weak 概率仅 0.526。
- league_seed2：C0 0.638 [0.502, 0.784]，C1 3.51 [2.571, 5.232]，C-weak 0.447 [0.334, 0.574]。CI 仍重叠但接近分离；direct 28-10-22 明显偏向 C0；modal ordering 概率 0.974。
- 全部 480 cross-pair 回合 0 次 KO，绝大多数回合以微小 HP 差/平局结束。
- 最终判定：两 seed modal ordering 一致（C1>C0>C-weak）= PASS，但严格的 CI 非重叠在两个 seed 均 FAIL。结论写为"有排序信号，但未达到最严格的 CI 非重叠门槛"，并明确机制：C-weak 的倒地 flailing 利用"倒地无惩罚 + 地面接触计分"规则漏洞压缩了联赛胜负对跟踪劣化的分辨率；robustness card（T1/T2）才是真正有区分度的信号。
- 这是预先确定样本量（60 rounds/pair，power-based）后的诚实阴性结果，未做任何 post-hoc 统计调整。

**Next step:** 更新 SUMMARY/todo，提交推送 locomotioncontrol 相关文件。

