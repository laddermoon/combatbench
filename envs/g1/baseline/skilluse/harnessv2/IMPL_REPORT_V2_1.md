# V2.1 实现与验证报告(IMPL_REPORT_V2_1)

> 评审入口。规格:SPEC_V2_1.md(v0.3 定稿);计划:IMPL_PLAN_V2_1.md(P0–P11)。
> 本报告按「实现映射 → 验证证据 → 验证期抓出的 bug → 已知风险与遗留」组织。

## 1. 实现映射(模块 → 代码)

| 计划模块 | 落地 | 关键点 |
|---|---|---|
| P0 打击部位配置 | `strike_parts.py` | 解析用户填写的 STRIKE_PARTS_V2.md;13 席位顺序与库顺序 fail-loud 校验;脚=foot1–7+shin(8 geom),手=1 geom;核心 3 geom(head/torso/pelvis),四肢 30 geom——计数硬校验 |
| P1 打击 sensor | `strike_sensor.py` | seat 无关接触事实矩阵 `[n,2向,4组,四肢/核心]` bool,逐 substep;注入零碰共享代码(harness 自建 env cfg 追加 sensor+删 ko 终止);auto-reset 语义 = prereset 快照 |
| P2 原子表限攻击 | `atom_table.py` 加载过滤 | 13/29 clip 带原子段;防守者合法动作天然不含攻击 clip 内部锚点 ⇒ 防守者永不锁定、每 macro 重决策——无需专门代码路径 |
| P3 倒地终止 | `rslrl_adapter.step` | 防守者倒地=真终止(time_outs=0 不 bootstrap),走 `_force_reset_physical` 显式复位(与随机截断同路径);KO 终止从 env cfg 删除,mjlab 层只剩 round_timeout |
| P4 初始池分角色 | `graph_harness` reset pool | nogetup 461/647 帧;防守者机器人只从 nogetup 子集取(倒地即终止,起身帧开场即终);攻击者保留起身 clip |
| P5 计分+奖励装配 | `strike_scoring.py` + `league_envs._assemble_reward` | 执行=一次连续锁定;半开窗口 [s,e);锁定释放⇒必达 e⇒执行必完整 ⇒ −1 仅在释锁控制步结算,唯一例外回合终止截断;r=sign·K+S,K=hit+miss_pen+R_down·防守者倒地 |
| P6 账本签判定制 | `league_envs._on_macro_damage` | dealt 通道重定向为攻击者视角 K;胜负按段累计 Z 符号(>0 胜/=0 平/<0 负),θ 退役;SegmentTracker/Ledger/PFSP 机制零改动 |
| P7 攻击者只打防守者 | `attack_defender_prob=1.0` | PFSP 采样层 |
| P8 训练脚本/meta 移除 | `train_league.sh` | 14 席位(13 攻击+1 防守)无 meta;meta 代码保留文件但不进编排 |
| P11 标定文档 | `LAUNCH_V2_1.md` | c_idle 盈亏平衡公式 + gen1-2 标定流程 + 症状处方表 |

**显式未动**:锁定机制(locked⇔f<e、掩码三处一致、PPO free 加权内核)、174 维观测、face/dist shaping、combat_damage sensor(仍在,仅物理观察量,不进奖励)。

## 2. 验证证据

| 验证 | 结果 | 说明 |
|---|---|---|
| T-scoring 单测 | **6/6** | 半开窗口边界、1→3 升级增量、−1 结算、截断不罚、robot_b 方向/席位选择性、inference_mode 混合上下文(回归) |
| test_league_env 集成 | **9/9** | 逻辑层:伪造 extras 驱动真实 scorer+assembly 逐分量精确(核心+3/挥空−1/idle 距离门控/w_fs/R_down/防守 sign 翻转);物理层:平躺传送倒地端到端(防守者倒地=真终止不 bootstrap;攻击者倒地不终止);随机截断语义 |
| smoke_v2 全链 | **25/25** | L0 观测契约(174/103)回归守卫;L1 锁定/掩码/in_atom/解锁;L2 **真实数据奖励分解误差 0.00e+00**;L3 PPO 3 updates 无 crash |
| 接触回放验证(用户目检通过) | 数值+视频 | 空放测脚落点 apex(frame30,伸展 0.726m)→ 防守者置于实测落点:**core=4 limb=7,窗口外 0**;挥空档:**0 接触 0 误报**;接触序列符合踢腿穿透物理(四肢→核心→四肢)。视频 runs/strike_validation/v2_hit_at_apex.mp4 / v2_miss_beyond.mp4 |
| P10 编排 smoke | **PASS** | 14 席位×gen3×2update,GPU1-7 每卡 2 席;launch→gen0 barrier→3 代际轮换→**14/14 final_policy.pt** 产出,无 ABORT,监控期约 3.5 分钟;gen03 stats.json V2.1 指标齐全(exec_per_macro/hit_rate/miss_rate/mean_k 链路数值符合未训练策略预期:exec 0.014、hit_rate 0、miss 1.0、K 负、locked_frac 0.23);Hq 随代际 0→0.56 上升(池多样性累积健康) |

## 3. 验证期抓出的三个真 bug(全部已修+回归)

1. **非活跃行伪结算**(T-scoring case4 抓出):回合终止后 locked_own 恒 False,执行结束
   条件 `exec_active & ~locked_own` 缺活跃行掩码,把「回合结束本身」当执行完结结算 −1。
   修:end 条件加 `& act`。
2. **sensor 目标位未移位**(接触回放全零的根因):扫描循环 `role & tgt_bit` 中 tgt_bit 是
   位号(10/11)从未移位成掩码,`& 10`(0b1010)对任何单 bit 角色恒为 0——sensor 逻辑上
   不可能报任何命中。手动复算写对移位所以复算通过、真实 update 失败,伪造接触决定性
   测试分离矛盾定位。顺带按 SPEC §3 移除 force>0 过滤(轻触求解力可归零误杀)。
   修后:伪造接触精确记录 (dir0,grp3,core),重叠隔离真实接触双向触发,回放验证落地。
3. **inference tensor 混合上下文**(P10 第一次编排 smoke 防守席崩溃):
   process_macro 在 rollout inference_mode 内 rebind 使状态变 inference tensor,
   代际热切换(推理模式外)set_attacker 就地下标写入 → RuntimeError 全局 ABORT。
   攻击席运行期不调 set_attacker 故幸免。修:set_attacker/end_episode 全改
   clone-inplace-rebind;新增 case6 混合上下文回归。

过程事实:不变量机制(`锁定期动作!=cont ⇒ raise`)在验证期三次抓住**测试驱动脚本自身**的
掩码泄漏——该机制在非训练路径上确实可靠履职。

## 4. 已知风险与遗留(评审应知)

| 项 | 状态 |
|---|---|
| SPEC §13-C2 非打击倒地也值 ±100(冲撞放倒/tracker 自摔) | 用户裁决不算问题(tracker benchmark 本意);训练统计按是否伴随命中拆开监控 |
| SPEC §13-C4 脚部目标/新接触滤(D3/D4) | 暂缓,「有问题再说」;回放验证未见量级性伪阳性 |
| c_idle/d_atk 初值未标定 | LAUNCH_V2_1 §3 流程就绪,需正式训练 gen1-2 数据 |
| 跨 tracker 评估需 per-robot tracker 驱动 | 训练后待建项,不影响训练 |
| w_dealt/w_taken 管道残留 | 构造参数仍传递但 V2.1 奖励不引用(纯无害残留,日志 wd/wt 打印可忽略) |
| atom_dmg_share 等伤害统计 | 保留作行为观察指标,不进奖励不进账本 |
