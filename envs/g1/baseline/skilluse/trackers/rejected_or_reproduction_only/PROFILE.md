# UniTracker / ASAP / OmniH2O / ExBody / HuB / InternHumanoid / EGM / RoboStriker / KungfuBot-PBHC

## 结论

**淘汰或仅复现线索，不进入本轮候选。** 主要原因是未找到开放通用 dense tracker 权重、不是 G1 29DoF dense tracking、或许可/平台不匹配。

## 权重与许可

- UniTracker：项目页/论文存在，但未找到明确公开 checkpoint；且固定 wrist/23DoF。
- ASAP：MIT、代码和 motion 数据开放，但主要是 HumanoidVerse/IsaacGym per-skill/delta-action 框架，未确认公开通用 G1 tracker 权重。
- OmniH2O/ExBody/ExBody2：teleop/task-specific，未找到适合 G1 29DoF dense tracking 的官方通用权重；部分许可非商用或不明。
- HuB：balance/task-specific，不是 general dense motion tracker。
- InternHumanoid：仓库 MIT，但文档仍显示 checkpoint TODO/未确认发布。
- EGM：未找到开放代码/权重。
- RoboStriker：本地已有移植与拳击 motion，但上游 preview 无正式通用 tracker 权重；它是 combat skill-specific 研究方向，不是开放通用 tracker。
- KungfuBot/PBHC：与高动态动作高度相关，代码/示例技能权重有公开迹象，但未确认公开通用 motion-tracking checkpoint；可作为高动态训练方法参考而非本轮直接候选。

## 平台与公开证据

这些项目多数原始平台是 IsaacGym/IsaacLab/HumanoidVerse 或真实机器人 teleop，不满足“已有 mjlab/MuJoCo Warp + G1 29DoF 可运行证据”的优先条件。

## 训练数据与论文指标

未找到完整可审计训练集清单；不要从论文 demo 推断。

## 精确接口 / 适配规格

接口未完全扒取，因为硬门槛（开放通用权重/平台）已不满足；若未来作者发布权重，应重新建 profile。

## CombatBench 衔接成本与验收建议

报告中保留它们是为了防止把论文 demo 误当成“可直接接入的 tracker”。本轮不投入适配。

统一约束：关节顺序、`default_joint_pos`、action scale/clip、PD gains、reset padding 都必须逐 tracker 复刻；本 profile 只说明可接入性和证据，不代表已经通过 CombatBench 高动态踢腿验收。
