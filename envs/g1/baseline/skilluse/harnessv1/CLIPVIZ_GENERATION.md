# clipviz_ref 跟踪评测视频生成说明

> 本文档说明 `clipviz_ref/<tracker>/<clip>.mp4` 视频的生成机制、语义解读与复现方法。
> 生成脚本: `track_render_clips.py`(单 tracker)+ `render_fleet_v2.sh`(全 tracker 并行舰队)。

## 视频是什么

对每个已注册的 tracker × 动作库每个技能 clip(39 条),生成一段**单机器人、跟踪相机**视频,
画面内容是 **tracker 在物理仿真中实际跟踪该 clip 的结果**——不是参考真值回放。
跟得好坏(漂移/僵硬/摔倒/抖动)在画面里直接可见。

格式与参考真值视频 `data/atom_skill/v2_base/videos/<同名clip>.mp4` **完全同款**
(同一渲染器、同相机、同分辨率 640×360、同 50fps),且**同起点同坐标系**——
可以左右并排逐帧对比 tracker 输出 vs 参考真值。

## 两段式生成管线

```
Phase 1(GPU,mjlab 物理仿真):
  GraphHarness 加载动作库 + tracker 适配器
  对每个 clip:
    1. 显式顺移 robot_a 到该 clip 首帧的参考状态
       (root pos/quat/lin_vel/ang_vel + joint pos/vel 全套,原始世界坐标)
    2. _jump_anchor 跳到首锚点(只做重锚定记账;因机器人已在参考姿态,
       锚定变换近似恒等,参考就在原始坐标系播放)
    3. 逐 macro 选择 continuation 锚点顺播到底,tracker 全程推理驱动机器人
    4. 每个控制步(50Hz,与库帧率 1:1)录制 robot_a 的
       root pos/quat + joint_pos → 存 amass_core_v1 同格式 npz
       (clipviz_ref/<tracker>/rec_npz/<clip>.npz)
    时长 = clip 帧数 + 2 个收尾 macro

Phase 2(CPU,运动学回放渲染):
  复用 data/amass/scripts/render_reference_clips.py——就是生成 v2_base
  参考视频的那个渲染器,零新造轮子。对 rec_npz 里录制的关节序列做
  运动学回放(set qpos + mj_forward,不跑物理),单机器人场景 + 跟踪相机出 mp4。
```

为什么分两段:harness 内逐帧渲染慢且视角是双机器人竞技场全景;录制+离线回放
渲染快 5 倍以上,且视觉格式与参考真值完全一致。

## 关键设计:显式顺移(2026-12-17 修复)

**harness 的 `_jump_anchor` 从不顺移机器人**——它只重锚定参考(把参考轨迹旋转/平移
对齐到机器人当前位置)。这是 combat 训练的正确设计:专员/元策略在战斗中跳转技能时
机器人不能被传送(等于作弊),参考必须迁就机器人。

但评测视频的语义不同:要测的是 tracker 跟踪参考的**本体能力**,必须与参考真值
同起点对比。因此录制脚本在 jump 前显式写态顺移。**修复前所有视频开头都是
`apply_random_init` 的随机姿态(深蹲/躺地),前 ~0.5s 是追赶过程,不能用于判断
跟踪质量**——那批视频已废弃删除。

## 语义解读(看片指南)

| 现象 | 含义 |
|---|---|
| 第 0 帧 | 应与参考视频第 0 帧姿态一致(浮点级);不一致=管线 bug,不是 tracker 问题 |
| 全程稳定贴参考 | tracker 跟踪能力好 |
| 越来越漂移/滞后 | 跟踪误差累积,能力弱 |
| 中途摔倒 | `report.json` 里记 `terminated@macroN`——本身就是失败信号,视频到此为止 |
| 高动态 clip(旋转/起身)崩但静态稳 | 能力边界,正常分化,用于分档 |

建议看片顺序:先 `gencoord/`(现役基线,establish 基准)→ 挑 3 个代表 clip 跨
tracker 横向对比: `accad_m2ma_kicks_g16_double_kick`(长连击)、
`getup_prone_cmu_140_01`(地面起身,最考验弱项)、`accad_m2ma_kicks_g4_spinning_back_kick`(高速旋转)。

每个 tracker 目录下的 `report.json` 记录逐 clip 状态(ok / terminated@macroN / 错误),
`rec_npz/` 保留原始录制数据(可改渲染参数重渲,不用重跑物理)。

## 复现

```bash
cd harnessv1/
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python

# 单个 tracker
MUJOCO_GL=osmesa CUDA_VISIBLE_DEVICES=2 $PY track_render_clips.py \
  --tracker gencoord --out-dir clipviz_ref/gencoord --device cuda:0

# 全舰队(6 泳道 GPU2-7,每 tracker 独立子进程隔离故障,断点续渲)
bash render_fleet_v2.sh clipviz_ref                # 全部已注册 tracker
bash render_fleet_v2.sh clipviz_ref gencoord,pintracker-s   # 指定子集
```

断点续渲:已存在的 mp4 跳过;`--overwrite` 强制重渲。
新 tracker 接入后无需改任何代码——`--tracker <注册名>` 直接可用(接口价值的兑现)。

## 已知局限

- 视频中机器人是与**静止蓝机器人**同场物理仿真的(robot_b idle 站桩),但离线渲染
  只回放 robot_a——若跟踪轨迹撞上 robot_b 会有轻微物理干扰(概率低,clip 原地动作为主)
- episode 终止(摔倒)后不再录制,视频截断——这是有意的,摔倒即失败
- rec_npz 的关节列序已按 xml 序重排,渲染器会校验 joint_names 一致性
