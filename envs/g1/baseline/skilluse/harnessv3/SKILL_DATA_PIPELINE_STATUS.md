# Skill 数据链路与处理现状(harnessv3 / V3.1)

> 日期:2026-12-25
> 范围:说明 `harnessv3` 特别是 V3.1 assay 当前实际使用的 Skill 动作数据从哪里来、如何离线加工、如何在训练/评估时被消费。
> 不把 V3.2 的新 defender-library 设计纳入主线;V3.2 是相邻实验线,本文只在边界处提及。

## 0. 一句话现状

`v31/` 本身**不含原始 Skill 数据,也不生成 Skill 数据**;它消费上游已经构建好的:

1. **Skill Package**(`skill_spec.yaml`):单个攻击技能的语义契约;
2. **dynlib**(`cache/dynlib/<hash>/`):16 个非攻击底座 clip + 1 个当前攻击 clip 的单技能动作库;
3. **skill baseline run root**:提供 `league_config.json`、`skill_spec.yaml`、baseline policy 文件结构等运行契约。

完整链路:

```text
AMASS/ACCAD 人体动捕
  → retarget 到 Unitree G1
  → 人工选段 / atom 标注
  → ELITE 动作库 frame_library_elite
  → materialize 成单个 Skill Package
  → build_dynamic_library 生成单技能 dynlib
  → train_v3.sh 训练/保存 skill baseline run root
  → v31 cell_launcher 装配 (tracker, skill) 细胞
  → v31 训练/评估:锚点动作 + atom lock + strike scoring
```

## 1. 原始数据来源

### 1.1 AMASS → G1 retargeted motion

最上游是 AMASS/ACCAD 人体动捕。原始 smplx 数据在 `combatbench/mocap/amass/`,经过:

- GMR/mink IK retarget 到 G1;
- clip 级地面校准;
- 30fps → 50fps lerp/slerp 重采样;
- 在 50Hz 网格上重构速度场;
- 输出 `mjlab_motion_npz_v2`。

产物根目录:

```text
envs/g1/baseline/data/amass/motions_mjcf/amass_core_v1/
```

关键文件语义见 `envs/g1/baseline/data/amass/README.md`。训练消费的是 npz 时间序列;视频只用于人工核对与标注,不进入训练。

### 1.2 人工选段与 atom 标注

人工在帧对齐参考视频上标注两层窗口:

- `skill_start/skill_end`:一条技能 clip 的有效截取范围;
- `atom_start/atom_end`:不可中断的原子动作核心段。

标注文件:

```text
envs/g1/baseline/skilluse/data/atom_skill/atom_annotations.json
```

示例(`accad_m2ma_punches_e3_cross_left`):

```text
skill_start=20, skill_end=100
atom_start=30,  atom_end=80
```

换算到输出 clip 相对帧:

```text
atom_window_rel = [30-20, 80-20] = [10, 60]
```

人工选段意图还记录在:

```text
envs/g1/baseline/skilluse/data/amassdata_right_front.md
```

当前库采用右前架单面语义,不做镜像扩增;这是为了避免抱架语义在左右镜像后混乱。

## 2. ELITE 动作库的离线构建

离线构建管线主要位于:

```text
envs/g1/baseline/skilluse/data/atom_skill/pipeline/
envs/g1/baseline/skilluse/data/build_library_elite.py
```

### 2.1 截取、加速、padding

处理规则:

- 普通 clip 按人工标注窗口直接切片;
- 转身、起身 clip 做 2x 时间加速:
  - 姿态/位置隔帧抽样 `[::2]`;
  - `joint_vel/body_lin_vel_w/body_ang_vel_w ×2`,保持时间压缩后的物理一致性;
- padding 长度公式:

```text
n_anchor = ceil(L / 5)
T = n_anchor * 5 + 9
```

padding 优先使用源数据后续真实帧;源数据耗尽时重复最后一帧。

### 2.2 锚点化

50fps 帧序列按 stride=5 布设锚点:

```text
1 个锚点间隔 = 5 个控制帧 = 0.1s = 1 个 macro step
```

`frame_library_elite/` 的关键产物:

```text
frame_library_elite/
  padded_clips/*.npz
  padded_clips/manifest.json
  clips_meta.json
  anchor_info.json
  frame_owners.json
  anchor_frames.npy
```

ELITE 库当前为 29 clips / 467 anchors:

- 8 movement;
- 6 defense;
- 7 kick;
- 6 punch;
- 2 getup。

详细台账见:

```text
envs/g1/baseline/skilluse/data/atom_skill/SKILL_LIB_ELITE.md
```

## 3. atom window 的二次加工

`build_atom_segments_elite.py` 把人工标注转换为训练使用的 V2 lock 语义:

```text
s_rel = atom_start - skill_start
e_rel = atom_end   - skill_start
e_v2  = min(ceil5(e_rel), 最后一个锚点帧)
```

锚点按窗口分为:

- `entry`:`f <= s`,可作为技能入口;
- `interior`:`s < f <= e`,不能外部跳入,只能锁定期顺播经过;
- `post`:`f > e`,技能后可自由跳入。

产物:

```text
envs/g1/baseline/skilluse/data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
```

以及相关检查视频、精确标注段 npz、V2 lock 段 npz。

### 3.1 坐标口径坑

`frame_library_elite/clips_meta.json` 中的 `atom_window` 仍是人工标注的**绝对帧号**,不能直接作为运行时窗口。

运行时真正使用的是 dynlib 内 `atom_manifest.json` 的:

```text
atom_window_rel_v2lock
```

或 SkillSpec 中同名字段。

## 4. Skill Package:单个技能的语义契约

`materialize_elite_skill.py` 把一个 ELITE 攻击 clip 包装为 `combatbench.skill/v1` YAML。典型内容:

```yaml
schema: combatbench.skill/v1
skill_id: elite_m2ma_punches_e3_cross_left
source:
  kind: elite_clip
  clip_name: accad_m2ma_punches_e3_cross_left
motion:
  fps: 50
  joint_layout: g1_elite_v1
semantics:
  cat: cross
  attack_type: punch
  atom_window_rel_v2lock: [10, 60]
  allowed_strike_groups: [L_HAND]
```

字段来源:

- `atom_window_rel_v2lock`:来自 atom segment manifest;
- `allowed_strike_groups`:来自 `STRIKE_PARTS_ELITE_SEED.md`;
- `cat`:来自 atom/subtype 标注;
- `skill_hash`:覆盖 spec 语义、攻击 clip npz 字节、clip meta、atom entry、anchor 信息。

`source.path` 与 free-text notes 不进 hash。当前 V3.1 生产技能全部是 `elite_clip`;代码支持 `external_elite_format`,但当前矩阵未使用。

## 5. dynlib:V3.1 真正消费的单技能动作库

`train_v3.sh` 调 `dynamic_library.build_dynamic_library()` 构建 dynlib,缓存到:

```text
/data1/dev/combatbench_v3/cache/dynlib/<dynlib_hash>/
```

构建逻辑:

1. 从 ELITE 29 clips 中删除全部攻击 clip;
2. 保留 16 个非攻击底座 clip:
   - 8 movement;
   - 6 defense;
   - 2 getup;
3. 将当前唯一被测攻击 clip append 到最后;
4. 重新编号 clip、anchor、continuation、frame owner;
5. 生成新的 `atom_manifest.json`;
6. 写入 `v3_library.json` 与内容 hash。

因此每个 dynlib 固定是:

```text
16 个非攻击 base clips + 1 个当前 attack clip = 17 clips
attack_clip_id = 16
```

这保证 V3.1 是单技能 assay:attacker 不能使用其他拳/踢 clip。

当前 `builder_schema=v3dynlib/2`,cache key 覆盖 base npz、attack npz、atom manifest、meta 等内容字节,避免旧库被静默复用。

## 6. 当前 V3.1 使用的主要技能实例

截至 2026-12-25,V3.1 wave1 矩阵登记过 4 个技能;wave2 当前只对 `cross_left` 做稳定性复跑。

| skill key | clip | type/cat | atom window | strike groups | dynlib anchors |
|---|---|---|---|---|---:|
| `cross_left` | `accad_m2ma_punches_e3_cross_left` | punch/cross | `[10,60]` | `L_HAND` | 250 |
| `jab_right` | `accad_m2ma_punches_e2_jab_right` | punch/jab | `[15,30]` | `R_HAND` | 250 |
| `roundhouse_leading_right` | `accad_m2ma_kicks_g11_roundhouse_leading_right` | kick/roundhouse | `[10,75]` | `R_FOOT,R_SHIN` | 253 |
| `roundhouse_left` | `accad_m2ma_kicks_g8_roundhouse_left` | kick/roundhouse | `[0,85]` | `L_FOOT,L_SHIN` | 254 |

对应 baseline run roots:

```text
/data1/dev/combatbench_v3/runs/cross_formal_v1
/data1/dev/combatbench_v3/runs/skill_p_e2_jab_right
/data1/dev/combatbench_v3/runs/roundhouse_formal_v3_2gpu
/data1/dev/combatbench_v3/runs/skill_k_g8_roundhouse_left
```

## 7. baseline run root 提供什么

`train_v3.sh` 训练/写出的 run root 典型结构:

```text
run_root/
  skill_spec.yaml
  league_config.json
  attacker/final_policy.pt
  defender/final_policy.pt
  sync/
```

其中 `league_config.json` 记录:

- `skill.id/hash/cat`;
- `base_library.dynlib_path/dynlib_hash/base_hash`;
- attacker/defender tracker 名称与 checkpoint;
- baseline 训练协议参数。

V3.1 对这些 run root 的使用方式不是重新训练 baseline,而是把它们当作**技能运行契约的载体**。

## 8. V3.1 细胞装配:同 skill 数据逐比特共享

`v31/cell_launcher.py` 对每个 `(tracker, skill)` 细胞:

1. symlink skill baseline run root 的全部内容;
2. 深拷贝 `league_config.json`;
3. 只替换 attacker tracker 的:
   - `name`;
   - `checkpoint`;
   - `checkpoint_hash`;
4. defender tracker 固定为 supermimic;
5. `skill_spec.yaml`、dynlib、baseline 文件通过 symlink 保持逐字节一致。

所以同一 skill 下,不同 tracker 细胞共享完全相同的 Skill 数据;唯一变量是 attacker tracker。

## 9. 训练/评估时 Skill 数据如何被消费

`train_probe.py`、`train_probe_pool.py` 与 `eval_v3.py` 都先从 run root 恢复两个环境变量:

```python
SKILL_LIB = cfg['base_library']['dynlib_path']
V3_SKILL_SPEC = run_root / 'skill_spec.yaml'
```

### 9.1 高层动作 = 锚点 id

PPO 高层策略输出的不是关节力矩,而是 anchor index。每个 anchor 对应:

```text
(clip_id, clip 内帧号 t, 语义 cat)
```

`GraphHarness` 根据 anchor 找到参考帧,tracker 再把参考动作转换为 29 维关节控制目标。

### 9.2 角色动作掩码

`v3_roles.build_role_masks()` 按 anchor `cat` 生成角色掩码:

- attacker:movement + 当前 attack clip,去掉 getup;
- defender:movement + defense,去掉 getup。

这保证 attacker 只有当前单技能,defender 没有攻击动作。

### 9.3 atom lock

`AtomTable` 从 dynlib 的 `atom_manifest.json` 装载攻击 clip 的 atom window 与 entry/interior/post 角色。规则:

- 跳入 entry anchor 即开始技能执行并锁定;
- 锁定期高层动作被强制为 continuation;
- interior anchor 不能作为外部跳转目标;
- 到 atom 末端后解锁。

这套机制是“技能一旦出手必须执行完”的实现核心。

### 9.4 观测中的技能状态

每个 macro 的观测包含:

- tracker 本体观测;
- 当前 anchor category one-hot;
- lock flag / lock remain / atom phase。

因此策略能感知当前技能类别与原子段进度。

## 10. 打击语义与奖励计分

`strike_sensor` 在物理层记录接触事实:

```text
[nenv, direction, 6 strike groups, 4 target tiers]
```

打击组:

```text
L_HAND/R_HAND/L_FOOT/R_FOOT/L_SHIN/R_SHIN
```

目标层:

```text
shin/mid/torso/head
```

脚作为目标是忽略层。 sensor 同时记录:

- `step_hits`:任意接触,判断是否“碰到”;
- `step_force_hits`:接触力超过阈值,用于计分。

`StrikeScorer` 使用 SkillSpec 的 `allowed_strike_groups` 过滤有效打击部位:

- 力阈值 `HIT_FORCE_N=10N`;
- 一次技能执行窗口内所有碰撞组成候选池;
- 不累计,只取最高价值的一次碰撞;
- V3.1 中分值先进入 `pending`,原子段自然结束步一次性交割;
- 执行被倒地重置/截断打断时 pending 丢弃。

零和核心收入:

```text
k_att = hit_points + 20 × defender_falls
```

V3.1 已协议化取消挥空罚:

```python
env.scorer.miss_pen_mag = 0.0
```

attacker reward 为 `+k_att + shaping`,defender reward 为 `-k_att + shaping`。

## 11. baseline policy 在 V3.1 中的真实作用

需要区分:

- **Skill 动作数据**:npz、anchors、atom windows、strike groups;
- **baseline policy 权重**:`attacker/final_policy.pt`、`defender/final_policy.pt`。

当前 V3.1 协议是 cold/random 初始化:

1. `random_attacker_gen.py` 读取 baseline attacker 的网络结构和 `legal_indices`;
2. 全部浮点权重重新随机化,生成 `A0.pt`;
3. D0 使用 `--init cold`;
4. A1 从随机化 `A0.pt` 开始训练;
5. 后续 A/D 代际从本细胞内上一代 checkpoint 续训。

因此 baseline `final_policy.pt` 在 V3.1 中主要用于:

- actor 网络结构模板;
- action/legal index 元数据;
- run root 契约完整性。

它不是当前 V3.1 的 warm-start 权重来源。

注意:`v31/README.md` 中仍有“当前全细胞 warm init 自 skill 基线”的旧开放问题描述;但 `protocol.yaml` 已写明:

```yaml
init:
  attacker: cold_random
  defender: cold_random
```

实际代码路径也已按 cold/random 执行。README 该段相对滞后,后续应修订。

## 12. hash 与可比性边界

当前存在三层容易混淆的 hash:

1. `skill_hash`
   Skill Package 内容 hash,表示“这是一道什么题”。

2. `dynlib_hash`
   动态动作库内容 hash,覆盖 builder schema、skill_hash、base library 内容与 attack clip 内容。

3. `protocol_hash`
   V3.1 assay 协议 hash,覆盖 protocol 固定件及计分相关代码,不表示动作数据本身。

跨 tracker 可比性依赖:

- 同 skill 的 `skill_hash` 一致;
- 同 skill 的 `dynlib_hash` 一致;
- 同协议批次的 `protocol_hash` 一致;
- 只有 attacker tracker 不同。

## 13. 当前已知边界与注意事项

1. **V3.1 不是自由格斗能力测量**
   defender 无攻击动作,测量语义是 offensive skill usability under adaptive defense。

2. **拳/踢跨族数值比较要谨慎**
   计分表结构不同;族内比较更可靠。

3. **视频不是训练输入**
   视频只用于人工标注、检查和验收。

4. **clips_meta.atom_window 不是运行时坐标**
   运行时使用 `atom_window_rel_v2lock`。

5. **V3.1 当前不 warm-start baseline policy**
   旧 README 口径与实际 protocol/code 存在滞后,见 §11。

6. **V3.2 正在旁边演化**
   `harnessv3/v32/` 开始引入独立 defender library/self-contained run root 等设计;本文描述的是 V3.1 现状,不应直接外推到 V3.2。

## 14. 关键文件索引

```text
harnessv3/
  materialize_elite_skill.py   # ELITE clip -> SkillSpec YAML
  dynamic_library.py           # SkillSpec + ELITE base -> dynlib
  train_v3.sh                  # 构建 dynlib + 写 league_config + 启动 baseline 训练
  v3_roles.py                  # attacker/defender 动作掩码
  atom_table.py                # atom lock 数学核心
  strike_sensor.py             # 打击接触物理事实记录
  strike_scoring.py            # 单次执行计分状态机
  train_probe.py               # 单冻结对手 probe 训练器
  eval_v3.py                   # canonical eval 与指标输出
  v31/
    cell_launcher.py           # (tracker,skill) 细胞装配
    v31_assay.py               # V3.1 交替对抗驱动器
    train_probe_pool.py        # 多冻结 defender 池 attacker 训练
    random_attacker_gen.py     # cold random attacker artifact
    protocol.yaml              # V3.1 协议固定件

../data/
  atom_skill/atom_annotations.json
  atom_skill/pipeline/
  atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
  frame_library_elite/
```
