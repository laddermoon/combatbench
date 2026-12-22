# IMPL_PLAN_V3 —— Harness V3 实施方案(草案)

> 状态:**草案 v0.1,待评审**。
> 依据:`SPEC_V3.md`(v3.0 草案) + harnessv2 当前实现摸底(2026-12-23)。
> 本文是工程实施方案,不重复论证 benchmark 语义;目标是给出可以按里程碑落地的模块拆分、数据流、改造点、测试与验收。
> 若 `SPEC_V3.md` §13 的默认裁决被用户改判,本文对应小节需同步修订。

---

## 0. 实施目标

实现一个可运行的最小 V3 闭环:

```text
Skill Package + candidate tracker
  → 动态组装单技能动作库
  → mixed-tracker 1+1 attacker/defender 共同训练
  → canonical mixed-tracker eval
  → stats.json + video + pair-level aggregation
```

第一批 pilot 只要求打通:

- ELITE 既有攻击 clip 转出的 Skill Package;
- attacker/defender tracker 均为已注册 adapter;
- 公共 defender tracker = supermimic;
- 1 个 `(skill, tracker)` assay 的 smoke 与 formal 训练评估链路。

实现架构不局限于 `elite_clip`:`external_elite_format` 只要满足 §5.1 的具体包布局,就走同一条 dynamic library pipeline;V3.0 不做自动 retarget/补帧/切分/标注。pilot 先只用 ELITE seed clip,是为了控制变量,不是把 external 推迟到另一套实现。

### 0.1 规则基线冻结审计(复制前置条件)

复制 harnessv2 前必须先冻结“V2.2.2 到底对应哪份代码”。当前仓库存在一个明确陷阱:

- `SPEC_V2_3.md` 写着“已实施”,但 main 上的 `strike_scoring.py` / `strike_sensor.py` 没有 impulse 计分路径;
- tag `v2.3-impulse-draft` 中的对应文件确实含 impulse 实现痕迹;
- 因此 **V3 绝不能从 `v2.3-impulse-draft` 或未来已合并 V2.3 的 main 复制计分链路**。

实施第一步是生成 `ruleset_freeze.json`(可放 run/config,不必单独成文档):

1. 记录复制源 commit hash;
2. 记录 `strike_scoring.py`、`strike_sensor.py`、`league_envs.py` 的 sha256;
3. 记录 grep 审计结果:主奖励路径无 impulse/V2.3 字段,仍为 V2.2.2 接触分层计分;
4. 若届时 main 已并入 V2.3,停止复制,改用最后一个 V2.2.2 主线 commit;禁止“顺手用更新版本”。

建议复制前打轻量 tag(例如 `v2.2.2-ruleset-for-v3`)指向审计通过的 commit,避免后续 V2 演进造成来源漂移。

---

## 1. 总体工程策略

### 1.1 复制独立,不从 harnessv2 import

沿用 V2 的版本隔离原则:

```text
harnessv3/ 不 import harnessv2/ 的 Python 文件;
从 harnessv2/ 复制 → 修改;同名文件尽量同名,便于 diff。
```

原因:

1. V3 的 rules version 固定为 V2.2.2,不能被 V2 后续演进静默污染;
2. V2 自身仍在迭代,直接 import 会让 V3 结果失去版本稳定性;
3. mixed tracker、动态库、单技能角色体系会改动核心文件,复制比加大量兼容分支更清晰。

### 1.2 继续共享的公共资产

| 资产 | 处置 | 理由 |
|---|---|---|
| `trackers/` | 共享,只读使用 | tracker 是被测对象,adapter 注册表必须统一 |
| `data/frame_library_elite` | 共享,只读使用 | 移动/防守基础库与 ELITE seed corpus 来源 |
| `data/atom_skill/` | 共享,只读使用 | ELITE 原子段标注真源 |
| mjlab / sm_port / 环境依赖 | 共享 | 与 V2 相同 |
| `rslrl_v2` | 从 harnessv2 复制到 harnessv3 | PPO 实现必须冻结且与同版规则一致 |

### 1.3 生成物放 `/data1/dev`

遵循 GPU server 数据纪律,默认生成物不放在 repo 内:

```text
/data1/dev/combatbench_v3/
  cache/dynlib/       # 动态动作库 content-addressed cache
  runs/               # assay 训练输出
  eval/               # 可选集中 eval 输出
```

repo 内只放代码、规格、小型测试 fixture;不把大型 cache/run 提交进 git。

---

## 2. 核心架构与数据流

### 2.1 运行时数据流

```text
skill_spec.yaml
    │
    ▼
skill_spec.py  ── validate/hash ──► SkillSpec
    │
    ▼
dynamic_library.py + frame_library_elite
    │
    ▼
derived library cache:
  padded_clips/manifest.json + npz
  clips_meta.json
  anchor_info.json
  atom_manifest.json
  v3_library.json
    │
    ▼
GraphHarness(v3 copy)
    │
    ├── attacker/defender masks(v3_roles.py)
    ├── atom table(仅输入攻击 clip 生效)
    ├── strike scorer(单 attack seat)
    └── mixed tracker pair(dual_tracker.py)
             │
             ▼
       V3LeagueCombatVecEnv
             │
             ▼
       PPO(rslrl_v2 copy)
             │
             ▼
       final policies → eval_v3.py → stats.json/video
```

### 2.2 角色与 seat 的内部表示

实现内部保留 V2 的数值 seat 机制,以最大程度复用 PFSP/sync/version pool:

```text
ATTACKER_SEAT = 0
DEFENDER_SEAT = 1
n_attack = 1
```

这只是 run-local 实现细节,不再是 V2 意义上的全局技能 seat id。对外报告一律使用 `attacker/defender` role 名与 `skill_id`。

好处:

- `league_sync.py` 的 `seat00.pt/seat01.pt` 可复用;
- `PFSPSampler(n_attack=1, active_attack_seats=[0])` 天然成立:
  - attacker 永远以 defender 为对手;
  - defender 永远以唯一 attacker 为对手;
  - version-level PFSP 逻辑不需要重写;
- `StrikeScorer` 继续使用 `[seat→clip]` 形式,只是 `n_attack=1`。

---

## 3. 关键设计决策

### D1. 动态动作库用“派生库缓存”,不重写 MotionLibrary 为纯内存组装

选择:为每个 skill 物化一个 ELITE 兼容的小动作库目录。

原因:

- `GraphHarness`、`anchor_info`、`clips_meta`、`padded_clips/manifest` 已有成熟契约,改动最小;
- cache 可复用,避免每次训练重复组装;
- 文件化便于审计、复现、手工检查;
- 外部 clip 只要满足同一格式即可接入,不需要入侵 harness 主循环。

库组装规则:

1. 固定 base = ELITE 中全部非攻击 clip(移动/姿态/防守/起身,保持原相对顺序);
2. 输入 attack clip 追加在最后,因此 ELITE seed 场景下 `attack_clip_id = 16`;
3. getup clip 保留在库内但锚点仍按 V2.2.2 从双方 mask 中剔除,保持“库存在、动作不可用”的 V2 语义;
4. 重新编号 clip id、anchor fid、continuation;原子段 manifest 同步重写;
5. 所有输出 atomic write,目录名使用内容 hash,重复构建幂等。

### D2. mixed tracker 在 GraphHarness 构造期注入,不做训练后补丁

V2 eval 的 `DualTracker` 是事后替换 `h.tracker`。V3 训练要求 embodiment 一致,不能依赖这种外部补丁时序。

在 V3 copy 的 `GraphHarness` 中新增可选参数:

```python
tracker_pair=None  # ((rb0_name, rb0_ckpt), (rb1_name, rb1_ckpt))
```

- 缺省保持单 tracker 行为,便于调试;
- `tracker_pair` 存在时,在 action_spec 构建完成后实例化 rb0/rb1 tracker;
- 若两侧 tracker name+checkpoint 完全相同,只实例化一个 adapter 复用;
- 否则用 `RoleDualTracker` facade 按 rb 路由;
- 对每个真实子 tracker 分别执行 `validate_body_requirements` 与可选 `bind_harness`。

训练进程映射:

| process | learner | rb0 | rb1 |
|---|---|---|---|
| attacker learner | attacker | attacker tracker | defender tracker |
| defender learner | defender | defender tracker | attacker tracker |

canonical eval 固定 `rb0=attacker tracker, rb1=defender tracker`。

### D3. 不重写 PFSP;把 13+1 坍缩为 1+1

现有 `PFSPSampler` 在 `n_attack=1` 下已经自然满足 V3 语义:

- attacker seat 0 的 Level1 opponent 永远 defender seat 1;
- defender seat 1 的 Level1 opponent 永远 attacker seat 0;
- Level2 仍按版本 `1..g-1` 做 PFSP,并保留 latest 混合;
- 段账本 key 仍是 `(seat, gen)`。

因此 V3 不写新的对手采样数学,只做配置收窄与命名/元数据适配。

### D4. 计分状态机不改数学,只替换 seat metadata 来源

`strike_scoring.py` 已经是 seat-general 状态机,可以原样复制。

需要替换的是输入:

```text
attack_clip_ids = [dynlib.attack_clip_id]
seat_groups = [1,6] bool,由 SkillSpec.allowed_strike_groups 生成
```

`strike_parts.py` 中 geom/group/tier/GROUP_VALUES 常量继续复制复用;固定 `STRIKE_PARTS_V2.md` 表格不再是真源,只作为生成 ELITE Skill Package 的输入材料。

### D5. 外部表现目录用 role 名,sync 内部仍用 seat 数字

对外 run root:

```text
run_root/
  attacker/
  defender/
  eval/
  league_config.json
  skill_spec.yaml
```

sync 快照内部可继续叫 `seat00.pt/seat01.pt`,但 `league_config.json` 必须明确:

```json
{
  "seat_role_map": {"0": "attacker", "1": "defender"}
}
```

这样既复用 barrier/sync 代码,又避免外部分析时把 seat0 误解成 V2 roundhouse seat。

---

## 4. 文件级实施清单

### 4.1 新增文件

| 文件 | 估计量级 | 责任 |
|---|---:|---|
| `skill_spec.py` | 150-220 行 | Skill Package dataclass、装载、校验、hash、ELITE/external 两类 source 解析 |
| `materialize_elite_skill.py` | 120-180 行 | 从 ELITE clip + STRIKE_PARTS_V2 + atom manifest 生成 skill_spec.yaml |
| `dynamic_library.py` | 250-350 行 | base subset 选择、clip 追加、anchor/continuation 重编号、atom manifest 重写、cache 构建 |
| `dual_tracker.py` | 100-150 行 | per-rb tracker facade、same-tracker 优化、reset/act 路由、验证/绑定辅助 |
| `v3_roles.py` | 100-150 行 | attacker/defender mask、role 常量、category vocabulary、单技能 attack metadata |
| `v3_strike.py` | 60-100 行 | SkillSpec.allowed_strike_groups → `[1,6]` bool matrix |
| `v3_envs.py` | 250-400 行 | 基于复制的 league env 改造:tracker_pair、单技能 scorer、动态库注入 |
| `train_v3_specialist.py` | 250-350 行 | 单 learner 训练入口,复制改造 `train_league_specialist.py` |
| `STRIKE_PARTS_ELITE_SEED.md` | 小 | 从 V2 固定打击表复制的只读迁移 fixture,仅用于生成 ELITE Skill Package |
| `train_v3.sh` | 150-220 行 | 1+1 编排、config 写入、进程监控 |
| `eval_v3.py` | 300-450 行 | canonical eval、指标计算、stats schema、video |
| `aggregate_v3.py` | 120-200 行 | pair-level 结果扫描/汇总/导出 |
| `test_v3_*.py` | 若干 | 见 §7 |

### 4.2 从 harnessv2 复制并修改

| 文件 | 修改量 | 修改点 |
|---|---|---|
| `graph_harness.py` | 中 | `tracker_pair` 注入;atom manifest/attack clip ids 改为显式输入;不再 import specialist_common;其余物理/倒地/锁定逻辑不动 |
| `rslrl_adapter.py` | 小 | 允许传入动态 lib 与 tracker_pair;其余 VecEnv/reset/truncation 逻辑不动 |
| `league_envs.py` | 中 | numeric seat 仍复用,但 attack metadata/scorer groups 改为构造注入;移除固定 13/ELITE 默认依赖 |
| `league_pool.py` | 基本不改 | `n_attack=1` 直接使用;只加单角色配置测试 |
| `league_sync.py` | 基本不改 | seat 文件机制复用;如需 role 元数据只增加 payload 字段 |
| `dyn_masked_categorical.py` | 不改 | 动态掩码核心 |
| `atom_table.py` | 小 | 已支持 manifest_path;仅需确认外部 SkillSpec 生成的 entry schema 完全兼容 |
| `strike_sensor.py` | 不改 | 五层接触物理事实 |
| `strike_scoring.py` | 不改或小 | 数学复用;若需要只改注释/类型文档 |
| `strike_parts.py` | 小 | 保留常量;固定表解析不再被 V3 训练路径调用 |
| `rslrl_v2/` | 复制不改 | PPO 语义冻结 |
| `test_league_env.py` / `test_league_pool.py` | 复制改造 | 作为 V3 测试基础 |

### 4.3 不复制

- meta 训练相关:`train_league_meta.py`、meta eval 工具;
- cross tracker matrix:`aggregate_cross_eval.py` 的矩阵语义不复制,仅借鉴 stats 计算;
- V2 chain shell 中只属于 13+1 全量 league 的部分;
- V2 历史 review/result 文档。

---

## 5. 模块实施细节

### 5.1 `skill_spec.py`

核心接口:

```python
@dataclass(frozen=True)
class SkillSpec:
    schema: str
    skill_id: str
    display_name: str
    source: dict
    motion: dict
    semantics: dict
    provenance: dict
    skill_hash: str

def load_skill_spec(path: str|Path) -> SkillSpec: ...
def validate_skill_spec(raw: dict) -> None: ...
def compute_skill_hash(payload: dict, artifact_blobs: list[bytes]) -> str: ...
```

实现要点:

1. YAML/JSON 都允许,但落盘统一 YAML;
2. 校验顺序固定,错误信息带字段路径;
3. `attack_type` 与 `allowed_strike_groups` 的一致性硬校验;
4. `cat` 只要求非空 snake_case token,不限制既有类别;
5. hash 使用 canonical JSON + 所有影响语义的字节工件 sha256:运动 npz、clips_meta fragment、anchor fragment;不把 notes 纳入;
6. `elite_clip` source 在 materialize 阶段解析成完整自包含 spec,训练路径不再反查固定表;
7. `external_elite_format` 的 `source.path` 在本方案中具体化为一个目录,至少包含:
   - `<clip_name>.npz`:50fps ELITE runtime 帧数据;
   - `clips_meta.fragment.json`:该 clip 的 meta 片段;
   - `anchor_info.fragment.json`:该 clip 的锚点 fragment(stride=5);
   缺任何一个文件都 fail loud。此目录布局是实现层契约,用于消除 spec 中 “path” 指向不明的歧义。

### 5.2 `materialize_elite_skill.py`

用途:第一批 pilot 不手写 YAML。

输入:

```bash
python materialize_elite_skill.py \
  --clip accad_m2ma_kicks_g11_roundhouse_leading_right \
  --out /data1/dev/combatbench_v3/skills/roundhouse_leading_right.yaml
```

数据来源:

- `frame_library_elite/clips_meta.json`:clip 名、n_anchor、帧数;
- `atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json`:原子段;
- `harnessv3/STRIKE_PARTS_ELITE_SEED.md`:从 V2 固定表复制来的 ELITE seed 用户标注(只读迁移输入,不是 V3 运行时真源;复制是为了避免 harnessv3 反向依赖 harnessv2 文件);
- `anchor_info.json`:类别与锚点 fragment。

输出必须是完整 `combatbench.skill/v1` spec,并附带 provenance 指向上述来源。

### 5.3 `dynamic_library.py`

核心接口:

```python
@dataclass(frozen=True)
class DynLib:
    root: Path
    attack_clip_id: int
    n_clips: int
    n_anchors: int
    base_hash: str
    category_vocab_hash: str
    movement_defense_hash: str

def build_dynamic_library(skill: SkillSpec,
                          base_lib: Path,
                          cache_root: Path) -> DynLib: ...
```

生成内容:

```text
<dynlib>/
  padded_clips/*.npz              # hardlink 优先,失败则 copy
  padded_clips/manifest.json
  clips_meta.json
  anchor_info.json
  frame_owners.json               # 为兼容下游工具生成
  atom_manifest.json
  v3_library.json                 # attack_clip_id/hash/cat vocabulary/base 信息
```

重编号规则:

1. base clip 保持原相对顺序;attack clip 追加最后;
2. `clips_meta.json` 按新 clip id 重写;
3. `anchor_info.anchors` 逐 clip 拼接,anchor `clip/fid` 全部重编号;
4. `continuation` 在同 clip 内指向下一个新 anchor,末锚点 -1;
5. atom manifest entry 使用 clip name 索引,因此 ELITE clip/name 不变时可直接迁移;外部 clip 从 SkillSpec 生成等价 entry;
6. `v3_library.json` 记录 base clip name list,禁止后续因 ELITE 库变化而静默改变 base。

cache key 覆盖:base library hash + skill hash + builder schema version。构建在 tmp dir 完成后 `os.replace` 到最终目录,避免并发训练读到半包。

### 5.4 `v3_roles.py`

职责:

```python
ATTACKER_SEAT = 0
DEFENDER_SEAT = 1

def build_role_masks(dynlib_root) -> dict[int,list[int]]:
    # attacker: movement cats + attack clip anchors - getup
    # defender: movement cats + defense cats - getup

def attack_clip_ids(dynlib_root) -> list[int]:
    return [v3_library_json['attack_clip_id']]
```

注意:

- movement/defense cat 判定只基于 base library,不让输入 attack cat 影响防守动作空间;
- interior 不属于静态 mask 禁区,仍由 free/locked 动态掩码处理;
- `cat` vocabulary 由 dynamic library 本身决定,写入 hash;不要求跨 skill 一致。

### 5.5 `dual_tracker.py` 与 GraphHarness 改造

Facade 设计:

```python
class RoleDualTracker:
    needs_raw_window = False

    def __init__(self, harness, rb0_tracker, rb1_tracker): ...
    def act(self, entity, window, rb): ...
    def reset(self, env_ids, rb=None): ...
```

要点:

1. facade 内部按目标 tracker 的 `needs_raw_window/ref_spec` 自行 gather raw window;
2. `reset(env_ids, rb=None)` 时两侧都 reset;带 rb 时只 reset 对应 tracker;
3. GraphHarness 初始化阶段统一完成 validate/bind,不在训练中途补;
4. same tracker 优化必须在 config 中记录 `shared_instance=true`,避免误以为 embodiment 不同;
5. 不允许 tracker adapter 在 act 中读写对方 rb 状态;现有 adapter 契约已按 rb 分槽,测试中显式验证。

GraphHarness 修改集中在 tracker 构建段,不动:

- macro/atom/lock 主循环;
- reset/fall reset;
- strike sensor 注入;
- obs/history 逻辑。

### 5.6 `v3_envs.py`

以复制的 `LeagueCombatVecEnv` 为底,改造点:

1. constructor 接收:
   - `dynlib_root`
   - `skill_spec_path`
   - `learner_role` / `agent_id`
   - `attacker_tracker_spec` / `defender_tracker_spec`
2. 根据 learner role 计算 rb0/rb1 tracker pair,传给 GraphHarness;
3. `n_attack=1`、`masks={0: attacker_mask, 1: defender_mask}`;
4. scorer:
   - attacker learner: `set_attacker(allids, rb=0, seats=0)`;
   - defender learner: opponent reassignment 时 `set_attacker(env_ids, rb=1, seats=0)`;
5. `own_attack_clip = dynlib.attack_clip_id` only for attacker;
6. 奖励/塑形/段账本逻辑不改;
7. stats 增加 V3 字段:skill_id、tracker pair、role、dynlib hash。

由于 defender 动作空间不含 attack clip,defender 自身永远不会被 scorer 配置为 attacker;scorer 只描述对面 attacker 的打击事件。

### 5.7 `train_v3_specialist.py`

从 `train_league_specialist.py` 复制,主要变化:

CLI:

```text
--role attacker|defender
--skill-spec path
--dynlib path
--attacker-tracker name [--attacker-checkpoint path]
--defender-tracker name [--defender-checkpoint path]
--base-seed int
```

内部映射:

```text
attacker → agent_id 0, seed = base_seed
defender → agent_id 1, seed = base_seed + 101
```

启动时必须把 tracker checkpoint 解析成实际路径并记录 sha256;尤其默认 checkpoint 不能只记 `null`,否则 config 不可复现。

保留:

- gen/update loop;
- gen0 初始快照;
- barrier;
- checkpoint/resume;
- stats.json;
- final_policy.pt。

版本 payload 增加:

```json
{
  "role": "attacker|defender",
  "skill_id": "...",
  "skill_hash": "...",
  "tracker_pair": {"attacker": "...", "defender": "..."},
  "dynlib_hash": "..."
}
```

### 5.8 `train_v3.sh`

概念命令:

```bash
bash train_v3.sh \
  --skill /data1/dev/combatbench_v3/skills/roundhouse.yaml \
  --atk-tracker supermimic \
  --run-root /data1/dev/combatbench_v3/runs/roundhouse_sm_seed0 \
  --gpus 0,1 \
  --seed 0
```

流程:

1. 解析/校验 skill spec;
2. 调 `dynamic_library.py` 预构建 cache(避免两个 learner 并发抢建);
3. 写 `league_config.json`;
4. 启动 attacker/defender 两个进程;
5. 监控 final policy / ABORT;
6. 可选 `--eval` 在训练成功后自动调用 `eval_v3.py`。

席位少于 GPU 时允许空闲;只有一张 GPU 时两个进程同卡串行/并行由 `--gpus` 与既有显存策略决定,初版不做自动调度优化。

### 5.9 `eval_v3.py`

输入优先从 run root 读取:

```bash
python eval_v3.py --run-root ... --mode stats
python eval_v3.py --run-root ... --mode video
```

canonical 构成:

```text
robot_a = attacker final policy + attacker tracker
robot_b = defender final policy + defender tracker
```

实现可大量借鉴 `cross_eval_v22.py`,但删除多 seat 循环与 cross pairing:

- `N_ATTACK=1`,只评输入 skill;
- stats 输出改为 SPEC_V3 schema;
- metrics/raw 同时落盘;
- null/NaN 规则严格执行;
- video overlay 增加 skill_id/tracker/hash 简短标识。

### 5.10 `aggregate_v3.py`

输入若干个 run root 或 eval stats 文件,输出 pair-level 表:

```text
skill_id, skill_hash, attacker_tracker, attacker_checkpoint_hash,
defender_tracker, defender_checkpoint_hash, seed,
zero_sum_income_per_min, hit_points_per_min, ...
```

规则:

- 不 cross-pair;
- schema/rules/base hash 不同的行必须分开展示或显式标记,禁止静默合并;
- 多 seed 聚合按 raw count + sim_minutes 加权,不直接平均 rate;
- 输出 csv + json 两种格式,csv 供人工,json 供后续报告。

---

## 6. 里程碑与交付物

### M1 — 数据契约与动态库基础

交付:

- `skill_spec.py` / `materialize_elite_skill.py` / `dynamic_library.py`;
- roundhouse + jab 两个 ELITE skill spec;
- 纯 CPU 单测通过。

验收:

- 生成的 dynlib 可被 GraphHarness 读取;
- anchor/continuation/atom/hash 不变量全绿;
- 同一输入重复构建 byte-identical。

### M2 — 单技能 harness 与角色掩码

交付:

- harnessv3 基础复制完成;
- `v3_roles.py` / `v3_strike.py`;
- GraphHarness 动态 atom/attack metadata 注入。

验收:

- attacker/defender 掩码正确;
- 锁定期 continuation 不变量无违反;
- 单 tracker supermimic 下可以随机/脚本动作跑若干 macro 不崩。

### M3 — mixed tracker 训练态注入

交付:

- `dual_tracker.py`;
- GraphHarness `tracker_pair`;
- fake tracker 单测 + real tracker smoke。

验收:

- attacker/defender 两种进程视角的 rb→tracker 映射正确;
- fall reset 只 reset 倒地侧 tracker history;
- same-tracker 优化与双 tracker 路径都能跑通。

### M4 — 1+1 训练闭环

交付:

- `v3_envs.py` / `train_v3_specialist.py` / `train_v3.sh`;
- attacker/defender sync、PFSP、stats、final export。

验收:

- smoke `3gen×2update×64envs` 双进程完成;
- 无 mask/scorer/tracker 方向错误;
- league_config 完整可复现。

### M5 — eval 与 aggregation

交付:

- `eval_v3.py` / `aggregate_v3.py`;
- stats.json + 30s video。

验收:

- eval schema 通过校验;
- canonical rb mapping 正确;
- aggregate 不按矩阵 cross-pair,只汇总 pair-level rows。

### M6 — pilot 验收

按 `SPEC_V3.md` §15:

1. roundhouse × supermimic;
2. jab × supermimic;
3. 一个非 supermimic candidate tracker 对照。

验收判读:

- 工程不变量全绿;
- attacker 有非零 skill usage;
- 视频中确实使用指定技能;
- 指标与直觉不冲突;
- 记录成本、显存、吞吐,为正式预算/seed 数决策提供数据。

---

## 7. 测试方案

### 7.1 纯单元测试(CPU,快速)

| 测试 | 内容 |
|---|---|
| `test_skill_spec.py` | 合法 ELITE spec;缺字段/非法 atom/非法 strike group/非法 cat/hash 稳定性 |
| `test_dynamic_library.py` | clip 顺序;attack_clip_id;anchor 数;continuation;atom manifest;cache 幂等 |
| `test_v3_roles.py` | attacker/defender mask;getup 剔除;defense/attack 隔离;interior 不作跳转目标 |
| `test_v3_strike.py` | allowed groups → bool matrix;非法组合 fail loud |
| `test_dual_tracker.py` | fake tracker act/reset 路由;raw window 按需构建;rb-specific reset |
| `test_league_pool_v3.py` | `n_attack=1` 下 PFSP seat 分布坍缩、version 分布与 V2 公式一致 |

### 7.2 计分/掩码回归

- 复制 V2 构造性 strike scorer 测试,改成单 seat 输入;
- 同一接触序列在 V2 fixed-table 与 V3 SkillSpec provider 下得分一致(以 ELITE roundhouse 为对照);
- 动态掩码三处一致:learner rollout、opponent inference、eval inference。

### 7.3 GPU/仿真集成测试

- `supermimic × roundhouse` 单 env 手工动作序列:跳 entry → continuation → unlock;
- fall reset 后 tracker routing 不串 rb;
- smoke training 全链路;
- eval stats/video 全链路。

### 7.4 故障注入

- 删除 sync 中一代文件 → barrier fail loud;
- skill spec 改一个 motion byte → hash 变化且 config 不匹配报错;
- 错误 checkpoint/tracker 名 → 启动前失败;
- 一个 learner 崩溃 → 另一进程不静默等待到永远,ABORT/超时机制生效。

---

## 8. 主要风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 双 tracker 显存/吞吐成本高 | 训练慢或 OOM | same-tracker 优化;smoke 先测 64 envs;记录 1024 envs吞吐;必要时降 num_envs 但写入 config |
| wide-contract tracker 的 `bind_harness` 与 facade 冲突 | tracker 行为错误或状态串扰 | M3 专项测试;bind 只读 harness;禁止 adapter 假设自己独占 harness |
| 动态库 anchor/continuation 重编号错误 | 掩码/锁定全错 | M1 byte-level 单元测试;与 ELITE 原表逐 clip 对照 |
| 外部 clip 数据格式复杂 | 范围蔓延 | v3.0 实现先只支持 elite_clip;external 只保留 schema |
| adaptive defender moving yardstick | 指标跨 tracker 可比性弱化 | 本轮如实记录;不在实现期偷偷加 fixed defender;必要时后续做对照版本 |
| seat 数字与 role 混淆 | 评估/同步错边 | 内部统一 0/1;config 明写 seat_role_map;eval 只按 role 读 final policy |
| 生成物污染 repo | git 膨胀/误提交 | 默认 `/data1/dev/combatbench_v3`;repo 内 cache/runs 加 ignore |

---

## 9. 建议实施顺序(执行 checklist)

1. 复制 harnessv2 基础文件到 harnessv3,先保证 import 层可启动(不做行为修改);
2. 实现 `skill_spec.py` + `materialize_elite_skill.py`;
3. 实现 `dynamic_library.py` 并完成纯数据测试;
4. 修改 GraphHarness 动态 atom/attack metadata 注入;
5. 实现 roles/strike provider 与掩码测试;
6. 实现 `dual_tracker.py` + GraphHarness tracker_pair;
7. 改造 env/train entrance,先单进程启动,再双进程 barrier;
8. 跑 smoke training;
9. 实现 eval/aggregation;
10. 跑 pilot 并写评审报告。

每一步完成后立即提交;不要把它做成一个巨大的“V3 重写 commit”。

---

## 10. 需要用户确认的实现拍板项

| # | 拍板项 | 本文建议 |
|---|---|---|
| C1 | harnessv3 复制独立还是 import harnessv2? | **复制独立** |
| C2 | 动态库物化 cache 还是纯内存组装? | **物化 cache** |
| C3 | 内部 seat 用数字 0/1 还是完全 role 字符串化? | **内部 0/1,对外 role** |
| C4 | 生成物默认位置 | `/data1/dev/combatbench_v3/` |
| C5 | external clip 支持范围 | **同一 pipeline 支持已转换包**;pilot 只用 `elite_clip`,不做自动转换/标注 |
| C6 | same tracker 时是否共享 adapter 实例 | **共享**,但 config 记录 |
| C7 | eval 是否训练后自动执行 | 默认不自动,提供 `--eval` 可选 |

---

## 11. 明确不做

- 不改 PPO/rslrl_v2 训练数学;
- 不改 V2.2.2 打击计分、倒地重置、奖励 shaping;
- 不做 meta、多技能或自由组合;
- 不做 cross tracker matrix;
- 不做自动 clip 标注/retarget;
- 不在第一版优化 GPU 调度,只保证 1+1 可跑、可监控、可复现。
