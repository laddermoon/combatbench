# IMPL_V2 —— Harness V2 实施方案(待评审)

> 依据: `TRAINING_PLAN_V2.md`(数学级规格,已冻结) + harnessv1 现状摸底(2026-12-18)。
> 本文是**实施工程方案**:目录独立性边界、rsl-rl 处置、逐文件复制/修改清单、
> 关键机制的实现设计、里程碑与验收。实施前需用户确认 §8 的拍板项。

## 1. 独立性边界(核心要求:与 V1 互不干扰)

```
原则: harnessv2/ 不 import harnessv1/ 的任何文件;两份可独立迭代。
方法: 复制 → 修改;同名文件保留原名,便于 diff harnessv1/x.py harnessv2/x.py。
```

**保持共享的(不是 V1 代码,是公共基础设施)**:

| 依赖 | 性质 | 理由 |
|---|---|---|
| `trackers/`(tracker_base + 适配器) | 共享基建 | tracker benchmark 的横评对象,两版必须面对同一组 tracker;V1 本身也不拥有它 |
| `data/frame_library_elite` | 只读数据 | 同一动作库;数据不是代码 |
| `data/atom_skill/ATOM_SEGMENTS_MANIFEST.json` | 只读数据 | 原子段真源(已生成的台账) |
| mjlab_combat env / sm_port / torch / numpy | 环境/三方库 |  obvious |
| `viz/` 可视化工具 | 共享工具 | 在 skilluse/ 下,本就不属于 harnessv1 |
| rsl-rl(见 §3) | **fork 后独立** | 需要改内核,不能共享 |

** runs/输出目录独立**: `harnessv2/runs/`,与 V1 完全分开;sync/run 命名加 v2 前缀防串。

## 2. 复制清单(逐文件处置)

### 2.1 复制并修改(核心)

| 文件 | 修改量 | 改什么 |
|---|---|---|
| `graph_harness.py` | 中 | 原子段表装载、锁定判定、逐控制步 in_atom 标记、末锚点尾部语义修正(§4.4)、锁定观测 3 维、运行期不变量 assert、entry/post 统计钩子 |
| `rslrl_adapter.py` | 中 | 奖励按 §4 规格改造(攻击专员原子段门控)、`get_action_mask_bias()` 学习者掩码输出、obs 拼接加锁定特征 |
| `masked_categorical.py` + `actor_categorical.py` | 重写合并 | → `dyn_masked_categorical.py`:batch-wise 动态掩码分布(§3.3) |
| `league_envs.py` | 中 | 对手推理走动态掩码(§4.3)、V2 新增统计(locked_frac/entry_hist/atom_fall_rate 等) |
| `league_pool.py` | 小 | `VersionPool.infer` 支持 per-env 动态掩码偏置 |
| `specialist_common.py` | 小 | 不变更角色定义;新增 interior 锚点全局表 `build_jump_forbidden()`(§4.2 设计:角色掩码与跳转禁区分离) |
| `train_league_specialist.py` | 小 | 超参 γ=0.995/λ=0.97/num_steps=16、V2 stats 落盘、其余编排不变 |
| `train_league_meta.py` | 中 | meta 锁定时合法席位集压缩(§5)、skills 推理动态掩码 |
| `train_league.sh` | 小 | 路径/命名改 v2;编排结构不变 |
| `league_sync.py` | 无 | 原样复制(barrier/快照语义与锁定无关) |
| `league_calib.py` / `league_ref_eval.py` | 小 | import 适配;评估同样要走动态掩码推理 |
| `test_league_env.py` / `test_league_pool.py` | 中 | 复制 + 新增锁定不变量/掩码正确性测试(§7) |

### 2.2 不复制(V1 历史路径,V2 不需要)

```
train_specialist.py / train_main.py / train_meta_spec.py / train_elite.sh /
launch_specialists.sh / diversity_sync.py / main_eval.py / specialist_eval.py /
meta_spec_eval.py(评估工具按需后补)/ clipviz_ref/ / runs/ / evalh1/ /
LEAGUE_V1_*.md / HARNESS.md / CONTEXT.md / IMPL_LEAGUE_V1.md / bootstrip.md
```

这些是 league 化之前的旧流程或 V1 文档。V2 的文档体系重新开始。

## 3. rsl-rl 处置:fork 进 harnessv2(关键决策)

### 3.1 为什么必须动 rsl-rl

V2 需要的三处内核级改动,stock rsl-rl(venv 里 5.4.2)都没有注入点:

1. **rollout 时**:runner 调 `alg.act(obs)`,动作采样前必须把**当步**动态掩码加进分布——obs 里不含掩码,接口也没有掩码通道。
2. **update 时**:PPO `update()` 对 minibatch 重算 `actor(batch.observations)` 得到 logprob/entropy——掩码必须按**存储的当步掩码**重放,否则锁定步 ratio≠1、自由步归一化错误,loss 直接算错。
3. **loss 加权**:`free_t` 需要进 storage 并逐 minibatch 携带,advantage 归一化/surrogate/entropy 都要按 free 掩码加权——`update()` 是单体方法,子类化等于全文重写,不如直接 fork。

### 3.2 方案:整体 vendor + 最小修改

```
harnessv2/rslrl_v2/   ← 从 venv 的 rsl_rl 5.4.2 整体复制(BSD-3-Clause,保留全部版权头+LICENSE)
  ├── 包名/内部 import 机械改名 rsl_rl → rslrl_v2(sed 级操作)
  ├── 修改点(全部用 `# V2-MOD` 注释标记,保持与上游可 diff):
  │     storage/rollout_storage.py   Transition 增加 action_mask_bias / free 两个字段,逐 minibatch 携带
  │     algorithms/ppo.py            act() 接受并记录掩码;update() 用存储掩码重放分布,
  │                                  surrogate/entropy/优势归一化按 free 加权(critic 不动)
  │     runners/on_policy_runner.py  rollout 循环加一行:从 env 取掩码传给 alg.act
  └── 其余文件原样(RND/symmetry/multi-gpu 死代码留着不删——删了反而增大 diff)
```

**为什么 vendor 而不是自研精简 PPO**:V1/V2 是 benchmark 对照关系,PPO 实现必须**逐字节同源**,
否则实现差异会污染版本对比结论。vendor 后 diff 可控、可审。
**为什么不 pip 依赖 + 子类**: pip 包升级会同炸两版;子类化要重写的方法占比太大,形式上是子类实际上是 fork,不如名正言顺 fork。

### 3.3 动态掩码分布(`dyn_masked_categorical.py`)

```python
# 核心机制:分布持有 batch-wise 加性偏置,forward 时加到 logits 上
class DynMaskedCategorical(CategoricalDistribution):
    def set_batch_bias(self, bias): ...   # [B, n_choices] float,0=合法,-1e9=非法
    def update(self, mlp_output):
        super().update(mlp_output + self._batch_bias)  # 调用前必须 set,fail loud
```

- 学习者 rollout:runner 从 env 取 `[nenv, n_choices]` bias → alg.act 注入 → 同时存进 transition
- update 重放:用 storage 里存的当步 bias,不用现算——**所见即所训**,无重建误差
- 对手/meta 推理:推理前 `set_batch_bias`(单线程即时消费,无竞态)
- 存储开销:float32 `[16 steps, 1024 env, 467]` ≈ 30MB/rollout,可忽略;不玩压缩花样

## 4. Harness 核心机制实现设计

### 4.1 原子段表装载(graph_harness)

```
数据源: data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json
        用 atom_window_rel_v2lock = [s, e_v2](已含 ceil5 取整+末锚点钳位,与规格 §1.1 一致)
装载后派生 per-anchor 属性(n_choices 维向量,全部 torch.long/bool 上 device):
  a_has_atom[motion] / a_atom_s[motion] / a_atom_e[motion]   (per-clip)
  a_is_interior[anchor]   s < f ≤ e
  a_is_entry / a_is_post  (统计与调试用)
启动时 fail-loud 校验: 库 clips_meta 与 manifest 的 clip 名集合一致;
  e ≤ f_last 恒成立;getup_supine 的钳位(e=95)打印进日志(规格 §1.1 要求记日志)
```

### 4.2 锁定判定与掩码计算

```python
# 无状态判定(规格 §1.2),vectorized,两机器人各自独立:
locked[env, rb] = has_atom[motion_id[env, rb]] & (frame_id[env, rb] < atom_e[motion_id[env, rb]])

# 掩码分工: harness 只输出锁态,角色知识在 VecEnv——
# harness: lock_state(rb) -> (locked[nenv], cont_anchor[nenv])   cont = a_cont_of[cur]
# VecEnv: 合成最终 bias
#   free_bias  : 静态 per-role,构造时预计算一次 = RoleMask \ J(J=全部 interior 锚点)
#   locked 行  : 全 -1e9,cont(cur) 处置 0
#   不变量 assert: locked 时 cont(cur) >= 0(数学上可证,见下;仍 assert 防数据错误)
```

**关键推论(设计正确性自证,已在方案评审中验证)**: entry 位置本身满足 f ≤ s < e ⇒
**entry 锚点处必为锁定态** ⇒ 自由态时 cont(cur) 永不落在 interior ⇒
自由掩码不需要对 cont 例外修正,规格 §2 的公式 `free → RoleMask \ J` 是完备的。
同理可证 locked ⇒ cont(cur) ≠ -1(e ≤ f_last,locked 要求 f < e,故 f < f_last,cont 存在)。

### 4.3 三处同一份掩码(规格硬要求)

| 路径 | 掩码应用点 |
|---|---|
| 学习者训练 | runner → `alg.act(obs, mask_bias)` → 分布采样/logprob/entropy 全走掩码 |
| 冻结对手推理 | `VersionPool.infer` 增加 per-env bias 参数;robot_b 的锁态由 harness 同一函数算出 |
| meta 执行 | skills(冻结专员)推理前 set_batch_bias;meta 自身动作掩码见 §5 |

### 4.4 末锚点尾部语义修正(与 V1 的有意偏差,需用户确认)

V1 现状(疑似 latent bug):跳入末锚点(cont=-1)后指针进入 padding 尾(如 frame 95→100),
此时 `a_lut[motion, frame] = -1 → clamp 成 anchor 0`——cur 变成**全表第一个锚点**,
若策略恰好选了 anchor 0 的 cont,会被误判为"续播"而不重锚定,状态退化。

**V2 修正**: `current_anchors` 对超出末锚点的帧,返回**该 clip 末锚点**(而非 anchor 0)。
效果:尾部 macro 边界 cont=-1 ⇒ 所有动作都是跳转,语义干净("clip 播完了,必须走")。
对 V2 影响实际很小(锁定结构下很少踩进尾部),但 post 末锚点可自由跳入,该路径真实存在。
此项会在 IMPL 文档和 commit message 中显式标注为与 V1 的 intentional deviation。

### 4.5 逐控制步 in_atom 与奖励门控(rslrl_adapter)

```
macro_step 控制步循环内(帧指针逐帧推进处),逐控制步记录:
  in_atom_step[t, env] = has_atom[m] & (s[m] ≤ f < e_end_inclusive)   # f ∈ [s, e] 闭区间
  motion_step[t, env]  = 当步 motion id
  (伤害本来就逐控制步累积,直接把 dmg_dealt/dmg_taken 也按步存 [macro_len, nenv])
VecEnv 奖励:
  攻击专员 i: dealt_in_atom = Σ_t dmg·in_atom·(motion == own_clip_i)
              ——显式校验 own_clip,不依赖"掩码保证只能播自己 clip"的间接推论
  W = 100·dealt_in_atom − 50·taken + shaping(同 League r2)
  防守/meta: 同规格 §4,不变
```

### 4.6 观测追加(规格 §3)

```
self 视角追加 3 维(harness `_make_obs` 内,ori6 之后):
  lock_flag, lock_remain = (e−f)/5/20 clip 到[0,1](未锁=0), atom_phase = clip((f−s)/(e−s), −1, 1)(未锁=0)
注意: e>s 恒成立由数据校验保证(否则除零 fail loud)。
obs 维度变化: 97+6+3=106,+cat onehot 维度不变——checkpoint 与 V1 不兼容是预期(本来就不能混用)。
```

### 4.7 运行期不变量 assert(规格 §8)

```
macro_step 内,默认开启(开销可忽略,全是 vectorized 布尔检查):
  1. locked 的 env:实际执行动作 ≡ cont(cur)(学习者和对手两侧都查)
  2. 全库历史:interior 锚点从未成为跳转目标(jump 动作的 target ∩ interior = ∅)
违反即 raise,带 env/frame/anchor 详情。smoke 必开;正式训练保留(开销 <1%,正确性红线)。
```

## 5. Meta 实现要点(规格 §6)

```
meta 动作掩码(在 VecEnv 合成,动态):
  locked(学习者机器人) → 合法席位 = { j : cont(cur) ∈ RoleMask_j }
    攻击/防守原子段 → 唯一拥有者;起身原子段 → 全部席位(C_move ⊂ 所有角色)
    实现:预计算 [n_seats, n_choices] 布尔表 seat_allows,按 cont(cur) 查列即得合法席位集
  free → 14 席全合法
meta 的 free_t 定义:以学习者机器人是否锁定为准(同规格)
skills 推理:冻结专员 actor 走各自动态掩码(§4.3)
```

## 6. 监控指标实现(规格 §8,逐代 stats.json 增量)

```
locked_frac         学习者锁定步占比(逐控制步或逐 macro 计,实现时定死口径:逐 macro 边界)
entry_hist          跳转目标为 entry 锚点的分布(按 clip × entry 锚点直方图)
atom_start_count    跳入 entry 的次数(= 起手次数)
atom_dmg_share      原子段内 dealt / 全部 dealt(攻击专员)
atom_fall_rate      原子段执行期间(locked)发生摔倒边沿的次数 / atom_start_count,逐 clip
post_entry_count    跳转目标为 post 锚点次数
全部挂钩点在 macro_step 的 jump/continuation 分流处,计数器 VecEnv 聚合。
```

## 7. 测试与验收

```
T1 纯逻辑单测(无 GPU/MuJoCo,pytest 秒级):
   - 锚点分类:逐 clip entry/interior/post 与台账 ATOM_SEGMENTS_V2.md 一致
   - 锁定判定真值表(含 getup_supine 钳位 e=95)
   - 自由掩码 = RoleMask \ J;锁定掩码 singleton;locked ⇒ cont≠-1
   - 末锚点尾部 current_anchors 修正行为
T2 集成冒烟(小 num_envs,GPU):
   - smoke 训练数 updates:locked 步 ratio=1、entropy=0、free 步正常反传(打日志断言)
   - 不变量 assert 全程无违反;locked_frac 在合理区间
   - 渲染 1 段视频肉眼验收:专员跳入攻击 entry 后整招打完才重新决策
T3 league 编排冒烟:train_league.sh --smoke 全席位 barrier 走通
T4 回归对照:与规格核对奖励数值(攻击专员非原子段伤害零收益,单测帧级构造场景)
```

## 8. 里程碑

```
M1 骨架: 目录复制 + rslrl_v2 vendor + import 全部改净 + 原子段表装载 + T1 通过
M2 harness: 锁定/掩码/in_atom/观测/不变量 + T2 前半(单 harness rollout)
M3 RL 内核: PPO/storage/runner 改完 + smoke 训练数值断言 + T2 后半
M4 league: 专员编排 + PFSP/热切换 + meta + T3,正式训练就绪
M5 评估: 参照评估/标定拷贝适配 + 原子段完成视频工具
M6 正式训练: 14 席位 16Gen + meta 1000u,按规格 §8 监控
```

## 9. 需用户拍板的实现项(⚑ 之外的真分歧)

```
1. rsl-rl 整体 vendor(§3.2)——还是只 vendor 用到的 6 个文件?
   推荐整体:diff 最干净;代价是目录多 ~4700 行死代码(RND/symmetry/cnn/rnn)。
2. 末锚点尾部修正(§4.4)——确认接受这个与 V1 的有意偏差。
3. 掩码存储用全量 float bias(30MB/rollout)——简单无重建误差;不推荐压缩。
4. 防守逃跑预热代(train_league 已有 --def-escape-warmup 4)——规格 §7 说的
   "先修早期误触发"在 V1 已修完,V2 复制即继承,无需额外工作,确认知悉。
```

## 10. 明确不做

```
✗ 不 import harnessv1 任何文件(包括用 sys.path 偷渡)
✗ 不改 harnessv1 任何文件(V1 保持可跑,作为对照基线冻结)
✗ 不共用 checkpoints/版本池(V1/V2 动作语义不同,规格 §7 明令不混)
✗ 不动共享数据脚本 build_library_elite.py 的现有输出(V1 依赖它)
   ——原子段元数据走 ATOM_SEGMENTS_MANIFEST.json,已在数据任务中生成
```
