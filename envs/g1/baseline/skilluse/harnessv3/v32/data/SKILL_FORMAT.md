# combatbench.skill/v2 — 攻击技能包协议(开放扩展)

> 本文是**外部用户扩展攻击技能的唯一协议**。造一个符合本文的目录,
> 即可作为 `train_skill_adapter.py --skill` 的输入训练 SkillAdapter——
> 不需要注册、不需要进入种子库、不需要改任何框架代码。
> 装载即硬校验(fail loud):任何一条不符,训练启动直接报错,不会静默降级。

## 1. 技能包 = 一个自包含目录

```
my_skill_dir/
  skill_spec.yaml               # 语义契约(见 §2)
  <clip_name>.npz               # 动作帧数据(mjlab_motion_npz_v2 格式,见 §3)
  clips_meta.fragment.json      # clip 元数据 fragment(见 §4)
  anchor_info.fragment.json     # 锚点 fragment(见 §4)
```

自包含是硬要求:拿到目录即可装载,禁止引用包外文件。
`source.clip_name` 必须与 npz 文件名(去后缀)一致。

## 2. skill_spec.yaml(combatbench.skill/v2)

```yaml
schema: combatbench.skill/v2          # 必须逐字相同
skill_id: rs_my_roundhouse            # 建议 rs_/ls_ 前缀显式携带站架
display_name: 任意展示名
source:
  kind: package                       # v2 只接受 package(自包含)
  clip_name: accad_xxx_my_clip        # = npz 文件名(去 .npz)
motion:
  fps: 50                             # 必须 50(锚点 stride=5 = 0.1s = 1 macro)
  joint_layout: g1_elite_v1           # 必须逐字相同(29 关节/30 body,见 §3)
semantics:
  cat: roundhouse                     # 语义类别,^[a-z0-9_]+$,且不得与底座词表冲突
  attack_type: kick                   # kick | punch
  stance: rs                          # ★ v2 一等字段:rs | ls——本动作在哪种站架语境下执行
  atom_window_rel_v2lock: [10, 75]    # 原子段窗口(clip 相对帧号,s<e,见 §5)
  allowed_strike_groups: [R_FOOT, R_SHIN]  # 合法打击部位(见 §6)
provenance:
  source_dataset: 自填                 # 数据来源说明
  notes: 可选自由文本                  # 不进 hash
skill_hash: <64 位 sha256 hex>         # 计算规则见 §7
```

**v2 相对 v1 的唯一语义变更:`semantics.stance` 必填。**
站架是技能的一等属性——SkillAdapter 按它配备**本架**移动底座(永不双架);
同一动作的左右镜像是**两个独立技能**,各自成包、各自训练。

## 3. clip npz 格式(mjlab_motion_npz_v2)

与 G1 ELITE 库完全相同的 npz schema:

| 键 | shape | 说明 |
|---|---|---|
| `joint_pos` / `joint_vel` | (T, 29) | 关节角/角速度,关节顺序 = `joint_names` |
| `body_pos_w` | (T, 30, 3) | body 世界位置 |
| `body_quat_w` | (T, 30, 4) | body 世界四元数(wxyz) |
| `body_lin_vel_w` / `body_ang_vel_w` | (T, 30, 3) | body 世界线/角速度 |
| `joint_names` / `body_names` | (29,) / (30,) | 名称数组,顺序必须与 g1_elite_v1 一致 |
| `fps` | (1,) | 必须 50 |
| 其余 convention/meta 标量键 | — | 参照种子包原样保留 |

最可靠的合法化路径:**从 ELITE 同源管线(AMASS→G1 retarget→50fps)产出**,
或与任一种子包逐键比对。`joint_names` 顺序不一致直接拒载。

## 4. 两个 fragment

**clips_meta.fragment.json**:

```json
{
  "name": "<clip_name>",
  "nframes": 109,                   // npz 实际帧数 T,须一致
  "n_anchor": 20,                   // 锚点数
  "cat": "roundhouse",              // = semantics.cat
  "atom_window_rel_v2lock": [10, 75],
  "anchor_roles_v2": {"entry": [0, 2], "interior": [3, 15], "post": [16, 19]}
}
```

`anchor_roles_v2` 是锚点索引(0 起,按 t 排序)的三段划分:
`t<=s` 为 entry(可跳入启动),`s<t<=e` 为 interior(锁定期顺播经过,不可跳入),`t>e` 为 post。

**anchor_info.fragment.json**:按 t 升序的锚点列表

```json
[{"t": 0, "cat": "roundhouse"}, {"t": 5, "cat": "roundhouse"}, ...]
```

硬约束:锚点 t 必须 stride=5 且连续(0,5,10,...);全部锚点 cat 相同且 = semantics.cat。

## 5. atom 窗口语义(不可中断段)

- 窗口 `[s, e]` 是 clip 相对帧号,`0<=s<e`,且 `e <= 5*(n_anchor-1)`(不超出末锚点);
- 必须存在 `t<=s` 的 entry 锚点(技能入口);
- 运行时语义:跳入 entry 锚点即开始技能执行并**硬锁定**,锁定期内高层动作
  被强制为 continuation 顺播,直到越过 e——这是"原子动作"的实现,
  窗口标定质量直接决定技能的可执行性,标错了训练会学不会。

## 6. 打击部位词表

| token | 含义 | 允许的攻击类型 |
|---|---|---|
| `L_HAND` / `R_HAND` | 手 | punch 专用 |
| `L_FOOT` / `R_FOOT` | 脚 | kick 专用 |
| `L_SHIN` / `R_SHIN` | 小腿 | kick 专用 |

一致性硬校验:`punch` 只允许 `*_HAND`;`kick` 不允许任何 `*_HAND`。
左右指**机器人自身解剖学左右**;ls 技能的打击肢体相对 rs 镜像自然翻转
(如 rs_cross_left[L_HAND] 的镜像 ls_cross_right[R_HAND])。

`cat` 不得与底座词表冲突:`idle/advance/retreat/sidestep/turn/bounce/block/dodge/getup`
全部保留,占用即拒载(否则攻击锚点会被误分类进防守/移动掩码)。

## 7. skill_hash 计算与校验

```
sha256( canonical_json(spec 去掉 skill_hash 与 provenance.notes)
        + len(npz 字节)‖npz 字节
        + len(canon(clips_meta.fragment))‖字节
        + len(canon(anchor_info.fragment))‖字节 )
```

(canonical_json = sort_keys+紧凑分隔符 utf-8;len 为 8 字节大端。参考实现:`builder/build_skill_packages.py` 的
`compute_skill_hash`,装载方重算不符即拒载——哈希是技能身份,任何字节变化都是新技能。)

## 8. 装载校验清单(fail loud 全量)

1. schema/必填字段/kind/fps/joint_layout 逐字检查;
2. stance ∈ {rs, ls};cat 合法且不撞底座词表;attack_type 与 strike groups 一致;
3. npz 帧数 = meta.nframes;锚点数 = meta.n_anchor;stride=5 连续;
4. atom 窗口合法、entry 锚点存在、roles 三段与窗口一致;
5. skill_hash 重算匹配。

## 9. 给外部用户的实操建议

- **最简路径**:复制任一种子包,替换 npz 与窗口/部位标注,重算 hash;
- 窗口标注方法:在帧对齐视频上标动作核心段(起脚/出拳到收势),宁窄勿宽——
  窗口外的帧是接近/恢复,不属于原子段;
- 剪辑长度自律:单技能原子动作的合理量级是 1-3s(种子库最长 25 锚点=2.5s);超过 ~6s 的往往是连招序列——连招的正确归宿是元策略层组合,不是单原子。长动作应拆解而非膨胀;
- 种子库(`skills/`)只是**预收集的语料**,你的技能不需要进入它即可使用;
  但若想让你的技能进入下游 defender 池/meta 库存,需要进入 registry——那是
  测量仪器的构成变更,按仪器纪律冻结留痕,不是本文范围。
