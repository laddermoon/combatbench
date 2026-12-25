# V32 阶段0 数据层:两类数据的身份与边界

> 构建产物,全部内容哈希化。任何变更 = 新哈希 = 下游按仪器纪律追溯。
> 设计依据: `../PIPELINE_PLAN.md` §2.2/§3.1/§5。

## 两类数据,两种身份

本目录的数据分两类,**开放性完全不同**,区别对待:

| 类 | 身份 | 位置 | 谁能改 |
|---|---|---|---|
| **框架数据:底座库** | 系统级基础设施,**固定** | `base_library/` | 不可改——改了就是新仪器、新指纹、新一代测量 |
| **攻击技能** | **开放输入**,任意符合协议的片段皆可 | `skills/`(种子实例) | 任何人——外部用户按 `SKILL_FORMAT.md` 造包即可扩展 |

为什么这样分:SkillAdapter 是开放世界方法,攻击片段是它的**输入**而非它的组成;
但底座(移动+防守)是所有角色共享的身体能力基础,必须全局唯一且固定,
否则跨 tracker/跨细胞的维度统一与可比性无从谈起。

## 目录布局

```
data/
  README.md             本文
  SKILL_FORMAT.md       ★ 攻击技能扩展协议(combatbench.skill/v2)——外部用户入口
  base_library/         框架数据:固定底座(双架 28 clips,390 锚点)
    padded_clips/       28 个 npz(14 rs 原稿 + 14 ls 严格镜像)
    canonical_map.json  ★ canonical 锚点地图(动作空间布局/块划分/cat 词表/掩码规则)
    clips_meta.json / anchor_info.json / frame_owners.json
    v32_base_library.json   清单 + base_library_sha256
  skills/               开放攻击技能:13 个 rs 种子实例(第一期)
    rs_cross_left/      每个目录是自包含技能包(spec+npz+fragments)
    ...(13 个)
  registry/             注册表
    trackers.json       18 个被测 tracker(家族实测最优代表各一)
    skills.json         13 个 rs 种子技能索引(下游攻击库存)
  builder/              构建脚本(可全量复现)
    mirror_core.py          严格运动学镜像核心(FK 验证,符号表经 1024 组合暴力验证)
    build_base_library.py   底座库构建
    build_skill_packages.py 技能包材料化
    build_registry.py       注册表构建
```

## 底座库(锚点调度范式下的角色)

> **2026-12-26 范式裁决**:本体系采用**锚点调度范式**——单元 = 有序剪辑表 + tracker + 调度策略,
> 不同单元的剪辑表可以完全不同,单元间零耦合(详见 ../PIPELINE_PLAN.md §3.1)。
> 底座库**不是统一动作空间**,而是框架提供的公共剪辑资源。

- 底座库 = 28 clips 的有序剪辑表(顺序固定),锚点块划分(canonical_map.json `blocks`):
  rs_movement `[0,97]` / rs_defense `[98,194]` / ls_movement `[195,292]` / ls_defense `[293,389]`
- **各单元从中取子集构成自己的剪辑表**:靶子 = 本架 movement+defense;
  defender = 双架 movement+defense;adapter = 本架 movement + 自己的攻击 clip(不入底座库)。
  剪辑表内容写入单元元数据,动作空间 = 合法集本身,无运行时静态掩码。
- 镜像:跨 XZ 平面严格运动学镜像,逐帧等长,MuJoCo FK 验证误差 ≤1e-5m。
  镜像命名机械 L↔R 互换(rs_step_right ↔ ls_step_left),语义自洽。
- getup 剔除(v32 协议不含起身);攻击 clip 不属于底座。

## 攻击技能(开放协议)

- 13 个 rs 种子 = 方法验证的标准题 + 下游(defender 池/meta 组件)的攻击库存。
- **SkillAdapter 训练不绑定种子库**:任何符合 `combatbench.skill/v2` 的包皆可输入,
  协议见 `SKILL_FORMAT.md`。
- 每个技能包自包含:`skill_spec.yaml` + clip npz + 两个 fragment,
  拿到目录即可装载,不依赖上游 ELITE 库内部结构。
- 站架(stance)是 v2 的一等必填字段:每个技能 rs 或 ls,adapter 只配本架移动底座。

## 复现

```bash
cd builder
python3 build_base_library.py     # 镜像+FK 验证+canonical 编号+哈希(约 1 分钟)
python3 build_skill_packages.py   # 13 个技能包(秒级)
python3 build_registry.py         # 注册表(秒级)
```

构建顺序即依赖顺序;上游输入是 `skilluse/data/frame_library_elite`(不动它,只读)。

> **git 口径**:npz 按仓库惯例(.gitignore `*.npz`)不入库,与上游 frame_library_elite 一致——
> 入库的是构建器、canonical 地图、注册表与全部 json/yaml 清单;数据本体机器本地,
> 完整性由内容哈希(base_library_sha256/skill_hash)保证,可从上游逐比特重建。
