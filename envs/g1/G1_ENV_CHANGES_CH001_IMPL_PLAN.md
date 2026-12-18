# G1_ENV_CHANGES_CH001_IMPL_PLAN —— CH-001 实施方案

> 对应公告: `G1_ENV_CHANGES.md` CH-001(手部视觉胶囊化 + 脚底摩擦 1.0)
> 状态: **待开工 —— 代码修改等待用户通知**
> 本文面向实施者(人或 Agent),自包含全部事实、步骤与验收标准。

## 0. 已验证的事实(实施前不必重复调研)

1. **单一改动点覆盖两个 env**: `mjlab_common/robots.py::make_g1_robot_cfg` 是唯一机器人构造函数。
   - skill: `mjlab_skill/scene_cfg.py` L27 直接使用;
   - combat: `mjlab_combat/robots.py` 包装后用于 robot_a/robot_b。
   - 训练、评测、clipviz、viz 全部走同一构造链,无遗漏路径。
2. **deepcopy 保护已实测**: `make_g1_robot_cfg` 内 `copy.deepcopy(get_g1_robot_cfg())`
   返回独立副本,改副本不影响 mjlab 模块级单例 `FULL_COLLISION`(已验证 `is` 为 False,改后单例不变)。
3. **摩擦生效机制**: 地面 `arena_circular.xml` 写 1.0,但脚 geom `priority=1` 覆盖接触参数,
   实际生效的是脚上的 0.6。**只需改脚,地面不用动。**
   目标键: `friction = {'^(left|right)_foot[1-7]_collision$': (0.6,)}`(dict 形式;
   注意部分 collision cfg 可能是标量形式,两种都要处理)。
4. **手形态现状**: `_with_capsule_hand_visuals` 已存在于 `mjlab_combat/robots.py`,
   仅链在 combat 两机器人上;**skill env 未同步**(仍显示张开手掌 mesh)。
   combat 侧实现要点:删除 rubber_hand mesh 视觉、原位加 capsule
   (fromto/size 从碰撞 geom 复制、`contype=0/conaffinity=0/density=0`)、材质用 torso tint。
   物理零影响已经过 600 步逐位等价验证(`tests/verify_hand_capsule_visual.py`)。
5. **skill 侧 torso 无材质**: 基础 g1.xml 中 torso mesh 视觉不设材质(继承 visual 默认外观),
   其余部件多为 `material="black"`。胶囊同样不设材质即可与 torso 外观一致。
6. **tracker 训练侧无泛化风险**: supermimic 训练时脚底摩擦域随机化 U(0.3, 1.2),μ=1.0 在分布内。
7. **正在运行的 league V1 训练处于 μ=0.6 物理下** —— 切换时机见 §5。

## 1. 实施步骤 A: 手部视觉同步到 skill env

```
A1. 重构下沉: 把 _with_capsule_hand_visuals 从 mjlab_combat/robots.py
    移到 mjlab_common/robots.py,签名改为:
        capsule_hand_visuals(cfg, material_name=None)
    material_name=None 时新胶囊不设材质(继承 visual 类默认外观);
    非 None 时行为与现状完全一致。
    mjlab_combat/robots.py 改为 import 使用,行为不变(先 torso tint 再链入)。

A2. skill 接入: mjlab_skill/scene_cfg.py 的 robot 构造链上
    capsule_hand_visuals(cfg, material_name=None)。

A3. 测试扩展: tests/verify_hand_capsule_visual.py 扩展覆盖 skill env:
    - rubber_hand mesh 视觉无残留;
    - 每手恰 1 个 capsule 视觉,fromto/size 与碰撞 geom 逐参数一致;
    - contype=0/conaffinity=0/density=0;
    - body_mass/inertia/dof/actuator 数组与未修改模型逐位相同;
    - 600 步随机扰动动态仿真,前后轨迹逐位相同(max diff 0.0);
    - combat 两侧(红/蓝)回归不退化。
```

**风险: 无。** 纯视觉变更,物理逐位不变,无版本问题。可独立先行合入。

## 2. 实施步骤 B: 脚底摩擦 0.6 → 1.0

```
B1. mjlab_common/robots.py::make_g1_robot_cfg 增加:
        mu = float(os.environ.get('G1_FOOT_MU', '1.0'))
        FOOT = r'^(left|right)_foot[1-7]_collision$'
        for coll in cfg.collisions:
            if isinstance(coll.friction, dict) and FOOT in coll.friction:
                coll.friction[FOOT] = (mu,)
            elif coll.friction is not None and not isinstance(coll.friction, dict):
                coll.friction = (mu,)          # 标量形式兜底
    (若配合参数传参,参数优先于 env var。)

B2. 静态验证脚本(新 tests/verify_foot_friction.py):
    - 编译 combat env 与 skill env;
    - 断言每机器人 14 个 foot geom 的 geom_friction[:, 0] == 1.0;
    - 断言其余 geom friction、condim、solref/solimp 与改前一致;
    - G1_FOOT_MU=0.6 时断言回落到 0.6(回退通道可用)。

B3. 明确不改: condim(保持3) / solref / solimp / impratio / 墙面 0.3 / 手部碰撞几何。
```

## 3. 采纳前验证(决定是否把默认值定为 1.0 的证据链)

摩擦是物理变更,先验证再切换。B1 实现后以下三步用 env var 对照,无需再改代码:

```
L2 参考滑板测量(纯数据,先做):
  对 ELITE clips 的 npz 参考,提取"脚应接触"(z 低+竖直速度小)帧的足部 xy 速度分布。
  目的: 量化"虚滑"中有多少是 tracker 在模仿参考本身的 foot skate。
  若参考本身滑,摩擦只能治一半 —— 预期管理,不是否决项。

L3a clipviz A/B: G1_FOOT_MU=0.6 vs 1.0
  supermimic × 移动/腿法代表 clip 各若干条。
  指标: 跟踪误差 / 接触段脚底实测滑移速度 / 摔倒率。
  采纳线: 1.0 侧跟踪误差不劣化且滑移显著下降。
  否决线: 跟踪误差显著上升(说明参考滑板与物理摩擦冲突激烈)。

L3b combat A/B: elite_sm1 冻结专员互殴各 64 局
  指标: dealt/taken 分布、KO 率、回合时长。
  目的: 确认伤害量级无离谱漂移(冲量传导变化是预期的,量级漂移需人工确认合理性)。
```

## 4. 切换与版本记录

```
C1. L2/L3 通过后,确认 G1_FOOT_MU 默认值 1.0 合理(或写死,届时定)。
C2. 在 G1_ENV_CHANGES.md 把 CH-001 状态从"预告"改为生效,填入日期。
C3. G1_MJLAB_SKILL_ENV.md / G1_MJLAB_COMBAT_ENV.md 各加一小节:
    手部视觉=碰撞胶囊、脚底摩擦 1.0 及生效日期。
C4. combat 榜单/league 文档记录切换日,前后分段解读。
```

## 5. 切换时机决策点(用户拍板,实施者不擅自决定)

正在运行的 league V1 处于 μ=0.6。两个选项:
- **A. 等 league V1 跑完再切**: 数据闭环干净,但要等;
- **B. 验证通过后即切**: league 后半段在 1.0 下继续(曲线会有物理阶跃,可解释;
  eval 统一在 1.0 重评即可)。

**默认建议: B,但必须在 L2/L3 验证完成之后。** 手形态(A 步骤)不受此限,可随时先行。

## 6. 验收清单

```
[ ] capsule_hand_visuals 下沉 mjlab_common,combat 行为不变(红/蓝拳头回归通过)
[ ] skill env 手部视觉为胶囊、与 torso 外观一致,动态逐位等价测试通过
[ ] 两个 env 编译后 foot geom friction == 1.0(默认)且 G1_FOOT_MU=0.6 可回退
[ ] L2 参考滑板测量报告产出
[ ] L3a/L3b A/B 结果产出并据此决定默认值
[ ] G1_ENV_CHANGES.md 状态更新 + 两个 env 文档小节
```

## 7. 工作量估计

实现(A+B 含静态测试)约半天;L2/L3 验证约一天(取决于 GPU 空档,
clipviz A/B 可用小规格插空跑)。
