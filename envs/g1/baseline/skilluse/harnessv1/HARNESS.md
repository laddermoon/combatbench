# Harness V1 —— 完整方案文档

> 本目录是 Harness V1 的**完整收束**:代码 + 方案文档。多版 harness 并存时,
> 本目录自包含,后续版本(harnessv2 原子技能版等)另行建目录,互不影响。
>
> 一句话定义: **ELITE 精英动作库 + 可插拔 tracker(适配器接口,不绑定任何具体 tracker)
> + 专员→元策略两阶段训练 + 随机状态 reset + 防守者无 quick_retreat**。

---

## 1. 动作库: ELITE 精英版

**库定义与台账**: `skilluse/data/atom_skill/SKILL_LIB_ELITE.md`

精英版 = v2 全量库的精简子集(39→29 clips, 656→467 锚点),去除非常规/冗余技法,
保留核心可靠技法。逐条溯源/加速/padding 规则与 v2 全量完全一致,见台账文档。

**锚点语义**:
- 每 clip 锚点位于帧 0,5,10,...,(n_anchor-1)×5,共 n_anchor 个
- 尾部 +9 帧**不是锚点**,是 tracker 参考窗前瞻(10帧窗的最后一段)
- 锚点跳转是**相对执行**: 以机器人当前 xy/yaw 为参考系接入动作(anchor_at_jump),
  **跳转从不顺移机器人**(combat 训练中顺移=作弊)
- continuation: 锚点 a 的顺播后继 = 同 clip +5 帧处锚点(宏步内自然经过)

**原子信息(本版不用)**: atom_window 已存于 MANIFEST.json,供 harnessv2 原子版使用。

## 2. Tracker: 可插拔适配器接口(不绑定任何 tracker)

**harness 不认识任何具体 tracker**。统一接入机制:

```
接口定义:   trackers/tracker_base.py —— ReferenceSpec(整数帧偏移声明)/
            RawRefWindow(世界系原料帧+锚定参数)/MotionTrackerAdapter 基类
封装位置:   trackers/<name>/adapter.py —— 每个 tracker 在自己目录下自包含封装
            (样板: trackers/gencoord/)
装载方式:   GraphHarness(tracker='<注册名>') 时自动扫描 trackers/*/adapter.py,
            importlib 装载触发 @register_tracker 自注册,零接线
封装指南:   trackers/TRACKER_ADAPTER_GUIDE.md —— 契约/模板/验收/坑的完整手册
```

**职责划分**: harness 只喂原料(世界系原始库帧+entity 句柄+HarnessActionSpec 动作元数据),
只收成品(canonical normalized action);所有 tracker 特异性(参考窗形状/锚定变换/
历史缓冲/关节顺序置换/输出归一化转换)全部封装在适配器内部。

**动作契约**: 适配器返回 canonical normalized action,env.step 内部执行
`pd_target = default_joint_pos + action_scale * a`。23-DoF tracker 缺关节补 0
(= default pose);输出语义(absolute/residual)必须实证,转换链用基类
`to_canonical()` 工具。

**没有 xmlswap 环节**。tracker 能力评估的方式是 clip 跟踪视频(见 §7),
从视频直接判断每个 tracker 的能力分档,登记在 trackers/TRACKER_ADAPTERS_STATUS.md。

## 3. 环境与决策结构

```
物理:     combatbench harness XML(mjlab 1.6 系),双 G1 对战
控制频率: 50Hz;macro 决策 = 5 控制步 = 0.1s
回合:     300 macro 步 = 30s
观测:     每帧 97d 基线 + 6d 锚点朝向特征(ori6)= 103d,含历史窗装配
动作:     categorical(锚点数随库),合法动作由角色掩码约束(训练与对手推理均施加)
终止:     超时/击倒/出界;摔倒有惩罚
```

## 4. Reset 机制(本版改进点)

**不再是固定站姿镜像开局**。每回合每个机器人独立:

```
状态采样: 从移动类 8 clips + 起身 2 clips 的标注段帧池均匀取一帧,
          以该帧完整动力学状态(关节角+速度+根姿态+根速度)初始化
          —— 抽到起身 clip 前段 = 躺/趴地开局,T2 倒地初始化自然实现
空间安置: 根位置平移+偏航旋转到随机位置/朝向:
          - 距场地边缘 ≥ 0.8m
          - 两机器人间距 ≥ 1m
采样细节: 帧池 = 10 个 clip 标注段拼接均匀采样(不含 padding 区);
          长 clip 概率自然加权
```

## 5. 训练模式

### 阶段一: 专员训练(多进程并行)

```
座位:     攻击专员(每席位绑定一个攻击 clip)+ 1 防守专员
          席位总数随库的攻击 clip 数(ELITE: 腿7+拳6=13 攻击 + 1 防守 = 14 进程)
掩码:
  攻击专员 i: 移动全部锚点 + 第 i 个攻击 clip 全部锚点
  防守专员:   移动全部(除 quick_retreat)+ 防守动作全部
对手配比:  攻击专员对手 = 70% 防守专员 + 30% 其他攻击专员
          防守专员对手 = 全部攻击专员均匀
同步:     快照同步,每 100 update 热加载他人最新 checkpoint
资源:     GPU 2-7(6卡),1024 envs/进程,2000 update
启动:     bash launch_specialists.sh runs/spec_h1 2000
```

**防守者掩码改进(本版)**: 去掉 quick_retreat —— 防守者不能最快速逃跑,
但仍可 advance/侧移/转身调整。只去这一个,最小剂量实验。

### 阶段二: 元策略训练

```
机制:     冻结专员,元策略 N 选 1 挑选执行专员,commit=1(每 macro 可换)
观测:     与专员相同;动作 = N 维 categorical(N=专员席位数)
对手配比: 防守者 40% + 攻击专员们均分 60%
预算:     2000 update
理由:     端到端已被证伪(见 §8),元组合绕开"0.1s 自由重决策拼不出完整攻击"的病根
```

## 6. 奖励

```
R = w_hit·(dmg_dealt − dmg_taken) − w_face·max(0,θ−30°) − w_dist·max(0,d−0.7) − 摔倒惩罚

w_hit=100  w_face=0.05  w_dist=0.02(防守专员 0.2)  w_fall=50  w_fall_opp=10

面向带:  抱架右手在前,正确面向 = 对手在右前方 30°~90° 扇区;扇区外按角度罚
距离税:  d > 0.7m 超出部分线性罚(d_free=0.7)
 shaping 在 macro 结束后评估;打击/被击为 5 控制步伤害累积
```

## 7. 评估协议

```
专员验收:  vs 冻结防守专员,24 回合/专员;有效线 = 场均伤害 > 0 且行为真实
元评估:    vs 全部专员对阵,记录 W/L/D、伤害输出/被击、平均距离、
          专员使用率分布、切换率/持续时长
视频:      红方=robot_a(主角),蓝方=robot_b(对手);索引文件写清对阵数据
```

**tracker 能力评估(与战斗评估独立)**: `viz/track_render_clips.py` 生成每个 tracker
× 全技能 clip 的单机器人跟踪视频(机制见 viz/CLIPVIZ_GENERATION.md),与参考真值
同格式同起点,肉眼+定量分档 trainable/eval-only/blocked。

**V1 参照基线(spec_v2 + meta_spec_v1,旧库)**:
```
专员:  8/20 零伤害(v1 库 15/20),mean dealt 0.509
meta:  W281/L74/D149,胜率 56%,场均输出 0.689,被击 0.456
切换率 0.52-0.90/步,jab#2 使用率 28.8% —— 踢腿库基本闲置(原子版动机)
```

## 8. 已证伪/阴性知识(不重复踩)

```
✗ 端到端主策略(1044 自由锚点): W1/L106/D397,输出 0.003 ——
  0.1s 重决策下攻击片段永远在起手式被切碎,结构性疾病
✗ 配比重排救不了端到端(防守40%版本一样零输出)
✗ 掩码泄漏: 对手推理必须用 masked 分布,裸 logits 会偷拳(实测 0.05% 概率质量)
✗ cv2 mp4v 编码视频播放器打不开,必须 ffmpeg libx264+yuv420p
✗ 评测视频靠 _jump_anchor 顺移是错觉——它从不顺移,要显式写态(见 viz/CLIPVIZ_GENERATION.md)
✗ pkill 匹配模式串会自杀(heredoc 内容也算 cmdline),必须 ps+PID 两步杀
```

## 9. 实施清单(当前进度)

```
[x] 动作库 pipeline(截取/padding/双视频)— data/atom_skill/pipeline/
[x] ELITE 精英库台账 — data/atom_skill/SKILL_LIB_ELITE.md
[x] tracker 适配器接口 — tracker_base.py + 扫描注册,graph_harness 零 tracker 知识
[x] gencoord 迁移标准形态 — trackers/gencoord/(零回归 diff=0.0)
[x] 库格式转换: pipeline npz → anchor_info/clips_meta 格式 — data/build_library_v2.py
[x] reset 改造: 随机状态初始化(§4)
[x] 掩码改造: 防守者去 quick_retreat(§5)
[x] 专员训练(21专员,v2全量库)→ 元训练 → 评估 — runs/h1spec_v1, runs/h1meta_v1
[ ] ELITE 库构建产物 + 训练编排适配(席位13+1,N_AGENTS 硬编码)
[ ] tracker 能力分档: clipviz_ref 视频 + TRACKER_ADAPTERS_STATUS.md
```

## 10. 文件布局

```
harnessv1/
  HARNESS.md                本文档
  CLIPVIZ_GENERATION.md     跟踪评测视频生成机制说明
  graph_harness.py          核心引擎(macro 决策/锚点跳转/观测装配/原料gather)
  (tracker 基础设施已移至 ../trackers/: tracker_base.py / mc_tensor_adapter.py / smoke_tracker_adapters.py)
  rslrl_adapter.py          VecEnv 适配器(奖励/对手分派)
  masked_categorical.py     掩码分布
  actor_categorical.py      categorical actor
  specialist_common.py      角色/掩码表
  train_specialist.py       专员训练入口
  launch_specialists.sh     多进程 GPU 编排
  specialist_eval.py        专员评估
  train_meta_spec.py        元策略训练
  meta_spec_eval.py         元评估
  (库构建脚本已移至 ../data/: build_library_v2.py / build_library_elite.py / build_anchor_table_amass.py)
  train_main.py / main_eval.py           (被元策略依赖的公共件;端到端已证伪仅存档)
  diversity_sync.py         快照同步
  watchdog.py               训练监控

viz/                        (在 harnessv1 外,skilluse/ 下)所有可视化/视频产出工具:
  viz_specialist/viz_meta_spec/viz_elite_matches  对局视频渲染
  render_all_clips/track_render_clips/render_fleet*  tracker×clip 评测视频
  CLIPVIZ_GENERATION.md / CLIPVIZ_DIVERGENCE_ANALYSIS.md  机制文档
  (脚本内 sys.path 指向 ../harnessv1 复用代码件;输出目录各自参数指定)

trackers/                   (在 harnessv1 外,skilluse/ 下)
  TRACKER_ADAPTER_GUIDE.md  tracker 封装指南(契约/模板/验收/坑)
  TRACKER_ADAPTERS_STATUS.md 接入与能力分档登记
  supermimic/               预留给完整版 SuperMimic 复现的槽位(现为调研/集成文档)
  gencoord/                 研发性复现 toy tracker(adapter.py + gencoord_impl.py)——
                            现役开发基线与接口样板,不参与最终 tracker 排名
  pintracker/ sonic*/ protomotions/ ...  各 tracker 自包含封装目录
```

###  tracker 实体名册(2026-12 更正后)

| 名字 | 实体 | 性质 |
|---|---|---|
| `supermimic` | SuperMimic 完整复现(129k BONES clips, 320k iters) | **排名正式参赛版**,trainable |
| `cordev` | 原研 tracker:Core 数据(amass_core_v1, 344 clips)+ SuperMimic 方法自训 | 研发/对照,**不参与排名** |
| (退役) `gencoord` | —— | 曾是复现 checkpoint 的重复封装,已删除;`vendor` 别名折价到 cordev |

**宽契约扩展(bind_harness)**:cordev 的输入契约超出纯 entity 接口表达能力
(97d proprio 含 imu 传感器与 action_manager raw_action),故适配器实现可选
`bind_harness(h)` 钩子,harness 装载后回调注入句柄,act() 内复用已验证的
vendor 推理路径,零数学重实现。标准 tracker 不受影响(纯 entity 契约不变);
`needs_raw_window=False` 可跳过无用 raw gather。数值验证:cordev vs legacy
vendor 差异(6e-6~2.5e-5)与同代码两次自跑噪声(8e-6~1.1e-5)同量级——
物理引擎自身噪声下限,封装零回归。
