# FRICTION_AB 结果 —— supermimic × μ=0.6 vs μ=1.0(CH-001 采纳验证)

> 日期: 2026-12-18。方法: `track_render_clips.py` 同款管线,`G1_FOOT_MU=0.6/1.0`
> 各跑一遍 supermimic × 全部 29 个 ELITE clip,录 rec_npz 后离线算指标
> (`compare_ab.py`)。参考滑板测量见 `reference_skate.json`(`measure_reference_skate.py`)。

## 结论: μ=1.0 显著减滑、零代价,采纳

| 指标 | μ=0.6 | μ=1.0 | μ=2.0(激进测试) |
|---|---|---|---|
| 支撑帧脚底滑移速度(均值) | **0.123 m/s** | **0.084 m/s** | **0.064 m/s** |
| 关节跟踪 RMSE | 0.119 rad | 0.117 rad | 0.116 rad |
| 骨盆位置跟踪误差 | 0.111 m | 0.110 m | 0.107 m |
| 摔倒(terminated) | 0/29 | 0/29 | 0/29 |

滑移收益递减: 0.6→1.0 降 31%,1.0→2.0 再降 24%。残余滑移(0.064)已远低于参考
自身滑板(0.22),接近"模仿下限"——继续加摩擦收益将趋零。

- 滑移改善是**系统性**的:29 个 clip 中 26 个改善,且改善幅度与 clip 动态强度正相关
  (roundhouse_left 0.174→0.063、getup_prone 0.563→0.227、quick_retreat 0.215→0.103);
  逐 clip 跟踪误差 ±0.01–0.02 的波动是轨迹发散噪声,均值持平才是真信号。
- **参考自身滑板(L2)**: 参考数据支撑帧滑移均值 0.220 m/s(p90 0.40,动态 clip 峰值 2.2)。
  即"虚滑"的大头是 tracker 在忠实模仿 AMaaSS retarget 残留的 foot skate,
  物理摩擦只治物理那一半。μ=1.0 后实测滑移(0.084)已**低于参考滑板(0.22)**——
  tracker 本来就无法完全复现参考的滑,物理再把实际滑移进一步压低。

## 解读

1. 机制成立:priority 覆盖规则下脚 geom 摩擦直接生效(MuJoCo 3.11 实测确认);
2. tracker 无代价:supermimic 训练摩擦域随机化 U(0.3,1.2),1.0 在分布内;
   **μ=2.0 已出训练分布**,实测跟踪仍无退化,但对未做摩擦随机化的 tracker
   (benchmark 里其他选手)泛化性无保证;
3. 视觉残留预期:参考动作本身滑 0.22 m/s,加摩擦后实际滑移 0.084——
   "虚滑"观感应明显改善但不会完全消失,残留主要来自模仿,不是物理。

## 为什么默认仍保持 1.0(不建议 2.0)

1. **收益递减**:1.0→2.0 的边际收益(0.084→0.064)已小于 0.6→1.0(0.123→0.084),
   且残余滑移越来越由"模仿参考滑板"主导,摩擦再加也压不下去;
2. **物理真实性**:μ=2.0 超出真实橡胶-地面摩擦范围(~0.5-1.2)。combat 里这意味着
   超人级的蹬地发力和"挨打不滑"的锚定感,偏离"真实格斗"目标;
3. **benchmark 公平**:2.0 超出 supermimic 训练分布,对其他 tracker(未知训练条件)
   可能构成域外物理,对比不公平。1.0 是所有参与方都覆盖得起的安全值;
4. 旋钮保留:`G1_FOOT_MU` 环境变量随时可调任意值做对照实验。

## 数据位置

- `mu06/rec_npz/*.npz`, `mu10/rec_npz/*.npz`: 跟踪录制(关节序列+root 状态,50fps)
- `mu06/report.json`, `mu10/report.json`: 逐 clip ok/terminated 状态
- `mu06/*.mp4`, `mu10/*.mp4`: 跟踪视频(可肉眼复核滑移观感)
- `ab_compare.json`: 逐 clip 全部指标;`reference_skate.json`: 参考滑板逐 clip 统计

## 复现

```bash
cd viz/
G1_FOOT_MU=0.6 MUJOCO_GL=osmesa $PY track_render_clips.py --tracker supermimic --out-dir friction_ab/mu06
G1_FOOT_MU=1.0 MUJOCO_GL=osmesa $PY track_render_clips.py --tracker supermimic --out-dir friction_ab/mu10
$PY friction_ab/compare_ab.py && $PY friction_ab/measure_reference_skate.py
```
