# v2_base —— 新动作基础库(无原子段版)

40 个 clip(42 标注 - duck_left/duck_right),按 atom_annotations.json 的
[skill_start, skill_end] 闭区间截取。**帧数据全部直接出自原始源**
`data/amass/motions_mjcf/amass_core_v1`,不经过 v1 frame_library 中间加工。

## 复现

```bash
python3 build_v2_base.py   # 重新生成 npz/ + videos/ + MANIFEST.json
```

前置依赖: atom_annotations.json(标注)、frame_library_amass_rf(仅用于换算链
参数 n_real/f0 与 ref 视频来源)、annotator/videos(转身/起身的加速版对齐视频)。

## 溯源链(MANIFEST.json 逐 clip 记录)

| 类别 | 链 | 换算 |
|---|---|---|
| 普通 clip | direct | 标注帧f → 源帧 f0+f(仅 quick_retreat f0=50) |
| 转身 ×2 | accel2x | 标注帧a → 源帧 2a,速度场×2 |
| 起身 ×2 | accel2x | 标注帧a → 源帧 W0+2a(prone W0=75, supine W0=50),速度场×2 |

所有链在构建前经零误差数值验证(库帧 vs 源帧逐帧对比 max err = 0)。

## 注意

- 视频帧数与 npz 帧数逐一相等(构建后有自动校验),视频帧N = npz帧N
- side_step_right 标注 end 落入 v1 padding 冻结区,已钳到最后真实帧(MANIFEST 有记录)
- 本库是"旧机制+新clip"的基础版;原子段信息在 MANIFEST 里有 atom_window 字段,
  但本版不使用——原子版构建时共用同一批 npz,只加原子元数据
- 入库 harness 前还需: 锚点化(5帧对齐padding)+ tracker xmlswap 验收,本目录是原始素材级
