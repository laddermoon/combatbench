# v2 动作库数据管线

从原始源数据到 padded clip 的完整构建管线。**自包含,可全量复现**。

```bash
python3 build_clips.py                # 全量 v2(39 clips)→ out/(约1分钟)
python3 build_clips_elite.py          # ELITE 子集(29 clips)→ out_elite/(约1分钟)
python3 build_atom_segments_elite.py  # ELITE 原子段抽取/检查视频 → ../atom_segments_elite/
                                      # 并生成台账 ../ATOM_SEGMENTS_V2.md
```

两个入口共用 `clip_pipeline.py` 的截取/padding/视频实现;输出目录分离,互不覆盖。

## 输入

| 输入 | 路径 | 说明 |
|---|---|---|
| 源 npz | `data/amass/motions_mjcf/amass_core_v1/*.npz` | 唯一数据源,50fps |
| 源视频 | `data/amass/videos/amass_core_v1/*.mp4` | 与源 npz 逐帧对齐(已验证同帧数) |
| 标注 | `../atom_annotations.json` | 人工标注的 skill/atom 起止帧 |

## Padding 规则(用户定义)

```
有效长度 T = n_anchor*5 + 9,  n_anchor = ceil(L/5),  L = 标注窗长度
- 标注帧全部落在前 n_anchor*5 内(ceil 保证)
- n_anchor*5 内的空缺(≤4帧) + 尾部+9: 优先用源数据后续帧(加速链同步 stride),
  源耗尽则重复最后一帧
```

## 产物(out/ 或 out_elite/)

```
npz/<name>.npz           T 帧 padded(唯一 npz 产物)
videos_raw/<name>.mp4    L 帧 pre-padding(纯标注段,检查截取是否正确)
videos_padded/<name>.mp4 T 帧 post-padding(与 npz 逐帧一致,检查填充是否自然)
MANIFEST.json            逐 clip: L/n_anchor/T/fill明细/源帧区间/链类型
```

## 已验证事实(构建后自动校验)

- 全量 39 clips / ELITE 29 clips: npz帧数 = padded视频帧数 = T,raw视频帧数 = L(全部一致)
- 填充统计: 全量 37/39、ELITE 27/29 全部用真实后续帧;side_step_right 源耗尽,尾部 10 帧重复冻结
  (源仅 94 帧,标注已到结尾,属预期行为);sidekick_leading_right 尾部 10 帧中 3 帧真实后续、7 帧重复冻结
- 重复尾帧在 padded 视频中精确从 L 帧开始冻结(像素差异实测)
- 加速链(转身/起身)视频帧与源帧像素级对齐(容差=编码损耗)

## 注意

- 重复的最后一帧是**整帧复制**(含速度场),严格按用户规则字面实现;
  若 tracker 对速度-位置不一致敏感,后续可改为重复帧速度清零
- `out/` 与 `out_elite/` 是两套独立产物目录;重跑各自入口只写自己的目录,不会互相覆盖
- v2_base/ 是此前的 pre-padding 版本产物,本管线是其超集(增加了 padding 与双视频);
  v2_base 的视频画面来自 lib ref 视频(广角),本管线来自源视频(近景),内容同源
