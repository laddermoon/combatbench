# V32 Defender 训练包(自包含,独立动作库设计)

bootstrip 协议的 defender 侧。**核心设计:defender 动作库独立,与 attacker 无关**——
库内没有任何攻击/起身动作,n_choices 由库自身锚点数决定。

## 布局

```
defenders/
├── def_00..07/              # 产物:8 个 defender(见下方"版本"说明)
├── defenders_random/        # 存档:bootstrip step1 的随机初始化 defender(旧设计遗物)
├── run_root/
│   ├── dynlib_def/          # ★ defender 独立动作库(唯一训练契约)
│   │   ├── padded_clips/    # 14 个 movement/defense clip npz(+manifest.json)
│   │   ├── clips_meta.json / anchor_info.json / atom_manifest.json
│   │   ├── frame_owners.json / v3_library.json
│   │   └── (195 锚点 = 14 clip 全量,零冗余;8 个 cat)
│   └── skill_spec.yaml      # scorer 构造占位件(防守训练无攻击执行,scorer 闲置)
└── train_defender.py        # ★ 最简训练器(唯一训练入口)
```

## 动作库剪枝口径

由 cross dynlib(0ebc8b02)尾部剪枝:clips 0-13(movement/defense)保留,
**clips 14-15(getup)+ clip 16(attack cross)整体删除**——被删锚点恰好是连续尾部
195-249,保留段索引零重排。结果:

- 195 个锚点 = defender 合法动作全集(mask 全集化,无攻击槽位)
- 8 个 cat:advance/block/bounce/dodge/idle/retreat/sidestep/turn
- num_obs=163,n_choices=195(与 attacker 的 250/253/254 世界完全解耦)

## 训练语义(train_defender.py)

- 奖励 **只有两项**:`rew = -w_face·θ - r_down·fell_self`(w_face=0.5,r_down=20)
- 对手 = 进程内即时构造的 8 个随机 actor(seeds 7000+i,**无物料文件**),均匀采样
- episode 随机截断 30-50 macro 步(≈3-5s)
- 双方低层 tracker 均为 supermimic(环境基础件)

## 复训

```bash
cd harnessv3
CUDA_VISIBLE_DEVICES=<i> python3 v32/defenders/train_defender.py \
  --num-updates 300 --num-envs 2048 --num-steps 8 \
  --seed <i> --device cuda:0 --out-dir v32/defenders/def_0<i>
```

## 部署注意(重要)

本设计下 defender 的 num_obs=163/n_choices=195 与 combat 细胞(165+/250+)**维度不同**,
载入 attacker 训练/ eval 时需要适配层:输入 cat one-hot 重映射(词表位移)+ 输出 logits
高位补 -inf(攻击锚点恒非法)。该适配层是独立 defender 设计的固有配套,尚未实现。

## 版本说明

- 当前 `def_00..07` 是**旧设计**产物(250 维,在完整 cross dynlib 下训练,
  train_defender_facebalance.py + 随机 attacker 文件池——该工具链已随设计修正删除);
- 新设计(train_defender.py + dynlib_def)产物维度 163/195,重训后替换。

## 左架(镜像)库 dynlib_def_left

`mirror_clips.py` 对 dynlib_def 全部 14 个 clip 做严格运动学镜像(跨 XZ 平面反射):

- 关节:左右互换 + FK 暴力验证的符号表(见脚本 SIGN_KEEP/SIGN_FLIP;wrist_yaw 为保持,勿按轴方向推断)
- 世界数组:位置/线速度按真矢量反射,角速度按赝矢量,四元数 R·M·R 共轭,左右 body 互换
- 验证:镜像后关节角经 MuJoCo FK 重建的 body 位姿与镜像 body 数组误差 ≤ 0.00001m(全部 14 clip)
- 注意:clip 文件名未改(锚点结构需与 meta 对齐),镜像后 `block_left_high` 实际内容是右高格挡——文件名语义不再可信,但库整体自洽(左抱架)
- 产物:`def_left_00..07/`(与 def_00..07 同配置训练,--lib 指向 dynlib_def_left)

