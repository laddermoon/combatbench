# V32 Defender 训练包(自包含)

bootstrip 协议的 defender 侧全部代码与物料。**defender 与 attacker 不混**:attacker 训练代码在 `v32/v32_train_attacker.py`,引用本目录的 `def_0*/` 作为对手池。

## 布局

```
defenders/
├── def_00..07/              # 产物:8 个 face+balance defender(300upd,seed 0-7)
│   ├── final_policy.pt      # league 版本文件格式,可直接入池
│   ├── probe_meta.json      # 训练配置记录
│   └── train.log
├── defenders_random/        # 存档:bootstrip step1 的 8 个随机初始化 defender(未训练)
├── opponents_random/        # defender 训练的对手池:8 个随机 attacker actor
│                            #   (random_attacker_gen.py 从 supermimic A1 模板重随机化)
├── run_root/                # 训练契约(自包含,不依赖 /data1/dev)
│   ├── league_config.json   # cross_formal_v1 配置,dynlib_path 已重指向 ./dynlib
│   ├── skill_spec.yaml      # cross_left 技能 spec
│   └── dynlib/              # v3dynlib/2 动作库(17 个 clip npz + meta,2.5MB)
├── train_defender_facebalance.py   # 训练器(拷自 v31/train_probe_pool.py 并简化)
└── random_attacker_gen.py   # 随机对手生成器(拷自 v31)
```

## 训练语义

- 奖励 **只有两项**:`rew = -w_face·θ - r_down·fell_self`(面向对手 + 不摔倒;k_core/距离项已移除)
- 对手 = 随机 attacker 池,均匀采样;episode 随机截断 30-50 macro 步(≈3-5s)
- defender 掩码 = 195 个非攻击 base 锚点,**结构上无攻击动作**(攻击 clip 锚点只进 attacker 掩码)

## 复训

```bash
cd harnessv3
POOL=$(for j in 0..7; echo -n "v32/defenders/opponents_random/atk_0$j/final_policy.pt ")
CUDA_VISIBLE_DEVICES=<i> python3 v32/defenders/train_defender_facebalance.py \
  --run-root v32/defenders/run_root --pool $POOL \
  --num-updates 300 --num-envs 2048 --num-steps 8 \
  --seed <i> --device cuda:0 --out-dir v32/defenders/def_0<i>
```

## 兼容性

- 产物 n_choices=250 → cross_left/jab_right 通用(掩码一致);
- roundhouse 两 skill n_choices=253/254,**不能复用**——需用对应 skill 的 dynlib 换 run_root 重训。
