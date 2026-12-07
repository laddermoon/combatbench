# CPose-only 数据扩增实验执行方案

> 状态：执行中。本文记录本轮 controlled pilot 的固定协议；结果完成后写入 `CPOSE_EXPANSION_RESULTS.md`。

## 1. 实验问题

先在一部分 boxing 数据 `D_A` 上训练 dense tracker，并在同一部分数据上蒸馏 CPose tracker；随后在 `D_B` 上只用 CPose 轨迹继续训练。验证 CPose-only 弱监督能否利用第一阶段学到的动力学/动作先验扩增训练集，而不是依赖 dense reward 或 dense intent。

## 2. 数据 split

由 `scripts/make_boxing_split.py` 生成，按 base clip 分组，mirror 不跨 split：

- `D_A`: 21 base / 42 clips，`manifest_splitA.json`
- `D_B`: 11 base / 22 clips，`manifest_splitB.json`
- `D_Test`: 11 base / 22 clips，`manifest_splitTest.json`

`kangning-015/018/019/021` 固定在 `D_A`，作为已验证可收敛的 easy8 课程种子。其余按 dense oracle 难度 snake 分配，仅用于平衡 split，不参与训练。

## 3. 严格 CPose-only 输入约束的重要实现决策

初版 full86 CPose 验证使用了 `motion_anchor_ori_b=True`。这会把 6 维 exact reference-anchor orientation 附加在 proprio history 后面。对“蒸馏接口”实验这是允许的，但对外部 CPose-only 数据不合法，因为外部数据没有 dense G1 reference。

实验性掩码结果显示，直接把这 6 维置零会使已有 CPose tracker从 86/86 崩到 0/86，说明它不是无害冗余通道。

因此本 pilot 采用更严格、更干净的方案：

- dense tracker / CPose tracker 全部 **不使用** `motion_anchor_ori_b`；
- actor decoder 的 proprio history 是 97 维纯本体感知；
- dense oracle 的 privileged 信息只存在于 dense goal/reward/critic 中；
- CPose tracker 的 actor 输入只包含 proprio history + CPoseClip；
- CPose-only 阶段的 critic/reward 也不使用 dense reference。

代价是 dense oracle 精度较低，但这是为了避免 hidden reference channel 造成假阳性。

## 4. 阶段一：D_A privileged training/distillation

### 4.1 easy curriculum dense tracker

```bash
SM_ENV=cb SM_PROPrio97=1 CUDA_VISIBLE_DEVICES=N \
python scripts/train_tracking.py \
  --manifest data/motions/boxing_20251226/manifest_splitA_easy8.json \
  --num-envs 1024 --device cuda:0 --seed 1 --iterations 1500 \
  --reference-dim 730 --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/splitA_easy8_noanchor_s1 --no-compile
```

当前状态：已完成，eval@1500 为 8/8 success、completion 100%、return 0.709。

### 4.2 splitA dense tracker

```bash
SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/splitA_easy8_noanchor_s1/last.pt \
CUDA_VISIBLE_DEVICES=N python scripts/train_tracking.py \
  --manifest data/motions/boxing_20251226/manifest_splitA.json \
  --num-envs 1024 --device cuda:0 --seed 1 --iterations 3000 \
  --reference-dim 730 --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/splitA_dense_noanchor --no-compile
```

### 4.3 splitA CPose distillation

使用 dense privileged reward/critic，训练 CPoseEncoder 接入 dense decoder；默认冻结 decoder。

```bash
SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/splitA_dense_noanchor/last.pt \
SM_CPOSE_DECODER_TRAINABLE=0 SM_CPOSE_WARMUP_UPDATES=500 \
CUDA_VISIBLE_DEVICES=N python scripts/train_cpose.py \
  --manifest data/motions/boxing_20251226/manifest_splitA.json \
  --num-envs 1024 --device cuda:0 --seed 1 --iterations 2000 \
  --reference-dim 730 --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/splitA_cpose_distill --no-compile
```

## 5. 阶段二：CPose-only reward/critic/training

核心实现：

- `sm_port/cpose_reward.py`
  - `actual_step_cpose`: 从机器人真实/想象状态 FK 提取 step-aligned CPose；
  - `cpose_tracking_reward`: limb vectors、torso/pelvis orientation、root path、smoothness、joint-limit；
  - `cpose_physical_termination`: reference-free height/tilt physical safety termination。
- `sm_port/cpose_critic.py`: physical state + flattened CPoseClip + physics context。
- `sm_port/cpose_only_imagination.py`: actor 用 CPose，critic 用 CPose，reward 用 CPose。
- `sm_port/cpose_only_training.py`: dense-free normalization、fresh CPose critic warmup、stage-1 prior regularization。
- `scripts/train_cpose_only.py`: 训练入口。

CPose reward 探针结果（用 full86 cpose tracker 在真实 rollout 上测）：

| target | reward/step | limb err | root step err | torso err |
|---|---:|---:|---:|---:|
| correct | 0.06924 | 0.0875 | 0.0037 | 0.0918 |
| shuffle | 0.02581 | 0.3715 | 0.0156 | 0.3374 |
| zero | 0.02218 | 0.7740 | 0.0093 | 0.2867 |

这说明 reward 对正确/错配/无意图有足够区分度，同时 kernel 不会太窄。

### 5.1 D_A sanity run

先在 `D_A` 上用 CPose-only reward 继续训练。目的不是提升，而是验证不会崩。

```bash
SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/splitA_cpose_distill/last.pt \
SM_CPOSE_WARMUP_UPDATES=0 SM_CPOSE_CRITIC_WARMUP_ITERS=100 \
CUDA_VISIBLE_DEVICES=N python scripts/train_cpose_only.py \
  --manifest data/motions/boxing_20251226/manifest_splitA.json \
  --num-envs 1024 --device cuda:0 --seed 1 --iterations 500 \
  --reference-dim 730 --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/splitA_cpose_only_sanity --no-compile
```

### 5.2 D_B expansion run

```bash
SM_ENV=cb SM_PROPrio97=1 SM_INIT_FROM=runs/splitA_cpose_distill/last.pt \
SM_CPOSE_WARMUP_UPDATES=0 SM_CPOSE_CRITIC_WARMUP_ITERS=100 \
CUDA_VISIBLE_DEVICES=N python scripts/train_cpose_only.py \
  --manifest data/motions/boxing_20251226/manifest_splitB.json \
  --num-envs 1024 --device cuda:0 --seed 1 --iterations 2000 \
  --reference-dim 730 --wm-batch-size 2048 --policy-batch-size 4096 --amp none \
  --actor-input-normalization --critic-input-normalization \
  --world-model-normalization --world-prediction state_delta \
  --eval-interval 250 --output runs/splitB_cpose_expand --no-compile
```

boxing pilot 中允许使用 dense reference 的 full state reset（用户已确认）；但：

- actor 不使用 dense reference；
- reward 不使用 dense reference；
- critic 不使用 dense reference；
- reset sampling 使用 uniform，不用 dense return；
- simulator dense failure termination 关闭，避免 dense reward/termination 影响数据分布。

## 6. 评估协议

主要评估都使用 hidden dense eval，不参与训练：

1. `splitA_cpose_distill` 在 `D_A/D_B/D_Test` 上的 dense eval；
2. `splitA_cpose_only_sanity` 在 `D_A` 上的 dense eval；
3. `splitB_cpose_expand` 在 `D_A/D_B/D_Test` 上的 dense eval；
4. CPose/shuffle/zero negative control；
5. dense-A oracle 在 `D_A/D_B/D_Test` 上作为 privileged reference。

成功标准：

- sanity run 不明显崩坏；
- expansion 后 `D_B` hidden dense tracking 明显提升；
- 理想情况下 `D_Test` 不退化或提升；
- zero/shuffle 与正确 CPose 差距仍大。

