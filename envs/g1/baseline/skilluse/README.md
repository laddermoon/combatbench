# skilluse — 动作图技能调用战斗系统

G1 人形机器人拳击对抗:高层策略在 1024 个 macro 锚点上做 10Hz 离散决策,
底层由冻结 tracker 执行 5 帧(0.1s)动作片段。详见:
- `TRAINING_PLAN.md` — 训练方案(rsl-rl PPO + 冻结对手轮换)
- `REWARD_SCHEME.md` — 奖励方案(朝向/距离/打击/被击四项)
- `data/DATA_PROCESSING_PLAN.md` — v4 数据切割方案

## 常用操作

### 训练 checkpoint 出演示视频(高频)

```bash
cd envs/g1/baseline/skilluse/scripts
PY=/data1/mono/things/combatbench/envs/g1/.venv/bin/python

# 最常用:自动取 run 目录里最新的 model_*.pt,对手自动取最新一代快照
CUDA_VISIBLE_DEVICES=6 $PY viz_checkpoint.py --run-dir runs/rslrl_v4_xxxxxx

# 指定 checkpoint / 输出路径 / 时长(默认 300 macro 步 = 30s)
$PY viz_checkpoint.py --ckpt runs/xxx/model_400.pt --out /tmp/a.mp4 --steps 100

# 对手模式: auto(默认,最新gen快照) | self(自博弈) | none(随机初始化)
$PY viz_checkpoint.py --run-dir runs/xxx --opponent self
```

输出:
- `runs/xxx/viz_model_NNN.mp4` — 25fps、0.5x 慢放视频
- 终端打印诊断三件套: **打击伤害 / 平均距离 / 平均朝向误差** ——
  不看视频也能快速判断行为阶段(贴墙龟缩 vs 接近交锋)

### 启动训练

```bash
cd envs/g1/baseline/skilluse/scripts
CUDA_VISIBLE_DEVICES=6 nohup $PY train_rslrl.py \
  --run-dir runs/rslrl_v4_$(date +%m%d_%H%M%S) --num-envs 512 \
  > runs/xxx/train.log 2>&1 &
```

10000 update,每 300 update 冻结当前策略为下一代对手(`opponent_genNNN_uNNN.pt`),
`model_*.pt` 每 50 update 自动保存。

### 冒烟测试(改代码后必跑)

```bash
$PY train_rslrl.py --run-dir /tmp/smoke --num-envs 64 --smoke   # ~2分钟
```
