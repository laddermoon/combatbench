# G1 环境安装解法（2026-12-02 验证通过）

本机约束：驱动 CUDA 12.4（550.163.01），不可升级。

## 可用的依赖组合（全部踩坑后验证）
```
python 3.11 (uv venv .venv)
uv pip install mjlab
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install warp-lang==1.17.0
```

## 三个死结及解法
1. mjlab 默认 torch（cu13x）→ 驱动拒绝。**解：torch 2.8.0+cu126**——CUDA 12 系 minor-version 兼容性允许 12.4 驱动跑 12.6 runtime；torch2.8 含 tensordict 需要的 is_structseq_instance（torch2.6/2.7 没有）
2. warp-lang 1.20 硬要求驱动 CUDA 13.0（编译期 CUDA 13.4）→ cuda_device_count=0。**解：warp-lang 1.17.0**（CUDA 12.9 toolkit）——mujoco_warp 3.11 API 兼容验证通过
3. wandb 新版 pydantic 拒绝 rsl_rl 的 start_method='thread'。**解：训练加 `--agent.logger tensorboard`**

## 验证结果
- GPU 物理步进：kernels 编译于 cuda:0，qpos 有限 ✓
- 端到端训练：2 iteration smoke 全指标输出正常 ✓
- mjlab 默认物理配置：physics dt 0.005（200Hz）、control dt 0.02（**50Hz 控制**）——bootstrip #7 频率实验的基线参照
- critic 观测含 foot_contact_forces——接触力框架内可得（Spike A 补充证据）

## 上游训练命令（bootstrip #10）
```
cd /data1/mono/things/combatbench/envs/g1
WANDB_DISABLED=true CUDA_VISIBLE_DEVICES=1 nohup .venv/bin/train \
  Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 1024 \
  --agent.logger tensorboard > runs/upstream_velocity_train.log 2>&1 &
```
注意 mjlab 训练日志实际写入 logs/rsl_rl/g1_velocity/<timestamp>/，nohup 日志只是 stdout。
网络：pip/uv 装包需 export http_proxy=http://192.168.16.76:18000 https_proxy同。
