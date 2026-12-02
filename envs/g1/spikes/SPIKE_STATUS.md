# G1 Spike 进度状态（2026-12-02 会话1，上下文耗尽中断点）

## 环境（已就绪）
- venv: `envs/g1/.venv`（python3.11），mjlab 1.6.x + mujoco 3.11 + **torch 2.6.0+cu124**
- 关键坑：mjlab 默认装最新 torch 要求新驱动，本机驱动 CUDA 12.4 → 必须手动降级 torch cu124（已做）
- 启动上游训练命令：`WANDB_DISABLED=true CUDA_VISIBLE_DEVICES=1 nohup .venv/bin/train Mjlab-Velocity-Flat-Unitree-G1 --env.scene.num-envs 1024 > runs/upstream_velocity_train.log 2>&1 &`
- **上游 velocity 训练正在后台跑（pid 曾用 3143056），先确认它活着并看日志是否正常出 iteration**

## Spike B 结论：Warp 积分语义与 CPU 一致 ✓
- 零重力速度注入测试：CPU/WARP 200 步曲线最大偏差 0.0000
- 注意：测试里速度变号是**关节限位反弹**（非失稳），设计后续测试时应选无限位关节或禁用限位
- 未决疑点：日志出现 "load on device 'cpu'"——需确认 spike 是否真的跑在 GPU 上（CUDA_VISIBLE_DEVICES=2 已设但 warp 初始化行为需验证；Spike C 吞吐数字会暴露真相，CPU 跑不出高吞吐）

## Spike A 部分结论
- `d.cfrc_ext` ✓ 存在（per-body 接触外力，shape (nworld, nbody)——伤害模型关键输入可用）
- `contact.geom` ✓ 存在（geom 配对可得）
- **contact 无 `force` 字段**——per-contact 力分解需查 efc_force 或 mj_contactForce 等价物（待办）
- 测试设计失误：复用了零重力模型导致 nacon=0，需在正常重力下重测接触数据填充

## 待办（按优先级）
1. 确认上游训练健康（tail runs/upstream_velocity_train.log）——bootstrip #10 纪律
2. 正常重力重测 Spike A 接触数据（nacon、cfrc_ext 非零、geom 配对）
3. Spike C：双 G1 场景（MjSpec 组合两个 g1 entity）+ 接触正确性 + 吞吐测量——参考 mjlab 文档 scene composition；脚本骨架待写 spikes/spike_c_dual.py
4. G1 XML 规格核对（bootstrip #3）：关节扭矩/限位/质量 vs Unitree 官方规格
5. spike 结论沉淀进 DATASPEC 雏形

## 会话教训
- mujoco_warp API: mjw.put_model(mjm) / mjw.put_data(mjm, mjd, nworld=N) / mjw.step(m,d) / 结果经 d.xxx.numpy() 读回
- G1 xml 路径: .venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml

## 依赖死结（当前 blocker，下个会话第一件事）
torch 降级引发链式冲突：
- mjlab 默认 torch（cu128+）→ 驱动 CUDA 12.4 拒绝初始化
- torch 2.6.0+cu124 → cuda 可用，但 tensordict 太新：`cannot import name 'is_structseq_instance' from torch.utils._pytree`
候选解法（按推荐序）：
1. 试 torch 2.7.x 或 2.8.x 的 cu126 wheel——CUDA 12 系 minor-version 兼容性理论上允许 12.4 驱动跑 12.6 runtime，pytorch 的版本检查未必拦（实测为准）
2. 降级 tensordict 到与 torch2.6 兼容的版本（如 0.6.x）——可能引发 rsl-rl 连锁冲突
3. 查 mjlab 官方 docker/requirements 的推荐 pin 组合照抄
上游训练因此暂未跑通（进程在但 import 即死）。


## 后续状态更新（2026-12-02）

上文“依赖死结”已在后续会话解决，最终可用组合记录在 `INSTALL.md`：torch 2.8.0+cu126、warp-lang 1.17.0、python3.11。当前正式 combat 环境实现见 `../mjlab_combat/`，验证记录见 `../G1_MJLAB_COMBAT_VALIDATION_SUMMARY.md`。
