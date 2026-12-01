## ★ AMP 复现线启动（2026-12-04 晚，amp28_g13_v1 运行中）

**同套路第三批**：MimicKit amp_agent/amp_model 逐字（learning/ 拷贝件已含）+
humanoid28 + CoreClip g13。与 DeepMimic 的本质差异全部按上游 amp_env.py
逐行核对复刻：

- 策略 obs=纯本体感觉 140d（无 tar_obs/相位）；disc_obs=10步历史×142d
- **关键语义陷阱**：AMP 的 enable_tar_obs=False → _track_global_root()=False
  → disc 位置观测相对角色自己最新帧 root（非世界原点）——不逐行读上游必错
- reset 用参考帧回填 disc 历史（落位自洽）；终止只有 10s timeout+非脚接触
- demo 采样帧对齐查表（vs 上游连续插值——documented simplification，零FK成本）
- 端到端验证：RSI 落位处物理提取特征 vs 参考帧特征全部件 maxdiff=0.00000

**新坑（已修）**：CUDA 张量过 multiprocessing pipe = worker 被迫建 CUDA 上下文，
64 worker 显存 OOM 团灭。action 必须 .detach().cpu() 后再分片下发——DM 版
原本就有这行，AMP MP 抄写时漏了。教训：跨进程边界绝不许 CUDA 张量。

**运行中**：
- mimic28_g4_v1（DeepMimic×g4 回旋踢，pid 2362898，200M 预算）
- amp28_g13_v1（AMP×g13，pid 2507944，200M 预算）
- AMP 无上游 golden 对照——判读指标：Disc_Reward_Mean 爬升、ep_len 延长、
  视频直接看动作像不像参考。渲染需适配 AMPModel（多 disc 键，eval_actor 同接口）

---

## ★★★ g13 复现成功 + g4 启动（2026-12-04 晚）

### g13_cresent_right 完结：DeepMimic 复现验证正式通过

`baseline/runs/mimic28_v3/` 200M 样本自动收官（iter1525）。最终指标：

| 指标 | 最终值 | 上游收敛对照 |
|---|---|---|
| reward/step | 0.90+ | 0.90 持平 |
| 全身位置误差 | 0.061m | ~0.074m（更紧） |
| 末段误差 | 0.045m | — |
| 峰值脚高保真 | 59%（0.83m/1.41m） | 上游无此数据 |
| Train_EpLen | 37.8 | 天花板~38（均匀落位+clip终止） |

学习曲线形态与上游 golden 同构：bootstrap 期磨（<52M）→ 突破窗口（52-79M
死亡相位图 f2/f9 全通）→ 幅度细化慢尾（100M+ 误差持续收紧）。脚高保真爬升
0.41→0.46→0.49→0.57→0.59——峰值瞬间是最难赚的最后收益。

**核心结论**：MimicKit 原版算法 + humanoid28 仿真器 + CoreClip 数据管线，
DeepMimic 单 clip 跟踪复现成立。项目级验证目标达成。

视频证据链（runs/mimic28_v3/）：reference_playback.mp4（运动学参考）、
iter500/700/1000/1400_eval.mp4、final_iter1525_eval.mp4（收敛成品）。
死亡相位图定量方法见历史会话 MESSAGE 441 段。

### g4_spinning_back_kick 启动（mimic28_g4_v1，运行中）

- clip 分析：82帧/30fps/2.7s；root z 0.76-0.88（无腾空——旋转踢贴地）；
  水平漂移 0.27m；峰值关节速度 18.58 rad/s；frame21-23 帧间跳变 0.55-0.69 rad
  （原判 L1_veto 数据断层，但也可能是真实高速旋转——与 joint_vel 峰值自洽。
  跑起来看跟踪残差自然分晓）
- 启动命令：`PYTHONPATH=baseline/mimic28:. python3 baseline/mimic28/train_h28.py
  --num-envs 4096 --workers 64 --motion mocap/humanoid28/data/core/accad_m2ma_kicks_g4_spinning_back_kick.npz
  --out baseline/runs/mimic28_g4_v1 --max-samples 200000000`
- 本次修复的埋伏 bug：h28_vec_env_mp 的 _worker 原来不传 motion——MP 版会
  静默回退 g13！（若用错 clip 训几千万样本又是白等）已修并提交
- 渲染 g4 视频需带环境变量：`DM_MOTION=mocap/humanoid28/data/core/accad_m2ma_kicks_g4_spinning_back_kick.npz`
- g4 运动学参考视频：baseline/runs/g4_reference_playback.mp4
- 判决时间线参照 g13：iter100/13M 首趋势点、52-79M 突破窗口、200M 收官

---


## 运维教训（2026-12-01）

1. **pkill -f train_h28 杀不死 spawn workers**——多进程 worker 命令行是
   `python3 -c from multiprocessing.spawn...` 不含入口名。v1 死后 86 个孤儿
   worker 继续烧 CPU 数小时。正确清理：按 PPID=1 找孤儿 spawn 进程杀掉，
   或 kill 主进程前记录 pid 用 pkill -g 进程组。
2. **机器重度共享**：192核常驻负载 500-670（他人 standup 训练 86workers +
   round_runner 400%CPU）。吞吐预期按 contention 打折，判决时间放宽。
3. iter0 的 SPS 含 torch.compile 预热水分（~3-5min），稳态看 iter100+。

## ★ mimic28_v2 运行中（2026-12-01，v1 终止 bug 修复后重跑）

**v1_corrupted 教训**：clip 终止误用局部步数→clamp 白拿奖励（ep_len 算术矛盾实锤）。
v2 修复三件：绝对时间终止/deviation 全身体世界系/接触判负补全。

**上游 golden 正确解读**（deepmimic_humanoid_spinkick_log.txt，tab分隔勿用空格parse）：
- 爆发点 52-79M 样本（iter400-600 ep_len 53→278），不是 13M！
- 收敛 plateau iter2000/262M：reward/step 0.90，ep_len≈300 上限
- 上游吞吐 ~33k samples/s（Isaac GPU）；我们 ~3.3k——50-80M 判决需 4-7 小时
- 注意尺度差异：上游 WRAP 循环 ep_len 上限 300；我们 clip 终止上限~37.5（均匀落位）——
  对照用 reward/step 不用 ep_len 绝对值

**判决纪律**：50M 样本前不下任何结论。对照指标 reward/step（Test_Return/Test_EpLen）。

## ★★ 最新方向（2026-12-04 用户重大决策）——MimicKit 原版直搬路线

**用户决定**：除 humanoid28 仿真器外全部放弃项目框架/策略——直接搬 MimicKit
一整套（agent/model/normalizer/optimizer）。目的：算法侧零差异，成败归因物理。
v4 MoG+紧探索路线已证伪放弃（17.5M样本后 eval reward 0.689→0.376 退化——
混合分布紧σ下 ratio 重尾爆炸结构性无解，dual-clip 绷带不够）。

**实施位置：`baseline/mimic28/`**（已提交）
- learning/anim/util = MimicKit 逐字拷贝（源头 /data1/mono/things/combatbench-research/learn/MimicKit）
- h28_vec_env.py：单进程批量适配器；h28_vec_env_mp.py：多进程分片（吞吐关键）
- train_h28.py：入口。运行：`PYTHONPATH=baseline/mimic28:. MUJOCO_GL=osmesa python3 baseline/mimic28/train_h28.py --num-envs 4096 --workers 64 --out <dir>`
- 参数上游原值：SGD lr1e-4（注意：yaml没写momentum——MPOptimizer内部可能有默认，待核）/
  FIXED σ0.05/epochs5+2/batch split 4+2/steps32/4096envs=131k样本iter/clip0.2/tdλ0.95

**运行中**：baseline/runs/mimic28_v1（pid 主 2652000 附近，max 200M 样本）
- 判决信号：log.txt 的 Samples_Per_Second（决定 13M bootstrap 到达时间）、
  Train_Episode_Length 爬坡形态 vs 上游 golden（deepmimic_humanoid_spinkick_log.txt 在
  combatbench-research/learn/mimickit_data_pack/logs）
- 已知 compromise：接触判负未实现（deviation+rootheight<0.4+clipend）；envs 命名空间合并 hack
- 退出时 worker EOFError 噪音无害

**关键坑**：torch import 破坏 osmesa GL 上下文——同进程渲染必失败，需两进程分离。
# DeepMimic28 复现会话交接（2026-12-03 CoreClip 转向）

> **最新方向（用户决策 2026-12-03）**：放弃上游 expmap pkl 数据链，改用自家
> `mocap/humanoid28` CoreClip 管线数据，在自己数据管线+仿真环境上复现 DeepMimic
> 方法。上游 golden 曲线仅作粗略参照（不同动作不同难度）。
> 历史章节（spinkick/pkl 时代）保留在下方备查，其中三个根因 bug 修复仍然有效。





## v4 = 紧探索+dual-clip（运行中，pid 3800565/3808652）

**v3 失败解剖（重要教训）**：explore_factor=-1 单独使用导致重要性比率爆炸——
u1600 kl 尖峰 15.7万、ratio_max 6.5e7。根因链：紧行为 σ0.117 → 微小策略移动
产生指数级 ratio → **负优势样本穿过标准 PPO clip 盲区**（min() 选中未裁剪分支，
ratio·A 无限放大）→ 单 minibatch 内梯度毁灭，KL 闸只能 epoch 边界拦截为时已晚。
eval key_err 0.216→0.547 退化实锤。v3 作废。

**v4 修复**：dual_clip_c=3.0（Ye et al. 2020 发表解，框架内置仅未接线 base.py:291）。
dual-clip floor：adv<0 且 ratio>c 时 surrogate 取 max(3·A, ratio·A) 封底。
从 v2 u1505 干净 checkpoint 重新 resume（v3 毁灭震荡段不计入）。

**判决信号**：ratio_max 是否回到 <100 量级；dual_clip_frac_mean 非零即机制在工作。
若 ratio 仍爆 → 下一嫌疑是混合分布本身的 ratio 重尾性（component 权重切换），
那时考虑 e=-0.5 或更小 lr。

## v3 紧探索实验（2026-12-03 深夜，运行中）——dmcc_v3_single/multi

**背景判决**：v2 跑到 u1507/53M样本 ep_len 仍平 18/max47——patience 证伪。
死亡相位图（u240/u366 一致）：死亡精确集中 frame 25-27；右脚参考踢到 1.41m
角色脚从未离地——策略"拒绝踢腿"被动局部最优。f24-32 为跳跃新月踢空中段
（双脚离地），起飞动量不精确即死。

**机制分析（DeepMimic 原版怎么破）**：RSI 的真正价值="免费成功体验"——
ballistic 相惯性贴合前几帧不需要控制，σ=0.05 紧噪声下随机策略也白拿高奖励，
critic 学到 crux 价值→反向传播→腐蚀式攻破。我们 σ0.32 噪声每帧摧毁空中轨迹，
机制断裂；sigma_state_std=0.003 证明 state-σ 也学不到哪里该精准（同源catch-22）。

**干预（用户指路 explore_factor 旋钮）**：explore_factor=-1.0 常数。
机制：`v_e = v + alpha·e` sigmoid前加性平移，实测当前ckpt σ 0.316→0.117
（饱和特性不会压过头）。**算法正确性确认**：explore_factor 逐帧记录在
sampling_ctx，PPO log_prob 按行为分布重算——重要性校正完备的正规用法。
resume 自 v2 u1505 保留已学 mean。v3 pid 3215157/3221468。

**早期观察**：u1523 kl=1.50 偏高（紧行为分布放大 ratio——预期机械效应，
target_kl 闸会压住更新幅度——小步快走是正确regime）。

**判决信号**：
- 看涨：死亡相位图 frame27 屏障后移/消融；ep_len max 突破 47；complete>0
- 看跌：500万样本内屏障纹丝不动 → 查 KL 闸是否过度压制学习（kl_mean 趋势）
- 复测死亡相位图方法见本文件下方或 git log（policy_exports + 确定性 rollout）

## v2 训练态势（u313/11M样本，2026-12-03 深夜）——健康推进，壁垒已定位
（u313/11M样本，2026-12-03 深夜）——健康推进，壁垒已定位

**机制修复验证有效**：reward/step 0.42→0.75、root_dev 0.15→0.066、key_err 0.9→0.23。
multi 各通道 EV 0.86-0.97 健康但略慢于 single（0.64 vs 0.73）。

**死亡相位图**（u240 确定性 rollout 逐帧落位）：
- f44+ 落位**全部完成全 clip**（后半条已学会）
- f2/f9/f16/f23 落位全部死在 **frame 25-27**
- 查参考数据：f24-32 右脚上挥 1.41m/8.6rad/s 且**双脚离地（跳跃新月踢空中段）**
- 死亡实质=起飞（f22-24）动量误差，空中无法纠正——与上游 spinkick 同类壁垒，非数据问题

**eval 指标修复**：complete 原统计 timeout 恒为 0（度量失明），已改为 track_clip_end（已推送，
运行中的 v2 进程用的旧代码，monitor 时看 rollout terms 即可）。

**下一判决信号**：死亡屏障是否从 f27 后移/消融；complete>0 出现。
若破垒后 ep_len 应跳升至 40-70 区间。

## 更新结构修复（2026-12-03 晚，用户决策"一次性修正"）——dmcc_v2_single/multi

数据流审计闭环后平台依旧（v1: 3.4M样本 ep_len 平15-18）→ 排除法锁定更新结构：
- **episodes_per_update 256→2048**（~35k样本/update，原 4k 噪声主导）
- **target_kl 0.03**（Adam 大步幅下 5epochs 重复扫荡小buffer 必爆——
  框架原生 per-minibatch 滑窗早停，actor 停 critic 续）
- 冒烟验证 kl_max 8.38→0.199；生产 u46: kl 0.14、frames/upd 35k、max 47 爬升
- v1 双跑已杀（科学结论已提取：数据流干净下仍平台=更新结构问题实锤）

**v2 判决纪律**（~7.3k样本/s/run）：
- 13M 样本点（上游 bootstrap 完成量）≈ 30-40min 后
- 看涨信号：ep_len_mean 持续爬坡、max 突破 60+、complete>0、reward/step>0.55
- 若 13M 样本仍平台 → 物理引擎接触模型差异成唯一剩余解释（上游 Isaac vs 我们 MuJoCo）

## 当前实验：dmcc_v1_single / dmcc_v1_multi（commit 33771f18）

- **clip**: `mocap/humanoid28/data/core/accad_m2ma_kicks_g13_cresent_right.npz`
  （L1 干净零跳变，2.6s/78帧/30fps，峰值速度 8.6rad/s；先用 L1 跑通再升级
  g4_spinning_back_kick——最像 spinkick 但第21帧有 0.69rad 跳变）
- **链路**: CoreClip npz（sim 原生 hinge，30Hz网格差分速度）→ CoreClipMotion
  后端（coreclip_ref.py，与 RefMotion 同接口）→ RSI rsi_ok_frames 采样
  （落位误差全零验证）→ clip 播完即终止（DeepMimic 2018 非循环动作原版惯例，
  GAE 真 terminal 正确）→ MoG截断正态策略 + normalize_actions=True + 框架默认Adam
  （用户三项决策，勿再翻案）
- **已验证**: FK关键点误差0.0；速度世界系转换与FD逐位一致；动作裁剪率0%；
  PD增益集与上游完全一致；短视界跟踪静止段8步偏差11-22mm
- **开环回放动态段发散属预期**（无反馈纠正，DeepMimic的意义就是学纠正），非数据问题
- **判决纪律**: ep_len 上限 ~76 步（clip长），survive 指标按300归一需×~4解读；
  关键指标=complete率（eval clip完成率）+ reward/step 爬坡 + ep_len_mean 形态。
  上游 bootstrap 需13M样本，我们每update仅~4k（256ep×~16步）——样本积累慢
  是结构性的，判决点放 5M+ 样本（约 u1200+）。

## 遗留观察项（非行动项）
- update 内 KL 5-8 偏高（epoch 重复扫荡小 buffer 所致）——若 5M 样本仍平台，
  这成为唯一剩余嫌疑，届时再议（用户已禁盲目超参实验，需先拿数据证据）
- eval complete=0 且 dev 主导——早期正常（RSI 近尾帧的 trivial clip_end 不算数）

---

# —— 以下为 spinkick/pkl 时代历史存档（2026-12-01 压缩）——

> 新会话入口：读本文件 + `envs/humanoid28/review.md` + `FREQ600_INVESTIGATION.md`。

## 目标
在 humanoid28/MuJoCo 上复现 MimicKit spinkick 跟踪（上游 golden：iter400-500 爆发，
train_eplen→300/300），并对比单/多 critic PPO。

## 已修复的两个根因级 bug（勿再重复排查）
1. **PD 阻尼显式积分失稳**（用户修复 `fb8097a7`）：kd 走 ctrl 显式路径，小惯性关节
   kd·dt/I≈8 自激。修复=阻尼入 XML 隐式积分，ctrl 只留 kp 项。
2. **参考数据欧拉分支跳变**（`f37b7d33`）：帧58-61 euler 分解在等价分支
   (x,y,z)≡(x+π,π−y,z+π) 间跳变，dof_vel FD 污染到 178 rad/s。修复=逐帧选连续
   分支+unwrap，验证 dof_vel max 24.5、分支等价性 4e-16。

## 关键教训
- critic_epochs 分离（`10531052` 已实现但**不要用**）：上游"2 epochs"是 131k 样本
  上 32 梯度步；我们 17-33k buffer 只有 4-6 步→critic 饥饿 EV 负值恶化。梯度步数
  才是本质，epoch 数保真是错误翻译。v3 因此夭折。
- 死亡相位分析（旧 dm28fix 策略）：相位 0.35-0.69 起步可活 100+ 步，姿势部分学会
  （pose_r 0.57）但 vel/key_pos 零学习——与欧拉污染区吻合。
- 旧 20Hz 基线（dm28fix 双跑完整 u10000）：ep_len 平台 11/200，无爆发。

## 第三个根因 bug 已修复（`81e3f02b`）——参考播放速率

`_step_count` 命名冲突：基类 humanoid28 每物理子步自增（自初始提交），
deepmimic28 set_action 也自增并驱动参考时间。训练每控制步 +21(30Hz)/+26(20Hz)：
- 30Hz：参考 21× 速度播放 → ep_len 3.3 暴毙（悬案真凶，非 clip 管线）
- 20Hz：78 帧/步 mod 77 = 净 1 帧/步 → **参考 1/3 慢速播放**——20Hz 时代全部
  结论需重归因：pose 可部分学（慢动作可跟）、vel 零学习（速度与位置进度内部
  矛盾）、平台期（慢速回旋踢物理不可能）全部由解释。
修复：deepmimic28 用独立 `_dm_step`（8 处）。验证：参考帧平滑、冒烟 ep_len
3.3→11.6。obs_norm 已在 30Hz 正确时序下重建。
**注意：欧拉修复和阻尼修复仍是真 bug 修复，但三者叠加才构成完整因果链。**

## 实验矩阵与判决纪律（2026-12-01 16:30 更新）

上游 golden 精确曲线（样本对齐）：13M→13.1 / 26M→19.9 / 39M→33.9 / 53M→53.5 /
66M→90.4 / 79M→211.8（爆发完成）。iter0-100 本来就是 slow grind。

**16:30 数据**：
- dm30v2_single（22.5M 样本）ep 9.9 比值 0.55 持续掉队；multi 同
- dm30v3_bigbuf（6.6M）**mean_abs 冻结 0.031——策略完全静止**！重大含义：
  精确梯度下被动方向就是局部最优——大 batch 不是答案，被动陷阱是真实局部最优
- 关键对照：上游 Imp_Ratio 恒 1.000/Clip_Frac 0.02——他们每迭代移动微小但方向
  持续正确；我们 clip 0.33 信任域饱和

**未解核心谜题**（下轮主攻）：为何上游能稳态逃离被动陷阱而我们不能。
已排除：bootstrap 语义（非timeout=真terminal 正确）、obs_norm（max4.04 无饱和）、
终止语义、时序、参考、奖励链。剩余未审候选：
1. 上游 obs/tar_obs 的某个语义细节（lookahead 帧 vs 控制步的确切定义）
2. 上游 action 到 PD target 的映射细节（rate limiting? smoothing?）
3. Isaac vs MuJoCo 接触/求解器差异导致的可跟踪性差异（物理天花板）
4. 上游 num_envs=4096 的相位覆盖密度差异
建议下一步：逐行对照上游 deepmimic_env 的 obs 构造和 action 应用——
这是最后一块没逐行审过的语义板。或者做上游环境 probe：用我们训练一半的
策略参数初始化，看是否继续学。

**运行中**：dm30v2_single/multi（基线对照）、dm30v3_bigbuf——监控 /tmp/mon30.sh

## 实验矩阵与判决纪律（2026-12-01 14:00 快照）

上游 golden 精确曲线（样本对齐）：13M→13.1 / 26M→19.9 / 39M→33.9 / 53M→53.5 /
66M→90.4 / 79M→211.8（爆发完成）。注意 iter0-100 本来就是 slow grind。

- dm30v2_single/multi（跑中）：基线配置 2048eps/mb8192。16.7M 样本 ep 9.7-9.8
  vs 上游同样本 15.0——比值 0.65-0.70 缓慢掉队。clip_frac 0.33 vs 上游 0.02-0.09
  ——信任域饱和是 half-rate 的首要结构嫌疑。
- dm30v3_bigbuf（跑中）：对照实验 8192eps/mb16384/adv_clip4——验证"上游每迭代
  131k 样本的梯度质量是 bootstrap 关键"假说。判决：同样本点 ep_len 斜率对比。

关键已排除项（勿再查）：control_freq 传递、时序链、终止语义（track_root=True
世界系身体+root 1m 与上游完全一致）、零动作基线（真实终止下也是 9.6≈训练策略，
bootstrap 本质困难非 bug）、core_clip 管线不在 deepmimic28 消费路径。
迁移测试混淆太多不可作证据。监控：/tmp/mon30.sh（样本归一化对照）。

## 当前实验（判决性）
`dm30v2_single`/`dm30v2_multi`（30Hz + 三个根因修复全量，无更新结构改动）
判决点：u1000-1500 若跟随上游曲线加速=复现成功在望。

## 30Hz 迁移现状（历史悬案，已破）
- 用户已将 humanoid28 物理改 600Hz 并验证物理层四项全绿（见 FREQ600_INVESTIGATION.md），
  开环 PD 跟不住是固有极限勿作回归测试。
- 我这层适配完成：`control_freq` 三层贯通（`1fa10487`）、episode_steps<=0 自动派生、
  yaml phy_steps=20（600/30 整除，`b7ba8911`）。时序链实测正确：dt 比值 20、帧对齐 2.0。
- **悬案**：dm30v1_single/multi（pid 2001528/2009913，可杀）ep_len 锁死 3.3（0.11s）、
  100% track_deviation、u1 起结构性。发散速度异常。
- 已排除：忘传 control_freq（启动命令显式传了 30.0/300；config.json 不显示是因为
  序列化只含 common/ppo params）；时序链 sim 层验证正确。
- **头号剩余嫌疑**：`mocap/humanoid28/clip/core_clip.py` 硬编码 CONTROL_DT=0.05/
  PHY_DT=0.002/PHY_STEPS=25——若 clip 数据按 20Hz 帧重采样生成，时间轴在数据层就错了，
  sim 层验证全对也无效。**下轮第一步：审计该管线与 deepmimic28 refmotion 的消费方式**。
- 第二嫌疑：阻尼走被动通道后不受 ctrlrange 限幅，高速踢腿被拖慢（解释差而非暴毙）。
- obs_norm.npz 仍是 20Hz 统计，30Hz 下需重建（语义布局未变，量级近似）。

## 操作要点
- 监控：`python3` 解析 train.log 的 `__RAW_STATS__` 行（/tmp/monfix.sh 模式）
- 启动训练必须 `PYTHONPATH=/data1/mono/things/combatbench`，--background 勿套 nohup
- ExportedGaussianMLPPolicy.act() 返回 tuple (action, None)
- 磁盘：runs 目录膨胀快，checkpoint 每 5 update 一份——定期清理
- 上游对照：MimicKit 仓库 /data1/mono/things/combatbench-research/learn/MimicKit
