"""打击计分状态机(strike_scoring.py)——SPEC_V2_1 §4/§6 的数学实现。

角色知识在 league_envs:每 env 配置攻击者 robot 索引(恒定的)与攻击者席位
(防守席位训练时随对手分派变化)。本模块只做状态机数学,全部 vectorized。

执行(SPEC §4):一次执行 = 一次连续锁定(跳入 entry → f≥e 解锁)。
  窗口半开 [s,e):hit 只在 s<=f<e 帧判定;
  锁定释放 ⇒ 必达 e ⇒ 执行必然完整 ⇒ 未命中罚(−miss_pen_mag)在释放当控制步结算;
  回合终止/截断造成的未完结执行不罚 −1(由 active_steps 掩码 + end_episode 清理保证)。

得分(V2.2.2 C7):p_j 从 0 开始,单调取大;每次命中分值 = 目标层分 × 攻击部位权重,
见 strike_parts.GROUP_VALUES([6,4]:踢表 小腿0.5/中段1/躯干3/头5,拳表 0/0/3/5;部位权重 手脚1.0 小腿0.5)。
窗口内所有接触独立计分取最大,按增量发放(新分值 − p_j)。
命中力阈值:只有接触力 > HIT_FORCE_N 才计分(strike_force_steps);没到阈值只算「碰到」(strike_steps),
既不得分也不算挥空。挥空 = 窗口释放时 p_j==0 且整次执行没碰到任何有效目标(任何非忽略层)。
对方的脚(唯一忽略层)被打到不产生任何记录;拳打小腿/中段:算碰到,0 分,不算挥空。
统计口径:core_hits 按 躯干+头 计,limb_hits 按 小腿+中段 计。
"""
from __future__ import annotations

import torch

from strike_parts import GROUP_VALUES


class StrikeScorer:
    def __init__(self, num_envs: int, atom_tab, attack_clip_ids: list[int],
                 seat_groups: torch.Tensor, device: str):
        """seat_groups: [n_attack, 6] bool——seat 可用的击打组(dim1 序 = sensor GROUP 序)。"""
        self.n = int(num_envs)
        self.device = device
        self.c_s = atom_tab.c_atom_s  # [n_clips] long
        self.c_e = atom_tab.c_atom_e
        self.seat_clip = torch.as_tensor(list(attack_clip_ids), dtype=torch.long, device=device)
        self.seat_groups = seat_groups.to(device).bool()  # [n_attack,6]
        if self.seat_groups.shape != (len(attack_clip_ids), len(GROUP_VALUES)):
            raise ValueError(f'seat_groups 形状 {tuple(self.seat_groups.shape)} 与 n_attack={len(attack_clip_ids)} 不符')
        # ---- 每 env 攻击者配置 ----
        self.att_rb = torch.zeros(self.n, dtype=torch.long, device=device)   # 0=robot_a 1=robot_b
        self.att_clip = torch.full((self.n,), -1, dtype=torch.long, device=device)
        self.att_gmask = torch.zeros(self.n, len(GROUP_VALUES), dtype=torch.bool, device=device)
        self.group_val = torch.as_tensor(GROUP_VALUES, dtype=torch.float32, device=device)  # [6,4] (小腿/中段/躯干/头)
        # ---- 执行状态机 ----
        self.exec_active = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.p_j = torch.zeros(self.n, dtype=torch.float32, device=device)
        # V31 协议:打击奖励在原子段末步一次性交割——执行窗口内的分值增量
        # 累计于 pending,执行自然结束时释放;中断(倒地重置/截断)则丢弃。
        self.pending = torch.zeros(self.n, dtype=torch.float32, device=device)
        self.touched = torch.zeros(self.n, dtype=torch.bool, device=device)   # 本次执行窗口内碰到过有效目标
        # 挥空罚量级(正数,结算时按 -mag 计)。默认 1.0 = V2.1 原行为;
        # V2.2 起由 league_envs.set_generation 按课表覆写(gen1-4=0 / 5-8=0.05 / 9+=0.1)。
        self.miss_pen_mag = 1.0

    def set_attacker(self, env_ids, rb: int, seats) -> None:
        """配置 env 的攻击者。席位变化意味着换对手,执行状态重置
        (热切换中变更等价于段边界,未完结执行不结算——与回合计径一致)。"""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        seats = torch.as_tensor(list(seats), dtype=torch.long, device=self.device)
        if len(env_ids) != len(seats):
            raise ValueError(f'set_attacker 长度不一致: envs={len(env_ids)} seats={len(seats)}')
        if int(seats.min()) < 0 or int(seats.max()) >= len(self.seat_clip):
            raise ValueError(f'攻击者席位越界: {seats.tolist()}')
        # clone-inplace-rebind 模式——clone 与写入同上下文产生的是全新张量,
        # rebind 后原 tensor 对象不再被就地触碰;根除 inference tensor 混合上下文崩溃
        # (process_macro 在 rollout 的 inference_mode 内 rebind 使状态变为 inference tensor,
        #  代际热切换在推理模式外就地写入即 RuntimeError——P10 编排 smoke 实锤)。
        for attr, vals in (('att_rb', torch.full((len(env_ids),), int(rb), dtype=torch.long, device=self.device)),
                           ('att_clip', self.seat_clip[seats])):
            nv = getattr(self, attr).clone()
            nv[env_ids] = vals
            setattr(self, attr, nv)
        nv = self.att_gmask.clone()
        nv[env_ids] = self.seat_groups[seats]
        self.att_gmask = nv
        nv = self.exec_active.clone(); nv[env_ids] = False
        self.exec_active = nv
        nv = self.p_j.clone(); nv[env_ids] = 0.0
        self.p_j = nv
        nv = self.touched.clone(); nv[env_ids] = False
        self.touched = nv
        nv = self.pending.clone(); nv[env_ids] = 0.0   # 未完结执行的挂账随回合终止丢弃
        self.pending = nv

    def end_episode(self, env_ids) -> None:
        """回合结束清理:未完结执行不罚 −1(SPEC §4),直接丢弃状态。"""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return
        nv = self.exec_active.clone(); nv[env_ids] = False
        self.exec_active = nv
        nv = self.p_j.clone(); nv[env_ids] = 0.0
        self.p_j = nv
        nv = self.touched.clone(); nv[env_ids] = False
        self.touched = nv
        nv = self.pending.clone(); nv[env_ids] = 0.0   # 未完结执行的挂账随回合终止丢弃
        self.pending = nv

    def process_macro(self, extras) -> dict:
        """处理一个 macro 的逐控制步数据,返回攻击者视角计分事件(全部 [n] float)。

        键:
          hit_points  命中得分(正;V31:仅原子段末步非零,=当次执行全体碰撞的单一峰值)
          miss_pen    未命中罚(负,-miss_pen_mag per miss)
          exec_starts/exec_ends/core_hits/limb_hits/misses  统计计数
        """
        dev = self.device
        n = self.n
        arange = torch.arange(n, device=dev)
        hit_points = torch.zeros(n, device=dev)
        miss_pen = torch.zeros(n, device=dev)
        c_start = torch.zeros(n, device=dev)
        c_end = torch.zeros(n, device=dev)
        c_core = torch.zeros(n, device=dev)
        c_limb = torch.zeros(n, device=dev)
        c_tier = torch.zeros(n, 4, device=dev)   # F8: shin/mid/torso/head 逐层升级计数(head=5 独立定价后 headhunting 监控用)
        c_miss = torch.zeros(n, device=dev)
        c_graze = torch.zeros(n, device=dev)
        c_gtch = torch.zeros(n, len(GROUP_VALUES), device=dev)   # [n,6] 窗口内碰到(不滤力)控制步数/组
        c_ghit = torch.zeros(n, len(GROUP_VALUES), device=dev)   # [n,6] 窗口内力过阈控制步数/组

        mo_a = extras['motion_a_steps']
        mo_b = extras['motion_b_steps']
        fr_a = extras['frame_a_steps']
        fr_b = extras['frame_b_steps']
        strike = extras['strike_steps']      # [L,n,2,6,4] 碰到(不滤力)
        strike_f = extras['strike_force_steps']  # [L,n,2,6,4] 力>阈值
        active = extras['active_steps']      # [L,n]
        L = strike.shape[0]
        clip_safe = self.att_clip.clamp(min=0)
        s_env = self.c_s[clip_safe]
        e_env = self.c_e[clip_safe]
        configured = self.att_clip >= 0

        for l in range(L):
            act = active[l] & configured
            rb = self.att_rb
            mo = torch.where(rb == 0, mo_a[l], mo_b[l])
            fr = torch.where(rb == 0, fr_a[l], fr_b[l])
            on_own = mo == self.att_clip
            locked_own = on_own & (fr < e_env) & act
            in_win = on_own & (fr >= s_env) & (fr < e_env) & act

            # 1) 执行开始(锁定上升沿)
            start = locked_own & ~self.exec_active
            self.exec_active = self.exec_active | start
            self.p_j = torch.where(start, torch.zeros_like(self.p_j), self.p_j)
            self.pending = torch.where(start, torch.zeros_like(self.pending), self.pending)
            self.touched = self.touched & ~start
            c_start += start.float()

            # 2) 命中判定:方向 dim1 = rb(攻击者 robot 索引即方向索引)
            touch = (strike[l][arange, rb] & self.att_gmask[:, :, None]).flatten(1).any(dim=1)
            self.touched = self.touched | (touch & in_win & self.exec_active)
            live0 = in_win & self.exec_active
            t_grp = (strike[l][arange, rb] & self.att_gmask[:, :, None]).any(dim=2)    # [n,6]
            h_grp0 = (strike_f[l][arange, rb] & self.att_gmask[:, :, None]).any(dim=2)
            c_gtch += (t_grp & live0[:, None]).float()
            c_ghit += (h_grp0 & live0[:, None]).float()
            hits = strike_f[l][arange, rb]                   # [n,6,4] (层序: 小腿/中段/躯干/头)
            grp = hits & self.att_gmask[:, :, None]
            val = grp.float() * self.group_val[None]         # [n,6,4] 命中分值
            limb_val = val[:, :, 0:2].flatten(1).max(dim=1).values   # 小腿+中段 → 统计口径 limb
            core_val = val[:, :, 2:4].flatten(1).max(dim=1).values   # 躯干+头 → 统计口径 core
            live = in_win & self.exec_active
            cand = torch.where(live, torch.maximum(limb_val, core_val), torch.zeros_like(self.p_j))
            up = cand > self.p_j
            self.pending += torch.where(up, cand - self.p_j, torch.zeros_like(self.p_j))
            c_core += (up & (core_val >= limb_val)).float()
            c_limb += (up & (core_val < limb_val)).float()
            # F8: 升级归属层——每层跨组最大,平局偏向更高层;up 行才计数
            tier_max = val.max(dim=1).values                       # [n,4]
            win = (tier_max == cand[:, None]) & up[:, None]
            win_idx = (win.float() * torch.arange(4, device=dev).float()).max(dim=1).indices
            c_tier += torch.nn.functional.one_hot(win_idx, 4).float() * up[:, None].float()
            self.p_j = torch.where(up, cand, self.p_j)

            # 3) 执行结束(锁定释放 ⇒ 必达 e ⇒ 完整执行):p_j==0 罚 −1。
            # 必须限活跃行:非活跃(post-termination)行 locked_own 恒 False,
            # 否则会因「回合结束本身」触发伪结算(T-scoring case4 抓到的 bug)。
            end = self.exec_active & ~locked_own & act
            nat = end & on_own   # 自然完成:仍在攻击 clip 上(帧指针越过 atom 末端)
            hit_points = torch.where(nat, self.pending, hit_points)
            self.pending = torch.where(end, torch.zeros_like(self.pending), self.pending)
            miss = end & (self.p_j == 0.0) & ~self.touched
            miss_pen -= miss.float() * self.miss_pen_mag
            c_miss += miss.float()
            c_graze += (end & (self.p_j == 0.0) & self.touched).float()
            c_end += end.float()
            self.exec_active = self.exec_active & ~end

        return {'hit_points': hit_points, 'miss_pen': miss_pen,
                'exec_starts': c_start, 'exec_ends': c_end,
                'core_hits': c_core, 'limb_hits': c_limb, 'misses': c_miss,
                'graze_ends': c_graze, 'grp_touch_steps': c_gtch, 'grp_hit_steps': c_ghit,
                'tier_hits': c_tier}   # [n,4] shin/mid/torso/head 逐层升级计数
