"""打击计分状态机(strike_scoring.py)——SPEC_V2_3 §1-§4 冲量质量制(取代 V2.1 整数分档)。

V2.3 计分:执行窗口 [s,e) 内累积攻击组→防守者 core/limb 的冲量 J_core/J_limb(N·s,
sensor 已按 2000N 钳位逐 substep 积分),质量 q(J)=max(0,(J-J_FLOOR)/J_REF) 无上限,
Q=W_CORE·q(J_core)+W_LIMB·q(J_limb),腿法 W_LIMB=1、拳法 W_LIMB=0;逐控制步增量发放。
miss = 执行完整结束且 J_core+J_limb<J_FLOOR(拳打到肢体 J_limb 过线不算 miss)。
以下为 V2.1 原文档(状态机骨架/窗口/执行边界沿用):

打击计分状态机(strike_scoring.py)——SPEC_V2_1 §4/§6 的数学实现。

角色知识在 league_envs:每 env 配置攻击者 robot 索引(恒定的)与攻击者席位
(防守席位训练时随对手分派变化)。本模块只做状态机数学,全部 vectorized。

执行(SPEC §4):一次执行 = 一次连续锁定(跳入 entry → f≥e 解锁)。
  窗口半开 [s,e):hit 只在 s<=f<e 帧判定;
  锁定释放 ⇒ 必达 e ⇒ 执行必然完整 ⇒ 未命中罚(−miss_pen_mag)在释放当控制步结算;
  回合终止/截断造成的未完结执行不罚 −1(由 active_steps 掩码 + end_episode 清理保证)。

得分:p_j 从 0 开始;核心命中 → 补到 3(增量发放 3-p_j);四肢命中且 p_j==0 → +1。
"""
from __future__ import annotations

import torch


class StrikeScorer:
    def __init__(self, num_envs: int, atom_tab, attack_clip_ids: list[int],
                 seat_groups: torch.Tensor, device: str):
        """seat_groups: [n_attack, 4] bool——seat 可用的击打组(dim1 序 = sensor GROUP 序)。"""
        self.n = int(num_envs)
        self.device = device
        self.c_s = atom_tab.c_atom_s  # [n_clips] long
        self.c_e = atom_tab.c_atom_e
        self.seat_clip = torch.as_tensor(list(attack_clip_ids), dtype=torch.long, device=device)
        self.seat_groups = seat_groups.to(device).bool()  # [n_attack,4]
        if self.seat_groups.shape != (len(attack_clip_ids), 4):
            raise ValueError(f'seat_groups 形状 {tuple(self.seat_groups.shape)} 与 n_attack={len(attack_clip_ids)} 不符')
        # ---- 每 env 攻击者配置 ----
        self.att_rb = torch.zeros(self.n, dtype=torch.long, device=device)   # 0=robot_a 1=robot_b
        self.att_clip = torch.full((self.n,), -1, dtype=torch.long, device=device)
        self.att_gmask = torch.zeros(self.n, 4, dtype=torch.bool, device=device)
        # ---- 执行状态机 ----
        self.exec_active = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.p_j = torch.zeros(self.n, dtype=torch.float32, device=device)   # 本次执行已发放质量分 Q
        self.j_core = torch.zeros(self.n, dtype=torch.float32, device=device)  # 本次执行累积核心冲量
        self.j_limb = torch.zeros(self.n, dtype=torch.float32, device=device)
        # 挥空罚量级(正数,结算时按 -mag 计)。默认 1.0 = V2.1 原行为;
        # V2.2 起由 league_envs.set_generation 按课表覆写(gen1-4=0 / 5-8=0.2 / 9+=0.5)。
        self.miss_pen_mag = 1.0

    # ---- V2.3 质量参数(SPEC_V2_3 §1/§3/§7-D1/D5)----
    W_CORE = 3.0
    W_LIMB_LEG = 1.0
    W_LIMB_PUNCH = 0.0
    J_FLOOR = 0.5   # N·s,擦碰地板
    J_REF = 10.0    # N·s,q=1 的标度(汇率,非饱和点)

    def _q(self, j):
        return (j - self.J_FLOOR).clamp(min=0.0) / self.J_REF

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
        for attr in ('p_j', 'j_core', 'j_limb'):
            nv = getattr(self, attr).clone(); nv[env_ids] = 0.0
            setattr(self, attr, nv)

    def end_episode(self, env_ids) -> None:
        """回合结束清理:未完结执行不罚 −1(SPEC §4),直接丢弃状态。"""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(env_ids) == 0:
            return
        nv = self.exec_active.clone(); nv[env_ids] = False
        self.exec_active = nv
        for attr in ('p_j', 'j_core', 'j_limb'):
            nv = getattr(self, attr).clone(); nv[env_ids] = 0.0
            setattr(self, attr, nv)

    def process_macro(self, extras) -> dict:
        """处理一个 macro 的逐控制步数据,返回攻击者视角计分事件(全部 [n] float)。

        键:
          hit_points  质量得分增量(正,Σ=执行总质量分 Q)
          miss_pen    未命中罚(负,-miss_pen_mag per miss;V2.3 起攻击者单方约束,不入零和)
          exec_starts/exec_ends/core_hits/limb_hits/misses  统计计数
            (core_hits/limb_hits = 本执行首次 J_core/J_limb 越过 J_FLOOR 的事件,可同时发生)
          j_core/j_limb  本 macro 内结束的执行的总冲量之和;blocked 被格挡执行数(J_limb 过线且 J_core 未过线)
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
        c_miss = torch.zeros(n, device=dev)
        c_jcore = torch.zeros(n, device=dev)
        c_jlimb = torch.zeros(n, device=dev)
        c_block = torch.zeros(n, device=dev)

        mo_a = extras['motion_a_steps']
        mo_b = extras['motion_b_steps']
        fr_a = extras['frame_a_steps']
        fr_b = extras['frame_b_steps']
        impulse = extras['impulse_steps']    # [L,n,2,4,2] N·s
        active = extras['active_steps']      # [L,n]
        L = impulse.shape[0]
        clip_safe = self.att_clip.clamp(min=0)
        s_env = self.c_s[clip_safe]
        e_env = self.c_e[clip_safe]
        configured = self.att_clip >= 0
        is_leg = self.att_gmask[:, 2:].any(dim=1)
        w_limb = torch.where(is_leg, torch.full((n,), self.W_LIMB_LEG, device=dev),
                             torch.full((n,), self.W_LIMB_PUNCH, device=dev))
        gm = self.att_gmask.float()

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
            z = torch.zeros_like(self.p_j)
            self.p_j = torch.where(start, z, self.p_j)
            self.j_core = torch.where(start, z, self.j_core)
            self.j_limb = torch.where(start, z, self.j_limb)
            c_start += start.float()

            # 2) 冲量累积与增量发放:方向 dim1 = rb;只计本席可用击打组
            imp = impulse[l][arange, rb]                     # [n,4,2]
            on = (in_win & self.exec_active).float()
            d_core = (imp[:, :, 1] * gm).sum(dim=1) * on
            d_limb = (imp[:, :, 0] * gm).sum(dim=1) * on
            jc_new = self.j_core + d_core
            jl_new = self.j_limb + d_limb
            c_core += ((self.j_core < self.J_FLOOR) & (jc_new >= self.J_FLOOR)).float()
            c_limb += ((self.j_limb < self.J_FLOOR) & (jl_new >= self.J_FLOOR)).float()
            q_now = self.W_CORE * self._q(jc_new) + w_limb * self._q(jl_new)
            hit_points += q_now - self.p_j
            self.p_j = q_now
            self.j_core, self.j_limb = jc_new, jl_new

            # 3) 执行结束(锁定释放 ⇒ 必达 e ⇒ 完整执行):总冲量 < J_FLOOR 罚 −miss_pen_mag。
            # 必须限活跃行:非活跃(post-termination)行 locked_own 恒 False,
            # 否则会因「回合结束本身」触发伪结算(T-scoring case4 抓到的 bug)。
            end = self.exec_active & ~locked_own & act
            miss = end & ((self.j_core + self.j_limb) < self.J_FLOOR)
            miss_pen -= miss.float() * self.miss_pen_mag
            c_miss += miss.float()
            c_end += end.float()
            c_jcore += torch.where(end, self.j_core, torch.zeros_like(self.j_core))
            c_jlimb += torch.where(end, self.j_limb, torch.zeros_like(self.j_limb))
            c_block += (end & (self.j_limb >= self.J_FLOOR) & (self.j_core < self.J_FLOOR)).float()
            self.exec_active = self.exec_active & ~end

        return {'hit_points': hit_points, 'miss_pen': miss_pen,
                'exec_starts': c_start, 'exec_ends': c_end,
                'core_hits': c_core, 'limb_hits': c_limb, 'misses': c_miss,
                'j_core': c_jcore, 'j_limb': c_jlimb, 'blocked': c_block}
