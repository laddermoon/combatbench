"""V1.2 续播偏置(continuation bias)核心实现。方案文档: LEAGUE_V1_2.md。

语义(R1): 锚点决策采样得动作 A(概率 P=π(A));若 A 不是续播锚点,
以 (1-P)·q 概率覆盖为续播。混合分布:
  π'(cont) = π(cont) + q·Σ_{a≠cont} π(a)(1-π(a))
  π'(a)    = π(a)·(1 - q(1-π(a)))   a≠cont
PPO logp 仍按原始 π 记账(已知二阶近似,见方案文档 §4)。

作用范围: 仅当前锚点 cat ∈ ATTACK∪DEFENSE 且 cont ≥ 0 时有效;
移动/getup 类、clip 末锚点、padding off-anchor 天然豁免(cont=-1)。

实现架构(不动分布类、不动 rsl_rl):
  - 学习者路径: runner 内部采样不变(buffer 记账正确);VecEnv.step 入口处
    用 learner_actor 对同一 obs 重算 π,应用混合覆盖后再进 macro_step。
    覆盖是环境动力学的一部分,算法层零影响。
  - 对手/冻结专员/eval 路径: biased_forward 手工前向,采样+混合一步完成。
  - q=0(默认): 所有路径回退标准前向,零额外 RNG 消耗,与 V1.1 逐位一致。

q 由环境变量 G1_CONT_BIAS 控制;train_league.sh --cont-bias 注入并写入
league_config.json;eval_league.sh 从 config 自动检测导出。
"""
from __future__ import annotations

import os

import torch
from tensordict import TensorDict

from specialist_common import ATTACK_CATS, DEFENSE_CATS

Q = float(os.environ.get('G1_CONT_BIAS', '0'))
_SCOPE_NAMES = set(ATTACK_CATS) | set(DEFENSE_CATS)


def enabled() -> bool:
    return Q > 0.0


def scope_mask(h) -> torch.Tensor:
    """per-anchor bool [n_anchors]: cat ∈ 攻击∪防守。按 harness 惰性缓存。"""
    m = getattr(h, '_cont_scope_mask', None)
    if m is None:
        m = torch.as_tensor([c in _SCOPE_NAMES for c in h.a_cats],
                            dtype=torch.bool, device=h.a_cat.device)
        h._cont_scope_mask = m
    return m


def candidates(h, rb: int) -> torch.Tensor:
    """每 env 的续播覆盖目标 [nenv];-1 = 本 macro 不施加偏置。

    纯函数: 由 harness 当前状态决定,macro 决策前调用。
    豁免: off-anchor(padding 区,cur=-1)、cat 非攻击/防守、clip 末锚点(cont=-1)。
    """
    cur = h.current_anchors(rb)
    curc = cur.clamp(min=0)
    neg1 = torch.full_like(cur, -1)
    cont = torch.where(cur >= 0, h.a_cont_of[curc], neg1)
    in_scope = scope_mask(h)[curc] & (cur >= 0)
    return torch.where(in_scope & (cont >= 0), cont, neg1)


def apply_mixture(actions: torch.Tensor, probs: torch.Tensor,
                  cand: torch.Tensor, q: float | None = None) -> torch.Tensor:
    """混合覆盖核心。actions [B] 预采样选择,probs [B,N] 掩码后概率,cand [B]。

    返回执行动作: A≠cont 时以 (1-π(A))·q 覆盖为 cont。消耗一次 rand [B]。
    """
    q = Q if q is None else q
    p_a = probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    u = torch.rand_like(p_a)
    over = (cand >= 0) & (actions != cand) & (u < (1.0 - p_a) * q)
    return torch.where(over, cand, actions)


@torch.no_grad()
def actor_logits(actor, obs_rows: torch.Tensor) -> torch.Tensor:
    """复制 forward 前半段重建掩码后 logits [B,N](不消耗采样 RNG,测量/诊断用)。

    注意: 不能用 actor(td, stochastic_output=False)——那返回的是 deterministic_output
    (argmax 索引 [B,1]),不是裸 logits!这里手动复现 get_latent→mlp→mask_bias。
    """
    td = TensorDict({'policy': obs_rows}, batch_size=[obs_rows.shape[0]])
    latent = actor.get_latent(td)
    mlp_out = actor.mlp(latent)
    bias = getattr(actor.distribution, 'mask_bias', None)
    return mlp_out + bias if bias is not None else mlp_out


def dist_probs(actor) -> torch.Tensor:
    """读取最近一次随机前向更新的分布状态(掩码后 logits)→softmax [B,N]。

    CategoricalDistribution.update 把(掩码后)logits 存进 params——与当次采样
    严格同源,零近似零额外 forward。调用方须保证时序:前向之后、下一次前向之前。
    """
    logits = actor.distribution.params[0]
    if logits is None:
        raise RuntimeError('分布状态为空——需先做一次 stochastic 前向')
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def biased_forward(actor, obs_rows: torch.Tensor, cand_rows: torch.Tensor) -> torch.Tensor:
    """受控调用点统一入口: 返回混合后的执行动作 [B]。

    q=0 时回退标准随机前向(保证与 V1.1 逐位一致,包括 RNG 消耗)。
    """
    td = TensorDict({'policy': obs_rows}, batch_size=[obs_rows.shape[0]])
    a = actor(td, stochastic_output=True).squeeze(-1).long()
    if not enabled():
        return a
    # 该前向已更新分布状态:采样与概率严格同源,无额外 forward。
    return apply_mixture(a, dist_probs(actor), cand_rows)


def biased_act(actor, obs_rows: torch.Tensor, h, rb: int, env_ids=None) -> torch.Tensor:
    """评估/受控侧一步到位: 自动按 harness 状态取续播候选再混合采样。

    rb=0 → robot_a(hero/学习者侧), rb=1 → robot_b(对手侧);
    env_ids 为子集索引(按席位/版本分片推理时)。
    q=0 时内部回退标准随机前向,逐位一致。
    """
    cand = candidates(h, rb)
    if env_ids is not None:
        cand = cand[env_ids]
    return biased_forward(actor, obs_rows, cand)


@torch.no_grad()
def det_forward(actor, obs_rows: torch.Tensor, cand_rows: torch.Tensor) -> torch.Tensor:
    """确定性推理路径(部署语义):策略输出 argmax π,混合覆盖仍作为环境规则生效。

    与 biased_forward 同接口(cand 由 candidates() 预先计算)。
    q=0 时退化为纯 argmax(无覆盖)。
    """
    logits = actor_logits(actor, obs_rows)
    a = logits.argmax(dim=1)
    if not enabled():
        return a
    return apply_mixture(a, torch.softmax(logits, dim=1), cand_rows)

def mixture_argmax(probs: torch.Tensor, cand: torch.Tensor,
                   q: float | None = None) -> torch.Tensor:
    """确定性推理 argmax π'(诊断用): 质量只朝 cont 单向转移,
    胜者必在 {argmax π, cont} 中,逐对比较即可。"""
    q = Q if q is None else q
    a_star = probs.argmax(dim=1)
    p_star = probs.gather(1, a_star.unsqueeze(1)).squeeze(1)
    pp_star = p_star * (1.0 - q * (1.0 - p_star))
    has = cand >= 0
    p_cont = torch.where(has, probs.gather(1, cand.clamp(min=0).unsqueeze(1)).squeeze(1),
                         torch.zeros_like(p_star))
    s_total = (probs * (1.0 - probs)).sum(dim=1)
    s_excl = s_total - p_cont * (1.0 - p_cont)  # Σ_{a≠cont} π(a)(1-π(a))
    pp_cont = p_cont + q * s_excl
    pick_cont = has & ((a_star == cand) | (pp_cont > pp_star))
    return torch.where(pick_cont, cand.clamp(min=0), a_star)
