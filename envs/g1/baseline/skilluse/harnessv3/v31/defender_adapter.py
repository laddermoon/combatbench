"""战斗世界(attacker 训练) <- 独立 defender 世界的严格适配层。

维度事实(已核实):
- 战斗世界:obs = base(152) + cat_onehot(10,含 cross/getup) + lock(3),n_choices=250/253/254;
- defender 世界:obs = base(152) + cat_onehot(8) + lock(3),n_choices=195;
- dynlib_def 是 cross dynlib 尾部截断产物:锚点 0-194 逐位对齐,base clip 布局一致;
- cat 词表按字母序生成(graph_harness.py:326),defender 词表是战斗词表的子集。

适配内容:
1. 输入:env 10 类 one-hot 按名称重映射到 defender 8 类(cross/getup 位恒零——
   defender 席位掩码使其不可能进入攻击/起身 clip,严格无信息损失);
2. bias:env 侧 [*, n_choices] 截断前 195 列(锚点逐位对齐,合法性语义不变);
3. 输出:action 是锚点索引(0-194),在战斗世界中本来就是合法 defender 锚点,无需变换。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from tensordict import TensorDict

BASE_PLUS_LOCK_TAIL = 3   # lock obs 维度(graph_harness._lock_obs_features)


class _BiasProxy:
    """把 env 宽度的 batch bias 截断到 defender 维度后透传。"""

    def __init__(self, inner_distribution, n_def_choices: int):
        self._inner = inner_distribution
        self._n = n_def_choices

    def set_batch_bias(self, bias: torch.Tensor) -> None:
        self._inner.set_batch_bias(bias[:, : self._n].contiguous())

    def __getattr__(self, name):
        return getattr(self._inner, name)


class DefenderObsAdapter(torch.nn.Module):
    """包装独立 defender actor,使其在战斗世界 obs/action 维度下可被 VersionPool 使用。

    必须是 nn.Module:VersionPool.add_actor 会调 actor.to(device)/eval()/parameters(),
    非 Module 包装会让 .to() 穿透委托返回裸 inner、适配层被静默剥离(血泪 bug)。
    """

    def __init__(self, inner, cat_remap: torch.Tensor, n_env_cats: int, n_def_cats: int, n_def_choices: int):
        """
        cat_remap: [n_env_cats] 长整型,值 = defender cat 索引或 -1(该 env cat 在 defender 词表无对应,丢弃)。
        """
        super().__init__()
        self.inner = inner
        self.n_env_cats = n_env_cats
        self.n_def_cats = n_def_cats
        self.register_buffer('cat_remap', cat_remap)
        # distribution 不是 Module/Parameter/buffer,走普通对象属性(nn.Module.__setattr__ 放行)
        object.__setattr__(self, 'distribution', _BiasProxy(inner.distribution, n_def_choices))

    def forward(self, td: TensorDict, stochastic_output: bool = True):
        obs = td['policy']
        n_base = obs.shape[-1] - self.n_env_cats - BASE_PLUS_LOCK_TAIL
        base = obs[:, :n_base]
        cats = obs[:, n_base: n_base + self.n_env_cats]
        lock = obs[:, n_base + self.n_env_cats:]
        newcat = torch.zeros(obs.shape[0], self.n_def_cats, dtype=cats.dtype, device=cats.device)
        remap = self.cat_remap
        valid = remap >= 0
        src = valid.nonzero(as_tuple=False).squeeze(-1)
        dst = remap[valid]
        newcat[:, dst] = cats[:, src]
        td2 = TensorDict({'policy': torch.cat([base, newcat, lock], dim=-1)}, batch_size=td.batch_size)
        return self.inner(td2, stochastic_output=stochastic_output)


def _defender_cat_vocab(policy_path: Path) -> list[str]:
    """从 defender 产物旁的 probe_meta.json 找到库路径,读 anchor_info 词表(字母序)。"""
    meta_p = policy_path.parent / 'probe_meta.json'
    if not meta_p.exists():
        raise FileNotFoundError(f'缺 probe_meta.json,无法确定 defender 词表: {meta_p}')
    lib = Path(json.load(open(meta_p))['lib'])
    ainfo = json.load(open(lib / 'anchor_info.json'))
    return sorted(set(a['cat'] for a in ainfo['anchors']))


def load_pool_actor_adaptive(policy_path, env, device, load_version_actor):
    """加载池对手:维度匹配则原样加载;163/195 独立 defender 则包装适配层。fail loud。"""
    blob = torch.load(policy_path, map_location='cpu', weights_only=False)
    sd = blob['actor'] if 'actor' in blob else blob
    ws = [v for k, v in sd.items() if k.endswith('weight') and v.ndim == 2]
    in_dim, out_dim = int(ws[0].shape[1]), int(ws[-1].shape[0])
    if in_dim == env.num_obs and out_dim == env.n_choices:
        return load_version_actor(policy_path, env.num_obs, env.n_choices, device)

    # 独立 defender 适配路径
    def_cats = _defender_cat_vocab(Path(policy_path))
    env_cats = list(env.h.cat_index.keys())   # 字母序,索引即 onehot 位
    missing = [c for c in def_cats if c not in env_cats]
    if missing:
        raise RuntimeError(f'defender 词表不是 env 词表子集,适配不安全: {missing} (env={env_cats})')
    n_def_cats = len(def_cats)
    n_env_cats = len(env_cats)
    exp_in = (env.num_obs - n_env_cats - BASE_PLUS_LOCK_TAIL) + n_def_cats + BASE_PLUS_LOCK_TAIL
    if in_dim != exp_in:
        raise RuntimeError(f'维度不符且非独立 defender 布局: in={in_dim} 期望 {exp_in} ({policy_path})')
    remap = torch.full((n_env_cats,), -1, dtype=torch.long)
    for ei, c in enumerate(env_cats):
        if c in def_cats:
            remap[ei] = def_cats.index(c)
    inner, _ = load_version_actor(policy_path, in_dim, out_dim, device)
    adapter = DefenderObsAdapter(inner, remap, n_env_cats, n_def_cats, out_dim)
    print(f'[pool-adapter] {Path(policy_path).parent.name}: {in_dim}/{out_dim} -> '
          f'{env.num_obs}/{env.n_choices} (cat {n_env_cats}->{n_def_cats})', flush=True)
    return adapter, blob
