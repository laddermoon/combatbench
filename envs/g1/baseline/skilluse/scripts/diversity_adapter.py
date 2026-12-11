"""DiverseCombatVecEnv: 多样性分化训练的 VecEnv。

与 MacroCombatVecEnv 的差异:
- 对手池不再是自史 FSP,而是 sync/ 目录里其他 3 个 agent 的最新快照(每 agent 一席)
- refresh_opponents(): 训练循环每代调用,热加载更新版本的快照
- 启动早期快照未就绪时,用本地随机初始化副本垫底
"""
from __future__ import annotations

import torch

from rslrl_adapter import MacroCombatVecEnv
from diversity_sync import scan_others, load_snapshot_actor


class DiverseCombatVecEnv(MacroCombatVecEnv):
    def __init__(self, *args, sync_dir=None, agent_id=0, n_agents=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.sync_dir = sync_dir
        self.agent_id = agent_id
        self.n_agents = n_agents
        # pool 语义:opp_pool[k] 与 opp_agents[k]/opp_versions[k] 平行,
        # 父类已放入 1 个随机初始化兜底对手(agent id 记为 -1)
        self.opp_agents = []
        self.opp_versions = []
        # 启动兜底:父类 __init__ 已放入 1 个随机初始化对手,登记其席位元数据
        self.opp_agents.append(-1)
        self.opp_versions.append(0)

    def add_opponent(self, state_dict):
        """FSP 自快照入池在多样性训练中禁用(对手全部来自其他 agent)。"""
        pass

    def refresh_opponents(self):
        """扫描 sync/,把有更新的其他 agent 快照换入池。返回新载入的 (agent_id, update) 列表。"""
        if self.sync_dir is None:
            return []
        metas = scan_others(self.sync_dir, self.agent_id, self.n_agents)
        loaded = []
        for aid, meta in sorted(metas.items()):
            ver = meta['update']
            # 已存在该 agent 席位?
            seat = None
            for k, a in enumerate(self.opp_agents):
                if a == aid:
                    seat = k
                    break
            if seat is not None and self.opp_versions[seat] >= ver:
                continue  # 无更新
            actor, u = load_snapshot_actor(self.sync_dir, meta, self._make_actor, self.device)
            if seat is None:
                self.opp_pool.append(actor)
                self.opp_agents.append(aid)
                self.opp_versions.append(u)
            else:
                self.opp_pool[seat] = actor
                self.opp_versions[seat] = u
            loaded.append((aid, u))
        # 席位变化后重排 opp_assign 到池大小内
        self.opp_assign = self.opp_assign % max(len(self.opp_pool), 1)
        return loaded
