"""combatbench.v3_eval/v1 结果 schema 的轻量运行时校验。"""
from __future__ import annotations

import math,re

METRIC_KEYS=('zero_sum_income_per_min','hit_points_per_min','knockdowns_per_min','exec_per_min','hit_rate','miss_rate','graze_rate','attacker_falls_per_min','knockdown_income_share')
RAW_KEYS=('hit_points','knockdowns','exec_starts','exec_ends','misses','graze_ends','attacker_falls','alive_macros','sim_minutes')

def _num_or_null(x):
    return x is None or (isinstance(x,(int,float)) and math.isfinite(float(x)))

def validate_eval_result(res: dict) -> None:
    if res.get('schema')!='combatbench.v3_eval/v1': raise ValueError('schema 必须是 combatbench.v3_eval/v1')
    if res.get('harness_version')!='v3.0': raise ValueError('harness_version 必须是 v3.0')
    if res.get('rules_version')!='v2.2.2': raise ValueError('rules_version 必须是 v2.2.2')
    for k in ('skill','base_library','attacker_tracker','defender_tracker','training','evaluation','metrics','raw','diagnostics'):
        if k not in res: raise ValueError(f'缺顶层字段: {k}')
    for k in ('id','hash','cat'):
        if not res['skill'].get(k): raise ValueError(f'缺 skill.{k}')
    if not re.fullmatch(r'[0-9a-f]{64}',res['skill']['hash']): raise ValueError('skill.hash 不是 sha256 hex')
    for k in ('movement_defense_hash','category_vocab_hash'):
        if not res['base_library'].get(k): raise ValueError(f'缺 base_library.{k}')
    for side in ('attacker_tracker','defender_tracker'):
        for k in ('name','checkpoint','checkpoint_hash'):
            if not res[side].get(k): raise ValueError(f'缺 {side}.{k}')
        if not re.fullmatch(r'[0-9a-f]{64}',res[side]['checkpoint_hash']): raise ValueError(f'{side}.checkpoint_hash 不是 sha256 hex')
    for k in ('seed','gen_count','updates_per_gen','num_envs'):
        if not isinstance(res['training'].get(k),int): raise ValueError(f'training.{k} 必须是 int')
    for k in ('nenv','macros','seeds','policy_mode'):
        if k not in res['evaluation']: raise ValueError(f'缺 evaluation.{k}')
    if res['evaluation']['policy_mode']!='stochastic': raise ValueError('evaluation.policy_mode 必须 stochastic')
    for k in METRIC_KEYS:
        if k not in res['metrics']: raise ValueError(f'缺 metrics.{k}')
        if not _num_or_null(res['metrics'][k]): raise ValueError(f'metrics.{k} 必须是有限数或 null')
    for k in RAW_KEYS:
        if k not in res['raw']: raise ValueError(f'缺 raw.{k}')
        if not isinstance(res['raw'][k],(int,float)) or not math.isfinite(float(res['raw'][k])):
            raise ValueError(f'raw.{k} 必须是有限数')
    if float(res['raw']['sim_minutes'])<=0: raise ValueError('raw.sim_minutes 必须为正')
