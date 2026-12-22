"""V3 Skill Package 装载、校验与内容哈希。"""
from __future__ import annotations

import hashlib, json, re
from dataclasses import dataclass
from pathlib import Path

import yaml

GROUP_NAMES = ('L_HAND','R_HAND','L_FOOT','R_FOOT','L_SHIN','R_SHIN')
CAT_RE = re.compile(r'^[a-z0-9_]+$')

@dataclass(frozen=True)
class SkillSpec:
    schema: str
    skill_id: str
    display_name: str
    source: dict
    motion: dict
    semantics: dict
    provenance: dict
    skill_hash: str
    path: Path | None = None

    @property
    def clip_name(self): return self.source.get('clip_name')
    @property
    def cat(self): return self.semantics['cat']
    @property
    def atom_window(self): return tuple(self.semantics['atom_window_rel_v2lock'])
    @property
    def strike_groups(self): return tuple(self.semantics['allowed_strike_groups'])


def canonical_payload(raw: dict) -> dict:
    out = json.loads(json.dumps(raw, ensure_ascii=False))
    out.pop('skill_hash', None)
    if isinstance(out.get('provenance'), dict):
        out['provenance'].pop('notes', None)
    return out


def compute_skill_hash(payload: dict, artifact_blobs: list[bytes]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(canonical_payload(payload), sort_keys=True, separators=(',',':'), ensure_ascii=False).encode())
    for b in artifact_blobs:
        h.update(len(b).to_bytes(8,'big')); h.update(b)
    return h.hexdigest()


def validate_raw(raw: dict) -> None:
    if raw.get('schema') != 'combatbench.skill/v1': raise ValueError('schema 必须是 combatbench.skill/v1')
    for k in ('skill_id','display_name','source','motion','semantics','provenance','skill_hash'):
        if k not in raw: raise ValueError(f'缺必填字段: {k}')
    if raw['source'].get('kind') not in ('elite_clip','external_elite_format'):
        raise ValueError(f"未知 source.kind: {raw['source'].get('kind')}")
    if not raw['source'].get('clip_name'): raise ValueError('source.clip_name 必填')
    if raw['source']['kind']=='external_elite_format' and not raw['source'].get('path'):
        raise ValueError('external_elite_format 需要 source.path')
    if int(raw['motion'].get('fps',0)) != 50: raise ValueError('motion.fps 必须为 50')
    if raw['motion'].get('joint_layout') != 'g1_elite_v1': raise ValueError('motion.joint_layout 必须为 g1_elite_v1')
    sem=raw['semantics']
    cat=sem.get('cat','')
    if not cat or not CAT_RE.match(cat): raise ValueError(f'semantics.cat 非法: {cat!r}')
    s,e=sem.get('atom_window_rel_v2lock',[None,None])
    if not isinstance(s,int) or not isinstance(e,int) or not (0<=s<e):
        raise ValueError(f'atom_window_rel_v2lock 非法: {[s,e]}')
    groups=sem.get('allowed_strike_groups')
    if not groups or any(g not in GROUP_NAMES for g in groups):
        raise ValueError(f'allowed_strike_groups 非法: {groups}')
    typ=sem.get('attack_type')
    if typ not in ('kick','punch'): raise ValueError('attack_type 必须 kick|punch')
    if typ=='punch' and any(not g.endswith('_HAND') for g in groups):
        raise ValueError('punch 只允许 *_HAND')
    if typ=='kick' and any(g.endswith('_HAND') for g in groups):
        raise ValueError('kick 只允许 *_FOOT/*_SHIN')
    if not re.fullmatch(r'[0-9a-f]{64}', str(raw['skill_hash'])):
        raise ValueError('skill_hash 必须是 sha256 hex')


def load_skill_spec(path: str|Path) -> SkillSpec:
    path=Path(path)
    raw=yaml.safe_load(path.read_text())
    validate_raw(raw)
    return SkillSpec(raw['schema'],raw['skill_id'],raw['display_name'],raw['source'],raw['motion'],raw['semantics'],raw['provenance'],raw['skill_hash'],path)


def dump_skill_spec(raw: dict, path: str|Path) -> Path:
    validate_raw(raw)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return path
