"""V3 Skill Package 装载、校验与内容哈希。"""
from __future__ import annotations

import hashlib, json, re
from dataclasses import dataclass
from pathlib import Path

import yaml
import numpy as np


def _load_npz_validated(*args, **kwargs):
    import sys as _sys
    from pathlib import Path as _Path
    for _parent in _Path(__file__).resolve().parents:
        if (_parent / 'motion_npz_contract.py').is_file():
            if str(_parent) not in _sys.path:
                _sys.path.insert(0, str(_parent))
            break
    from motion_npz_contract import validate_mjlab_motion_npz
    _z = np.load(*args, **kwargs)
    validate_mjlab_motion_npz(_z, str(args[0]) if args else '<np.load>')
    return _z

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
    if isinstance(out.get('source'), dict) and out['source'].get('path') is not None:
        # path 是文件位置而非技能语义;移动/重命名 package 不应改变题目 hash。
        # 但 ELITE 既有 spec 显式携带 path:null,保留该键以维持既有 hash 兼容。
        out['source'].pop('path', None)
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
    if raw['source']['kind']=='external_elite_format':
        if not raw['source'].get('path'):
            raise ValueError('external_elite_format 需要 source.path')
        if not Path(raw['source']['path']).expanduser().is_absolute():
            raise ValueError('external_elite_format 的 source.path 必须是绝对路径(skill_spec 拷入 run root 后相对路径会失去锚点)')
    if int(raw['motion'].get('fps',0)) != 50: raise ValueError('motion.fps 必须为 50')
    if raw['motion'].get('joint_layout') != 'g1_elite_v1': raise ValueError('motion.joint_layout 必须为 g1_elite_v1')
    sem=raw['semantics']
    cat=sem.get('cat','')
    if not cat or not CAT_RE.match(cat): raise ValueError(f'semantics.cat 非法: {cat!r}')
    from v3_roles import MOVEMENT_CATS, DEFENSE_CATS
    if cat in MOVEMENT_CATS or cat in DEFENSE_CATS:
        raise ValueError(f'semantics.cat={cat!r} 与移动/防守词表冲突:攻击锚点会被误分类进 defender 掩码')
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


def _skilluse_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_json(path: Path):
    return json.loads(path.read_text())


def validate_against_runtime_artifacts(raw: dict) -> None:
    """校验 spec 声明与真实帧/锚点工件一致(§5.2 的装载期 fail-loud 部分)。"""
    root=_skilluse_root()
    sem=raw['semantics']; s,e=sem['atom_window_rel_v2lock']; clip=raw['source']['clip_name']
    if raw['source']['kind']=='elite_clip':
        base=root/'data/frame_library_elite'
        cm=_load_json(base/'clips_meta.json'); ai=_load_json(base/'anchor_info.json')
        meta=next((m for m in cm if m['name']==clip),None)
        if meta is None: raise ValueError(f'ELITE clip 不存在: {clip}')
        cid=cm.index(meta)
        anchors=[a for a in ai['anchors'] if a['clip']==cid]
        npz=base/'padded_clips'/(clip+'.npz')
    else:
        pkg=Path(raw['source']['path']).expanduser()
        if not pkg.is_absolute():
            # load_skill_spec 会再按 spec 文件位置解析;此处只接受调用方已给绝对/ cwd 相对路径。
            pkg=pkg.resolve()
        meta_file=pkg/'clips_meta.fragment.json'; anchor_file=pkg/'anchor_info.fragment.json'; npz=pkg/(clip+'.npz')
        for f in (meta_file,anchor_file,npz):
            if not f.exists(): raise ValueError(f'external skill 缺文件: {f}')
        meta=dict(_load_json(meta_file)); meta.setdefault('nframes',meta.get('T_total'))
        anchors=list(_load_json(anchor_file))
    if not anchors: raise ValueError('attack clip 没有锚点')
    ts=sorted(int(a['t']) for a in anchors)
    if any((t%5)!=0 for t in ts) or any(b-a!=5 for a,b in zip(ts,ts[1:])):
        raise ValueError(f'attack clip 锚点必须 stride=5 且连续: {ts[:10]}...')
    cats={a.get('cat') for a in anchors}
    if cats != {sem['cat']}:
        raise ValueError(f'锚点 cat {sorted(cats)} 与 semantics.cat={sem["cat"]} 不一致')
    n_anchor=int(meta.get('n_anchor',len(anchors)))
    f_last=5*(n_anchor-1)
    if e>f_last: raise ValueError(f'atom e={e} 超出末锚点 {f_last}')
    if not any(int(a['t'])<=s for a in anchors):
        raise ValueError('atom entry 锚点不存在(需要 t<=s)')
    if raw['source']['kind']=='external_elite_format':
        z=_load_npz_validated(npz)
        if 'fps' in z and int(np.asarray(z['fps']).reshape(-1)[0])!=50:
            raise ValueError('external npz 实际 fps 不是 50')
        base=root/'data/frame_library_elite'
        ref=_load_npz_validated(base/'padded_clips'/'accad_m2ma_kicks_g11_roundhouse_leading_right.npz')
        if 'joint_names' in z and tuple(z['joint_names'].tolist())!=tuple(ref['joint_names'].tolist()):
            raise ValueError('external npz joint_names 与 g1_elite_v1 不一致')
        if int(z['joint_pos'].shape[0]) != int(meta.get('nframes',z['joint_pos'].shape[0])):
            raise ValueError('external npz 帧数与 clips_meta fragment 不一致')


def load_skill_spec(path: str|Path) -> SkillSpec:
    path=Path(path)
    raw=yaml.safe_load(path.read_text())
    validate_raw(raw)
    if raw['source'].get('kind')=='external_elite_format':
        sp=Path(raw['source']['path']).expanduser()
        if not sp.is_absolute():
            raw=dict(raw); raw['source']=dict(raw['source']); raw['source']['path']=str((path.parent/sp).resolve())
    validate_against_runtime_artifacts(raw)
    return SkillSpec(raw['schema'],raw['skill_id'],raw['display_name'],raw['source'],raw['motion'],raw['semantics'],raw['provenance'],raw['skill_hash'],path)


def dump_skill_spec(raw: dict, path: str|Path) -> Path:
    validate_raw(raw)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return path
