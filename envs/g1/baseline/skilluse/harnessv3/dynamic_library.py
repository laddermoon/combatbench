"""V3 单技能动态动作库构建。输入固定 ELITE 非攻击底座 + 一个 attack clip。"""
from __future__ import annotations

import hashlib,json,os,shutil,tempfile
from dataclasses import dataclass
from pathlib import Path

from skill_spec import SkillSpec, compute_skill_hash

BUILDER_SCHEMA='v3dynlib/2'
BASE_ATTACK_GROUP_PREFIX='攻击'

@dataclass(frozen=True)
class DynLib:
    root: Path
    attack_clip_id: int
    n_clips: int
    n_anchors: int
    base_hash: str
    category_vocab_hash: str
    movement_defense_hash: str

def _canon(obj): return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def _sha(b): return hashlib.sha256(b).hexdigest()

def attack_clip_names(atom_manifest_path: str|Path) -> set[str]:
    man=json.load(open(atom_manifest_path))['clips']
    return {n for n,e in man.items() if e.get('has_atom') and str(e.get('group','')).startswith(BASE_ATTACK_GROUP_PREFIX)}

def elite_clip_artifacts(base_lib: str|Path, atom_manifest_path: str|Path, clip_name: str) -> list[bytes]:
    base=Path(base_lib); cm=json.load(open(base/'clips_meta.json')); ai=json.load(open(base/'anchor_info.json'))
    am=json.load(open(atom_manifest_path))['clips']
    meta=next((m for m in cm if m['name']==clip_name),None)
    if meta is None or clip_name not in am: raise KeyError(f'ELITE clip 不存在: {clip_name}')
    cid=cm.index(meta)
    anchors=[a for a in ai['anchors'] if a['clip']==cid]
    return [(base/'padded_clips'/(clip_name+'.npz')).read_bytes(),_canon(meta),_canon(am[clip_name]),_canon(anchors)]

def _role_ranges(anchors,s,e):
    roles={'entry':[], 'interior':[], 'post':[]}
    for i,a in enumerate(anchors):
        t=int(a['t'])
        roles['entry' if t<=s else 'interior' if t<=e else 'post'].append(i)
    def rng(xs): return [min(xs),max(xs)] if xs else [1,0]
    return {k:rng(v) for k,v in roles.items()}

def _copy_or_link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    try: os.link(src,dst)
    except OSError: shutil.copy2(src,dst)

def _skill_raw(skill: SkillSpec) -> dict:
    return {'schema':skill.schema,'skill_id':skill.skill_id,'display_name':skill.display_name,'source':skill.source,'motion':skill.motion,'semantics':skill.semantics,'provenance':skill.provenance,'skill_hash':skill.skill_hash}

def verify_skill_hash(skill: SkillSpec, base_lib: str|Path, atom_manifest_path: str|Path) -> None:
    if skill.source['kind']=='elite_clip':
        blobs=elite_clip_artifacts(base_lib,atom_manifest_path,skill.clip_name)
    else:
        pkg=Path(skill.source['path']).expanduser()
        if not pkg.is_absolute() and skill.path: pkg=(skill.path.parent/pkg).resolve()
        blobs=[]
        for f in (pkg/(skill.clip_name+'.npz'),pkg/'clips_meta.fragment.json',pkg/'anchor_info.fragment.json'):
            if not f.exists(): raise FileNotFoundError(f'external skill 缺文件: {f}')
            blobs.append(f.read_bytes())
    got=compute_skill_hash(_skill_raw(skill),blobs)
    if got != skill.skill_hash:
        raise ValueError(f'skill_hash 不匹配: spec={skill.skill_hash} actual={got}')

def build_dynamic_library(skill: SkillSpec, base_lib: str|Path, atom_manifest_path: str|Path, cache_root: str|Path) -> DynLib:
    base=Path(base_lib); cache_root=Path(cache_root)
    verify_skill_hash(skill,base,atom_manifest_path)
    cm0=json.load(open(base/'clips_meta.json')); ai0=json.load(open(base/'anchor_info.json'))
    am0=json.load(open(atom_manifest_path))['clips']
    attacks=attack_clip_names(atom_manifest_path)
    base_names=[m['name'] for m in cm0 if m['name'] not in attacks]
    clip=skill.clip_name
    external=skill.source['kind']=='external_elite_format'
    if external:
        pkg=Path(skill.source['path']).expanduser()
        if not pkg.is_absolute() and skill.path: pkg=(skill.path.parent/pkg).resolve()
        npz_src=pkg/(clip+'.npz'); meta_frag=json.load(open(pkg/'clips_meta.fragment.json')); anch_frag=json.load(open(pkg/'anchor_info.fragment.json'))
        meta=dict(meta_frag); meta['name']=clip
        ext_anchors=list(anch_frag)
        atom_entry={'has_atom':True,'subtype':skill.cat,'group':'攻击-external','atom_window_rel_v2lock':list(skill.atom_window),'n_anchor':int(meta['n_anchor']),'T_total':int(meta['nframes']),'anchor_roles_v2':_role_ranges(ext_anchors,*skill.atom_window),'atom_end_adjustment':0}
    else:
        if clip not in attacks: raise ValueError(f'{clip} 不是 ELITE 攻击 clip')
        npz_src=base/'padded_clips'/(clip+'.npz')
        meta=dict(next(m for m in cm0 if m['name']==clip))
        atom_entry=dict(am0[clip])
    keyh=hashlib.sha256()
    keyh.update((BUILDER_SCHEMA+skill.skill_hash).encode())
    for f in (base/'clips_meta.json',base/'anchor_info.json',Path(atom_manifest_path)):
        keyh.update(f.read_bytes())
    for name in base_names:
        keyh.update((base/'padded_clips'/(name+'.npz')).read_bytes())
    keyh.update(npz_src.read_bytes())
    keyhash=keyh.hexdigest()[:24]
    final=cache_root/keyhash
    if (final/'v3_library.json').exists():
        d=json.load(open(final/'v3_library.json'))
        return DynLib(final,d['attack_clip_id'],d['n_clips'],d['n_anchors'],d['base_hash'],d['category_vocab_hash'],d['movement_defense_hash'])
    cache_root.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=keyhash+'.tmp.',dir=cache_root))
    try:
        names=base_names+[clip]; newcm=[]; newanchors=[]; owners=[]; foff=0; cont=[]
        oldidx={m['name']:i for i,m in enumerate(cm0)}
        for newcid,name in enumerate(names):
            if name==clip and external: m=dict(meta); anchors_local=[dict(a) for a in ext_anchors]
            else:
                m=dict(cm0[oldidx[name]])
                anchors_local=[dict(a) for a in ai0['anchors'] if a['clip']==oldidx[name]]
            newcm.append(m)
            start=len(newanchors)
            for j,a in enumerate(sorted(anchors_local,key=lambda x:x['t'])):
                newanchors.append({'fid':foff+int(a['t']),'clip':newcid,'t':int(a['t']),'cat':a['cat']})
                cont.append(start+j+1 if j<len(anchors_local)-1 else -1)
            for t in range(int(m['nframes'])): owners.append({'clip_idx':newcid,'t':t,'cat':anchors_local[0]['cat'] if anchors_local else m.get('subtype','unknown')})
            foff += int(m['nframes'])
            _copy_or_link(npz_src if name==clip else base/'padded_clips'/(name+'.npz'),tmp/'padded_clips'/(name+'.npz'))
        manclips={n:dict(am0[n]) for n in base_names}; manclips[clip]=atom_entry
        for d in (tmp/'padded_clips',): d.mkdir(exist_ok=True)
        json.dump({'schema_version':1,'fps':50,'quaternion_order':'wxyz','clips':[{'file':n+'.npz','frames':int(m['nframes'])} for n,m in zip(names,newcm)]},open(tmp/'padded_clips/manifest.json','w'),indent=2)
        json.dump(newcm,open(tmp/'clips_meta.json','w'),indent=2,ensure_ascii=False)
        json.dump({'stride':5,'anchors':newanchors,'continuation':cont},open(tmp/'anchor_info.json','w'),indent=2)
        json.dump(owners,open(tmp/'frame_owners.json','w'),indent=2)
        json.dump({'schema':'atom_segments_v3_dynlib_v1','fps':50,'clips':manclips},open(tmp/'atom_manifest.json','w'),indent=2,ensure_ascii=False)
        cats=sorted({a['cat'] for a in newanchors})
        # movement/defense base library hash 必须是内容 hash,不只是 clip 名列表:
        # 覆盖每个非攻击 base clip 的 npz 字节、clip meta、锚点与 atom 条目。
        bh=hashlib.sha256()
        for name in base_names:
            oid=oldidx[name]
            bh.update(_canon(name)); bh.update((base/'padded_clips'/(name+'.npz')).read_bytes())
            bh.update(_canon(cm0[oid])); bh.update(_canon([a for a in ai0['anchors'] if a['clip']==oid])); bh.update(_canon(am0[name]))
        base_content_hash=bh.hexdigest()
        libinfo={'builder_schema':BUILDER_SCHEMA,'skill_id':skill.skill_id,'skill_hash':skill.skill_hash,'attack_clip_id':len(base_names),'n_clips':len(names),'n_anchors':len(newanchors),'base_clip_names':base_names,'attack_clip_name':clip,'dynlib_hash':keyhash,'base_hash':base_content_hash,'category_vocab_hash':_sha(_canon(cats)),'movement_defense_hash':base_content_hash}
        json.dump(libinfo,open(tmp/'v3_library.json','w'),indent=2,ensure_ascii=False)
        os.replace(tmp,final)
        return DynLib(final,libinfo['attack_clip_id'],len(names),len(newanchors),libinfo['base_hash'],libinfo['category_vocab_hash'],libinfo['movement_defense_hash'])
    except Exception:
        shutil.rmtree(tmp,ignore_errors=True); raise
