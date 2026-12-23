"""V3 M1/M2 纯逻辑测试:SkillSpec、动态库、atom/roles/strike、dual tracker 路由。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).parent))
from atom_table import load_atom_table
from dual_tracker import RoleDualTracker
from dynamic_library import build_dynamic_library
from materialize_elite_skill import materialize
from skill_spec import load_skill_spec, validate_raw
from v3_roles import build_role_masks, tracker_pair_for_learner
from v3_strike import seat_group_matrix_from_skill

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/frame_library_elite'
ATOM=ROOT/'data/atom_skill/atom_segments_elite/ATOM_SEGMENTS_MANIFEST.json'
CLIP='accad_m2ma_kicks_g11_roundhouse_leading_right'

class V3FoundationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        td=Path(cls.tmp.name)
        cls.spec_path=materialize(CLIP,td/'roundhouse.yaml')
        cls.skill=load_skill_spec(cls.spec_path)
        cls.dyn=build_dynamic_library(cls.skill,BASE,ATOM,td/'cache')

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_skill_spec(self):
        s=self.skill
        self.assertEqual(s.cat,'roundhouse')
        self.assertEqual(s.atom_window,(10,75))
        self.assertEqual(s.strike_groups,('R_FOOT','R_SHIN'))
        self.assertEqual(len(s.skill_hash),64)
        self.assertEqual(seat_group_matrix_from_skill(s),[[False,False,False,True,False,True]])

    def test_dynamic_library_invariants(self):
        root=self.dyn.root
        cm=json.load(open(root/'clips_meta.json')); ai=json.load(open(root/'anchor_info.json'))
        self.assertEqual(len(cm),17); self.assertEqual(self.dyn.attack_clip_id,16)
        self.assertEqual(cm[16]['name'],CLIP)
        self.assertEqual(len(ai['anchors']),len(ai['continuation']))
        for a in ai['anchors']:
            cid,t=a['clip'],a['t']
            idx=ai['anchors'].index(a)
            c=ai['continuation'][idx]
            if c>=0:
                self.assertEqual(ai['anchors'][c]['clip'],cid)
                self.assertGreater(ai['anchors'][c]['t'],t)
        am=json.load(open(root/'atom_manifest.json'))
        self.assertEqual(set(am['clips']),{m['name'] for m in cm})

    def test_atom_and_roles(self):
        root=self.dyn.root
        cm=json.load(open(root/'clips_meta.json')); ai=json.load(open(root/'anchor_info.json'))
        tab=load_atom_table(cm,ai['anchors'],'cpu',manifest_path=root/'atom_manifest.json',attack_clips={16})
        self.assertEqual(tab.c_has_atom.nonzero().flatten().tolist(),[16])
        self.assertFalse(bool(tab.a_is_interior.sum().item()==0))
        masks=build_role_masks(root)
        self.assertEqual(set(masks),{0,1})
        self.assertTrue(any(ai['anchors'][i]['clip']==16 for i in masks[0]))
        self.assertFalse(any(ai['anchors'][i]['clip']==16 for i in masks[1]))
        self.assertFalse(any(ai['anchors'][i]['cat']=='getup' for v in masks.values() for i in v))

    def test_rebuild_cache_reuses(self):
        again=build_dynamic_library(self.skill,BASE,ATOM,Path(self.tmp.name)/'cache')
        self.assertEqual(again.root,self.dyn.root)
    def test_skill_spec_negative_schema(self):
        import yaml
        raw=yaml.safe_load(open(self.spec_path))
        cases=[]
        bad=json.loads(json.dumps(raw)); bad.pop('display_name'); cases.append(bad)
        bad=json.loads(json.dumps(raw)); bad['semantics']['cat']='RoundHouse'; cases.append(bad)
        bad=json.loads(json.dumps(raw)); bad['semantics']['attack_type']='punch'; cases.append(bad)
        bad=json.loads(json.dumps(raw)); bad['semantics']['atom_window_rel_v2lock']=[20,20]; cases.append(bad)
        bad=json.loads(json.dumps(raw)); bad['motion']['fps']=30; cases.append(bad)
        bad=json.loads(json.dumps(raw)); bad['skill_hash']='abc'; cases.append(bad)
        for i,case in enumerate(cases):
            with self.assertRaises(ValueError,msg=f'negative case {i}'):
                validate_raw(case)

    def test_v2_seed_vs_v3_strike_provider_equivalence(self):
        from strike_parts import GROUP_NAMES, load_strike_table
        rows=load_strike_table(Path(__file__).with_name('STRIKE_PARTS_ELITE_SEED.md'))
        row=next(r for r in rows.values() if r['clip_name']==CLIP)
        expected=[g in row['groups'] for g in GROUP_NAMES]
        self.assertEqual(seat_group_matrix_from_skill(self.skill)[0],expected)
        self.assertEqual(tuple(row['window']),self.skill.atom_window)

    def test_pfsp_collapse_one_plus_one(self):
        import numpy as np
        from league_pool import Ledger, PFSPSampler
        sampler=PFSPSampler(Ledger('attacker'),n_attack=1,attack_defender_prob=1.0,rng=np.random.default_rng(0))
        atk=sampler.specialist_seat_probs(0)
        dfn=sampler.specialist_seat_probs(1)
        self.assertEqual(len(atk),2); self.assertEqual(len(dfn),2)
        self.assertEqual(atk.tolist(),[0.0,1.0])
        self.assertEqual(dfn.tolist(),[1.0,0.0])
        self.assertEqual(sampler.specialist_version_probs(1,1),{0:1.0})
        self.assertEqual(sampler.specialist_version_probs(1,2),{1:1.0})
        keys=sampler.sample_specialist_keys(0,1,32)
        self.assertEqual(set(keys),{(1,0)})

    def test_two_process_tracker_mapping(self):
        atk=('atk','/tmp/a.pt'); dfn=('def','/tmp/d.pt')
        self.assertEqual(tracker_pair_for_learner(0,1,atk,dfn),(atk,dfn))
        self.assertEqual(tracker_pair_for_learner(1,1,atk,dfn),(dfn,atk))

    def test_eval_result_schema_validation(self):
        from eval_schema import validate_eval_result
        good={
          'schema':'combatbench.v3_eval/v1','harness_version':'v3.0','rules_version':'v2.2.2',
          'skill':{'id':'s','hash':'0'*64,'cat':'roundhouse'},
          'base_library':{'movement_defense_hash':'a','category_vocab_hash':'b'},
          'attacker_tracker':{'name':'atk','checkpoint':'/x','checkpoint_hash':'1'*64},
          'defender_tracker':{'name':'def','checkpoint':'/y','checkpoint_hash':'2'*64},
          'training':{'seed':0,'gen_count':16,'updates_per_gen':50,'num_envs':1024},
          'evaluation':{'nenv':16,'macros':300,'seeds':[100],'policy_mode':'stochastic'},
          'metrics':{k:0.0 for k in ('zero_sum_income_per_min','hit_points_per_min','knockdowns_per_min','exec_per_min','hit_rate','miss_rate','graze_rate','attacker_falls_per_min','knockdown_income_share')},
          'raw':{'hit_points':0.0,'knockdowns':0.0,'exec_starts':0.0,'exec_ends':0.0,'misses':0.0,'graze_ends':0.0,'attacker_falls':0.0,'alive_macros':1.0,'sim_minutes':0.1},
          'diagnostics':{},
        }
        good['metrics']['hit_rate']=None; good['metrics']['miss_rate']=None
        validate_eval_result(good)
        bad=json.loads(json.dumps(good)); bad['metrics'].pop('zero_sum_income_per_min')
        with self.assertRaises(ValueError): validate_eval_result(bad)
        bad=json.loads(json.dumps(good)); bad['raw']['sim_minutes']=0
        with self.assertRaises(ValueError): validate_eval_result(bad)

    def test_scorer_end_to_end_v2_v3_equivalence(self):
        """N6: 同一合成输入流经 byte-identical StrikeScorer,V2 固定表行 vs V3 SkillSpec provider 行,
        全部输出键逐 macro 一致(不止输入矩阵相等,而是状态机出口相等)。"""
        import torch
        from strike_parts import load_strike_table, GROUP_NAMES
        from strike_scoring import StrikeScorer
        rows=load_strike_table(Path(__file__).with_name('STRIKE_PARTS_ELITE_SEED.md'))
        row=next(r for r in rows.values() if r['clip_name']==CLIP)
        v2row=[g in row['groups'] for g in GROUP_NAMES]
        v3row=seat_group_matrix_from_skill(self.skill)[0]
        s,e=self.skill.atom_window   # roundhouse [10,75]

        class FakeAtom:
            def __init__(self,dev):
                self.c_atom_s=torch.zeros(20,dtype=torch.long,device=dev)
                self.c_atom_e=torch.zeros(20,dtype=torch.long,device=dev)
                self.c_atom_s[16]=s; self.c_atom_e[16]=e

        def make_ex(L,dev):
            st=torch.zeros(L,1,2,6,4,dtype=torch.bool,device=dev)
            return {'strike_force_steps':st,'strike_steps':st,
                    'motion_a_steps':torch.full((L,1),16,dtype=torch.long,device=dev),
                    'motion_b_steps':torch.zeros(L,1,dtype=torch.long,device=dev),
                    'frame_a_steps':torch.zeros(L,1,dtype=torch.long,device=dev),
                    'frame_b_steps':torch.zeros(L,1,dtype=torch.long,device=dev),
                    'active_steps':torch.ones(L,1,dtype=torch.bool,device=dev)}

        dev='cpu'; keys=None; series=[]
        for rowvec in (v2row,v3row):
            groups=torch.tensor([rowvec],dtype=torch.bool)
            sc=StrikeScorer(1,FakeAtom(dev),[16],groups,dev)
            sc.set_attacker(torch.arange(1),0,[0])
            outs=[]
            # 脚本化三段:窗口内 R_FOOT 命中 → 空窗 → 窗口结束结算
            for base,hit in ((s+0,True),(s+5,False),(e,False)):
                ex=make_ex(5,dev)
                ex['frame_a_steps'][:]=torch.arange(base,base+5)[...,None]
                if hit: ex['strike_steps'][1,0,0,3,2]=True  # R_FOOT 核心命中
                outs.append(sc.process_macro(ex))
            series.append(outs)
            keys=list(outs[0].keys())
        for k in keys:
            seq0=[float(o[k].sum().item()) for o in series[0]]
            seq1=[float(o[k].sum().item()) for o in series[1]]
            self.assertEqual(seq0,seq1,f'scorer 输出键 {k} 在 V2/V3 provider 间不一致')
        self.assertGreater(sum(float(o['hit_points'].sum().item()) for o in series[0]),0.0,'脚本命中应产生分数(防止空转等价)')


class DualTrackerTest(unittest.TestCase):
    def test_routing_and_reset(self):
        class FakeGraph:
            def build_raw_ref_window(self,motion,frame,rb,spec): return ('w',rb,spec)
        class H:
            def __init__(self):
                import torch
                self.graph_lib=FakeGraph(); self.motion_id=torch.zeros(2,2,dtype=torch.long); self.frame_id=torch.zeros(2,2,dtype=torch.long)
        class T:
            def __init__(self,tag): self.tag=tag; self.calls=[]; self.ref_spec='spec'+tag; self.needs_raw_window=True
            def act(self,entity,window,rb): self.calls.append(('act',rb,window)); return self.tag+str(rb)
            def reset(self,env_ids,rb=None): self.calls.append(('reset',env_ids,rb))
        a,b=T('a'),T('b'); d=RoleDualTracker(H(),a,b)
        self.assertEqual(d.act(None,None,0),'a0'); self.assertEqual(d.act(None,None,1),'b1')
        self.assertEqual(a.calls[0][2],('w',0,'speca')); self.assertEqual(b.calls[0][2],('w',1,'specb'))
        d.reset([0],rb=1); self.assertEqual(b.calls[-1],('reset',[0],1)); self.assertNotEqual(a.calls[-1],('reset',[0],1))

if __name__=='__main__': unittest.main()
