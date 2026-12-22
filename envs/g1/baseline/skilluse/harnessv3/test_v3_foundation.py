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
from skill_spec import load_skill_spec
from v3_roles import build_role_masks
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
