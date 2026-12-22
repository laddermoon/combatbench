"""按 robot slot(rb0/rb1)路由的 mixed-tracker facade。"""
from __future__ import annotations

class RoleDualTracker:
    name='dual'
    needs_raw_window=False   # harness 不为 facade gather;子 tracker 按需各自 gather

    def __init__(self,harness,rb0_tracker,rb1_tracker):
        self.harness=harness
        self.children=(rb0_tracker,rb1_tracker)
        self.shared_instance=rb0_tracker is rb1_tracker

    def _child(self,rb:int):
        if rb not in (0,1): raise ValueError(f'rb 必须 0/1: {rb}')
        return self.children[rb]

    def act(self,entity,window,rb:int):
        tr=self._child(rb)
        if getattr(tr,'needs_raw_window',True):
            h=self.harness
            window=h.graph_lib.build_raw_ref_window(h.motion_id[:,rb],h.frame_id[:,rb],rb,tr.ref_spec)
        else:
            window=None
        return tr.act(entity,window,rb)

    def reset(self,env_ids,rb=None):
        if rb is None:
            for tr in dict.fromkeys(self.children): tr.reset(env_ids)
        else:
            self._child(rb).reset(env_ids,rb)
