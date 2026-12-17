"""cordev 适配器:原研 Core 数据(amass_core_v1, 344 clips)+ SuperMimic 方法自训 tracker。

性质:研发/对照用途,不参与最终排名。
checkpoint: envs/g1/baseline/supermimic/runs/amass344/policy_best.pt

与其他 tracker 的本质差异——输入契约更宽:
  vendor 策略消费 (history[n,10,103], reference window):
    - 103d = 97d env 级 proprio(imu 传感器 + action_manager raw_action,
      无法从 entity 单独忠实重建) + 6d anchor ori feature
    - reference 为 graph_lib.get_future 的锚定变换后参考窗(vendor schema,
      连续 10 帧 stride-1,与 supermimic 的 stride-5 窗不同)
  这些量 harness 本来就在维护(self.history / graph_lib),因此本适配器通过
  可选 bind_harness 钩子获取 harness 句柄,act() 内复用已验证的 vendor 推理
  路径,零数学重实现。这是接口的诚实扩展:纯 entity 契约表达能力不足时,
  适配器显式声明并走宽契约,而不是静默近似。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from tracker_base import MotionTrackerAdapter, ReferenceSpec, register_tracker

ROOT = Path(__file__).resolve().parents[3]          # envs/g1/baseline
SM = ROOT / "supermimic"
VENDOR = SM / "vendor" / "supermimic_mjlab"
DEFAULT_CKPT = SM / "runs/amass344/policy_best.pt"


def _shim_mjlab_compat():
    """mjlab 1.6 缺失 vendor supermimic 需要的 1.2 符号——仅推理路径用不到的补桩。"""
    import mjlab.utils.os as _os_utils
    if not hasattr(_os_utils, 'update_assets'):
        def update_assets(*a, **k):
            raise RuntimeError('update_assets shim: vendor env construction not supported under mjlab 1.6')
        _os_utils.update_assets = update_assets


@register_tracker
class CordevAdapter(MotionTrackerAdapter):
    name = 'cordev'
    trainable = False   # 研发/对照 tracker,不作为训练底座、不参与排名
    # vendor 参考窗语义:连续 10 帧 stride-1。注:act() 实际消费 harness
    # graph_lib.get_future 的锚定变换窗,raw window 不被使用,此 spec 仅作声明。
    ref_spec = ReferenceSpec(offsets=tuple(range(10)))
    needs_raw_window = False  # 宽契约:参考走 graph_lib.get_future,跳过 raw gather

    def __init__(self, checkpoint, device, num_envs, action_spec):
        super().__init__(checkpoint, device, num_envs, action_spec)
        ckpt = Path(checkpoint) if checkpoint else DEFAULT_CKPT
        _shim_mjlab_compat()
        for p in (str(VENDOR), str(SM), str(SM / 'scripts')):
            if p not in sys.path:
                sys.path.insert(0, p)
        from eval_cpose import load_actor, make_policy
        self.actor, self._saved = load_actor(ckpt, device)
        self.policy = make_policy(self.actor, 'dense')
        self._h = None

    def bind_harness(self, harness):
        """宽契约注入:harness 装载 tracker 后回调,获取 history/graph_lib/帧指针访问权。"""
        self._h = harness

    def act(self, entity, window, rb: int) -> torch.Tensor:
        h = self._h
        if h is None:
            raise RuntimeError('cordev adapter requires bind_harness() before act()')
        ref = h.graph_lib.get_future(h.motion_id[:, rb], h.frame_id[:, rb], rb)
        return self.policy(h.history[:, rb], ref)
