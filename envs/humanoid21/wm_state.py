"""WMStateObserver — humanoid21's recommended world-model state encoding.

Emits ``{agent_id: (55,) float32}`` per action step via ``get_output()``:
``[root_pos(3), root_rot quat wxyz(4), root_vel_local(3),
  root_angular_vel_local(3), joint_pos_norm(21), joint_vel_norm(21)]``.

Opt-in like ``VideoRecorderPlugin``: declare it in the env blueprint's
``observer_plugins`` when a trainer wants world-model states recorded
into ``episode.observer_outputs``; leave it out otherwise.  The output
lands under the observer's declared name, e.g.::

    observer_plugins:
      wm_state:
        cls: "envs.humanoid21.wm_state:WMStateObserver"
        config: {}

    # -> episode.observer_outputs["wm_state"]["robot_a"]  (T, 55)

Frame semantics: the recorder captures this observer's post-action-step
output, so frame[i] carries s_{i+1}; pairs ``(cs[i-1], action[i]) -> cs[i]``
are the world-model transitions (i >= 1; the s_0 transition is dropped).

External world-model implementations that want a different encoding
should ship their own observer class and declare it instead — nothing
in the framework depends on this particular layout.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from envs.framework.observer_plugin import BaseObserverPlugin
from envs.framework.context import ReadOnlySimContext

STATE_KEYS = (
    "root_pos",
    "root_rot",
    "root_vel_local",
    "root_angular_vel_local",
    "joint_pos_norm",
    "joint_vel_norm",
)
STATE_DIM = 55


def flatten_core_state(core_state: Dict[str, Any], agent_id: str) -> np.ndarray:
    parts = [np.asarray(core_state[agent_id][k], dtype=np.float32) for k in STATE_KEYS]
    return np.concatenate(parts)


def unflatten_core_state(vec: np.ndarray) -> Dict[str, np.ndarray]:
    """Inverse of ``flatten_core_state`` — 55-dim vector → named arrays."""
    vec = np.asarray(vec, dtype=np.float32)
    out, i = {}, 0
    for k in STATE_KEYS:
        n = {"root_pos": 3, "root_rot": 4, "root_vel_local": 3,
             "root_angular_vel_local": 3}[k] if not k.startswith("joint") else 21
        out[k] = vec[i:i + n]
        i += n
    return out


class WMStateObserver(BaseObserverPlugin):
    def __init__(self) -> None:
        self._out: Dict[str, np.ndarray] = {}

    def on_post_action_step(self, ctx: ReadOnlySimContext) -> None:
        cs = ctx.accessor.get_core_state()
        self._out = {aid: flatten_core_state(cs, aid) for aid in cs}

    def get_output(self) -> Dict[str, np.ndarray]:
        return self._out

    def to_blueprint(self) -> Dict[str, Any]:
        return {}

    @classmethod
    def from_blueprint(cls, config: Dict[str, Any]) -> "WMStateObserver":
        return cls()
