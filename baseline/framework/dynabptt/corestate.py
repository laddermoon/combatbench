"""Back-compat re-exports — canonical home moved to envs/humanoid21/wm_state.py.

``CoreStateObserver`` is now ``WMStateObserver`` in
``envs.humanoid21.wm_state`` (a plain opt-in BaseObserverPlugin, same
per-frame ``{agent_id: (55,)}`` output).  This shim keeps existing
imports and blueprint ``cls`` strings working.
"""
from envs.humanoid21.wm_state import (
    STATE_DIM,
    STATE_KEYS,
    WMStateObserver,
    flatten_core_state,
    unflatten_core_state,
)

# Historical name kept for blueprint "cls" strings and dynabptt callers.
CoreStateObserver = WMStateObserver

__all__ = [
    "STATE_DIM",
    "STATE_KEYS",
    "WMStateObserver",
    "CoreStateObserver",
    "flatten_core_state",
    "unflatten_core_state",
]
