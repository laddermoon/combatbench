"""sonic-v1-1 CombatBench standard tracker adapter.

Thin registration wrapper around the shared MotionChallenge tensor-adapter bridge.
The heavyweight network/converter modules are loaded lazily only when this tracker
is instantiated, keeping module scan cheap and dependency-isolated.
"""
from mc_tensor_adapter import MotionChallengeTensorAdapter
from tracker_base import register_tracker


@register_tracker
class AdapterSonicV11(MotionChallengeTensorAdapter):
    name = 'sonic-v1-1'
    mc_repo = 'MotionChallenge-sonic-v1-1'
