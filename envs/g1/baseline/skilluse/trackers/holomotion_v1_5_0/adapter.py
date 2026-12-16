"""holomotion-v1-5-0 CombatBench standard tracker adapter.

Thin registration wrapper around the shared MotionChallenge tensor-adapter bridge.
The heavyweight network/converter modules are loaded lazily only when this tracker
is instantiated, keeping module scan cheap and dependency-isolated.
"""
from mc_tensor_adapter import MotionChallengeTensorAdapter
from tracker_base import register_tracker


@register_tracker
class AdapterHolomotionV150(MotionChallengeTensorAdapter):
    name = 'holomotion-v1-5-0'
    mc_repo = 'MotionChallenge-holomotion-v1-5-0'
