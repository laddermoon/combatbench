"""protomotions CombatBench standard tracker adapter.

Thin registration wrapper around the shared MotionChallenge tensor-adapter bridge.
The heavyweight network/converter modules are loaded lazily only when this tracker
is instantiated, keeping module scan cheap and dependency-isolated.
"""
from mc_tensor_adapter import MotionChallengeTensorAdapter
from tracker_base import register_tracker


@register_tracker
class AdapterProtomotions(MotionChallengeTensorAdapter):
    name = 'protomotions'
    mc_repo = 'MotionChallenge-protomotions'
