"""humanoid-gpt-transformer-216 CombatBench standard tracker adapter.

Thin registration wrapper around the shared MotionChallenge tensor-adapter bridge.
The heavyweight network/converter modules are loaded lazily only when this tracker
is instantiated, keeping module scan cheap and dependency-isolated.
"""
from mc_tensor_adapter import MotionChallengeTensorAdapter
from tracker_base import register_tracker


@register_tracker
class AdapterHumanoidGptTransformer216(MotionChallengeTensorAdapter):
    name = 'humanoid-gpt-transformer-216'
    mc_repo = 'MotionChallenge-humanoid-gpt-transformer-216'
