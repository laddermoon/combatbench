"""GPU-native multi-agent multi-critic PPO framework MVP."""

from .envs import MultiAgentVecEnv, flatten_ba, row_indices, unflatten_ba
from .gae import combine_advantages, compute_multichannel_gae, explained_variance, normalize_advantages
from .experiment import ExperimentController
from .models import CriticMLP, GaussianActor
from .population import PolicyPopulation
from .rewards import RewardComposer
from .semantic import EpisodeSegment, export_episode_segments
from .storage import StorageSchema, TensorRolloutStorage
from .types import AgentSpec, ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec

__all__ = [
  "AgentSpec",
  "CriticMLP",
  "EpisodeSegment",
  "ExperimentController",
  "ExperimentState",
  "GaussianActor",
  "MultiAgentStep",
  "MultiAgentVecEnv",
  "MultiChannelRewardBatch",
  "PolicyPopulation",
  "RewardChannelSpec",
  "RewardComposer",
  "StorageSchema",
  "TensorRolloutStorage",
  "combine_advantages",
  "compute_multichannel_gae",
  "explained_variance",
  "export_episode_segments",
  "flatten_ba",
  "normalize_advantages",
  "row_indices",
  "unflatten_ba",
]
