"""GPU-native multi-agent multi-critic PPO framework MVP."""

from .envs import MultiAgentVecEnv, flatten_ba, row_indices, unflatten_ba
from .gae import combine_advantages, compute_multichannel_gae, explained_variance, normalize_advantages
from .experiment import (
  CallbackCurriculum,
  CallbackEvaluator,
  CallbackInstrumentation,
  CurriculumController,
  Evaluator,
  Experiment,
  ExperimentController,
  ExplorationSpec,
  InstrumentationPlan,
  StaticCurriculum,
  UpdateControl,
)
from .models import CriticMLP, GaussianActor
from .population import PolicyPopulation, PopulationController
from .rewards import RewardComposer
from .semantic import EpisodeSegment, export_episode_segments
from .storage import StorageSchema, TensorRolloutStorage
from .types import AgentSpec, ExperimentState, MultiAgentStep, MultiChannelRewardBatch, RewardChannelSpec

__all__ = [
  "AgentSpec",
  "CriticMLP",
  "CallbackCurriculum",
  "CallbackEvaluator",
  "CallbackInstrumentation",
  "CurriculumController",
  "EpisodeSegment",
  "Evaluator",
  "Experiment",
  "ExperimentController",
  "ExperimentState",
  "ExplorationSpec",
  "InstrumentationPlan",
  "GaussianActor",
  "MultiAgentStep",
  "MultiAgentVecEnv",
  "MultiChannelRewardBatch",
  "PolicyPopulation",
  "PopulationController",
  "RewardChannelSpec",
  "RewardComposer",
  "StaticCurriculum",
  "StorageSchema",
  "TensorRolloutStorage",
  "UpdateControl",
  "combine_advantages",
  "compute_multichannel_gae",
  "explained_variance",
  "export_episode_segments",
  "flatten_ba",
  "normalize_advantages",
  "row_indices",
  "unflatten_ba",
]
