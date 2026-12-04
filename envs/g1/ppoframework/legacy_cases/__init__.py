"""Legacy-inspired validation cases for the new tensor-native framework."""

from .outcome_reach import (
  OutcomeReachComposer,
  OutcomeReachCurriculum,
  OutcomeReachEvaluator,
  SparseOutcomeReachEnv,
)
from .step_budget import (
  StepBudgetComposer,
  StepBudgetCurriculum,
  StepBudgetEnv,
  StepBudgetEvaluator,
)
from .frozen_tag import (
  FrozenTagComposer,
  FrozenTagEnv,
  FrozenTagEvaluator,
  PursuerEvaderPopulation,
  ScriptedFleePolicy,
)

__all__ = [
  "FrozenTagComposer",
  "FrozenTagEnv",
  "FrozenTagEvaluator",
  "OutcomeReachComposer",
  "OutcomeReachCurriculum",
  "OutcomeReachEvaluator",
  "PursuerEvaderPopulation",
  "ScriptedFleePolicy",
  "SparseOutcomeReachEnv",
  "StepBudgetComposer",
  "StepBudgetCurriculum",
  "StepBudgetEnv",
  "StepBudgetEvaluator",
]
