"""Experiment semantics layered on top of the mainstream runner.

The experiment layer is intentionally high-level and Pythonic.  It runs once per
update, not once per frame: it chooses curriculum parameters, exploration controls,
policy assignments, evaluation and instrumentation, while the hot path consumes
fixed tensors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, MutableMapping, Sequence

import torch

from .population import PopulationController
from .rewards import RewardComposer


@dataclass(frozen=True)
class ExplorationSpec:
  """Structured per-update exploration/action-distribution controls.

  ``None`` means "do not override the base PPO config".  ``extra`` is an escape
  hatch for future policy-specific controls, but explicit fields are preferred
  because they make experiment semantics auditable.
  """

  uncertainty_floor: float | None = None
  uncertainty_floor_coef: float | None = None
  entropy_coef: float | None = None
  target_kl: float | None = None
  extra: Mapping[str, Any] = field(default_factory=dict)

  def as_ppo_overrides(self) -> dict[str, Any]:
    out = dict(self.extra)
    for key in ("uncertainty_floor", "uncertainty_floor_coef", "entropy_coef", "target_kl"):
      value = getattr(self, key)
      if value is not None:
        out[key] = value
    return out


@dataclass(frozen=True)
class UpdateControl:
  """Control-plane output for one update.

  * ``reward_params`` are visible to the tensor reward composer.
  * ``ppo_overrides`` patch ordinary PPO hyperparameters.
  * ``exploration`` is structured because exploration intent was a valuable legacy
    experiment asset and should not be represented only by magic dict keys.
  """

  reward_params: Mapping[str, Any] = field(default_factory=dict)
  ppo_overrides: Mapping[str, Any] = field(default_factory=dict)
  exploration: ExplorationSpec = field(default_factory=ExplorationSpec)


class CurriculumController:
  """Update-level curriculum/objective-control semantics."""

  def control_for_update(self, update_index: int) -> UpdateControl:
    del update_index
    return UpdateControl()

  def after_update(self, update_index: int, stats: Mapping[str, float]) -> None:
    del update_index, stats


class StaticCurriculum(CurriculumController):
  """Curriculum controller that always returns the same control object."""

  def __init__(self, control: UpdateControl) -> None:
    self.control = control

  def control_for_update(self, update_index: int) -> UpdateControl:
    del update_index
    return self.control


class CallbackCurriculum(CurriculumController):
  """Convenience curriculum wrapping Python callbacks.

  The control callback must return a structured ``UpdateControl``.  It runs once
  per update, so ordinary Python branching/scheduling is acceptable here.
  """

  def __init__(
    self,
    control_callback: Callable[[int], UpdateControl],
    after_callback: Callable[[int, Mapping[str, float]], None] | None = None,
  ) -> None:
    self.control_callback = control_callback
    self.after_callback = after_callback

  def control_for_update(self, update_index: int) -> UpdateControl:
    control = self.control_callback(update_index)
    if not isinstance(control, UpdateControl):
      raise TypeError(f"curriculum callback must return UpdateControl, got {type(control).__name__}")
    return control

  def after_update(self, update_index: int, stats: Mapping[str, float]) -> None:
    if self.after_callback is not None:
      self.after_callback(update_index, stats)


class Evaluator(ABC):
  """Low-frequency experiment evaluator.

  Evaluators are composed by an Experiment but executed by the runner after PPO
  updates.  They can own separate evaluation environments or artifact writers;
  the training runner only consumes scalar metrics.
  """

  def __init__(self, interval: int = 1) -> None:
    if interval <= 0:
      raise ValueError(f"evaluator interval must be positive, got {interval}")
    self.interval = int(interval)

  def should_run(self, update_index: int) -> bool:
    return (update_index + 1) % self.interval == 0

  @abstractmethod
  def evaluate(self, runner: Any) -> Mapping[str, float]:
    """Return scalar metrics for this evaluation."""


class CallbackEvaluator(Evaluator):
  """Convenience evaluator wrapping a Python callable."""

  def __init__(self, callback: Callable[[Any], Mapping[str, float]], interval: int = 1) -> None:
    super().__init__(interval=interval)
    self.callback = callback

  def evaluate(self, runner: Any) -> Mapping[str, float]:
    return self.callback(runner)


class InstrumentationPlan:
  """Low-frequency debugging/export hook.

  This is the correct home for dumpkit-style semantic export scheduling.  It is
  explicitly outside the rollout/learner hot path.
  """

  def on_update_end(
    self,
    update_index: int,
    stats: Mapping[str, float],
    runner: Any,
  ) -> None:
    del update_index, stats, runner


class CallbackInstrumentation(InstrumentationPlan):
  """Convenience instrumentation plan wrapping a Python callable."""

  def __init__(self, callback: Callable[[int, Mapping[str, float], Any], None]) -> None:
    self.callback = callback

  def on_update_end(self, update_index: int, stats: Mapping[str, float], runner: Any) -> None:
    self.callback(update_index, stats, runner)


class ExperimentController:
  """Backward-compatible base controller with no-op behavior.

  New code should prefer composing ``Experiment`` from a curriculum controller,
  population controller, evaluators and instrumentation.  This adapter remains so
  simple custom controllers from the first MVP continue to work conceptually:
  legacy ``params_for_update`` keys are visible both to reward composition and as
  PPO overrides, matching the initial unstructured behavior.
  """

  def params_for_update(self, update_index: int) -> Mapping[str, Any]:
    del update_index
    return {}

  def control_for_update(self, update_index: int) -> UpdateControl:
    legacy = dict(self.params_for_update(update_index))
    return UpdateControl(reward_params=legacy, ppo_overrides=legacy)

  def policy_assignments(
    self,
    update_index: int,
    num_envs: int,
    num_agents: int,
    device: torch.device | str,
  ) -> torch.Tensor:
    """Return [B,A] integer policy ids for this rollout chunk."""
    del update_index
    return torch.zeros(num_envs, num_agents, dtype=torch.int64, device=device)

  def after_update(
    self,
    update_index: int,
    stats: MutableMapping[str, float],
    runner: Any | None = None,
  ) -> None:
    del update_index, stats, runner


class Experiment(ExperimentController):
  """Composition root for experiment semantics.

  The experiment does not own the rollout loop, storage layout or PPO mechanics.
  It declares research intent by composing reward semantics, curriculum control,
  population control, evaluation and instrumentation.  ``OnPolicyRunner`` remains
  the mainstream execution engine.
  """

  def __init__(
    self,
    reward_composer: RewardComposer,
    curriculum: CurriculumController | None = None,
    population_controller: PopulationController | None = None,
    evaluators: Sequence[Evaluator] = (),
    instrumentation: InstrumentationPlan | None = None,
  ) -> None:
    self.reward_composer = reward_composer
    self.curriculum = curriculum or CurriculumController()
    self.population_controller = population_controller or PopulationController()
    self.evaluators = tuple(evaluators)
    self.instrumentation = instrumentation or InstrumentationPlan()

  def control_for_update(self, update_index: int) -> UpdateControl:
    return self.curriculum.control_for_update(update_index)

  def params_for_update(self, update_index: int) -> Mapping[str, Any]:
    """Legacy flattened view of structured control for compatibility/debugging."""
    control = self.control_for_update(update_index)
    return {
      **dict(control.reward_params),
      **dict(control.ppo_overrides),
      **control.exploration.as_ppo_overrides(),
    }

  def policy_assignments(
    self,
    update_index: int,
    num_envs: int,
    num_agents: int,
    device: torch.device | str,
  ) -> torch.Tensor:
    return self.population_controller.policy_assignments(
      update_index, num_envs, num_agents, device
    )

  def after_update(
    self,
    update_index: int,
    stats: MutableMapping[str, float],
    runner: Any | None = None,
  ) -> None:
    self.curriculum.after_update(update_index, stats)
    self.population_controller.after_update(update_index, stats)

    if runner is not None:
      for evaluator in self.evaluators:
        if evaluator.should_run(update_index):
          metrics = evaluator.evaluate(runner)
          for key, value in metrics.items():
            stats[f"eval/{key}"] = float(value)

    self.instrumentation.on_update_end(update_index, stats, runner)
