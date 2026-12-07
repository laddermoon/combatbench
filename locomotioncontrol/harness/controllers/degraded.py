from __future__ import annotations

import torch

from .base import ControllerState, TrackingController


class DegradedController:
  """C-weak validity control: fixed observation delay plus action noise.

  Observation delay is applied to the privileged physical/proprioceptive state,
  not to the commanded reference stream. This models sensing/estimation latency
  rather than tactical latency. Noise is deterministic under the configured seed.
  """

  def __init__(
    self,
    inner: TrackingController,
    delay_steps: int = 2,
    action_noise_sigma: float = 0.05,
    seed: int = 0,
    name: str | None = None,
  ):
    if delay_steps < 0 or action_noise_sigma < 0:
      raise ValueError("delay_steps/action_noise_sigma must be non-negative")
    self.inner = inner
    self.delay_steps = int(delay_steps)
    self.action_noise_sigma = float(action_noise_sigma)
    self.name = name or f"C-weak({inner.name},delay{delay_steps},sigma{action_noise_sigma})"
    self._queue: list[ControllerState] = []
    first_device = getattr(inner, "device", torch.device("cpu"))
    self.generator = torch.Generator(device=first_device).manual_seed(seed)

  def reset(self) -> None:
    self._queue.clear()
    self.inner.reset()

  @torch.no_grad()
  def act(self, state: ControllerState, future_reference: dict[str, torch.Tensor]) -> torch.Tensor:
    self._queue.append(state)
    if len(self._queue) <= self.delay_steps:
      delayed = self._queue[0]
    else:
      delayed = self._queue.pop(0)
    action = self.inner.act(delayed, future_reference)
    if self.action_noise_sigma:
      noise = torch.randn(action.shape, generator=self.generator, device=action.device, dtype=action.dtype)
      action = action + noise * self.action_noise_sigma
    if not torch.isfinite(action).all():
      raise FloatingPointError(f"{self.name} produced non-finite action")
    return action
