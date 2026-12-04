import torch

from ppoframework.gae import compute_multichannel_gae


def test_timeout_bootstraps_final_value_but_does_not_leak_across_boundary():
  values = torch.zeros(1, 2, 1)
  next_values = torch.zeros(1, 2, 1)
  next_values[0, 1, 0] = 10.0
  rewards = torch.tensor([[[1.0], [2.0]]])
  bootstrap = torch.ones(1, 2, 1)
  continue_mask = torch.tensor([[[True], [False]]], dtype=torch.float32)

  adv, ret = compute_multichannel_gae(
    values, next_values, rewards, bootstrap, continue_mask,
    torch.ones(1), torch.ones(1),
  )
  assert torch.allclose(adv[0, 1], torch.tensor([12.0]))
  assert torch.allclose(adv[0, 0], torch.tensor([13.0]))
  assert torch.allclose(ret, adv + values)


def test_true_terminal_has_no_bootstrap():
  values = torch.zeros(1, 2, 1)
  next_values = torch.zeros(1, 2, 1)
  next_values[0, 1, 0] = 10.0
  rewards = torch.tensor([[[1.0], [2.0]]])
  bootstrap = torch.tensor([[[1.0], [0.0]]])
  continue_mask = torch.tensor([[[True], [False]]], dtype=torch.float32)

  adv, _ = compute_multichannel_gae(
    values, next_values, rewards, bootstrap, continue_mask,
    torch.ones(1), torch.ones(1),
  )
  assert torch.allclose(adv[0, 1], torch.tensor([2.0]))
  assert torch.allclose(adv[0, 0], torch.tensor([3.0]))


def test_channel_continue_mask_cuts_future_credit_without_env_reset():
  values = torch.zeros(1, 3, 1)
  next_values = torch.zeros(1, 3, 1)
  rewards = torch.tensor([[[0.0], [1.0], [100.0]]])
  bootstrap = torch.ones(1, 3, 1)
  # Transition t=1 completes a logical channel task.  The large reward in the
  # next logical task at t=2 must not leak into t=1 or t=0 even though there is
  # no physical episode reset.
  continue_mask = torch.tensor([[[1.0], [0.0], [1.0]]])

  adv, _ = compute_multichannel_gae(
    values, next_values, rewards, bootstrap, continue_mask,
    torch.ones(1), torch.ones(1),
  )
  assert torch.allclose(adv.flatten(), torch.tensor([1.0, 1.0, 100.0]))
