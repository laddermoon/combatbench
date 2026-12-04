import torch

from ppoframework.gae import compute_multichannel_gae


def test_timeout_bootstraps_final_value_but_does_not_leak_across_boundary():
  values = torch.zeros(1, 2, 1)
  next_values = torch.zeros(1, 2, 1)
  next_values[0, 1, 0] = 10.0
  rewards = torch.tensor([[[1.0], [2.0]]])
  bootstrap = torch.ones(1, 2, 1)
  continue_mask = torch.tensor([[True], [False]])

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
  continue_mask = torch.tensor([[True], [False]])

  adv, _ = compute_multichannel_gae(
    values, next_values, rewards, bootstrap, continue_mask,
    torch.ones(1), torch.ones(1),
  )
  assert torch.allclose(adv[0, 1], torch.tensor([2.0]))
  assert torch.allclose(adv[0, 0], torch.tensor([3.0]))
