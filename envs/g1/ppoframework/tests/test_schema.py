import torch

from ppoframework.envs import flatten_ba, unflatten_ba
from ppoframework.population import select_by_assignment


def test_flatten_ba_env_major_order_roundtrip():
  x = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)
  flat = flatten_ba(x)
  assert flat.shape == (6, 2)
  assert torch.equal(flat[0], x[0, 0])
  assert torch.equal(flat[1], x[0, 1])
  assert torch.equal(flat[3], x[1, 0])
  assert torch.equal(unflatten_ba(flat, 2, 3), x)


def test_policy_selection_uses_assignment_without_python_row_loop():
  values = torch.arange(2 * 4 * 2, dtype=torch.float32).reshape(2, 4, 2)
  assignment = torch.tensor([0, 1, 1, 0])
  selected = select_by_assignment(values, assignment)
  expected = torch.stack((values[0, 0], values[1, 1], values[1, 2], values[0, 3]), dim=0)
  assert torch.equal(selected, expected)
