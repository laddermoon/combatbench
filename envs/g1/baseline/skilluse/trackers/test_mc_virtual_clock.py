"""Unit tests for the MotionChallenge tracker-local virtual stream clock."""
from __future__ import annotations

import unittest

import torch

from mc_tensor_adapter import _VirtualStreamClock


class VirtualStreamClockTest(unittest.TestCase):
    def test_initial_times_and_dtype(self):
        clock = _VirtualStreamClock(3, (-1, 0, 1, 5), 0.02, 'cpu')
        st = clock.state_time()
        rt = clock.reference_times()
        self.assertEqual(st.dtype, torch.float64)
        self.assertEqual(rt.dtype, torch.float64)
        self.assertTrue(torch.equal(st, torch.zeros(3, dtype=torch.float64)))
        expected = torch.tensor([-0.02, 0.0, 0.02, 0.10], dtype=torch.float64)
        self.assertTrue(torch.equal(rt, expected.expand(3, 4).clone()))

    def test_overlap_keys_are_bitwise_identical(self):
        clock = _VirtualStreamClock(2, (0, 1, 5), 0.02, 'cpu')
        before = clock.reference_times()
        clock.advance()
        after_one = clock.reference_times()
        self.assertTrue(torch.equal(before[:, 1], after_one[:, 0]))
        clock.reset(torch.arange(2))
        before = clock.reference_times()
        for _ in range(5):
            clock.advance()
        after_five = clock.reference_times()
        self.assertTrue(torch.equal(before[:, 2], after_five[:, 0]))

    def test_negative_offsets_and_monotonic_steps(self):
        clock = _VirtualStreamClock(1, (-2, 0, 2), 0.02, 'cpu')
        first = clock.reference_times().clone()
        clock.advance()
        second = clock.reference_times()
        self.assertTrue(bool((first[0, 0] < 0).item()))
        self.assertTrue(bool((second[0] > first[0]).all().item()))

    def test_partial_reset_only_selected_rows(self):
        clock = _VirtualStreamClock(6, (0, 1), 0.02, 'cpu')
        for _ in range(7):
            clock.advance()
        clock.reset(torch.tensor([1, 4], dtype=torch.long))
        expected = torch.tensor([7, 0, 7, 7, 0, 7], dtype=torch.long)
        self.assertTrue(torch.equal(clock.steps, expected))

    def test_role_clocks_are_independent(self):
        a = _VirtualStreamClock(2, (0, 1), 0.02, 'cpu')
        b = _VirtualStreamClock(2, (0, 1), 0.02, 'cpu')
        for _ in range(3):
            a.advance()
        b.reset(torch.tensor([0]))
        self.assertTrue(torch.equal(a.steps, torch.tensor([3, 3])))
        self.assertTrue(torch.equal(b.steps, torch.tensor([0, 0])))


if __name__ == '__main__':
    unittest.main()
