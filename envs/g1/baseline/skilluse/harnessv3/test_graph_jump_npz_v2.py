"""Graph-jump anchoring smoke test against migrated mjlab_motion_npz_v2 data."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from graph_harness import MotionGraphLibrary, yaw_of_quat_torch  # noqa: E402

BASE = HERE.parent / 'data/frame_library_elite/padded_clips/manifest.json'


class GraphJumpNpzV2Test(unittest.TestCase):
    def test_motion_graph_library_loads_v2_and_jump_anchor_is_exact(self):
        device = 'cpu'
        glib = MotionGraphLibrary(BASE, num_envs=2, device=device)
        self.assertGreater(len(glib.lengths()), 0)
        env_ids = torch.tensor([0, 1], dtype=torch.long)
        motion_ids = torch.tensor([0, 1], dtype=torch.long)
        frame_ids = torch.tensor([3, 7], dtype=torch.long)
        robot_xy = torch.tensor([[1.25, -0.4], [-0.7, 2.1]], dtype=torch.float32)
        robot_yaw = torch.tensor([0.63, -1.2], dtype=torch.float32)

        glib.anchor_at_jump(env_ids, 0, motion_ids, frame_ids, robot_xy, robot_yaw)
        frame = glib.get_frame(motion_ids, frame_ids, 0)
        root_pos = frame['body_pos_w'][:, 0, :]
        root_yaw = yaw_of_quat_torch(frame['body_quat_w'][:, 0, :])
        torch.testing.assert_close(root_pos[:, :2], robot_xy, atol=2e-5, rtol=0)
        yaw_err = torch.atan2(torch.sin(root_yaw - robot_yaw), torch.cos(root_yaw - robot_yaw))
        self.assertLess(float(yaw_err.abs().max()), 2e-5)

        spec = type('Spec', (), {'offsets': (0, 1, 2)})()
        window = glib.build_raw_ref_window(motion_ids, frame_ids, 0, spec)
        self.assertEqual(tuple(window.frames['joint_pos'].shape[:2]), (2, 3))
        self.assertIn('body_lin_vel_w', window.frames)


if __name__ == '__main__':
    unittest.main()
