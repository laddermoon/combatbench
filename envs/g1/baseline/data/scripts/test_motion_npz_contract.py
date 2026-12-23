#!/usr/bin/env python3
"""Algebraic tests for the mjlab_motion_npz_v2 velocity contract."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

for parent in Path(__file__).resolve().parents:
    if (parent / 'motion_npz_contract.py').is_file():
        sys.path.insert(0, str(parent))
        break

from motion_npz_contract import (  # noqa: E402
    ANGVEL_BODY_COM,
    LINVEL_BODY_COM,
    PROVENANCE_CORRECTED_CVEL_V1,
    SCHEMA_V1,
    SCHEMA_V2,
    MotionNpzContractError,
    body_com_positions,
    convert_cvel_to_body_com,
    subtree_com_positions,
    validate_mjlab_motion_npz,
)


class MotionNpzContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        xml = root / '.venv/lib/python3.11/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
        cls.xml = str(xml)
        cls.model = mujoco.MjModel.from_xml_path(cls.xml)
        cls.names = [cls.model.body(i).name for i in range(1, cls.model.nbody)]

    def random_state(self, seed):
        rng = np.random.default_rng(seed)
        model = self.model
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        data.qpos[:] = model.qpos0
        data.qpos[:3] += rng.normal(scale=0.15, size=3)
        data.qpos[2] = max(data.qpos[2], 0.35)
        random_quat = rng.normal(size=4)
        random_quat /= np.linalg.norm(random_quat)
        data.qpos[3:7] = random_quat
        data.qpos[7:] += rng.normal(scale=0.25, size=model.nq - 7)
        data.qvel[:] = rng.normal(scale=0.8, size=model.nv)
        mujoco.mj_forward(model, data)
        return data

    def test_subtree_com_matches_mujoco(self):
        data = self.random_state(1)
        pos = data.xpos[1:].copy()
        quat = data.xquat[1:].copy()
        com = body_com_positions(pos, quat, self.names, self.xml)
        subtree = subtree_com_positions(com, self.names, self.xml)
        np.testing.assert_allclose(subtree, data.subtree_com[1], atol=2e-12, rtol=0)

    def test_cvel_conversion_matches_body_com_jacobian(self):
        for seed in range(5):
            data = self.random_state(seed)
            pos = data.xpos[1:].copy()[None]
            quat = data.xquat[1:].copy()[None]
            cvel_lin = data.cvel[1:, 3:6].copy()[None]
            cvel_ang = data.cvel[1:, 0:3].copy()[None]
            converted = convert_cvel_to_body_com(pos, quat, cvel_lin, cvel_ang, self.names, self.xml)[0]
            for local_row, body_name in enumerate(self.names):
                body_id = self.model.body(body_name).id
                jac = np.zeros((3, self.model.nv))
                mujoco.mj_jacBodyCom(self.model, data, jac, None, body_id)
                expected = jac @ data.qvel
                np.testing.assert_allclose(
                    converted[local_row], expected, atol=2e-11, rtol=0,
                    err_msg=f'seed={seed} body={body_name}')

    def test_body_com_to_link_velocity_matches_link_jacobian(self):
        for seed in range(5):
            data = self.random_state(100 + seed)
            pos = data.xpos[1:].copy()[None]
            quat = data.xquat[1:].copy()[None]
            cvel_lin = data.cvel[1:, 3:6].copy()[None]
            cvel_ang = data.cvel[1:, 0:3].copy()[None]
            com_lin = convert_cvel_to_body_com(pos, quat, cvel_lin, cvel_ang, self.names, self.xml)[0]
            com_pos = body_com_positions(pos, quat, self.names, self.xml)[0]
            link_pos = pos[0]
            ang = cvel_ang[0]
            link_lin = com_lin - np.cross(ang, com_pos - link_pos)
            for local_row, body_name in enumerate(self.names):
                body_id = self.model.body(body_name).id
                jac = np.zeros((3, self.model.nv))
                mujoco.mj_jacBody(self.model, data, jac, None, body_id)
                expected = jac @ data.qvel
                np.testing.assert_allclose(
                    link_lin[local_row], expected, atol=2e-11, rtol=0,
                    err_msg=f'seed={seed} body={body_name}')

    def test_schema_validation_rejects_legacy_v1(self):
        z = {
            'schema_version': np.asarray(SCHEMA_V1),
            'linear_velocity_semantics': np.asarray(LINVEL_BODY_COM),
            'angular_velocity_semantics': np.asarray(ANGVEL_BODY_COM),
            'fps': np.asarray(50.0),
            'joint_pos': np.zeros((1, 29), dtype=np.float32),
            'joint_vel': np.zeros((1, 29), dtype=np.float32),
            'body_pos_w': np.zeros((1, 30, 3), dtype=np.float32),
            'body_quat_w': np.zeros((1, 30, 4), dtype=np.float32),
            'body_lin_vel_w': np.zeros((1, 30, 3), dtype=np.float32),
            'body_ang_vel_w': np.zeros((1, 30, 3), dtype=np.float32),
            'joint_names': np.asarray(['j'] * 29),
            'body_names': np.asarray(['b'] * 30),
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'legacy.npz'
            np.savez(path, **z)
            with np.load(path, allow_pickle=False) as legacy:
                with self.assertRaises(MotionNpzContractError):
                    validate_mjlab_motion_npz(legacy, str(path))
            z['schema_version'] = np.asarray(SCHEMA_V2)
            z['velocity_provenance'] = np.asarray(PROVENANCE_CORRECTED_CVEL_V1)
            path2 = Path(td) / 'v2.npz'
            np.savez(path2, **z)
            with np.load(path2, allow_pickle=False) as v2:
                self.assertTrue(validate_mjlab_motion_npz(v2, str(path2)))


if __name__ == '__main__':
    unittest.main()
