"""Protocol parity and helper tests for the DoRobot Native Nexus DSIM bridge server."""

from __future__ import annotations

import unittest

import numpy as np

from dsim_mujoco_server import (
    DEFAULT_JOINT_NAMES,
    DsimMujocoServer,
    TAG_JOINT_COMMAND,
    TAG_VR_POSE,
    decode_wire_joint_command,
    encode_wire_joint_command,
    mujoco,
)
from dsim_nexus_server import (
    DsimNexusServer,
    build_joint_vectors,
    finger_pos_to_grip,
    grip_to_finger_pos,
    robot_to_world_xyz,
    world_to_robot_xyz,
)


class DsimNexusServerHelperTests(unittest.TestCase):
    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_vr_to_world_parity_with_mujoco(self):
        mj = DsimMujocoServer(scene_id="g1-nearbench-blocks", width=160, height=120)
        for vr_pt in ([0.30, 0.20, 0.890], [0.30, 0.20, 0.845], [0.30, 0.16, 0.846], [0.30, 0.16, 0.905]):
            mj_w = mj._robot_to_world_xyz(vr_pt)
            nx_w = robot_to_world_xyz(vr_pt)
            np.testing.assert_allclose(nx_w, mj_w, atol=1e-6)
            back = world_to_robot_xyz(nx_w)
            np.testing.assert_allclose(back, vr_pt, atol=1e-4)

    def test_gripper_and_joint_vector_projection(self):
        self.assertAlmostEqual(finger_pos_to_grip(grip_to_finger_pos(0.0)), 0.0, places=6)
        self.assertAlmostEqual(finger_pos_to_grip(grip_to_finger_pos(1.0)), 1.0, places=6)
        self.assertAlmostEqual(finger_pos_to_grip(grip_to_finger_pos(0.5)), 0.5, places=6)

        names = ["left_shoulder_pitch_joint", "left_dex1_finger_joint_1", "right_dex1_finger_joint_1"]
        pos = np.array([-0.8, grip_to_finger_pos(0.8), grip_to_finger_pos(0.2)], dtype=np.float64)
        vel = np.array([0.1, 0.0, 0.0], dtype=np.float64)
        vec_p, vec_v = build_joint_vectors(names, pos, vel)
        self.assertEqual(len(vec_p), len(DEFAULT_JOINT_NAMES))
        self.assertEqual(len(vec_v), len(DEFAULT_JOINT_NAMES))
        self.assertAlmostEqual(vec_p[DEFAULT_JOINT_NAMES.index("left_shoulder_pitch")], -0.8, places=6)
        self.assertAlmostEqual(vec_v[DEFAULT_JOINT_NAMES.index("left_shoulder_pitch")], 0.1, places=6)
        self.assertAlmostEqual(vec_p[DEFAULT_JOINT_NAMES.index("left_dex1_gripper")], 0.8, places=6)
        self.assertAlmostEqual(vec_p[DEFAULT_JOINT_NAMES.index("right_dex1_gripper")], 0.2, places=6)

    def test_capabilities_and_control_contract(self):
        srv = DsimNexusServer(control_port=0, data_port=0, scene_id="g1-nearbench-blocks")
        caps = srv.capabilities()
        self.assertEqual(caps["protocol_version"], 1)
        self.assertEqual(caps["backend_id"], "nexus-g1-studio")
        self.assertEqual(caps["joint_names"], list(DEFAULT_JOINT_NAMES))
        self.assertIn("overview", [c["name"] for c in caps["cameras"]])

        r_estop = srv.handle_control({"version": 1, "id": 10, "action": "estop"})
        self.assertTrue(r_estop["snapshot"]["estop_latched"])
        self.assertEqual(r_estop["snapshot"]["phase"], "estopped")
        epoch0 = r_estop["snapshot"]["control_epoch"]
        # Stale rearm(id=9) MUST NOT clear estop(id=10)
        r_stale = srv.handle_control({"version": 1, "id": 9, "action": "rearm"})
        self.assertFalse(r_stale["ok"])
        self.assertEqual(r_stale["code"], "stale_command_id")
        self.assertTrue(r_stale["snapshot"]["estop_latched"])
        self.assertEqual(r_stale["snapshot"]["phase"], "estopped")
        # Step and reset blocked while estopped (only rearm clears estop; reference returns invalid_phase)
        r_blocked = srv.handle_control({"version": 1, "id": 11, "action": "step", "steps": 1})
        self.assertFalse(r_blocked["ok"])
        self.assertEqual(r_blocked["code"], "invalid_phase")
        r_rst_blocked = srv.handle_control({"version": 1, "id": 11, "action": "reset"})
        self.assertFalse(r_rst_blocked["ok"])
        self.assertTrue(r_rst_blocked["snapshot"]["estop_latched"])
        # Rearm -> reset_required -> reset -> ready
        r_rearm = srv.handle_control({"version": 1, "id": 12, "action": "rearm"})
        self.assertTrue(r_rearm["ok"])
        self.assertFalse(r_rearm["snapshot"]["estop_latched"])
        self.assertEqual(r_rearm["snapshot"]["phase"], "reset_required")
        self.assertGreater(r_rearm["snapshot"]["control_epoch"], epoch0)
        r_reset = srv.handle_control({"version": 1, "id": 13, "action": "reset"})
        self.assertTrue(r_reset["ok"])
        self.assertEqual(r_reset["snapshot"]["phase"], "ready")
        # Save rejected when export_lerobot_v3=False
        self.assertTrue(srv.handle_control({"version": 1, "id": 14, "action": "record"})["ok"])
        self.assertTrue(srv.handle_control({"version": 1, "id": 15, "action": "finish"})["ok"])
        r_save = srv.handle_control({"version": 1, "id": 16, "action": "save"})
        self.assertFalse(r_save["ok"])
        self.assertEqual(r_save["code"], "not_supported")
        self.assertEqual(r_save["snapshot"]["saved_episodes"], 0)
        # Estop clears pending manual steps & pending vr pose; stop -> reset still blocked while estopped
        srv._manual_steps_pending = 5
        srv._pending_vr_pose = {"left_grip_held": True}
        r_estop2 = srv.handle_control({"version": 1, "id": 17, "action": "estop"})
        self.assertTrue(r_estop2["ok"])
        self.assertEqual(srv._manual_steps_pending, 0)
        self.assertIsNone(srv._pending_vr_pose)
        r_stop_e = srv.handle_control({"version": 1, "id": 18, "action": "stop"})
        self.assertTrue(r_stop_e["ok"])
        self.assertFalse(r_stop_e["snapshot"]["paused"])
        self.assertTrue(r_stop_e["snapshot"]["estop_latched"])
        r_rst_after_stop = srv.handle_control({"version": 1, "id": 19, "action": "reset"})
        self.assertFalse(r_rst_after_stop["ok"])
        self.assertEqual(r_rst_after_stop["code"], "invalid_phase")
        self.assertTrue(r_rst_after_stop["snapshot"]["estop_latched"])

    def test_ijcm_flatbuffers_roundtrip_and_rejects_json(self):
        import struct

        # Omitted optional fields (names=[], kp=None, kd=None) MUST have zero vtable voffsets.
        minimal = encode_wire_joint_command(42, "epoch:1", [], [0.1, -0.2])
        self.assertEqual(minimal[4:8], b"IJCM")
        self.assertEqual(struct.unpack_from("<H", minimal, 14)[0], 0, "names voffset must be 0")
        self.assertEqual(struct.unpack_from("<H", minimal, 22)[0], 0, "kp voffset must be 0")
        self.assertEqual(struct.unpack_from("<H", minimal, 24)[0], 0, "kd voffset must be 0")
        dec_min = decode_wire_joint_command(minimal)
        self.assertEqual(dec_min["names"], [])
        np.testing.assert_allclose(dec_min["position"], [0.1, -0.2], atol=1e-6)

        payload = encode_wire_joint_command(
            123456,
            "nexus",
            list(DEFAULT_JOINT_NAMES[:3]),
            [0.1, -0.2, 0.3],
        )
        self.assertEqual(payload[4:8], b"IJCM")
        decoded = decode_wire_joint_command(payload)
        self.assertEqual(decoded["timestamp_ns"], 123456)
        self.assertEqual(decoded["frame_id"], "nexus")
        self.assertEqual(decoded["names"], list(DEFAULT_JOINT_NAMES[:3]))
        np.testing.assert_allclose(decoded["position"], [0.1, -0.2, 0.3], atol=1e-6)
        self.assertNotEqual(TAG_VR_POSE, TAG_JOINT_COMMAND)
        with self.assertRaises(ValueError):
            decode_wire_joint_command(b'{"joint_names":["a"],"positions":[0.0]}')

    def test_p1_8_nexus_wall_and_sim_epoch_fencing(self):
        import time

        srv = DsimNexusServer()
        srv._last_time_ns = 3_000_000_000
        old_wall = time.time_ns()
        time.sleep(0.002)
        srv._set_epoch_fence_locked()
        self.assertTrue(srv._is_stale_ts_locked(old_wall))
        self.assertFalse(srv._is_stale_ts_locked(time.time_ns() + 1_000_000))
        self.assertTrue(srv._is_stale_ts_locked(2_000_000_000))
        self.assertFalse(srv._is_stale_ts_locked(4_000_000_000))


if __name__ == "__main__":
    unittest.main()
