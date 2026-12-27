"""Unit/integration tests for the real Unitree G1 + Studio workshop MuJoCo DSIM server."""

from __future__ import annotations

import json
import socket
import time
import unittest
import urllib.request

import numpy as np

from dsim_mujoco_server import (
    DSIM_HEADER_STRUCT,
    DSIM_MAGIC,
    DsimMujocoServer,
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    TAG_VR_POSE,
    _configure_headless_mujoco_gl,
    decode_wire_joint_command,
    encode_wire_joint_command,
    _orbit_from_pos_lookat,
    _validate_orbit_payload,
    mujoco,
    pack_dsim_frame,
)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF")
        buf.extend(chunk)
    return bytes(buf)


def _http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        with urllib.request.urlopen(url, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


class DsimMujocoServerTests(unittest.TestCase):
    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_real_g1_studio_scene_stream_camera_switch_and_ik_motion(self):
        srv = DsimMujocoServer(
            host="127.0.0.1",
            control_port=0,
            data_port=0,
            width=160,
            height=120,
            publish_hz=20.0,
            scene_id="workshop-four-stations-realistic",
            camera="studio_workstation",
        )
        srv.start()
        try:
            base = f"http://127.0.0.1:{srv.control_port}"
            health = _http_json(f"{base}/health")
            self.assertEqual(health["model_kind"], "real_g1_flat_fixed")
            self.assertEqual(health["scene_id"], "workshop-four-stations-realistic")
            self.assertGreaterEqual(health["nmesh"], 40)
            self.assertIn("studio_overview", health["available_cameras"])
            self.assertIn("head", health["available_cameras"])

            caps = _http_json(f"{base}/capabilities")
            self.assertEqual(caps["protocol_version"], 1)
            self.assertEqual(caps["data_port"], srv.data_port)
            self.assertEqual(caps["backend_id"], "mujoco-g1-studio")

            status = _http_json(f"{base}/status")
            self.assertEqual(status["version"], 1)
            self.assertEqual(status["phase"], "ready")

            # Live camera switching endpoint works cleanly.
            for cam in ("studio_overview", "head", "studio_workstation"):
                sw = _http_json(f"{base}/camera", {"camera": cam})
                self.assertTrue(sw["ok"])
                self.assertEqual(sw["camera"], cam)

            # Missing version MUST fail closed with unsupported_version.
            r_nover = _http_json(f"{base}/control", {"id": 4, "action": "reset"})
            self.assertFalse(r_nover["ok"])
            self.assertEqual(r_nover["code"], "unsupported_version")

            # Reset bumps reset_id and keeps ack monotonic.
            r1 = _http_json(f"{base}/control", {"version": 1, "id": 5, "action": "reset"})
            self.assertTrue(r1["ok"])
            self.assertGreaterEqual(r1["snapshot"]["ack"], 5)
            self.assertGreaterEqual(r1["snapshot"]["reset_id"], 1)

            # Connect TCP DSIM client and read TIME + JOINT_STATE + IMAGE frames.
            sock = socket.create_connection(("127.0.0.1", srv.data_port), timeout=5)
            try:
                sock.settimeout(5.0)
                seen_tags: set[int] = set()
                img_blob: bytes | None = None
                for _ in range(15):
                    hdr = _recv_exact(sock, DSIM_HEADER_STRUCT.size)
                    magic, tag, meta_len, blob_len = DSIM_HEADER_STRUCT.unpack(hdr)
                    self.assertEqual(magic, DSIM_MAGIC)
                    meta = _recv_exact(sock, meta_len)
                    blob = _recv_exact(sock, blob_len)
                    self.assertGreater(len(meta), 0)
                    seen_tags.add(tag)
                    if tag == TAG_IMAGE:
                        img_blob = blob
                    if {TAG_TIME, TAG_JOINT_STATE, TAG_IMAGE}.issubset(seen_tags):
                        break
                self.assertTrue({TAG_TIME, TAG_JOINT_STATE, TAG_IMAGE}.issubset(seen_tags))
                assert img_blob is not None
                self.assertEqual(len(img_blob), 160 * 120 * 3)
                arr = np.frombuffer(img_blob, dtype=np.uint8).reshape((120, 160, 3))
                self.assertGreater(float(arr.std()), 5.0, "rendered Studio frame must not be blank")

                # Raw JSON on TAG_JOINT_COMMAND MUST be rejected (FlatBuffers IJCM only).
                cmds_before = srv._commands_received
                sock.sendall(pack_dsim_frame(TAG_JOINT_COMMAND, b'{"joint_names":["left_elbow"],"positions":[0.5]}'))
                time.sleep(0.15)
                self.assertEqual(srv._commands_received, cmds_before, "JSON must be rejected on TAG_JOINT_COMMAND")

                # Canonical FlatBuffers IJCM encode/decode roundtrip works on TAG_JOINT_COMMAND.
                ijcm = encode_wire_joint_command(
                    time.time_ns(),
                    "test",
                    ["left_shoulder_pitch", "left_elbow"],
                    [-0.1, 0.2],
                    kp=[80.0, 80.0],
                    kd=[5.0, 5.0],
                )
                self.assertEqual(ijcm[4:8], b"IJCM")
                dec = decode_wire_joint_command(ijcm)
                self.assertEqual(dec["names"], ["left_shoulder_pitch", "left_elbow"])
                self.assertAlmostEqual(dec["position"][1], 0.2, places=5)
                sock.sendall(pack_dsim_frame(TAG_JOINT_COMMAND, ijcm))
                time.sleep(0.15)
                self.assertGreater(srv._commands_received, cmds_before)

                # Record initial left arm qpos, engage Grip at neutral (zero-delta -> no lunge),
                # then send relative delta move and verify real G1 arm motion + gripper close.
                q0, _ = srv._collect_joint_vectors()
                engage_meta = json.dumps(
                    {
                        "timestamp_ns": time.time_ns(),
                        "vr_pose": {
                            "left_xyz": [0.30, 0.20, 1.00],
                            "left_gripper": 0.0,
                            "left_grip_held": True,
                            "right_xyz": [0.30, -0.20, 1.00],
                            "right_gripper": 0.0,
                            "right_grip_held": False,
                        },
                    }
                ).encode("utf-8")
                sock.sendall(pack_dsim_frame(TAG_VR_POSE, engage_meta))
                time.sleep(0.15)
                cmd_meta = json.dumps(
                    {
                        "timestamp_ns": time.time_ns(),
                        "vr_pose": {
                            "left_xyz": [0.42, 0.08, 0.90],
                            "left_gripper": 0.95,
                            "left_grip_held": True,
                            "right_xyz": [0.30, -0.20, 1.00],
                            "right_gripper": 0.0,
                            "right_grip_held": False,
                        },
                    }
                ).encode("utf-8")
                sock.sendall(pack_dsim_frame(TAG_VR_POSE, cmd_meta))
                time.sleep(0.65)
                q1, _ = srv._collect_joint_vectors()
                arm_delta = sum(abs(a - b) for a, b in zip(q0[13:18], q1[13:18]))
                self.assertGreater(arm_delta, 0.05, f"expected real G1 arm motion, delta={arm_delta}")
                self.assertGreater(q1[23], 0.5, f"expected real Dex1 gripper closure, got {q1[23]}")

                # E-STOP latches 'estopped', increments control_epoch, rejects stale rearm, blocks save when unsupported.
                r_pause = _http_json(f"{base}/control", {"version": 1, "id": 6, "action": "pause"})
                self.assertTrue(r_pause["ok"])
                r_step_q = _http_json(f"{base}/control", {"version": 1, "id": 7, "action": "step", "steps": 2})
                self.assertTrue(r_step_q["ok"])
                r_resume = _http_json(f"{base}/control", {"version": 1, "id": 8, "action": "resume"})
                self.assertTrue(r_resume["ok"])
                r_rec = _http_json(f"{base}/control", {"version": 1, "id": 9, "action": "record"})
                self.assertTrue(r_rec["ok"])
                r_fin = _http_json(f"{base}/control", {"version": 1, "id": 10, "action": "finish"})
                self.assertTrue(r_fin["ok"])
                r_save = _http_json(f"{base}/control", {"version": 1, "id": 11, "action": "save"})
                self.assertFalse(r_save["ok"])
                self.assertEqual(r_save["code"], "not_supported")
                self.assertEqual(r_save["snapshot"]["saved_episodes"], 0)
                r_disc = _http_json(f"{base}/control", {"version": 1, "id": 12, "action": "discard"})
                self.assertTrue(r_disc["ok"])
                r_rst0 = _http_json(f"{base}/control", {"version": 1, "id": 13, "action": "reset"})
                self.assertTrue(r_rst0["ok"])

                r_estop = _http_json(f"{base}/control", {"version": 1, "id": 20, "action": "estop"})
                self.assertTrue(r_estop["snapshot"]["estop_latched"])
                self.assertEqual(r_estop["snapshot"]["phase"], "estopped")
                epoch_estop = r_estop["snapshot"]["control_epoch"]
                # Stale rearm(id=19) MUST NOT clear estop(id=20)!
                r_stale = _http_json(f"{base}/control", {"version": 1, "id": 19, "action": "rearm"})
                self.assertFalse(r_stale["ok"])
                self.assertEqual(r_stale["code"], "stale_command_id")
                self.assertTrue(r_stale["snapshot"]["estop_latched"])
                self.assertEqual(r_stale["snapshot"]["phase"], "estopped")
                # Bad version MUST be rejected!
                r_badver = _http_json(f"{base}/control", {"version": 99, "id": 21, "action": "rearm"})
                self.assertFalse(r_badver["ok"])
                self.assertEqual(r_badver["code"], "unsupported_version")
                self.assertTrue(r_badver["snapshot"]["estop_latched"])
                # Step blocked while estopped (reference SimControlV1 returns invalid_phase)
                r_step_blocked = _http_json(f"{base}/control", {"version": 1, "id": 22, "action": "step", "steps": 1})
                self.assertFalse(r_step_blocked["ok"])
                self.assertEqual(r_step_blocked["code"], "invalid_phase")
                # Direct reset while estopped MUST be refused (only rearm clears estop).
                r_rst_blocked = _http_json(f"{base}/control", {"version": 1, "id": 22, "action": "reset"})
                self.assertFalse(r_rst_blocked["ok"])
                self.assertTrue(r_rst_blocked["snapshot"]["estop_latched"])
                # Monotonic rearm moves to reset_required, then reset restores ready
                r_rearm = _http_json(f"{base}/control", {"version": 1, "id": 23, "action": "rearm"})
                self.assertTrue(r_rearm["ok"])
                self.assertFalse(r_rearm["snapshot"]["estop_latched"])
                self.assertEqual(r_rearm["snapshot"]["phase"], "reset_required")
                self.assertGreater(r_rearm["snapshot"]["control_epoch"], epoch_estop)
                r_rst1 = _http_json(f"{base}/control", {"version": 1, "id": 24, "action": "reset"})
                self.assertTrue(r_rst1["ok"])
                self.assertEqual(r_rst1["snapshot"]["phase"], "ready")
            finally:
                sock.close()
        finally:
            srv.stop()

    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_camera_orbit_reset_validation_and_dynamic_substeps(self):
        import urllib.error

        # Verify publish_hz=30 derives substeps=13 (dt=0.0025 -> ~0.0325s) and publish_hz=20 derives 20.
        srv30 = DsimMujocoServer(
            host="127.0.0.1",
            control_port=0,
            data_port=0,
            width=80,
            height=60,
            publish_hz=30.0,
            scene_id="workshop-four-stations-realistic",
            camera="studio_workstation",
            stream_cameras=["studio_workstation", "head", "left_wrist", "right_wrist"],
        )
        self.assertEqual(srv30.substeps_per_frame, 13)
        self.assertAlmostEqual(srv30.sim_dt_per_frame_s, 0.0325, places=5)

        srv = DsimMujocoServer(
            host="127.0.0.1",
            control_port=0,
            data_port=0,
            width=80,
            height=60,
            publish_hz=20.0,
            scene_id="workshop-four-stations-realistic",
            camera="studio_workstation",
            stream_cameras=["studio_workstation", "head", "left_wrist", "right_wrist"],
        )
        self.assertEqual(srv.substeps_per_frame, 20)
        srv.start()
        try:
            base = f"http://127.0.0.1:{srv.control_port}"
            # Pause physics so frame diffs come strictly from camera orbit changes.
            _http_json(f"{base}/control", {"version": 1, "id": 1, "action": "pause"})
            cam_get = _http_json(f"{base}/camera")
            self.assertTrue(cam_get["ok"])
            self.assertEqual(cam_get["mode"], "preset")
            self.assertIn("default_orbit", cam_get)

            health = _http_json(f"{base}/health")
            self.assertEqual(health["substeps_per_frame"], 20)
            self.assertAlmostEqual(health["publish_hz"], 20.0, places=4)
            self.assertIn("default_orbit", health)

            def _read_cams() -> dict[str, np.ndarray]:
                sock = socket.create_connection(("127.0.0.1", srv.data_port), timeout=5)
                try:
                    sock.settimeout(5.0)
                    out: dict[str, np.ndarray] = {}
                    for _ in range(40):
                        hdr = _recv_exact(sock, DSIM_HEADER_STRUCT.size)
                        _, tag, meta_len, blob_len = DSIM_HEADER_STRUCT.unpack(hdr)
                        meta = _recv_exact(sock, meta_len)
                        blob = _recv_exact(sock, blob_len)
                        if tag == TAG_IMAGE:
                            text = meta.decode("latin1")
                            for cname in ("studio_workstation", "head", "left_wrist", "right_wrist"):
                                if cname in text:
                                    w, h = (320, 240) if cname in ("left_wrist", "right_wrist") else (80, 60)
                                    if len(blob) == w * h * 3:
                                        out[cname] = np.frombuffer(blob, dtype=np.uint8).reshape((h, w, 3)).copy()
                                        break
                        if len(out) == 4:
                            break
                    return out
                finally:
                    sock.close()

            baseline = _read_cams()
            self.assertEqual(set(baseline.keys()), {"studio_workstation", "head", "left_wrist", "right_wrist"})

            # Invalid orbit payloads MUST fail closed with HTTP 400.
            for bad in (
                {"orbit": {"azimuth": 0.0, "elevation": -10.0, "distance": 0.01, "lookat": [0, 0, 0]}},
                {"orbit": {"azimuth": True, "elevation": -10.0, "distance": 2.0, "lookat": [0, 0, 0]}},
                {"orbit": {"azimuth": 0.0, "elevation": -95.0, "distance": 2.0, "lookat": [0, 0, 0]}},
            ):
                req = urllib.request.Request(
                    f"{base}/camera",
                    data=json.dumps(bad).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=3)
                self.assertEqual(ctx.exception.code, 400)

            def _wait_cam_gen(target_gen: int) -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if _http_json(f"{base}/camera")["rendered_camera_gen"] >= target_gen:
                        return
                    time.sleep(0.02)
                self.fail(f"timed out waiting for rendered_camera_gen >= {target_gen}")

            # Set a distinct free orbit; overview pixels MUST change while sensor cameras stay identical.
            moved_resp = _http_json(
                f"{base}/camera",
                {
                    "orbit": {
                        "azimuth": 155.0,
                        "elevation": -42.0,
                        "distance": 2.8,
                        "lookat": [-3.2, 2.54, 0.92],
                    }
                },
            )
            self.assertTrue(moved_resp["ok"])
            self.assertEqual(moved_resp["mode"], "free")
            _wait_cam_gen(moved_resp["camera_gen"])
            orbited = _read_cams()
            ov_diff = float(np.abs(orbited["studio_workstation"].astype(np.float32) - baseline["studio_workstation"].astype(np.float32)).mean())
            self.assertGreater(ov_diff, 3.0, f"expected free orbit to change overview view, diff={ov_diff}")
            for sensor in ("head", "left_wrist", "right_wrist"):
                s_diff = float(np.abs(orbited[sensor].astype(np.float32) - baseline[sensor].astype(np.float32)).mean())
                self.assertLess(s_diff, 1e-3, f"sensor camera {sensor} must not change under free orbit, diff={s_diff}")

            # Reset orbit restores preset overview image.
            reset_resp = _http_json(f"{base}/camera", {"reset_orbit": True})
            self.assertTrue(reset_resp["ok"])
            self.assertEqual(reset_resp["mode"], "preset")
            _wait_cam_gen(reset_resp["camera_gen"])
            restored = _read_cams()
            res_diff = float(np.abs(restored["studio_workstation"].astype(np.float32) - baseline["studio_workstation"].astype(np.float32)).mean())
            self.assertLess(res_diff, 1e-3, f"reset_orbit must restore preset overview pixels, diff={res_diff}")

            # Zero-delta default_orbit parity: posting default_orbit yields visually identical view.
            default_resp = _http_json(f"{base}/camera", {"orbit": cam_get["default_orbit"]})
            self.assertTrue(default_resp["ok"])
            self.assertEqual(default_resp["mode"], "free")
            _wait_cam_gen(default_resp["camera_gen"])
            at_default = _read_cams()
            def_diff = float(np.abs(at_default["studio_workstation"].astype(np.float32) - baseline["studio_workstation"].astype(np.float32)).mean())
            self.assertLess(def_diff, 1.0, f"default_orbit must match preset view, diff={def_diff}")

            # /status must not block behind 4-camera rendering (render runs outside self._lock).
            status_samples_ms = []
            for _ in range(6):
                t0 = time.perf_counter()
                st_r = _http_json(f"{base}/status")
                status_samples_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertIn("phase", st_r)
                time.sleep(0.03)
            self.assertLess(
                sum(status_samples_ms) / len(status_samples_ms),
                80.0,
                f"/status blocked during rendering: {status_samples_ms}",
            )

            # While paused, emitted FlatBuffers TAG_TIME frames stay byte-identical instead of advancing synthetically.
            sock_t = socket.create_connection(("127.0.0.1", srv.data_port), timeout=5)
            try:
                sock_t.settimeout(5.0)
                seen_time_frames: list[bytes] = []
                for _ in range(30):
                    hdr = _recv_exact(sock_t, DSIM_HEADER_STRUCT.size)
                    _, tag, meta_len, blob_len = DSIM_HEADER_STRUCT.unpack(hdr)
                    meta = _recv_exact(sock_t, meta_len)
                    _recv_exact(sock_t, blob_len)
                    if tag == TAG_TIME:
                        seen_time_frames.append(meta)
                        if len(seen_time_frames) >= 3:
                            break
                self.assertGreaterEqual(len(seen_time_frames), 2)
                self.assertGreater(len(seen_time_frames[0]), 0)
                self.assertEqual(len(set(seen_time_frames)), 1, "paused TAG_TIME payload must stay frozen")
            finally:
                sock_t.close()
        finally:
            srv.stop()


class OrbitMathPureTests(unittest.TestCase):
    """Pure-Python orbit helper tests that run in CI without mujoco or cv2."""

    def test_orbit_from_pos_lookat_and_payload_validation(self):
        orb = _orbit_from_pos_lookat((1.0, 0.0, 2.0), (0.0, 0.0, 1.0))
        self.assertAlmostEqual(orb["distance"], 2.0 ** 0.5, places=3)
        self.assertAlmostEqual(orb["elevation"], -45.0, places=3)
        self.assertEqual(orb["lookat"], [0.0, 0.0, 1.0])

        validated = _validate_orbit_payload(
            {"azimuth": 420.0, "elevation": -89.0, "distance": 0.15, "lookat": [0, 1, -2.5]}
        )
        self.assertEqual(validated["azimuth"], 420.0)
        self.assertEqual(validated["elevation"], -89.0)
        self.assertEqual(validated["distance"], 0.15)
        self.assertEqual(validated["lookat"], [0.0, 1.0, -2.5])

        for bad in (
            None,
            {"azimuth": 0.0, "elevation": -10.0, "distance": 1.0},
            {"azimuth": True, "elevation": -10.0, "distance": 1.0, "lookat": [0, 0, 0]},
            {"azimuth": float("nan"), "elevation": -10.0, "distance": 1.0, "lookat": [0, 0, 0]},
            {"azimuth": 0.0, "elevation": -89.1, "distance": 1.0, "lookat": [0, 0, 0]},
            {"azimuth": 0.0, "elevation": 90.0, "distance": 1.0, "lookat": [0, 0, 0]},
            {"azimuth": 0.0, "elevation": 0.0, "distance": 0.14, "lookat": [0, 0, 0]},
            {"azimuth": 0.0, "elevation": 0.0, "distance": 50.1, "lookat": [0, 0, 0]},
            {"azimuth": 0.0, "elevation": 0.0, "distance": 2.0, "lookat": [0, 0]},
            {"azimuth": 0.0, "elevation": 0.0, "distance": 2.0, "lookat": [20000, 0, 0]},
        ):
            with self.assertRaises(ValueError):
                _validate_orbit_payload(bad)

    def test_headless_linux_mujoco_gl_auto_fallback(self):
        # Headless Linux with EGL present -> egl
        env1: dict[str, str] = {}
        self.assertEqual(
            _configure_headless_mujoco_gl(env1, platform="linux", find_library=lambda name: "libEGL.so.1" if name == "EGL" else None),
            "egl",
        )
        self.assertEqual(env1["MUJOCO_GL"], "egl")

        # Headless Linux without EGL but with OSMesa -> osmesa
        env2: dict[str, str] = {}
        self.assertEqual(
            _configure_headless_mujoco_gl(env2, platform="linux", find_library=lambda name: "libOSMesa.so.8" if name == "OSMesa" else None),
            "osmesa",
        )
        self.assertEqual(env2["MUJOCO_GL"], "osmesa")

        # Explicit MUJOCO_GL preserved
        env3 = {"MUJOCO_GL": "glfw"}
        self.assertIsNone(
            _configure_headless_mujoco_gl(env3, platform="linux", find_library=lambda _: "libEGL.so.1")
        )
        self.assertEqual(env3["MUJOCO_GL"], "glfw")

        # DISPLAY or WAYLAND_DISPLAY set -> untouched
        for disp_env in ({"DISPLAY": ":0"}, {"WAYLAND_DISPLAY": "wayland-0"}):
            self.assertIsNone(
                _configure_headless_mujoco_gl(disp_env, platform="linux", find_library=lambda _: "libEGL.so.1")
            )
            self.assertNotIn("MUJOCO_GL", disp_env)

        # Non-Linux platforms untouched
        for plat in ("win32", "darwin"):
            env_other: dict[str, str] = {}
            self.assertIsNone(
                _configure_headless_mujoco_gl(env_other, platform=plat, find_library=lambda _: "libEGL.so.1")
            )
            self.assertNotIn("MUJOCO_GL", env_other)

    def test_start_fails_fast_when_render_thread_crashes(self):
        import threading

        class _FakeCrashServer(DsimMujocoServer):
            def __init__(self):
                self.host = "127.0.0.1"
                self.requested_control_port = 0
                self.requested_data_port = 0
                self.control_port = 0
                self.data_port = 0
                self._stop_event = threading.Event()
                self._render_ready = threading.Event()
                self._render_error = None
                self._clients_lock = threading.Lock()
                self._clients = []
                self._data_sock = None
                self._http_server = None
                self._threads = []

            def _make_handler(self):
                from http.server import BaseHTTPRequestHandler

                class _NoopHandler(BaseHTTPRequestHandler):
                    def log_message(self, fmt, *args):
                        return

                return _NoopHandler

            def _accept_loop(self):
                self._stop_event.wait(2.0)

            def _sim_render_loop(self):
                self._render_error = RuntimeError("simulated GLFW missing DISPLAY")
                self._stop_event.set()
                self._render_ready.set()

        srv = _FakeCrashServer()
        t0 = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "simulated GLFW missing DISPLAY"):
            srv.start(wait_ready_timeout=2.0)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertIsNone(srv._http_server)
        self.assertIsNone(srv._data_sock)
        self.assertEqual(srv._threads, [])

    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_parent_watchdog_stdin_exits_cleanly_on_eof(self):
        from pathlib import Path
        import subprocess
        import sys

        script = Path(__file__).resolve().parent / "dsim_mujoco_server.py"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(script),
                "--host",
                "127.0.0.1",
                "--control-port",
                "0",
                "--data-port",
                "0",
                "--width",
                "80",
                "--height",
                "60",
                "--hz",
                "10",
                "--parent-watchdog-stdin",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            assert proc.stdout is not None and proc.stdin is not None
            ready_line = ""
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                if "DSIM server ready" in line:
                    ready_line = line
                    break
            self.assertIn("DSIM server ready", ready_line)
            proc.stdin.close()
            rc = proc.wait(timeout=8.0)
            self.assertEqual(rc, 0)
            stderr_out = proc.stderr.read() if proc.stderr is not None else ""
            self.assertNotIn("_enter_buffered_busy", stderr_out)
            self.assertNotIn("Fatal Python error", stderr_out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None and not pipe.closed:
                    pipe.close()

    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_p1_8_ijcm_frame_id_and_wall_sim_epoch_fencing(self):
        from dsim_mujoco_server import decode_wire_joint_command
        from dsim_nexus_server import encode_wire_joint_command

        payload = encode_wire_joint_command(
            time.time_ns(),
            "epoch:3",
            ["j0", "j1"],
            [0.1, 0.2],
        )
        decoded = decode_wire_joint_command(payload)
        self.assertEqual(decoded["frame_id"], "epoch:3")

        srv = DsimMujocoServer(profile_id="unitree_g1_23dof_dex1", width=80, height=60, publish_hz=10.0)
        srv._last_time_ns = 2_000_000_000
        old_wall = time.time_ns()
        time.sleep(0.002)
        srv._set_epoch_fence_locked()
        self.assertTrue(srv._is_stale_ts_locked(old_wall))
        self.assertFalse(srv._is_stale_ts_locked(time.time_ns() + 1_000_000))
        self.assertTrue(srv._is_stale_ts_locked(1_500_000_000))
        self.assertFalse(srv._is_stale_ts_locked(2_500_000_000))

    @unittest.skipUnless(mujoco is not None, "mujoco not installed")
    def test_p0_0_grip_rising_edge_zero_delta_no_forward_lunge(self):
        srv = DsimMujocoServer(
            host="127.0.0.1",
            control_port=0,
            data_port=0,
            width=80,
            height=60,
            publish_hz=20.0,
            scene_id="workshop-four-stations-realistic",
            camera="studio_workstation",
        )
        srv.start()
        try:
            base = f"http://127.0.0.1:{srv.control_port}"
            _http_json(f"{base}/control", {"version": 1, "id": 1, "action": "reset"})
            time.sleep(0.15)
            _http_json(f"{base}/control", {"version": 1, "id": 2, "action": "record"})

            left_site = srv._left_grasp_site_id if srv._contact_grasp_mode else srv._left_site_id
            right_site = srv._right_site_id
            left_acts = [srv._act_id[n] for n in srv._left_arm_joints if n in srv._act_id]
            right_acts = [srv._act_id[n] for n in srv._right_arm_joints if n in srv._act_id]
            ctrl_l_home = srv.data.ctrl[left_acts].copy()
            ctrl_r_home = srv.data.ctrl[right_acts].copy()

            def _drain(s: socket.socket) -> None:
                s.setblocking(False)
                try:
                    while True:
                        chunk = s.recv(65536)
                        if not chunk:
                            break
                except (BlockingIOError, InterruptedError):
                    pass
                except OSError:
                    pass
                finally:
                    s.setblocking(True)
                    s.settimeout(5)

            sock = socket.create_connection(("127.0.0.1", srv.data_port), timeout=5)
            sock2 = None
            try:
                # 1) Immediate post-reset rising edge at delta=0: arm ctrl MUST not move at all.
                for _ in range(4):
                    meta = json.dumps(
                        {
                            "timestamp_ns": time.time_ns(),
                            "vr_pose": {
                                "left_xyz": [0.30, 0.20, 1.00],
                                "left_gripper": 0.0,
                                "left_grip_held": True,
                                "right_xyz": [0.30, -0.20, 1.00],
                                "right_gripper": 0.0,
                                "right_grip_held": True,
                            },
                        }
                    ).encode("utf-8")
                    sock.sendall(pack_dsim_frame(TAG_VR_POSE, meta))
                    _drain(sock)
                    time.sleep(0.05)
                    self.assertLessEqual(
                        float(np.max(np.abs(srv.data.ctrl[left_acts] - ctrl_l_home))),
                        1e-12,
                        "left arm ctrl changed on zero-delta Grip rising edge immediately after reset",
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(srv.data.ctrl[right_acts] - ctrl_r_home))),
                        1e-12,
                        "right arm ctrl changed on zero-delta Grip rising edge immediately after reset",
                    )

                # Wait for passive spring-damper gravity sag around home stance to settle.
                # Note: MuJoCo's non-contact home stance settles ~3.4 cm vertically under gravity
                # even with zero VR packets; release Grip and close sock so the 20 Hz stream
                # does not reset a stalled consumer socket during settling.
                rel_meta = json.dumps(
                    {
                        "timestamp_ns": time.time_ns(),
                        "vr_pose": {
                            "left_xyz": [0.30, 0.20, 1.00],
                            "left_gripper": 0.0,
                            "left_grip_held": False,
                            "right_xyz": [0.30, -0.20, 1.00],
                            "right_gripper": 0.0,
                            "right_grip_held": False,
                        },
                    }
                ).encode("utf-8")
                sock.sendall(pack_dsim_frame(TAG_VR_POSE, rel_meta))
                sock.close()
                sock = None

                prev_l = srv.data.site_xpos[left_site].copy()
                prev_tick = srv._sim_tick
                stable_ticks = 0
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline and stable_ticks < 3:
                    time.sleep(0.05)
                    if srv._sim_tick == prev_tick:
                        continue
                    prev_tick = srv._sim_tick
                    cur_l = srv.data.site_xpos[left_site].copy()
                    if float(np.linalg.norm(cur_l - prev_l)) < 0.001:
                        stable_ticks += 1
                    else:
                        stable_ticks = 0
                    prev_l = cur_l

                ctrl_l_settled = srv.data.ctrl[left_acts].copy()
                ctrl_r_settled = srv.data.ctrl[right_acts].copy()
                l0 = srv.data.site_xpos[left_site].copy()
                r0 = srv.data.site_xpos[right_site].copy()
                max_l_disp = 0.0
                max_r_disp = 0.0
                sock2 = socket.create_connection(("127.0.0.1", srv.data_port), timeout=5)
                # 2) Stream 12 ticks with BOTH grips held at constant neutral XYZ (delta=0).
                for _ in range(12):
                    meta = json.dumps(
                        {
                            "timestamp_ns": time.time_ns(),
                            "vr_pose": {
                                "left_xyz": [0.30, 0.20, 1.00],
                                "left_gripper": 0.0,
                                "left_grip_held": True,
                                "right_xyz": [0.30, -0.20, 1.00],
                                "right_gripper": 0.0,
                                "right_grip_held": True,
                            },
                        }
                    ).encode("utf-8")
                    sock2.sendall(pack_dsim_frame(TAG_VR_POSE, meta))
                    _drain(sock2)
                    time.sleep(0.05)
                    self.assertLessEqual(
                        float(np.max(np.abs(srv.data.ctrl[left_acts] - ctrl_l_settled))),
                        1e-12,
                        "left arm ctrl changed on settled zero-delta Grip",
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(srv.data.ctrl[right_acts] - ctrl_r_settled))),
                        1e-12,
                        "right arm ctrl changed on settled zero-delta Grip",
                    )
                    l_disp = float(np.linalg.norm(srv.data.site_xpos[left_site] - l0))
                    r_disp = float(np.linalg.norm(srv.data.site_xpos[right_site] - r0))
                    max_l_disp = max(max_l_disp, l_disp)
                    max_r_disp = max(max_r_disp, r_disp)

                self.assertLessEqual(
                    max_l_disp, 0.005, f"left wrist lunged {max_l_disp:.4f}m on zero-delta Grip"
                )
                self.assertLessEqual(
                    max_r_disp, 0.005, f"right wrist lunged {max_r_disp:.4f}m on zero-delta Grip"
                )

                # Now apply a real relative hand delta and confirm wrist follows (> 15 mm).
                for _ in range(10):
                    move_meta = json.dumps(
                        {
                            "timestamp_ns": time.time_ns(),
                            "vr_pose": {
                                "left_xyz": [0.38, 0.16, 0.97],
                                "left_gripper": 0.0,
                                "left_grip_held": True,
                                "right_xyz": [0.30, -0.20, 1.00],
                                "right_gripper": 0.0,
                                "right_grip_held": True,
                            },
                        }
                    ).encode("utf-8")
                    sock2.sendall(pack_dsim_frame(TAG_VR_POSE, move_meta))
                    _drain(sock2)
                    time.sleep(0.05)
                moved_l_disp = float(np.linalg.norm(srv.data.site_xpos[left_site] - l0))
                self.assertGreater(
                    moved_l_disp, 0.015, f"left wrist failed to track relative delta: {moved_l_disp:.4f}m"
                )
            finally:
                if sock is not None:
                    sock.close()
                if sock2 is not None:
                    sock2.close()
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
