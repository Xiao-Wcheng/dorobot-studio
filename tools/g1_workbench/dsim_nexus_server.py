"""Standalone DoRobot Native Rust Nexus Physics + wgpu Renderer server exposing SimControlV1 + DSIM.

Exposes the exact same HTTP/1.1 SimControlV1 control plane and TCP DSIM FlatBuffers data plane as
`dsim_mujoco_server.py`, so an unmodified client such as `web_vr_sim.exe` can swap between MuJoCo 3.3.7
and DoRobot Native Nexus Physics without changing a single line of client or protocol code.

Note on process/thread affinity:
- On Windows, `render_nexus.py` spawns a renderer worker via `multiprocessing.spawn`, so this module
  must always be executed from a real `.py` file guarded by `if __name__ == "__main__":`.
- `Simulation` (Rust `NexusPhysics` + `wgpu` renderer) is created, stepped, rendered, and closed
  exclusively inside the dedicated `_sim_render_loop` thread.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np

WORKBENCH_DIR = Path(__file__).resolve().parent
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

from dsim_mujoco_server import (  # noqa: E402
    CONTROL_PROTOCOL_VERSION,
    DEFAULT_JOINT_NAMES,
    DSIM_HEADER_STRUCT,
    DSIM_MAGIC,
    FINGER_CLOSE_POS,
    FINGER_LINK_NAMES,
    FINGER_OPEN_POS,
    IMAGE_ENCODING_RGB8,
    SimControlV1Machine,
    TAG_IMAGE,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    TAG_VR_POSE,
    _recv_exact,
    _is_allowed_control_host,
    _is_allowed_control_origin,
    _is_json_content_type,
    _parse_epoch_from_frame_id,
    decode_wire_joint_command,
    encode_wire_image_meta,
    encode_wire_joint_command,
    encode_wire_joint_state,
    encode_wire_time,
    pack_dsim_frame,
)
from environment_catalog import load_environment  # noqa: E402
from grasp_task import (  # noqa: E402
    FIXED_CONTROLLER_TARGETS,
    GRASP_TCP_LOCAL,
    READY_ARM_YAW_MINUS90,
    ROTATION_YAW_MINUS90,
)
from nexus_model import home_position  # noqa: E402
from simulation import Simulation  # noqa: E402

DEFAULT_SCENE_ID = "g1-nearbench-blocks"
DEFAULT_CAMERA = "overview"
AVAILABLE_CAMERAS = ("overview", "head", "left_wrist", "right_wrist")
TABLE_TOP_Z = 0.715
Z_OFFSET = (TABLE_TOP_Z + 0.03) - 0.85  # -0.105, identical to dsim_mujoco_server.py
DEFAULT_TARGET_WORLD = np.array([0.30, 0.16, 0.7155], dtype=np.float64)
ARM_PARTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
LEFT_ARM_NAMES = [f"left_{part}_joint" for part in ARM_PARTS]
RIGHT_ARM_NAMES = [f"right_{part}_joint" for part in ARM_PARTS]


def robot_to_world_xyz(xyz: Any) -> np.ndarray:
    """Convert VR robot-frame target coordinates to Nexus world coordinates (matches MuJoCo)."""
    rx, ry, rz = float(xyz[0]), float(xyz[1]), float(xyz[2])
    wx = max(0.18, min(0.42, rx))
    wy = max(0.06, min(0.34, ry))
    wz = max(0.735, min(0.96, rz + Z_OFFSET))
    return np.array([wx, wy, wz], dtype=np.float64)


def world_to_robot_xyz(wxyz: np.ndarray) -> list[float]:
    return [round(float(wxyz[0]), 4), round(float(wxyz[1]), 4), round(float(wxyz[2]) - Z_OFFSET, 4)]


def grip_to_finger_pos(grip: float) -> float:
    g = float(np.clip(grip, 0.0, 1.0))
    return FINGER_OPEN_POS * (1.0 - g) + FINGER_CLOSE_POS * g


def finger_pos_to_grip(raw: float) -> float:
    span = FINGER_OPEN_POS - FINGER_CLOSE_POS
    return float(np.clip((FINGER_OPEN_POS - float(raw)) / span, 0.0, 1.0))


def build_joint_vectors(
    sim_names: list[str],
    sim_positions: np.ndarray,
    sim_velocities: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Project Nexus joint state arrays onto the canonical 25-element DSIM joint vector."""
    name_to_idx = {n: i for i, n in enumerate(sim_names)}
    positions: list[float] = []
    velocities: list[float] = []
    for name in DEFAULT_JOINT_NAMES:
        if name == "left_dex1_gripper":
            idx = name_to_idx.get("left_dex1_finger_joint_1")
            positions.append(finger_pos_to_grip(float(sim_positions[idx])) if idx is not None else 0.0)
            velocities.append(0.0)
        elif name == "right_dex1_gripper":
            idx = name_to_idx.get("right_dex1_finger_joint_1")
            positions.append(finger_pos_to_grip(float(sim_positions[idx])) if idx is not None else 0.0)
            velocities.append(0.0)
        else:
            jkey = name if name in name_to_idx else f"{name}_joint"
            idx = name_to_idx.get(jkey)
            if idx is not None:
                positions.append(float(sim_positions[idx]))
                velocities.append(float(sim_velocities[idx]))
            else:
                positions.append(0.0)
                velocities.append(0.0)
    return positions, velocities


class DsimNexusServer:
    """Coupled Unitree G1 + Studio nearbench Native Rust Nexus + SimControlV1 HTTP + DSIM TCP server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        control_port: int = 18550,
        data_port: int = 18551,
        width: int = 640,
        height: int = 480,
        profile_id: str = "unitree_g1_23dof_dex1",
        publish_hz: float = 20.0,
        scene_id: str = DEFAULT_SCENE_ID,
        camera: str = DEFAULT_CAMERA,
        stream_cameras: list[str] | None = None,
        robot_initial_pose: dict[str, list[float]] | None = None,
    ) -> None:
        self.host = host
        self.requested_control_port = int(control_port)
        self.requested_data_port = int(data_port)
        self.robot_initial_pose = (
            dict(robot_initial_pose)
            if robot_initial_pose is not None
            else {"position": [0.0, 0.0, 0.0], "rpy_rad": [0.0, 0.0, 0.0]}
        )
        self.width = int(width)
        self.height = int(height)
        self.profile_id = profile_id
        self.scene_id = scene_id
        self.frame_period_s = max(0.02, 1.0 / max(1.0, float(publish_hz)))
        self._available_cameras = list(AVAILABLE_CAMERAS)
        self._active_camera = camera if camera in self._available_cameras else DEFAULT_CAMERA
        self._stream_cameras = [c.strip() for c in stream_cameras if c.strip()] if stream_cameras else None
        self._joint_names = list(DEFAULT_JOINT_NAMES)
        self._target_world = DEFAULT_TARGET_WORLD.copy()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None
        self._clients_lock = threading.Lock()
        self._clients: list[socket.socket] = []

        # Control-plane state (authoritative SimControlV1Machine)
        self._ctrl_caps = {
            "reset": True,
            "pause_step": True,
            "record_episode": True,
            "export_lerobot_v3": False,
            "remote_host": True,
            "estop": True,
        }
        self._ctrl = SimControlV1Machine(
            self._ctrl_caps,
            initial_phase="starting",
            initial_message=f"Initializing Nexus ({scene_id})",
        )
        self._phase = "starting"
        self._message = self._ctrl.snapshot["message"]
        self._ack = 0
        self._control_epoch = 1
        self._reset_id = 0
        self._sim_tick = 0
        self._paused = False
        self._estop_latched = False
        self._recorded_frames = 0
        self._saved_episodes = 0
        self._task_success: bool | None = False
        self._prev_left_grip_held = False

        # Telemetry mirrored for /health
        self._scene_title = scene_id
        self._sim_time = 0.0
        self._block_xyz = np.array([0.30, 0.20, 0.74], dtype=np.float64)
        self._initial_block_z = 0.74
        self._contact_fingers: list[str] = []
        self._bilateral_contact = False
        self._ever_bilateral_contact = False
        self._lift_m = 0.0
        self._max_lift_m = 0.0
        self._lift_verified = False
        self._target_dist_m = 0.04
        self._renderer_label = "nexus-wgpu"
        self._physics_label = "nexus-rust"

        # Command queue
        self._pending_vr_pose: dict[str, Any] | None = None
        self._pending_vr_pose_at: float = 0.0
        self._pending_joint_cmd: dict[str, float] | None = None
        self._epoch_fence_ts_ns: int = 0
        self._epoch_fence_wall_ns: int = 0
        self._reset_pending = False
        self._manual_steps_pending = 0
        self._commands_received = 0
        self._frames_published = 0
        self._last_time_ns = 0

        self._data_sock: socket.socket | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self.control_port = 0
        self.data_port = 0

    def _set_epoch_fence_locked(self) -> None:
        self._epoch_fence_ts_ns = self._last_time_ns
        self._epoch_fence_wall_ns = time.time_ns()

    def _is_stale_ts_locked(self, ts_ns: int) -> bool:
        if ts_ns <= 0:
            return False
        if ts_ns >= 10**15:
            return self._epoch_fence_wall_ns > 0 and ts_ns <= self._epoch_fence_wall_ns
        return self._epoch_fence_ts_ns > 0 and ts_ns <= self._epoch_fence_ts_ns

    def _sync_ctrl_fields_locked(self) -> None:
        snap = self._ctrl.snapshot
        self._phase = str(snap["phase"])
        self._message = str(snap["message"])
        self._ack = int(snap["ack"])
        self._control_epoch = int(snap["control_epoch"])
        self._reset_id = int(snap["reset_id"])
        self._paused = bool(snap["paused"])
        self._estop_latched = bool(snap["estop_latched"])
        self._saved_episodes = int(snap["saved_episodes"])

    def _snapshot_locked(self) -> dict[str, Any]:
        snap = self._ctrl.snapshot
        snap["sim_tick"] = self._sim_tick
        snap["recorded_frames"] = self._recorded_frames
        snap["task_success"] = self._task_success
        return dict(snap)

    def capabilities(self) -> dict[str, Any]:
        return {
            "protocol_version": CONTROL_PROTOCOL_VERSION,
            "backend_id": "nexus-g1-studio",
            "robot_id": self.profile_id,
            "joint_names": self._joint_names,
            "cameras": [
                {
                    "name": cname,
                    "tag_name": "isaac.Image",
                    "width": self.width,
                    "height": self.height,
                    "encoding": "rgb8",
                }
                for cname in self._available_cameras
            ],
            "transports": ["tcp-framed"],
            "capabilities": dict(self._ctrl_caps),
            "data_port": self.data_port,
        }

    def handle_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._ctrl.snapshot["sim_tick"] = self._sim_tick
            self._ctrl.snapshot["recorded_frames"] = self._recorded_frames
            self._ctrl.snapshot["task_success"] = self._task_success
            resp = self._ctrl.handle_command(payload)
            if resp.get("ok"):
                action = str(payload.get("action") or "").strip().lower()
                if action == "reset":
                    self._reset_pending = True
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._set_epoch_fence_locked()
                    self._recorded_frames = 0
                    self._task_success = False
                    self._prev_left_grip_held = False
                elif action == "step":
                    steps = int(payload.get("steps", 1))
                    self._manual_steps_pending += steps
                    self._sim_tick += steps
                elif action == "record":
                    self._recorded_frames = 0
                    self._task_success = None
                elif action == "discard":
                    self._recorded_frames = 0
                    self._task_success = None
                elif action in ("estop", "stop"):
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._set_epoch_fence_locked()
                    self._prev_left_grip_held = False
                elif action == "rearm":
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._set_epoch_fence_locked()
            self._sync_ctrl_fields_locked()
            resp["snapshot"] = self._snapshot_locked()
        return resp

    def _broadcast(self, payload: bytes) -> None:
        with self._clients_lock:
            alive: list[socket.socket] = []
            for conn in self._clients:
                try:
                    conn.sendall(payload)
                    alive.append(conn)
                except OSError:
                    try:
                        conn.close()
                    except OSError:
                        pass
            self._clients = alive

    def _client_reader_loop(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(0.5)
            while not self._stop_event.is_set():
                try:
                    hdr = _recv_exact(conn, DSIM_HEADER_STRUCT.size)
                except socket.timeout:
                    continue
                except EOFError:
                    break
                magic, tag, meta_len, blob_len = DSIM_HEADER_STRUCT.unpack(hdr)
                if magic != DSIM_MAGIC or meta_len > 16 * 1024 * 1024 or blob_len > 64 * 1024 * 1024:
                    break
                meta = _recv_exact(conn, meta_len) if meta_len else b""
                if blob_len:
                    _ = _recv_exact(conn, blob_len)
                if tag == TAG_JOINT_COMMAND and meta:
                    try:
                        cmd = decode_wire_joint_command(meta)
                    except ValueError:
                        continue
                    names = cmd["names"] or self._joint_names[: len(cmd["position"])]
                    if len(names) != len(cmd["position"]):
                        continue
                    with self._lock:
                        cmd_epoch = _parse_epoch_from_frame_id(cmd.get("frame_id", ""))
                        ts_ns = int(cmd.get("timestamp_ns", 0))
                        stale_epoch = cmd_epoch is not None and cmd_epoch < self._control_epoch
                        stale_ts = self._is_stale_ts_locked(ts_ns)
                        if (
                            not self._estop_latched
                            and self._phase in ("ready", "recording", "running")
                            and not stale_epoch
                            and not stale_ts
                        ):
                            self._commands_received += 1
                            self._pending_joint_cmd = {
                                str(k): float(v)
                                for k, v in zip(names, cmd["position"])
                            }
                elif tag == TAG_VR_POSE and meta:
                    try:
                        msg = json.loads(meta.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(msg, dict) and isinstance(msg.get("vr_pose"), dict):
                        with self._lock:
                            raw_ep = msg.get("control_epoch")
                            stale_epoch = type(raw_ep) is int and raw_ep < self._control_epoch
                            raw_ts = msg.get("timestamp_ns")
                            ts_ns = int(raw_ts) if type(raw_ts) is int else 0
                            stale_ts = self._is_stale_ts_locked(ts_ns)
                            if (
                                not self._estop_latched
                                and self._phase in ("ready", "recording", "running")
                                and not stale_epoch
                                and not stale_ts
                            ):
                                self._commands_received += 1
                                self._pending_vr_pose = dict(msg["vr_pose"])
                                self._pending_vr_pose_at = time.monotonic()
        except OSError:
            pass
        finally:
            with self._clients_lock:
                self._clients = [c for c in self._clients if c is not conn]
            try:
                conn.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        assert self._data_sock is not None
        self._data_sock.settimeout(0.2)
        while not self._stop_event.is_set():
            try:
                conn, _ = self._data_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._clients_lock:
                self._clients.append(conn)
            t = threading.Thread(
                target=self._client_reader_loop, args=(conn,), name="dsim-nexus-rx", daemon=True
            )
            t.start()

    def _configure_home(
        self,
        sim: Simulation,
        left_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        joints = {name: home_position(name) for name in sim.names}
        joints.update(left_dex1_finger_joint_1=FINGER_OPEN_POS, left_dex1_finger_joint_2=FINGER_OPEN_POS)
        joints.update(READY_ARM_YAW_MINUS90)
        sim.reset(joint_positions=joints)
        sim.fixed_task_targets = dict(FIXED_CONTROLLER_TARGETS)
        sim.command(sim.fixed_task_targets)
        # Match close-up front-left 3/4 nearbench framing used in MuJoCo (full G1 head visible).
        sim.camera.lookat = np.array([0.16, 0.16, 0.86], dtype=float)
        sim.camera.distance = 1.65
        sim.camera.azimuth = 135.0
        sim.camera.elevation = -18.0
        desired = sim.physics.positions[left_indices].copy()
        integral = np.zeros(len(LEFT_ARM_NAMES), dtype=np.float64)
        solution = dict(zip(LEFT_ARM_NAMES, desired.tolist()))
        return desired, integral, solution

    def _update_contact_metrics(
        self,
        sim: Simulation,
        prev_block_xyz: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, list[str], bool, float, float, float]:
        objs = sim.physics.world_from_objects
        bpos = np.asarray(objs["block"][:3, 3], dtype=np.float64)
        target = objs.get("placement-target")
        if target is not None:
            target_xy = np.asarray(target[:2, 3], dtype=np.float64)
        else:
            target_xy = self._target_world[:2]
        xy_dist = float(np.linalg.norm(bpos[:2] - target_xy))
        bspeed = float(np.linalg.norm(bpos - prev_block_xyz) / dt) if dt > 1e-6 else 0.0

        fingers: set[str] = set()
        if sim.sequence > 0:
            try:
                contacts = sim.physics.diagnostic_contacts()
                if contacts.get("available") is True and contacts.get("sample_valid") is not False:
                    for c in contacts.get("normal_contacts", []):
                        if (
                            c.get("other_object_id") == "block"
                            and float(c.get("normal_impulse", 0.0)) > 1e-8
                            and c.get("link") in FINGER_LINK_NAMES
                        ):
                            fingers.add(str(c["link"]))
            except Exception:
                pass
        finger_list = sorted(fingers)
        bilateral = len(finger_list) == 2
        lift_m = float(bpos[2] - self._initial_block_z)
        return bpos, finger_list, bilateral, lift_m, min(xy_dist, 99.0), bspeed

    def _sim_render_loop(self) -> None:
        sim: Simulation | None = None
        try:
            env = load_environment(self.scene_id)
            sim = Simulation(render=True, environment=env)
            left_indices = np.asarray([sim.names.index(n) for n in LEFT_ARM_NAMES], dtype=int)
            desired, integral, last_solution = self._configure_home(sim, left_indices)
            last_gripper_pos = FINGER_OPEN_POS
            last_target_world: np.ndarray | None = None

            marker = sim.physics.world_from_objects.get("placement-target")
            if marker is not None:
                self._target_world = np.array([float(marker[0, 3]), float(marker[1, 3]), 0.7155], dtype=np.float64)
            init_block = np.asarray(sim.physics.world_from_objects["block"][:3, 3], dtype=np.float64)
            prev_block = init_block.copy()

            rinfo = sim.renderer.info() if sim.renderer is not None else {}
            with self._lock:
                self._scene_title = str(env.get("title", {}).get("zh-CN") or self.scene_id)
                self._renderer_label = str(rinfo.get("backend") or "nexus-wgpu")
                self._physics_label = str(sim.physics.identity.get("engine") or "nexus-rust")
                self._block_xyz = init_block.copy()
                self._initial_block_z = float(init_block[2])
                self._target_dist_m = float(np.linalg.norm(init_block[:2] - self._target_world[:2]))
                self._ctrl.snapshot["phase"] = "ready"
                self._ctrl.snapshot["message"] = f"Nexus ready ({self.scene_id})"
                self._ctrl.snapshot["robot_initial_pose"] = dict(self.robot_initial_pose)
                self._sync_ctrl_fields_locked()
            self._ready_event.set()

            dt_sub = 0.02
            substeps_per_frame = 2  # 0.04 s sim time per frame
            next_tick = time.monotonic()

            while not self._stop_event.is_set():
                with self._lock:
                    should_step = (not self._paused) or (self._manual_steps_pending > 0) or self._reset_pending
                    if self._manual_steps_pending > 0:
                        self._manual_steps_pending -= 1
                    do_reset = self._reset_pending
                    if do_reset:
                        self._reset_pending = False
                    vr_pose = dict(self._pending_vr_pose) if self._pending_vr_pose is not None else None
                    vr_pose_stale = vr_pose is not None and (time.monotonic() - self._pending_vr_pose_at) > 0.5
                    joint_cmd = dict(self._pending_joint_cmd) if self._pending_joint_cmd is not None else None
                    self._pending_joint_cmd = None
                    estop = self._estop_latched
                    cam_name = self._active_camera
                    phase = self._phase

                if do_reset:
                    desired, integral, last_solution = self._configure_home(sim, left_indices)
                    last_gripper_pos = FINGER_OPEN_POS
                    last_target_world = None
                    prev_block = np.asarray(sim.physics.world_from_objects["block"][:3, 3], dtype=np.float64)
                    with self._lock:
                        self._sim_tick = 0
                        self._last_time_ns = 0
                        self._sim_time = 0.0
                        self._block_xyz = prev_block.copy()
                        self._initial_block_z = float(prev_block[2])
                        self._contact_fingers = []
                        self._bilateral_contact = False
                        self._ever_bilateral_contact = False
                        self._lift_m = 0.0
                        self._max_lift_m = 0.0
                        self._lift_verified = False
                        self._task_success = False

                if should_step:
                    if estop:
                        desired = sim.physics.positions[left_indices].copy()
                        integral[:] = 0.0
                        last_target_world = None
                        sim.hold()
                    else:
                        if joint_cmd:
                            safe_cmd = {
                                k: float(v)
                                for k, v in joint_cmd.items()
                                if math.isfinite(v) and (k in sim.names or k in ("left_gripper", "right_gripper"))
                            }
                            if safe_cmd:
                                try:
                                    sim.command(safe_cmd)
                                except ValueError:
                                    pass

                        if vr_pose is not None:
                            last_gripper_pos = grip_to_finger_pos(float(vr_pose.get("left_gripper", 0.0)))
                            left_held = False if vr_pose_stale else bool(vr_pose.get("left_grip_held"))
                            if left_held:
                                target_world = robot_to_world_xyz(vr_pose.get("left_xyz", [0.30, 0.20, 0.90]))
                                if last_target_world is None or float(np.linalg.norm(target_world - last_target_world)) > 1e-4:
                                    try:
                                        sol = sim.ik_pose(
                                            "left",
                                            target_world,
                                            ROTATION_YAW_MINUS90,
                                            initial=last_solution,
                                            local_point=GRASP_TCP_LOCAL,
                                        )
                                        last_solution = sol
                                        desired = np.asarray([sol[n] for n in LEFT_ARM_NAMES], dtype=np.float64)
                                        last_target_world = target_world.copy()
                                    except ValueError:
                                        pass
                            elif self._prev_left_grip_held:
                                # Release-stop: immediately halt at measured position instead of chasing stale desired.
                                desired = sim.physics.positions[left_indices].copy()
                                integral[:] = 0.0
                                last_target_world = None
                                last_solution = dict(zip(LEFT_ARM_NAMES, desired.tolist()))
                            self._prev_left_grip_held = left_held

                        for _ in range(substeps_per_frame):
                            error = desired - sim.physics.positions[left_indices]
                            integral = np.clip(integral + 0.4 * dt_sub * error, -0.1, 0.1)
                            torques = sim.physics.gravity_torques("left", last_solution)
                            ff = np.asarray([torques[n] for n in LEFT_ARM_NAMES], dtype=np.float64) / sim.physics.kp[left_indices]
                            goal = np.clip(
                                desired + np.clip(ff, -0.2, 0.2) + integral,
                                sim.ranges[left_indices, 0],
                                sim.ranges[left_indices, 1],
                            )
                            cmd = dict(zip(LEFT_ARM_NAMES, goal.tolist()))
                            cmd["left_gripper"] = last_gripper_pos
                            cmd.update(FIXED_CONTROLLER_TARGETS)
                            sim.command(cmd)
                            sim.step(dt_sub)

                    dt_total = dt_sub * substeps_per_frame
                    bpos, finger_list, bilateral, lift_m, xy_dist, bspeed = self._update_contact_metrics(
                        sim, prev_block, dt_total
                    )
                    prev_block = bpos.copy()

                    f1 = float(sim.physics.positions[sim.names.index("left_dex1_finger_joint_1")])
                    f2 = float(sim.physics.positions[sim.names.index("left_dex1_finger_joint_2")])
                    open_gripper = min(f1, f2) > 0.015

                    with self._lock:
                        self._sim_tick += 1
                        if phase == "recording":
                            self._recorded_frames += 1
                        self._sim_time = float(sim.time)
                        self._block_xyz = bpos.copy()
                        self._contact_fingers = finger_list
                        self._bilateral_contact = bilateral
                        if bilateral:
                            self._ever_bilateral_contact = True
                        self._lift_m = lift_m
                        self._max_lift_m = max(self._max_lift_m, lift_m)
                        if bilateral and lift_m >= 0.025:
                            self._lift_verified = True
                        self._target_dist_m = xy_dist
                        self._task_success = bool(
                            self._lift_verified
                            and not finger_list
                            and xy_dist <= 0.035
                            and abs(float(bpos[2]) - self._initial_block_z) <= 0.012
                            and bspeed < 0.05
                            and open_gripper
                        )

                with self._lock:
                    if should_step:
                        sim_ns = max(self._last_time_ns + 1, int(round(sim.time * 1e9)))
                        self._last_time_ns = sim_ns
                    else:
                        sim_ns = self._last_time_ns
                img_frames: list[bytes] = []
                if self._stream_cameras:
                    for logical_cam in self._stream_cameras:
                        if logical_cam not in self._available_cameras:
                            continue
                        rgb = sim.render(logical_cam)
                        tw, th = (320, 240) if logical_cam in ("left_wrist", "right_wrist") else (self.width, self.height)
                        if rgb.shape[1] != tw or rgb.shape[0] != th:
                            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
                        blob = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
                        img_frames.append(
                            pack_dsim_frame(
                                TAG_IMAGE,
                                encode_wire_image_meta(sim_ns, logical_cam, tw, th, IMAGE_ENCODING_RGB8),
                                blob,
                            )
                        )
                else:
                    rgb = sim.render(cam_name)
                    if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                        rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
                    blob = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
                    img_frames.append(
                        pack_dsim_frame(
                            TAG_IMAGE,
                            encode_wire_image_meta(sim_ns, cam_name, self.width, self.height, IMAGE_ENCODING_RGB8),
                            blob,
                        )
                    )
                positions, velocities = build_joint_vectors(
                    sim.names, sim.physics.positions, sim.physics.velocities
                )
                time_frame = pack_dsim_frame(TAG_TIME, encode_wire_time(sim_ns))
                js_frame = pack_dsim_frame(
                    TAG_JOINT_STATE,
                    encode_wire_joint_state(sim_ns, "g1_base", self._joint_names, positions, velocities),
                )
                self._broadcast(time_frame + js_frame + b"".join(img_frames))
                with self._lock:
                    self._frames_published += 1

                next_tick += self.frame_period_s
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
                else:
                    next_tick = time.monotonic()
        except BaseException as exc:
            self._init_error = exc
            with self._lock:
                self._ctrl.snapshot["phase"] = "failed"
                self._ctrl.snapshot["message"] = f"Nexus error: {exc}"
                self._sync_ctrl_fields_locked()
            self._ready_event.set()
        finally:
            if sim is not None:
                try:
                    sim.close()
                except Exception:
                    pass

    def _make_handler(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    with server_ref._lock:
                        snap = server_ref._snapshot_locked()
                        bpos = server_ref._block_xyz.copy()
                        stats = {
                            "ok": snap["phase"] != "error",
                            "backend": "nexus-g1-studio",
                            "model_kind": "real_g1_nexus_urdf",
                            "scene_id": server_ref.scene_id,
                            "scene_title": server_ref._scene_title,
                            "camera": server_ref._active_camera,
                            "available_cameras": server_ref._available_cameras,
                            "renderer": server_ref._renderer_label,
                            "physics_engine": server_ref._physics_label,
                            "physics_mode": "contact_real",
                            "control_port": server_ref.control_port,
                            "data_port": server_ref.data_port,
                            "frames_published": server_ref._frames_published,
                            "commands_received": server_ref._commands_received,
                            "primary_object": "block",
                            "sim_time": round(float(server_ref._sim_time), 4),
                            "cube_xyz": [round(float(v), 4) for v in bpos],
                            "cube_robot_xyz": world_to_robot_xyz(bpos),
                            "grasped_by": None,
                            "bilateral_contact": server_ref._bilateral_contact,
                            "ever_bilateral_contact": server_ref._ever_bilateral_contact,
                            "contact_fingers": list(server_ref._contact_fingers),
                            "lift_m": round(float(server_ref._lift_m), 4),
                            "max_lift_m": round(float(server_ref._max_lift_m), 4),
                            "lift_verified": server_ref._lift_verified,
                            "target_world_xyz": [round(float(v), 4) for v in server_ref._target_world],
                            "target_dist_m": round(float(server_ref._target_dist_m), 4),
                            "task_success": snap["task_success"],
                        }
                    self._send_json(200 if stats["ok"] else 500, stats)
                elif path == "/capabilities":
                    self._send_json(200, server_ref.capabilities())
                elif path == "/status":
                    with server_ref._lock:
                        snap = server_ref._snapshot_locked()
                    self._send_json(200, snap)
                else:
                    self._send_json(404, {"error": f"Unknown path {path}"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                if not _is_allowed_control_host(self.headers.get("Host", ""), server_ref.host):
                    self._send_json(403, {"error": "Forbidden Host header"})
                    return
                origin = self.headers.get("Origin", "")
                if origin and not _is_allowed_control_origin(origin, server_ref.host):
                    self._send_json(403, {"error": "Forbidden cross-origin request"})
                    return
                if not _is_json_content_type(self.headers.get("Content-Type", "")):
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return
                length_raw = (self.headers.get("Content-Length") or "0").strip()
                if not length_raw.isascii() or not length_raw.isdigit():
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                length = int(length_raw)
                if length > 64 * 1024:
                    self._send_json(413, {"error": "Payload too large"})
                    return
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                if not isinstance(payload, dict):
                    self._send_json(400, {"error": "Expected JSON object"})
                    return
                if path == "/camera":
                    if "orbit" in payload or payload.get("reset_orbit") is True:
                        self._send_json(
                            501,
                            {
                                "ok": False,
                                "code": "not_supported",
                                "error": "Free-camera orbit is not supported on nexus-g1-studio",
                            },
                        )
                        return
                    cam = str(payload.get("camera") or "").strip()
                    with server_ref._lock:
                        if cam not in server_ref._available_cameras:
                            self._send_json(
                                400,
                                {
                                    "ok": False,
                                    "error": f"Unknown camera {cam!r}",
                                    "available": server_ref._available_cameras,
                                },
                            )
                            return
                        server_ref._active_camera = cam
                    self._send_json(200, {"ok": True, "camera": cam})
                    return
                if path in ("/control", "/command"):
                    self._send_json(200, server_ref.handle_control(payload))
                    return
                self._send_json(404, {"error": f"Unknown path {path}"})

        return Handler

    def start(self, ready_timeout_s: float = 45.0) -> None:
        self._data_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._data_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._data_sock.bind((self.host, self.requested_data_port))
        self._data_sock.listen(8)
        self.data_port = int(self._data_sock.getsockname()[1])

        self._http_server = ThreadingHTTPServer((self.host, self.requested_control_port), self._make_handler())
        self.control_port = int(self._http_server.server_address[1])

        sim_t = threading.Thread(target=self._sim_render_loop, name="dsim-nexus-sim", daemon=True)
        acc_t = threading.Thread(target=self._accept_loop, name="dsim-nexus-accept", daemon=True)
        http_t = threading.Thread(target=self._http_server.serve_forever, name="dsim-nexus-http", daemon=True)
        self._threads = [sim_t, acc_t, http_t]
        sim_t.start()
        if not self._ready_event.wait(timeout=ready_timeout_s):
            self.stop()
            raise TimeoutError(f"Nexus Simulation did not initialize within {ready_timeout_s:.0f}s")
        if self._init_error is not None:
            err = self._init_error
            self.stop()
            raise RuntimeError(f"Nexus Simulation failed to initialize: {err}") from err
        acc_t.start()
        http_t.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._data_sock is not None:
            try:
                self._data_sock.close()
            except OSError:
                pass
            self._data_sock = None
        with self._clients_lock:
            for conn in self._clients:
                try:
                    conn.close()
                except OSError:
                    pass
            self._clients.clear()
        for t in self._threads:
            t.join(timeout=8.0)
        self._threads.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="DoRobot Native Rust Nexus + wgpu DSIM server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=18550)
    parser.add_argument("--data-port", type=int, default=18551)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--profile", default="unitree_g1_23dof_dex1")
    parser.add_argument("--scene", default=DEFAULT_SCENE_ID)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--stream-cameras", default="", help="Comma-separated cameras to stream each tick")
    parser.add_argument("--hz", type=float, default=20.0)
    args = parser.parse_args()
    stream_cams = [c.strip() for c in args.stream_cameras.split(",") if c.strip()] or None

    srv = DsimNexusServer(
        host=args.host,
        control_port=args.control_port,
        data_port=args.data_port,
        width=args.width,
        height=args.height,
        profile_id=args.profile,
        publish_hz=args.hz,
        scene_id=args.scene,
        camera=args.camera,
        stream_cameras=stream_cams,
    )
    srv.start()
    print(
        f"DoRobot Nexus DSIM server ready | "
        f"physics={srv._physics_label} | renderer={srv._renderer_label} | "
        f"scene={srv.scene_id} | cam={srv._active_camera} | "
        f"control=http://{args.host}:{srv.control_port} | "
        f"data=tcp://{args.host}:{srv.data_port} | "
        f"{args.width}x{args.height} rgb8 @ {args.hz:.0f} Hz",
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
