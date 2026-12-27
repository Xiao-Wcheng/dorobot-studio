"""Standalone MuJoCo 3.3.7 dynamics simulator exposing SimControlV1 (HTTP) + DSIM (TCP).

By default loads DoRobot Studio's REAL assets:
- Unitree G1 + dual Dex1 parallel-jaw gripper model (`data/g1_workbench/flat_fixed.xml` + STL meshes)
- Indoor Studio environment JSON (`data/g1_workbench/scenes/workshop-four-stations-realistic.json`,
  `workshop-four-stations.json`, or `g1-nearbench-blocks.json`)

Falls back to a self-contained primitive G1 tabletop MJCF only when the gitignored Unitree STL
meshes cannot be located in this checkout or sibling checkouts.

Wire protocol matches `crates/dorobot-sim-protocol`:
- Control plane (`SimControlV1`, HTTP/1.1):
  GET /health, GET /capabilities, GET /status, POST /control, POST /command, POST /camera
- Data plane (`DSIM` 16-byte `<4sIII` framing + FlatBuffers payloads over TCP):
  Outbound: TAG_TIME (0xB1EBCEDF), TAG_JOINT_STATE (0xE2E1A077), TAG_IMAGE (0x1018C86B, rgb8)
  Inbound:  TAG_JOINT_COMMAND (0x3AD708D3, JSON metadata with `vr_pose` and/or `joint_names`/`positions`)

Note on renderer affinity:
`mujoco.Renderer` is created, used, and closed exclusively on the dedicated simulation loop thread.
"""

from __future__ import annotations

import argparse
import ctypes.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET


def _configure_headless_mujoco_gl(
    env: dict[str, str] | None = None,
    platform: str | None = None,
    find_library=None,
) -> str | None:
    """Default MUJOCO_GL on headless Linux (no DISPLAY/WAYLAND_DISPLAY) to avoid GLFW crash/hang."""
    target_env = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    if not plat.startswith("linux"):
        return None
    if (target_env.get("MUJOCO_GL") or "").strip():
        return None
    if (target_env.get("DISPLAY") or "").strip() or (target_env.get("WAYLAND_DISPLAY") or "").strip():
        return None
    lib_finder = ctypes.util.find_library if find_library is None else find_library
    if lib_finder("EGL") or (find_library is None and Path("/usr/lib/x86_64-linux-gnu/libEGL.so.1").is_file()):
        chosen = "egl"
    elif lib_finder("OSMesa"):
        chosen = "osmesa"
    else:
        chosen = "egl"
    target_env["MUJOCO_GL"] = chosen
    return chosen


_configure_headless_mujoco_gl()

try:
    import mujoco
except ImportError:
    mujoco = None  # type: ignore[assignment]
import numpy as np

CONTROL_PROTOCOL_VERSION = 1
DSIM_MAGIC = b"DSIM"
DSIM_HEADER_STRUCT = struct.Struct("<4sIII")

def fnv1a_32(name: str) -> int:
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


TAG_JOINT_STATE = 0xE2E1A077
TAG_JOINT_COMMAND = 0x3AD708D3
TAG_TIME = 0xB1EBCEDF
TAG_IMAGE = 0x1018C86B
MAX_ARM_JOINT_STEP_RAD = 0.20  # Per-tick joint slew clamp at 20 Hz (ref: g1_wrist.py safety limit).
TAG_VR_POSE = fnv1a_32("dorobot.sim.VrPose")
JOINT_COMMAND_FILE_ID = b"IJCM"

IMAGE_ENCODING_RGB8 = 1

SIM_CONTROL_VALID_PHASES = frozenset(
    {
        "starting",
        "reset_required",
        "resetting",
        "ready",
        "paused",
        "recording",
        "review",
        "saving",
        "saved",
        "training",
        "running",
        "stopping",
        "stopped",
        "completed",
        "failed",
        "estopped",
    }
)

SIM_CONTROL_ALLOWED_PHASES: dict[str, frozenset[str]] = {
    "reset": frozenset({"starting", "reset_required", "ready", "paused", "saved", "stopped"}),
    "pause": frozenset({"ready"}),
    "resume": frozenset({"paused"}),
    "step": frozenset({"paused"}),
    "record": frozenset({"ready"}),
    "finish": frozenset({"recording"}),
    "save": frozenset({"review"}),
    "discard": frozenset({"review"}),
    "estop": SIM_CONTROL_VALID_PHASES,
    "rearm": frozenset({"estopped"}),
    "stop": SIM_CONTROL_VALID_PHASES,
}


def _extract_host_only(raw_host: str) -> str:
    h = (raw_host or "").strip().lower()
    if h.startswith("["):
        return h.split("]", 1)[0] + "]"
    return h.split(":", 1)[0]


def _is_allowed_control_host(raw_host: str, bound_host: str) -> bool:
    h = _extract_host_only(raw_host)
    if not h:
        return False
    allowed = {"127.0.0.1", "localhost", "[::1]"}
    b = _extract_host_only(bound_host)
    if b and b not in ("0.0.0.0", "::"):
        allowed.add(b)
    return h in allowed


def _is_allowed_control_origin(raw_origin: str, bound_host: str) -> bool:
    from urllib.parse import urlsplit

    if not raw_origin:
        return True
    parsed = urlsplit(raw_origin.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    return _is_allowed_control_host(parsed.netloc, bound_host)


def _is_json_content_type(raw_ct: str) -> bool:
    media = (raw_ct or "").split(";", 1)[0].strip().lower()
    return media == "application/json"


def _parse_epoch_from_frame_id(frame_id: str) -> int | None:
    s = (frame_id or "").strip()
    if not s.startswith("epoch:"):
        return None
    tail = s[6:].strip()
    if tail.isascii() and tail.isdigit():
        return int(tail)
    return None


class SimControlV1Machine:
    """Deterministic SimControlV1 state machine matching `dorobot-nexus/tools/sim_bridge/sim_control.py`."""

    def __init__(
        self,
        capabilities: dict[str, bool],
        *,
        initial_phase: str = "reset_required",
        initial_message: str = "Backend ready for scene reset",
    ) -> None:
        self.capabilities = dict(capabilities)
        self.snapshot: dict[str, Any] = {
            "version": CONTROL_PROTOCOL_VERSION,
            "phase": initial_phase if initial_phase in SIM_CONTROL_VALID_PHASES else "starting",
            "message": initial_message,
            "ack": 0,
            "control_epoch": 1,
            "reset_id": 0,
            "sim_tick": 0,
            "paused": False,
            "estop_latched": False,
            "recorded_frames": 0,
            "saved_episodes": 0,
            "task_success": None,
        }

    def handle_command(self, req: dict[str, Any]) -> dict[str, Any]:
        if "version" not in req:
            return {
                "ok": False,
                "code": "unsupported_version",
                "reason": "missing required protocol version (expected 1)",
                "snapshot": dict(self.snapshot),
            }
        version = req.get("version")
        cmd_id = req.get("id")
        action = req.get("action")

        if type(version) is not int or version != CONTROL_PROTOCOL_VERSION:
            return {"ok": False, "code": "unsupported_version", "reason": f"unsupported version {version!r}", "snapshot": dict(self.snapshot)}
        if type(cmd_id) is not int or cmd_id <= self.snapshot["ack"]:
            return {
                "ok": False,
                "code": "stale_command_id",
                "reason": f"id {cmd_id!r} must exceed ack {self.snapshot['ack']}",
                "snapshot": dict(self.snapshot),
            }
        if not isinstance(action, str) or action.strip().lower() not in SIM_CONTROL_ALLOWED_PHASES:
            self.snapshot["ack"] = cmd_id
            return {"ok": False, "code": "unknown_action", "reason": f"Unsupported action: {action!r}", "snapshot": dict(self.snapshot)}
        act = action.strip().lower()

        if act in ("pause", "resume", "step") and not self.capabilities.get("pause_step", False):
            self.snapshot["ack"] = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "pause_step unsupported by backend", "snapshot": dict(self.snapshot)}
        if act in ("record", "finish") and not self.capabilities.get("record_episode", False):
            self.snapshot["ack"] = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "record_episode unsupported", "snapshot": dict(self.snapshot)}
        if act == "save" and not self.capabilities.get("export_lerobot_v3", False):
            self.snapshot["ack"] = cmd_id
            return {"ok": False, "code": "not_supported", "reason": "export_lerobot_v3 unsupported", "snapshot": dict(self.snapshot)}

        if self.snapshot["estop_latched"] and act not in ("estop", "rearm", "stop"):
            self.snapshot["ack"] = cmd_id
            return {
                "ok": False,
                "code": "invalid_phase",
                "reason": f"E-STOP latched; only rearm/estop/stop permitted (got {act!r})",
                "snapshot": dict(self.snapshot),
            }
        if self.snapshot["phase"] not in SIM_CONTROL_ALLOWED_PHASES[act]:
            self.snapshot["ack"] = cmd_id
            return {
                "ok": False,
                "code": "invalid_phase",
                "reason": f"Action {act!r} unavailable while phase={self.snapshot['phase']!r}",
                "snapshot": dict(self.snapshot),
            }

        if act == "step":
            steps = req.get("steps", 1)
            if type(steps) is not int or steps < 1 or steps > 1000:
                self.snapshot["ack"] = cmd_id
                return {"ok": False, "code": "bad_request", "reason": "steps must be 1..1000", "snapshot": dict(self.snapshot)}

        self.snapshot["ack"] = cmd_id

        if act == "estop":
            self.snapshot["estop_latched"] = True
            self.snapshot["control_epoch"] += 1
            self.snapshot["paused"] = False
            self.snapshot["phase"] = "estopped"
            self.snapshot["message"] = f"Fail-closed estop latched (control_epoch={self.snapshot['control_epoch']})"
        elif act == "rearm":
            self.snapshot["estop_latched"] = False
            self.snapshot["control_epoch"] += 1
            self.snapshot["paused"] = False
            self.snapshot["phase"] = "reset_required"
            self.snapshot["message"] = f"Rearmed cleanly (control_epoch={self.snapshot['control_epoch']}); reset scene to proceed"
        elif act == "reset":
            self.snapshot["estop_latched"] = False
            self.snapshot["paused"] = False
            self.snapshot["reset_id"] += 1
            self.snapshot["recorded_frames"] = 0
            self.snapshot["task_success"] = None
            self.snapshot["phase"] = "ready"
            self.snapshot["message"] = f"Scene reset #{self.snapshot['reset_id']} confirmed"
        elif act == "pause":
            self.snapshot["paused"] = True
            self.snapshot["phase"] = "paused"
            self.snapshot["message"] = "Simulation paused"
        elif act == "resume":
            self.snapshot["paused"] = False
            self.snapshot["phase"] = "ready"
            self.snapshot["message"] = "Simulation resumed"
        elif act == "step":
            steps = int(req.get("steps", 1))
            self.snapshot["sim_tick"] += steps
            self.snapshot["message"] = f"Stepped {steps} tick(s) to sim_tick={self.snapshot['sim_tick']}"
        elif act == "record":
            self.snapshot["recorded_frames"] = 0
            self.snapshot["task_success"] = None
            self.snapshot["phase"] = "recording"
            self.snapshot["message"] = "Recording synchronized episode"
        elif act == "finish":
            self.snapshot["phase"] = "review"
            self.snapshot["task_success"] = True
            self.snapshot["message"] = f"Captured {self.snapshot['recorded_frames']} frames; awaiting save/discard"
        elif act == "save":
            self.snapshot["saved_episodes"] += 1
            self.snapshot["phase"] = "saved"
            self.snapshot["message"] = f"Saved LeRobot v3 episode #{self.snapshot['saved_episodes']}"
        elif act == "discard":
            self.snapshot["recorded_frames"] = 0
            self.snapshot["task_success"] = None
            self.snapshot["phase"] = "reset_required"
            self.snapshot["message"] = "Episode discarded; reset required"
        elif act == "stop":
            self.snapshot["phase"] = "stopped"
            self.snapshot["message"] = "Session stopped cleanly"

        return {"ok": True, "code": "ok", "reason": None, "snapshot": dict(self.snapshot)}

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_ID = "workshop-four-stations-realistic"
DEFAULT_CAMERA = "studio_workstation"

DEFAULT_JOINT_NAMES = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "left_dex1_gripper",
    "right_dex1_gripper",
)

# G1 leg stance matching `tools/g1_workbench/nexus_model.py:home_position`, with arms raised to a
# tabletop-ready pose above table-blocks so hands clear the front edge during VR teleop.
G1_HOME_ANGLES = {
    "left_hip_pitch_joint": -0.1,
    "right_hip_pitch_joint": -0.1,
    "left_knee_joint": 0.3,
    "right_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "right_ankle_pitch_joint": -0.2,
    "left_shoulder_pitch_joint": -0.35,
    "right_shoulder_pitch_joint": -0.35,
    "left_shoulder_roll_joint": 0.25,
    "right_shoulder_roll_joint": -0.25,
    "left_elbow_joint": 0.45,
    "right_elbow_joint": 0.45,
    "left_dex1_finger_joint_1": 0.015,
    "left_dex1_finger_joint_2": 0.015,
    "right_dex1_finger_joint_1": 0.015,
    "right_dex1_finger_joint_2": 0.015,
}

# Fallback self-contained primitive MJCF (used only if Unitree STL meshes are absent).
PRIMITIVE_FALLBACK_MJCF = r"""
<mujoco model="dorobot_g1_tabletop_fallback">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight ambient="0.45 0.48 0.52" diffuse="0.55 0.58 0.62" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.72 0.76 0.80" rgb2="0.56 0.61 0.66" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.75 0.77 0.79" rgb2="0.69 0.72 0.75"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="6 6"/>
    <material name="table_mat" rgba="0.63 0.56 0.46 1"/>
    <material name="torso_mat" rgba="0.26 0.29 0.34 1"/>
    <material name="arm_left_mat" rgba="0.34 0.50 0.66 1"/>
    <material name="arm_right_mat" rgba="0.45 0.38 0.62 1"/>
    <material name="joint_mat" rgba="0.16 0.18 0.22 1"/>
    <material name="finger_mat" rgba="0.86 0.88 0.91 1"/>
    <material name="cube_mat" rgba="0.34 0.50 0.64 1"/>
    <material name="target_mat" rgba="0.14 0.72 0.48 0.95"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.8 0.6 2.5" dir="0 -0.2 -1" diffuse="0.9 0.9 0.88" castshadow="true"/>
    <camera name="studio_workstation" pos="0.96 -0.72 1.56" xyaxes="0.72647 0.68720 0.0 -0.34003 0.35946 0.86900" fovy="52"/>
    <camera name="head" pos="0.14 0.0 1.36" xyaxes="0 -1 0 0.62 0 0.7846" fovy="62"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor_mat"/>
    <body name="table" pos="0.44 0.0 0.0">
      <geom name="table_top" type="box" pos="0 0 0.71" size="0.30 0.48 0.03" material="table_mat"/>
      <geom name="target_pad" type="cylinder" pos="-0.02 -0.14 0.742" size="0.075 0.002" material="target_mat" contype="0" conaffinity="0"/>
    </body>
    <body name="block" pos="0.42 0.08 0.765">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.025 0.025 0.025" mass="0.08" material="cube_mat"/>
    </body>
    <body name="torso" pos="0 0 0.86">
      <joint name="waist_yaw_joint" type="hinge" axis="0 0 1" range="-1.2 1.2" damping="6"/>
      <geom type="box" pos="0 0 0.22" size="0.095 0.145 0.14" material="torso_mat"/>
      <geom type="ellipsoid" pos="0.01 0 0.47" size="0.082 0.072 0.078" material="torso_mat"/>
      <body name="left_shoulder_p_link" pos="0.02 0.185 0.31">
        <joint name="left_shoulder_pitch_joint" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
        <geom type="sphere" size="0.04" material="joint_mat" contype="0" conaffinity="0"/>
        <body name="left_elbow_link" pos="0 0 -0.24">
          <joint name="left_elbow_joint" type="hinge" axis="0 1 0" range="-2.5 0.4"/>
          <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.026" material="arm_left_mat" contype="0" conaffinity="0"/>
          <site name="left_tcp" pos="0.32 0 0" size="0.008"/>
          <body name="left_dex1_finger_link_1" pos="0.30 0.04 0">
            <joint name="left_dex1_finger_joint_1" type="slide" axis="0 -1 0" range="-0.02 0.0245"/>
            <geom type="box" size="0.025 0.008 0.015" mass="0.04" material="finger_mat"/>
          </body>
          <body name="left_dex1_finger_link_2" pos="0.30 -0.04 0">
            <joint name="left_dex1_finger_joint_2" type="slide" axis="0 1 0" range="-0.02 0.0245"/>
            <geom type="box" size="0.025 0.008 0.015" mass="0.04" material="finger_mat"/>
          </body>
        </body>
      </body>
      <body name="right_shoulder_p_link" pos="0.02 -0.185 0.31">
        <joint name="right_shoulder_pitch_joint" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
        <geom type="sphere" size="0.04" material="joint_mat" contype="0" conaffinity="0"/>
        <body name="right_elbow_link" pos="0 0 -0.24">
          <joint name="right_elbow_joint" type="hinge" axis="0 1 0" range="-2.5 0.4"/>
          <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.026" material="arm_right_mat" contype="0" conaffinity="0"/>
          <site name="right_tcp" pos="0.32 0 0" size="0.008"/>
          <body name="right_dex1_finger_link_1" pos="0.30 0.04 0">
            <joint name="right_dex1_finger_joint_1" type="slide" axis="0 -1 0" range="-0.02 0.0245"/>
            <geom type="box" size="0.025 0.008 0.015" mass="0.04" material="finger_mat"/>
          </body>
          <body name="right_dex1_finger_link_2" pos="0.30 -0.04 0">
            <joint name="right_dex1_finger_joint_2" type="slide" axis="0 1 0" range="-0.02 0.0245"/>
            <geom type="box" size="0.025 0.008 0.015" mass="0.04" material="finger_mat"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="waist_yaw_joint" joint="waist_yaw_joint" kp="220" kv="22"/>
    <position name="left_shoulder_pitch_joint" joint="left_shoulder_pitch_joint" kp="180" kv="18"/>
    <position name="left_elbow_joint" joint="left_elbow_joint" kp="180" kv="18"/>
    <position name="left_dex1_finger_joint_1" joint="left_dex1_finger_joint_1" kp="180" kv="8"/>
    <position name="left_dex1_finger_joint_2" joint="left_dex1_finger_joint_2" kp="180" kv="8"/>
    <position name="right_shoulder_pitch_joint" joint="right_shoulder_pitch_joint" kp="180" kv="18"/>
    <position name="right_elbow_joint" joint="right_elbow_joint" kp="180" kv="18"/>
    <position name="right_dex1_finger_joint_1" joint="right_dex1_finger_joint_1" kp="180" kv="8"/>
    <position name="right_dex1_finger_joint_2" joint="right_dex1_finger_joint_2" kp="180" kv="8"/>
  </actuator>
</mujoco>
"""


# ------------------------------------------------------------------ Asset & Scene Composer Helpers

def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _hex_rgba(hex_color: str, alpha: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"0.6 0.6 0.6 {alpha:.2f}"
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return f"{r:.3f} {g:.3f} {b:.3f} {alpha:.2f}"


def _lookat_xyaxes(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> str:
    cam = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - cam
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up /= max(1e-9, float(np.linalg.norm(up)))
    return " ".join(f"{v:.5f}" for v in (*right, *up))


def _orbit_cam_pos(overview: dict[str, Any]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    lookat = tuple(float(v) for v in overview["lookat"])
    dist = float(overview["distance"])
    az = math.radians(float(overview["azimuth"]))
    el = math.radians(float(overview["elevation"]))
    # Matches MuJoCo / Studio orbit convention: azimuth around +Z, negative elevation looks down from above.
    dx = dist * math.cos(el) * math.cos(az)
    dy = dist * math.cos(el) * math.sin(az)
    dz = -dist * math.sin(el)
    return (lookat[0] - dx, lookat[1] - dy, lookat[2] + dz), lookat


def _orbit_from_pos_lookat(
    cam_pos: tuple[float, float, float] | list[float],
    lookat: tuple[float, float, float] | list[float],
) -> dict[str, Any]:
    fwd = np.asarray(lookat, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    dist = max(0.15, float(np.linalg.norm(fwd)))
    horiz = math.hypot(float(fwd[0]), float(fwd[1]))
    azimuth = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    elevation = max(-85.0, min(85.0, math.degrees(math.atan2(float(fwd[2]), horiz))))
    return {
        "azimuth": round(azimuth, 4),
        "elevation": round(elevation, 4),
        "distance": round(min(50.0, dist), 4),
        "lookat": [round(float(v), 4) for v in lookat],
    }


def _validate_orbit_payload(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("orbit must be a JSON object")

    def _finite_float(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"orbit.{name} must be a finite number")
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"orbit.{name} must be finite")
        return f

    for key in ("azimuth", "elevation", "distance", "lookat"):
        if key not in raw:
            raise ValueError(f"missing orbit.{key}")
    azimuth = _finite_float(raw["azimuth"], "azimuth")
    elevation = _finite_float(raw["elevation"], "elevation")
    distance = _finite_float(raw["distance"], "distance")
    if not (-89.0 <= elevation <= 89.0):
        raise ValueError("orbit.elevation must be in [-89, 89]")
    if not (0.15 <= distance <= 50.0):
        raise ValueError("orbit.distance must be in [0.15, 50]")
    lookat_raw = raw["lookat"]
    if not isinstance(lookat_raw, list) or len(lookat_raw) != 3:
        raise ValueError("orbit.lookat must be a 3-element array")
    lookat = [_finite_float(lookat_raw[i], f"lookat[{i}]") for i in range(3)]
    if sum(v * v for v in lookat) > 10000.0 * 10000.0:
        raise ValueError("orbit.lookat magnitude exceeds limit")
    return {
        "azimuth": azimuth,
        "elevation": elevation,
        "distance": distance,
        "lookat": lookat,
    }


def _candidate_roots(repo_root: Path) -> list[Path]:
    roots: list[Path] = [repo_root]
    # Include sibling checkouts under workspace root (e.g., C:\Projects\dorobot).
    for ancestor in (repo_root.parent, repo_root.parent.parent):
        if not ancestor.is_dir():
            continue
        for sub in ("dorobot-studio", "dorobot-nexus"):
            cand = ancestor / sub
            if cand.is_dir() and cand not in roots:
                roots.append(cand)
        wt = ancestor / ".worktrees"
        if wt.is_dir():
            for child in sorted(wt.iterdir()):
                if child.is_dir() and child not in roots:
                    roots.append(child)
    return roots


def _find_g1_mesh_dir(repo_root: Path) -> Path | None:
    for root in _candidate_roots(repo_root):
        cand = root / "data" / "g1_workbench" / "meshes"
        if (cand / "pelvis.STL").is_file() and (cand / "Dex1_base_link.STL").is_file():
            return cand
    return None


def _find_scene_json(repo_root: Path, scene_id: str) -> tuple[str, Path] | None:
    candidates = [scene_id]
    if scene_id == "workshop-four-stations-realistic":
        candidates.append("workshop-four-stations")
    for sid in candidates:
        for root in _candidate_roots(repo_root):
            cand = root / "data" / "g1_workbench" / "scenes" / f"{sid}.json"
            if cand.is_file():
                return sid, cand
    return None


# Nearbench top-down grasp posture matching `tools/g1_workbench/grasp_task.py`.
READY_ARM_YAW_MINUS90 = {
    "left_shoulder_pitch_joint": -0.8416390292281873,
    "left_shoulder_roll_joint": 0.8409437322601551,
    "left_shoulder_yaw_joint": -1.0442965365512302,
    "left_elbow_joint": 0.33365187803369495,
    "left_wrist_roll_joint": 0.20733033435293413,
    "left_wrist_pitch_joint": 0.48206974954348286,
    "left_wrist_yaw_joint": -1.274986221830812,
}
ROTATION_YAW_MINUS90 = np.array(
    [[0.0, 1.0, 6.123233995736766e-17], [0.0, 6.123233995736766e-17, -1.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)
FIXED_CONTROLLER_TARGETS = {"waist_pitch_joint": -0.05}
FINGER_LINK_NAMES = ("left_dex1_finger_link_1", "left_dex1_finger_link_2")
FINGER_OPEN_POS = 0.0245
FINGER_CLOSE_POS = -0.020


def _scene_layout_spec(scene_id: str) -> dict[str, Any]:
    if scene_id.startswith("workshop-four-stations"):
        return {
            "base_xyz": (-3.24, 2.13, 0.79),
            "base_yaw": math.pi * 0.5,  # face +Y toward table-blocks
            "table_top_z": 0.74,
            "primary_body": "env_block-blue",
            "dynamic_prefixes": (
                "env_block-blue",
                "env_block-red",
                "env_block-cylinder",
                "env_block-sphere",
                "env_block-arch",
            ),
            "target_world_xyz": (-3.32, 2.74, 0.7415),
            "add_target_pad": True,
            "workstation_cam_pos": (-4.42, 1.48, 1.86),
            "workstation_lookat": (-3.20, 2.54, 0.92),
            "workstation_fovy": 52.0,
        }
    ws_pos, ws_lookat = _orbit_cam_pos(
        {"lookat": [0.16, 0.16, 0.86], "distance": 1.65, "azimuth": 135.0, "elevation": -18.0}
    )
    return {
        "base_xyz": (0.0, 0.0, 0.79),
        "base_yaw": 0.0,
        "table_top_z": 0.715,
        "primary_body": "env_block",
        "dynamic_prefixes": ("env_block",),
        "target_world_xyz": (0.30, 0.16, 0.7155),
        "add_target_pad": False,
        "workstation_cam_pos": ws_pos,
        "workstation_lookat": ws_lookat,
        "workstation_fovy": 42.0,
    }


def _strip_missing_optional_meshes(root: ET.Element, mesh_dir: Path) -> None:
    """Drop optional visual meshes (e.g., D405 mount STL) if absent in a fallback checkout."""
    asset = root.find("asset")
    if asset is None:
        return
    missing_names: set[str] = set()
    for mesh_el in list(asset.findall("mesh")):
        fname = mesh_el.get("file") or ""
        if fname and not (mesh_dir / fname).is_file():
            name = mesh_el.get("name")
            if name:
                missing_names.add(name)
            asset.remove(mesh_el)
    if not missing_names:
        return
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("mesh") in missing_names:
                parent.remove(child)


def build_real_g1_studio_scene_xml(
    repo_root: Path,
    scene_id: str,
) -> tuple[str, dict[str, Any]]:
    """Compose real Unitree G1 + Dex1 `flat_fixed.xml` with a Studio `dorobot.environment.v1` scene."""
    xml_path = repo_root / "data" / "g1_workbench" / "flat_fixed.xml"
    mesh_dir = _find_g1_mesh_dir(repo_root)
    scene_found = _find_scene_json(repo_root, scene_id)
    if not xml_path.is_file() or mesh_dir is None or scene_found is None:
        raise FileNotFoundError(
            f"Missing real G1/Studio assets (xml={xml_path.is_file()}, meshes={mesh_dir}, scene={scene_found})"
        )

    resolved_scene_id, scene_path = scene_found
    layout = _scene_layout_spec(resolved_scene_id)
    doc = json.loads(scene_path.read_text(encoding="utf-8"))

    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", str(mesh_dir))
    _strip_missing_optional_meshes(root, mesh_dir)

    asset = root.find("asset")
    world = root.find("worldbody")
    visual = root.find("visual")
    assert asset is not None and world is not None

    # Bright neutral studio lighting & skybox matching `workshop-four-stations-realistic.png`.
    if visual is not None:
        hl = visual.find("headlight")
        if hl is None:
            hl = ET.SubElement(visual, "headlight")
        hl.set("ambient", "0.48 0.50 0.54")
        hl.set("diffuse", "0.45 0.46 0.48")
        hl.set("specular", "0.18 0.18 0.20")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "studio_skybox",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.78 0.81 0.85",
            "rgb2": "0.66 0.70 0.75",
            "width": "512",
            "height": "512",
        },
    )

    # Replace flat default ground & lights with room floor + interior studio key/fill lights.
    for g in list(world.findall("geom")):
        if g.get("name") == "ground":
            world.remove(g)
    for l_el in list(world.findall("light")):
        world.remove(l_el)
    ET.SubElement(
        world,
        "light",
        {
            "name": "studio_key",
            "pos": "1.5 -2.5 5.2",
            "dir": "-0.35 0.45 -1",
            "diffuse": "0.78 0.77 0.75",
            "specular": "0.28 0.28 0.30",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "studio_fill",
            "pos": "-4.5 4.0 4.0",
            "dir": "0.25 -0.30 -1",
            "diffuse": "0.42 0.44 0.48",
            "castshadow": "false",
        },
    )

    # Inject grasp TCP site matching `grasp_task.GRASP_TCP_LOCAL = (0.144, 0.0, 0.0)`.
    left_dex_base = world.find(".//body[@name='left_dex1_base_link']")
    if left_dex_base is not None and left_dex_base.find("site[@name='left_grasp_tcp']") is None:
        ET.SubElement(
            left_dex_base,
            "site",
            {"name": "left_grasp_tcp", "pos": "0.144 0 0", "size": "0.004", "rgba": "0 0.8 0.2 0"},
        )

    is_nearbench_contact = resolved_scene_id == "g1-nearbench-blocks"
    if is_nearbench_contact:
        opt_el = root.find("option")
        if opt_el is None:
            opt_el = ET.SubElement(root, "option")
        opt_el.set("cone", "elliptic")
        opt_el.set("noslip_iterations", "5")
        for col_mesh in ("dex1_col_1", "dex1_col_2"):
            for g_el in world.findall(f".//geom[@mesh='{col_mesh}']"):
                g_el.set("friction", "1.4 0.02 0.005")
                g_el.set("condim", "4")
        # Hide debug cyan TCP markers so wrist cameras render clean hardware views.
        for tcp_name in ("left_tcp", "right_tcp"):
            for s_el in world.findall(f".//site[@name='{tcp_name}']"):
                s_el.set("rgba", "0 0.6 0.8 0")

    # Position the real Unitree G1 pelvis in front of the active workstation.
    pelvis = world.find("body[@name='pelvis']")
    assert pelvis is not None
    bx, by, bz = layout["base_xyz"]
    qw, qx, qy, qz = _rpy_to_quat(0.0, 0.0, layout["base_yaw"])
    pelvis.set("pos", f"{bx:.5f} {by:.5f} {bz:.5f}")
    pelvis.set("quat", f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}")

    # Inject every static & dynamic object from the Studio `dorobot.environment.v1` JSON.
    mesh_idx = 0
    for obj in doc["objects"]:
        obj_id = obj["id"]
        o_qw, o_qx, o_qy, o_qz = _rpy_to_quat(*obj["rpy"])
        body_el = ET.SubElement(
            world,
            "body",
            {
                "name": f"env_{obj_id}",
                "pos": " ".join(f"{float(v):.5f}" for v in obj["position"]),
                "quat": f"{o_qw:.6f} {o_qx:.6f} {o_qy:.6f} {o_qz:.6f}",
            },
        )
        if obj["motion"] == "dynamic":
            ET.SubElement(body_el, "freejoint", {"name": f"env_{obj_id}_free"})

        for vi, vis in enumerate(obj["visuals"]):
            v_qw, v_qx, v_qy, v_qz = _rpy_to_quat(*vis["rpy"])
            attrs = {
                "name": f"vis_{obj_id}_{vi}",
                "pos": " ".join(f"{float(v):.5f}" for v in vis["position"]),
                "quat": f"{v_qw:.6f} {v_qx:.6f} {v_qy:.6f} {v_qz:.6f}",
                "rgba": _hex_rgba(vis["color"]),
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "1",
            }
            kind = vis["kind"]
            if kind == "box":
                attrs["type"] = "box"
                attrs["size"] = " ".join(f"{float(s) * 0.5:.5f}" for s in vis["size"])
            elif kind == "cylinder":
                attrs["type"] = "cylinder"
                attrs["size"] = f"{float(vis['radius']):.5f} {float(vis['length']) * 0.5:.5f}"
            elif kind == "sphere":
                attrs["type"] = "sphere"
                attrs["size"] = f"{float(vis['radius']):.5f}"
            elif kind == "mesh":
                mname = f"envmesh_{mesh_idx}"
                mesh_idx += 1
                verts = " ".join(f"{float(c):.5f}" for pt in vis["vertices"] for c in pt)
                faces = " ".join(str(int(idx)) for tri in vis["triangles"] for idx in tri)
                ET.SubElement(asset, "mesh", {"name": mname, "vertex": verts, "face": faces})
                attrs["type"] = "mesh"
                attrs["mesh"] = mname
            else:
                continue
            ET.SubElement(body_el, "geom", attrs)

        for ci, col in enumerate(obj["colliders"]):
            c_qw, c_qx, c_qy, c_qz = _rpy_to_quat(*col["rpy"])
            attrs = {
                "name": f"col_{obj_id}_{ci}",
                "pos": " ".join(f"{float(v):.5f}" for v in col["position"]),
                "quat": f"{c_qw:.6f} {c_qx:.6f} {c_qy:.6f} {c_qz:.6f}",
                "rgba": "0.5 0.5 0.5 0",
                "group": "3",
                "friction": (
                    "1.4 0.02 0.005"
                    if (is_nearbench_contact and obj_id == "block")
                    else f"{float(col.get('friction', 1.0)):.3f} 0.02 0.005"
                ),
                **({"condim": "4"} if (is_nearbench_contact and obj_id == "block") else {}),
            }
            if obj["motion"] == "dynamic" and ci == 0 and obj.get("mass_kg"):
                attrs["mass"] = f"{float(obj['mass_kg']):.4f}"
            kind = col["kind"]
            if kind == "box":
                attrs["type"] = "box"
                attrs["size"] = " ".join(f"{float(s) * 0.5:.5f}" for s in col["size"])
            elif kind == "cylinder":
                attrs["type"] = "cylinder"
                attrs["size"] = f"{float(col['radius']):.5f} {float(col['length']) * 0.5:.5f}"
            elif kind == "sphere":
                attrs["type"] = "sphere"
                attrs["size"] = f"{float(col['radius']):.5f}"
            else:
                continue
            ET.SubElement(body_el, "geom", attrs)

    # Tune arm servo damping inside MuJoCo so real 7-DoF VR teleop tracks smoothly without lag or overshoot.
    for act_el in root.findall("./actuator/position"):
        aname = act_el.get("name") or ""
        if any(k in aname for k in ("shoulder", "elbow")):
            act_el.set("kp", "220")
            act_el.set("kv", "24")
            act_el.set("forcerange", "-60 60")
        elif "wrist" in aname:
            act_el.set("kp", "80")
            act_el.set("kv", "10")
            act_el.set("forcerange", "-20 20")
        elif is_nearbench_contact and "left_dex1_finger" in aname:
            act_el.set("kp", "350")
            act_el.set("kv", "20")
            act_el.set("forcerange", "-25 25")

    # Optional visual target pad placed on open space on table-blocks for VR pick-and-place feedback.
    if layout["add_target_pad"]:
        tx, ty, tz = layout["target_world_xyz"]
        pad = ET.SubElement(world, "body", {"name": "env_target_pad", "pos": f"{tx:.5f} {ty:.5f} {tz:.5f}"})
        ET.SubElement(
            pad,
            "geom",
            {
                "name": "vis_target_pad",
                "type": "cylinder",
                "size": "0.068 0.0015",
                "rgba": "0.10 0.78 0.50 0.90",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "1",
            },
        )
        ET.SubElement(
            pad,
            "geom",
            {
                "name": "vis_target_ring",
                "type": "cylinder",
                "pos": "0 0 -0.0005",
                "size": "0.078 0.0008",
                "rgba": "0.26 0.94 0.66 0.95",
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
                "group": "1",
            },
        )

    # Studio cameras alongside flat_fixed.xml's onboard D435 `head` & D405 `left_wrist`/`right_wrist`.
    ws_pos = layout["workstation_cam_pos"]
    ws_tgt = layout["workstation_lookat"]
    ET.SubElement(
        world,
        "camera",
        {
            "name": "studio_workstation",
            "pos": " ".join(f"{v:.5f}" for v in ws_pos),
            "xyaxes": _lookat_xyaxes(ws_pos, ws_tgt),
            "fovy": f"{layout['workstation_fovy']:.1f}",
        },
    )
    ov_pos, ov_tgt = _orbit_cam_pos(doc["overview"])
    ET.SubElement(
        world,
        "camera",
        {
            "name": "studio_overview",
            "pos": " ".join(f"{v:.5f}" for v in ov_pos),
            "xyaxes": _lookat_xyaxes(ov_pos, ov_tgt),
            "fovy": "45.0",
        },
    )

    meta = {
        "model_kind": "real_g1_flat_fixed",
        "scene_id": resolved_scene_id,
        "scene_title": doc["title"]["zh-CN"],
        "scene_path": str(scene_path),
        "mesh_dir": str(mesh_dir),
        "layout": layout,
    }
    return ET.tostring(root, encoding="unicode"), meta


# ------------------------------------------------------------------ Zero-dep FlatBuffers encoders

def _fb_align(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _fb_patch_u32(buf: bytearray, pos: int, val: int) -> None:
    struct.pack_into("<I", buf, pos, val)


def _fb_write_string(buf: bytearray, text: str) -> int:
    _fb_align(buf, 4)
    pos = len(buf)
    raw = text.encode("utf-8")
    buf.extend(struct.pack("<I", len(raw)))
    buf.extend(raw)
    buf.append(0)
    return pos


def _fb_align_vec_elem(buf: bytearray, align: int) -> None:
    rem = (len(buf) + 4) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _fb_write_header(buf: bytearray, ts_ns: int, frame_id: str) -> int:
    _fb_align(buf, 4)
    vtable = len(buf)
    buf.extend(struct.pack("<HHHHH", 10, 16, 0, 4, 8))
    _fb_align(buf, 8)
    tbl = len(buf)
    buf.extend(struct.pack("<i", tbl - vtable))
    frame_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    buf.extend(struct.pack("<q", int(ts_ns)))
    frame_pos = _fb_write_string(buf, frame_id)
    _fb_patch_u32(buf, frame_ref, frame_pos - frame_ref)
    return tbl


def _fb_write_f32_tensor(buf: bytearray, values: list[float] | np.ndarray) -> int:
    arr = np.asarray(values, dtype="<f4")
    count = int(arr.size)
    _fb_align(buf, 4)
    vtable = len(buf)
    buf.extend(struct.pack("<HHHHHHH", 14, 28, 4, 8, 12, 16, 24))
    _fb_align(buf, 4)
    tbl = len(buf)
    buf.extend(struct.pack("<i", tbl - vtable))
    data_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    shape_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    # DLDataType(code=2 float, bits=32, lanes=1), DLDevice(type=1 CPU, id=0), ndim=1
    buf.extend(struct.pack("<BBHiiI", 2, 32, 1, 1, 0, 1))

    _fb_align(buf, 4)
    data_pos = len(buf)
    raw = arr.tobytes()
    buf.extend(struct.pack("<I", len(raw)))
    buf.extend(raw)

    _fb_align_vec_elem(buf, 8)
    shape_pos = len(buf)
    buf.extend(struct.pack("<Iq", 1, count))

    _fb_patch_u32(buf, data_ref, data_pos - data_ref)
    _fb_patch_u32(buf, shape_ref, shape_pos - shape_ref)
    return tbl


def encode_wire_joint_command(
    timestamp_ns: int,
    frame_id: str,
    names: list[str] | tuple[str, ...],
    position: list[float] | np.ndarray,
    velocity: list[float] | np.ndarray | None = None,
    effort: list[float] | np.ndarray | None = None,
    kp: list[float] | np.ndarray | None = None,
    kd: list[float] | np.ndarray | None = None,
) -> bytes:
    """Encode canonical `isaac.JointCommand` FlatBuffers payload (`file_identifier = b'IJCM'`)."""
    pos = np.asarray(position, dtype="<f4").reshape(-1)
    n = int(pos.size)
    if n == 0 or not np.all(np.isfinite(pos)):
        raise ValueError("JointCommand position must be non-empty and finite")
    vel = np.zeros(n, dtype="<f4") if velocity is None else np.asarray(velocity, dtype="<f4").reshape(-1)
    eff = np.zeros(n, dtype="<f4") if effort is None else np.asarray(effort, dtype="<f4").reshape(-1)
    if vel.size != n or eff.size != n:
        raise ValueError("JointCommand velocity/effort length mismatch")
    if names and len(names) != n:
        raise ValueError("JointCommand names length mismatch")

    buf = bytearray(4)
    buf.extend(JOINT_COMMAND_FILE_ID)
    vtable = len(buf)
    names_voff = 8 if names else 0
    kp_voff = 24 if kp is not None else 0
    kd_voff = 28 if kd is not None else 0
    buf.extend(struct.pack("<HHHHHHHHH", 18, 32, 4, names_voff, 12, 16, 20, kp_voff, kd_voff))
    _fb_align(buf, 4)
    root = len(buf)
    buf.extend(struct.pack("<i", root - vtable))
    hdr_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    names_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    pos_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    vel_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    eff_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    kp_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    kd_ref = len(buf)
    buf.extend(struct.pack("<I", 0))

    hdr_pos = _fb_write_header(buf, timestamp_ns, frame_id)
    _fb_patch_u32(buf, hdr_ref, hdr_pos - hdr_ref)
    if names:
        _fb_align(buf, 4)
        names_vec_pos = len(buf)
        buf.extend(struct.pack("<I", len(names)))
        name_refs = []
        for _ in names:
            name_refs.append(len(buf))
            buf.extend(struct.pack("<I", 0))
        for n_ref, text in zip(name_refs, names):
            s_pos = _fb_write_string(buf, text)
            _fb_patch_u32(buf, n_ref, s_pos - n_ref)
        _fb_patch_u32(buf, names_ref, names_vec_pos - names_ref)

    pos_tbl = _fb_write_f32_tensor(buf, pos)
    vel_tbl = _fb_write_f32_tensor(buf, vel)
    eff_tbl = _fb_write_f32_tensor(buf, eff)
    _fb_patch_u32(buf, pos_ref, pos_tbl - pos_ref)
    _fb_patch_u32(buf, vel_ref, vel_tbl - vel_ref)
    _fb_patch_u32(buf, eff_ref, eff_tbl - eff_ref)
    if kp is not None:
        kp_arr = np.asarray(kp, dtype="<f4").reshape(-1)
        if kp_arr.size != n:
            raise ValueError("JointCommand kp length mismatch")
        kp_tbl = _fb_write_f32_tensor(buf, kp_arr)
        _fb_patch_u32(buf, kp_ref, kp_tbl - kp_ref)
    if kd is not None:
        kd_arr = np.asarray(kd, dtype="<f4").reshape(-1)
        if kd_arr.size != n:
            raise ValueError("JointCommand kd length mismatch")
        kd_tbl = _fb_write_f32_tensor(buf, kd_arr)
        _fb_patch_u32(buf, kd_ref, kd_tbl - kd_ref)
    _fb_patch_u32(buf, 0, root)
    return bytes(buf)


def _fb_field_offset(buf: bytes, tbl_pos: int, vslot: int) -> int | None:
    if tbl_pos < 4 or tbl_pos + 4 > len(buf):
        raise ValueError("FlatBuffer table offset out of bounds")
    vtable_rel = struct.unpack_from("<i", buf, tbl_pos)[0]
    vtable_pos = tbl_pos - vtable_rel
    if vtable_pos < 0 or vtable_pos + 4 > len(buf):
        raise ValueError("FlatBuffer vtable out of bounds")
    vtable_len = struct.unpack_from("<H", buf, vtable_pos)[0]
    if vtable_len < 4 or vtable_pos + vtable_len > len(buf):
        raise ValueError("FlatBuffer vtable length out of bounds")
    if vslot + 2 > vtable_len:
        return None
    rel = struct.unpack_from("<H", buf, vtable_pos + vslot)[0]
    if rel == 0:
        return None
    pos = tbl_pos + rel
    if pos >= len(buf):
        raise ValueError("FlatBuffer field offset out of bounds")
    return pos


def _fb_indirect(buf: bytes, pos: int) -> int:
    if pos + 4 > len(buf):
        raise ValueError("FlatBuffer uoffset out of bounds")
    rel = struct.unpack_from("<I", buf, pos)[0]
    target = pos + rel
    if rel == 0 or target >= len(buf):
        raise ValueError("FlatBuffer indirect target out of bounds")
    return target


def _fb_read_string(buf: bytes, ref_pos: int) -> str:
    str_pos = _fb_indirect(buf, ref_pos)
    if str_pos + 4 > len(buf):
        raise ValueError("FlatBuffer string header out of bounds")
    slen = struct.unpack_from("<I", buf, str_pos)[0]
    start = str_pos + 4
    end = start + slen
    if end > len(buf):
        raise ValueError("FlatBuffer string extends past buffer")
    return buf[start:end].decode("utf-8", errors="replace")


def _fb_read_f32_tensor(buf: bytes, tbl_pos: int, vslot: int, required: bool) -> list[float]:
    fpos = _fb_field_offset(buf, tbl_pos, vslot)
    if fpos is None or struct.unpack_from("<I", buf, fpos)[0] == 0:
        if required:
            raise ValueError(f"Missing required float32 tensor at vslot {vslot}")
        return []
    tpos = _fb_indirect(buf, fpos)
    dt_pos = _fb_field_offset(buf, tpos, 8)
    dv_pos = _fb_field_offset(buf, tpos, 10)
    if dt_pos is None or dt_pos + 4 > len(buf) or dv_pos is None or dv_pos + 4 > len(buf):
        raise ValueError("Tensor missing DLDataType/DLDevice")
    code, bits, lanes = struct.unpack_from("<BBH", buf, dt_pos)
    dev_type = struct.unpack_from("<i", buf, dv_pos)[0]
    if code != 2 or bits != 32 or lanes != 1 or dev_type != 1:
        raise ValueError("Tensor must be CPU f32x1")
    sh_fpos = _fb_field_offset(buf, tpos, 6)
    if sh_fpos is None:
        raise ValueError("Tensor missing shape vector")
    sh_pos = _fb_indirect(buf, sh_fpos)
    if sh_pos + 4 > len(buf):
        raise ValueError("Tensor shape header out of bounds")
    sh_len = struct.unpack_from("<I", buf, sh_pos)[0]
    if sh_len != 1 or sh_pos + 12 > len(buf):
        raise ValueError("Tensor must be 1D")
    count = struct.unpack_from("<q", buf, sh_pos + 4)[0]
    if count < 0:
        raise ValueError("Tensor shape negative")
    if count == 0:
        return []
    da_fpos = _fb_field_offset(buf, tpos, 4)
    if da_fpos is None:
        raise ValueError("Tensor missing data vector")
    da_pos = _fb_indirect(buf, da_fpos)
    if da_pos + 4 > len(buf):
        raise ValueError("Tensor data header out of bounds")
    dlen = struct.unpack_from("<I", buf, da_pos)[0]
    expected = count * 4
    start = da_pos + 4
    if dlen != expected or start + dlen > len(buf):
        raise ValueError("Tensor data length mismatch")
    vals = [float(v) for v in struct.unpack_from(f"<{count}f", buf, start)]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Tensor contains non-finite float")
    return vals


def decode_wire_joint_command(meta: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode canonical `isaac.JointCommand` FlatBuffers payload (`file_identifier = b'IJCM'`)."""
    buf = bytes(meta)
    if len(buf) < 8:
        raise ValueError("JointCommand FlatBuffer too short")
    if buf[4:8] != JOINT_COMMAND_FILE_ID:
        raise ValueError(f"Expected file_identifier {JOINT_COMMAND_FILE_ID!r}, got {buf[4:8]!r}")
    root = struct.unpack_from("<I", buf, 0)[0]
    if root < 8 or root + 4 > len(buf):
        raise ValueError("JointCommand root offset out of bounds")
    hdr_fpos = _fb_field_offset(buf, root, 4)
    if hdr_fpos is None:
        raise ValueError("JointCommand missing header")
    hdr_pos = _fb_indirect(buf, hdr_fpos)
    fid_fpos = _fb_field_offset(buf, hdr_pos, 6)
    frame_id = (
        _fb_read_string(buf, fid_fpos)
        if (fid_fpos is not None and fid_fpos + 4 <= len(buf) and struct.unpack_from("<I", buf, fid_fpos)[0] != 0)
        else ""
    )
    ts_fpos = _fb_field_offset(buf, hdr_pos, 8)
    ts_ns = struct.unpack_from("<q", buf, ts_fpos)[0] if (ts_fpos is not None and ts_fpos + 8 <= len(buf)) else 0
    names: list[str] = []
    nm_fpos = _fb_field_offset(buf, root, 6)
    if nm_fpos is not None and struct.unpack_from("<I", buf, nm_fpos)[0] != 0:
        nm_vec = _fb_indirect(buf, nm_fpos)
        if nm_vec + 4 > len(buf):
            raise ValueError("JointCommand names header out of bounds")
        nlen = struct.unpack_from("<I", buf, nm_vec)[0]
        if nm_vec + 4 + nlen * 4 > len(buf):
            raise ValueError("JointCommand names vector out of bounds")
        for i in range(nlen):
            names.append(_fb_read_string(buf, nm_vec + 4 + i * 4))
    position = _fb_read_f32_tensor(buf, root, 8, True)
    velocity = _fb_read_f32_tensor(buf, root, 10, True)
    effort = _fb_read_f32_tensor(buf, root, 12, True)
    if not position or len(velocity) != len(position) or len(effort) != len(position):
        raise ValueError("JointCommand position/velocity/effort must be non-empty and equal length")
    if names and len(names) != len(position):
        raise ValueError("JointCommand names count mismatch")
    return {
        "timestamp_ns": ts_ns,
        "frame_id": frame_id,
        "names": names,
        "position": position,
        "velocity": velocity,
        "effort": effort,
    }


def encode_wire_time(time_ns: int, acqtime_ns: int | None = None) -> bytes:
    acq = int(time_ns if acqtime_ns is None else acqtime_ns)
    buf = bytearray(4)
    vtable = len(buf)
    buf.extend(struct.pack("<HHHH", 8, 20, 4, 12))
    _fb_align(buf, 4)
    root = len(buf)
    buf.extend(struct.pack("<iqq", root - vtable, int(time_ns), acq))
    _fb_patch_u32(buf, 0, root)
    return bytes(buf)


def encode_wire_joint_state(
    timestamp_ns: int,
    frame_id: str,
    names: list[str] | tuple[str, ...],
    positions: list[float],
    velocities: list[float],
) -> bytes:
    buf = bytearray(4)
    vtable = len(buf)
    buf.extend(struct.pack("<HHHHHH", 12, 20, 4, 8, 12, 16))
    _fb_align(buf, 4)
    root = len(buf)
    buf.extend(struct.pack("<i", root - vtable))
    hdr_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    names_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    pos_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    vel_ref = len(buf)
    buf.extend(struct.pack("<I", 0))

    hdr_pos = _fb_write_header(buf, timestamp_ns, frame_id)

    _fb_align(buf, 4)
    names_vec_pos = len(buf)
    buf.extend(struct.pack("<I", len(names)))
    name_refs = []
    for _ in names:
        name_refs.append(len(buf))
        buf.extend(struct.pack("<I", 0))
    for n_ref, text in zip(name_refs, names):
        s_pos = _fb_write_string(buf, text)
        _fb_patch_u32(buf, n_ref, s_pos - n_ref)

    pos_tbl = _fb_write_f32_tensor(buf, positions)
    vel_tbl = _fb_write_f32_tensor(buf, velocities)

    _fb_patch_u32(buf, hdr_ref, hdr_pos - hdr_ref)
    _fb_patch_u32(buf, names_ref, names_vec_pos - names_ref)
    _fb_patch_u32(buf, pos_ref, pos_tbl - pos_ref)
    _fb_patch_u32(buf, vel_ref, vel_tbl - vel_ref)
    _fb_patch_u32(buf, 0, root)
    return bytes(buf)


def encode_wire_image_meta(
    timestamp_ns: int,
    frame_id: str,
    width: int,
    height: int,
    encoding_id: int = IMAGE_ENCODING_RGB8,
) -> bytes:
    buf = bytearray(4)
    vtable = len(buf)
    buf.extend(struct.pack("<HHHHHH", 12, 20, 4, 8, 12, 16))
    _fb_align(buf, 4)
    root = len(buf)
    buf.extend(struct.pack("<i", root - vtable))
    hdr_ref = len(buf)
    buf.extend(struct.pack("<I", 0))
    buf.extend(struct.pack("<iiBBBB", int(height), int(width), int(encoding_id), 0, 0, 0))
    hdr_pos = _fb_write_header(buf, timestamp_ns, frame_id)
    _fb_patch_u32(buf, hdr_ref, hdr_pos - hdr_ref)
    _fb_patch_u32(buf, 0, root)
    return bytes(buf)


def pack_dsim_frame(tag: int, meta: bytes, blob: bytes = b"") -> bytes:
    return DSIM_HEADER_STRUCT.pack(DSIM_MAGIC, tag, len(meta), len(blob)) + meta + blob


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        chunk = sock.recv(count - len(chunks))
        if not chunk:
            raise EOFError("DSIM peer closed connection")
        chunks.extend(chunk)
    return bytes(chunks)


# ------------------------------------------------------------------ MuJoCo Dynamics Engine + Wire Server

class DsimMujocoServer:
    """Coupled real Unitree G1 + Studio workshop MuJoCo dynamics + SimControlV1 HTTP + DSIM TCP server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        control_port: int = 18510,
        data_port: int = 18511,
        width: int = 640,
        height: int = 480,
        profile_id: str = "unitree_g1_23dof_dex1",
        publish_hz: float = 20.0,
        scene_id: str = DEFAULT_SCENE_ID,
        camera: str = DEFAULT_CAMERA,
        stream_cameras: list[str] | None = None,
        mjcf_path: str | None = None,
    ) -> None:
        if mujoco is None:
            raise RuntimeError("mujoco is required to instantiate DsimMujocoServer")
        self.host = host
        self.requested_control_port = int(control_port)
        self.requested_data_port = int(data_port)
        self.width = int(width)
        self.height = int(height)
        self.profile_id = profile_id
        self.publish_hz = max(1.0, min(120.0, float(publish_hz)))
        self.frame_period_s = 1.0 / self.publish_hz
        self._stream_cameras = [c.strip() for c in stream_cameras if c.strip()] if stream_cameras else None

        try:
            if mjcf_path and Path(mjcf_path).is_file():
                xml_str = Path(mjcf_path).read_text(encoding="utf-8")
                self._scene_meta = {
                    "model_kind": "custom_mjcf",
                    "scene_id": scene_id,
                    "scene_title": f"Custom MJCF ({Path(mjcf_path).name})",
                    "scene_path": str(Path(mjcf_path)),
                    "mesh_dir": str(Path(mjcf_path).parent),
                    "layout": {
                        "base_xyz": (0.0, 0.0, 0.0),
                        "base_yaw": 0.0,
                        "table_top_z": 0.74,
                        "primary_body": "block",
                        "dynamic_prefixes": ("block",),
                        "target_world_xyz": (0.42, -0.14, 0.742),
                    },
                }
                self._is_real_g1 = False
            else:
                xml_str, scene_meta = build_real_g1_studio_scene_xml(REPO_ROOT, scene_id)
                self._scene_meta = scene_meta
                self._is_real_g1 = True
        except Exception as exc:
            xml_str = PRIMITIVE_FALLBACK_MJCF
            self._scene_meta = {
                "model_kind": "primitive_fallback",
                "scene_id": "primitive-fallback",
                "scene_title": f"Primitive fallback ({exc})",
                "scene_path": None,
                "mesh_dir": None,
                "layout": {
                    "base_xyz": (0.0, 0.0, 0.79),
                    "base_yaw": 0.0,
                    "table_top_z": 0.74,
                    "primary_body": "block",
                    "dynamic_prefixes": ("block",),
                    "target_world_xyz": (0.42, -0.14, 0.742),
                },
            }
            self._is_real_g1 = False

        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        dt = float(self.model.opt.timestep)
        if not math.isfinite(dt) or dt <= 0.0:
            dt = 0.0025
        self.substeps_per_frame = max(1, int(round(self.frame_period_s / dt)))
        self.sim_dt_per_frame_s = self.substeps_per_frame * dt

        self._camera_lock = threading.Lock()
        self._camera_gen = 0
        self._rendered_camera_gen = 0
        self._available_cameras = [self.model.camera(i).name for i in range(self.model.ncam)]
        if camera in self._available_cameras:
            self._active_camera = camera
        elif "studio_workstation" in self._available_cameras:
            self._active_camera = "studio_workstation"
        else:
            self._active_camera = self._available_cameras[0]

        self._layout = self._scene_meta["layout"]
        mujoco.mj_forward(self.model, self.data)
        sensor_names = ("head", "left_wrist", "right_wrist")
        if self._active_camera not in sensor_names:
            overview_preset = self._active_camera
        elif "studio_workstation" in self._available_cameras:
            overview_preset = "studio_workstation"
        elif "studio_overview" in self._available_cameras:
            overview_preset = "studio_overview"
        else:
            overview_preset = self._available_cameras[0]
        ov_cam_id = int(self.model.camera(overview_preset).id)
        preset_fovy = float(self.model.cam_fovy[ov_cam_id])
        if math.isfinite(preset_fovy) and 1.0 <= preset_fovy <= 160.0:
            self.model.vis.global_.fovy = preset_fovy
        if (
            overview_preset == "studio_workstation"
            and "workstation_cam_pos" in self._layout
            and "workstation_lookat" in self._layout
        ):
            self._default_orbit: dict[str, Any] = _orbit_from_pos_lookat(
                self._layout["workstation_cam_pos"],
                self._layout["workstation_lookat"],
            )
        else:
            cam_pos = np.asarray(self.data.cam_xpos[ov_cam_id], dtype=np.float64)
            cam_mat = np.asarray(self.data.cam_xmat[ov_cam_id], dtype=np.float64).reshape(3, 3)
            fwd = -cam_mat[:, 2]
            ref_target = np.asarray(self._layout.get("workstation_lookat", (0.2, 0.0, 0.85)), dtype=np.float64)
            proj = float(np.dot(ref_target - cam_pos, fwd))
            dist = proj if (math.isfinite(proj) and 0.5 <= proj <= 10.0) else 2.0
            lookat = cam_pos + fwd * dist
            self._default_orbit = _orbit_from_pos_lookat(cam_pos.tolist(), lookat.tolist())
        self._free_orbit: dict[str, Any] | None = None
        self._base_xy = np.array(self._layout["base_xyz"][:2], dtype=np.float64)
        self._base_yaw = float(self._layout["base_yaw"])
        self._cos_y = math.cos(self._base_yaw)
        self._sin_y = math.sin(self._base_yaw)
        self._table_top_z = float(self._layout["table_top_z"])
        self._z_offset = (self._table_top_z + 0.03) - 0.85
        self._target_world = np.array(self._layout["target_world_xyz"], dtype=np.float64)

        self._joint_names = list(DEFAULT_JOINT_NAMES)
        self._joint_qpos_map = {
            self.model.joint(i).name: int(self.model.jnt_qposadr[i])
            for i in range(self.model.njnt)
            if self.model.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        }
        self._joint_qvel_map = {
            self.model.joint(i).name: int(self.model.jnt_dofadr[i])
            for i in range(self.model.njnt)
            if self.model.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        }
        self._act_id = {self.model.actuator(i).name: i for i in range(self.model.nu)}

        all_left_arm = (
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        )
        all_right_arm = (
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        )
        self._left_arm_joints = [n for n in all_left_arm if n in self._joint_qpos_map]
        self._right_arm_joints = [n for n in all_right_arm if n in self._joint_qpos_map]
        self._left_qpos_idx = [self._joint_qpos_map[n] for n in self._left_arm_joints]
        self._left_dof_idx = [self._joint_qvel_map[n] for n in self._left_arm_joints]
        self._right_qpos_idx = [self._joint_qpos_map[n] for n in self._right_arm_joints]
        self._right_dof_idx = [self._joint_qvel_map[n] for n in self._right_arm_joints]

        self._left_site_id = int(self.model.site("left_tcp").id)
        self._right_site_id = int(self.model.site("right_tcp").id)
        try:
            self._left_grasp_site_id = int(self.model.site("left_grasp_tcp").id)
        except KeyError:
            self._left_grasp_site_id = self._left_site_id

        self._contact_grasp_mode = bool(
            self._is_real_g1 and self._scene_meta["scene_id"] == "g1-nearbench-blocks"
        )
        self._left_act_ids = [self._act_id[n] for n in self._left_arm_joints if n in self._act_id]
        self._left_kp = np.array(
            [
                float(self.model.actuator_gainprm[self._act_id[n], 0]) if n in self._act_id else 80.0
                for n in self._left_arm_joints
            ],
            dtype=np.float64,
        )
        self._left_desired_q = np.zeros(len(self._left_arm_joints), dtype=np.float64)
        self._left_integral = np.zeros(len(self._left_arm_joints), dtype=np.float64)
        self._finger_body_map: dict[int, str] = {}
        for fname in FINGER_LINK_NAMES:
            try:
                self._finger_body_map[int(self.model.body(fname).id)] = fname
            except KeyError:
                pass
        self._contact_fingers: list[str] = []
        self._bilateral_contact = False
        self._initial_block_z = float(self._table_top_z + 0.025)
        self._lift_m = 0.0
        self._max_lift_m = 0.0
        self._lift_verified = False
        self._target_dist_m = 0.0
        self._ever_bilateral_contact = False
        self._clear_vr_anchors()

        self._dynamic_bodies: list[dict[str, Any]] = []
        for bname in self._layout["dynamic_prefixes"]:
            try:
                bid = int(self.model.body(bname).id)
                jadr = int(self.model.body_jntadr[bid])
                if jadr >= 0 and self.model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
                    self._dynamic_bodies.append(
                        {
                            "name": bname,
                            "body_id": bid,
                            "qpos_adr": int(self.model.jnt_qposadr[jadr]),
                            "dof_adr": int(self.model.jnt_dofadr[jadr]),
                        }
                    )
            except KeyError:
                continue
        self._primary_dyn = self._dynamic_bodies[0]

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._render_ready = threading.Event()
        self._render_error: BaseException | None = None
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
            initial_phase="ready",
            initial_message=f"MuJoCo ready ({self._scene_meta['scene_id']})",
        )
        self._phase = "ready"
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
        self._prev_right_grip_held = False
        self._left_fk_anchor_world: np.ndarray | None = None
        self._left_pose_anchor_world: np.ndarray | None = None
        self._right_fk_anchor_world: np.ndarray | None = None
        self._right_pose_anchor_world: np.ndarray | None = None

        # Command state
        self._pending_vr_pose: dict[str, Any] | None = None
        self._pending_vr_pose_at: float = 0.0
        self._pending_joint_cmd: dict[str, float] | None = None
        self._epoch_fence_ts_ns: int = 0
        self._epoch_fence_wall_ns: int = 0
        self._grasped_by: str | None = None
        self._grasped_body: dict[str, Any] | None = None
        self._last_time_ns = 0
        self._reset_pending = False
        self._manual_steps_pending = 0
        self._commands_received = 0
        self._frames_published = 0

        self._apply_home_stance()

        self._data_sock: socket.socket | None = None
        self._http_server: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self.control_port = 0
        self.data_port = 0

    def _robot_to_world_xyz(self, xyz: Any) -> np.ndarray:
        rx, ry, rz = float(xyz[0]), float(xyz[1]), float(xyz[2])
        wx = self._base_xy[0] + self._cos_y * rx - self._sin_y * ry
        wy = self._base_xy[1] + self._sin_y * rx + self._cos_y * ry
        if self._contact_grasp_mode:
            wz = max(0.735, min(1.05, rz + self._z_offset))
        else:
            wz = max(self._table_top_z + 0.025, min(self._table_top_z + 0.55, rz + self._z_offset))
        return np.array([wx, wy, wz], dtype=np.float64)

    def _world_to_robot_xyz(self, wxyz: np.ndarray) -> list[float]:
        dx = float(wxyz[0]) - self._base_xy[0]
        dy = float(wxyz[1]) - self._base_xy[1]
        rx = self._cos_y * dx + self._sin_y * dy
        ry = -self._sin_y * dx + self._cos_y * dy
        rz = float(wxyz[2]) - self._z_offset
        return [round(rx, 4), round(ry, 4), round(rz, 4)]

    def _apply_home_stance(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        angles = dict(G1_HOME_ANGLES)
        if self._contact_grasp_mode:
            angles.update(READY_ARM_YAW_MINUS90)
            angles.update(FIXED_CONTROLLER_TARGETS)
            angles["left_dex1_finger_joint_1"] = FINGER_OPEN_POS
            angles["left_dex1_finger_joint_2"] = FINGER_OPEN_POS
        for jname, val in angles.items():
            qadr = self._joint_qpos_map.get(jname)
            if qadr is not None:
                self.data.qpos[qadr] = val
            act = self._act_id.get(jname)
            if act is not None:
                self.data.ctrl[act] = val
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._left_desired_q = self.data.qpos[self._left_qpos_idx].copy()
        self._left_integral = np.zeros(len(self._left_arm_joints), dtype=np.float64)
        self._grasped_by = None
        self._grasped_body = None
        self._contact_fingers = []
        self._bilateral_contact = False
        self._ever_bilateral_contact = False
        self._clear_vr_anchors()
        self._initial_block_z = float(self.data.xpos[self._primary_dyn["body_id"]][2])
        self._lift_m = 0.0
        self._max_lift_m = 0.0
        self._lift_verified = False
        bpos = self.data.xpos[self._primary_dyn["body_id"]]
        self._target_dist_m = float(np.linalg.norm(bpos[:2] - self._target_world[:2]))
        self._task_success = False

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
            "backend_id": "mujoco-g1-studio" if self._is_real_g1 else "mujoco-g1-fallback",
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
                    self._prev_right_grip_held = False
                    self._clear_vr_anchors()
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
                elif action == "estop":
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._set_epoch_fence_locked()
                    self._prev_left_grip_held = False
                    self._prev_right_grip_held = False
                    self._clear_vr_anchors()
                    self._left_desired_q = self.data.qpos[self._left_qpos_idx].copy()
                    self._left_integral[:] = 0.0
                elif action == "rearm":
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._clear_vr_anchors()
                    self._set_epoch_fence_locked()
                elif action == "stop":
                    self._manual_steps_pending = 0
                    self._pending_vr_pose = None
                    self._pending_joint_cmd = None
                    self._clear_vr_anchors()
                    self._set_epoch_fence_locked()
            self._sync_ctrl_fields_locked()
            resp["snapshot"] = self._snapshot_locked()
        return resp

    def _clear_vr_anchors(self) -> None:
        self._left_fk_anchor_world = None
        self._left_pose_anchor_world = None
        self._right_fk_anchor_world = None
        self._right_pose_anchor_world = None

    def _solve_arm_ik_to_ctrl(
        self,
        site_id: int,
        qpos_idx: list[int],
        dof_idx: list[int],
        joint_names: list[str],
        target_world: np.ndarray,
    ) -> None:
        """Damped-least-squares Jacobian IK update onto `data.ctrl` without corrupting live `qpos`."""
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        q_cur = self.data.qpos[qpos_idx].copy()
        prev_ctrl = np.array(
            [
                float(self.data.ctrl[self._act_id[name]])
                if name in self._act_id
                else float(q_cur[k])
                for k, name in enumerate(joint_names)
            ],
            dtype=np.float64,
        )
        for _ in range(12):
            mujoco.mj_forward(self.model, self.data)
            cur = self.data.site_xpos[site_id]
            err = target_world - cur
            if float(np.linalg.norm(err)) < 0.006:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
            j_arm = jacp[:, dof_idx]
            jjt = j_arm @ j_arm.T + 0.02 * np.eye(3)
            dq = j_arm.T @ np.linalg.solve(jjt, err)
            dq = np.clip(dq, -0.35, 0.35)
            for k, qadr in enumerate(qpos_idx):
                j_id = int(self.model.joint(joint_names[k]).id)
                lo, hi = self.model.jnt_range[j_id]
                self.data.qpos[qadr] = float(np.clip(self.data.qpos[qadr] + 0.65 * dq[k], lo, hi))
        target_q = self.data.qpos[qpos_idx].copy()
        self.data.qpos[qpos_idx] = q_cur
        mujoco.mj_forward(self.model, self.data)
        for k, name in enumerate(joint_names):
            act = self._act_id.get(name)
            if act is not None:
                j_id = int(self.model.joint(name).id)
                lo, hi = self.model.jnt_range[j_id]
                step_lo = max(float(lo), prev_ctrl[k] - MAX_ARM_JOINT_STEP_RAD)
                step_hi = min(float(hi), prev_ctrl[k] + MAX_ARM_JOINT_STEP_RAD)
                self.data.ctrl[act] = float(np.clip(target_q[k], step_lo, step_hi))

    def _solve_arm_ik_6dof(
        self,
        site_id: int,
        qpos_idx: list[int],
        dof_idx: list[int],
        joint_names: list[str],
        target_world: np.ndarray,
        target_rot: np.ndarray,
        warm_start: np.ndarray,
    ) -> np.ndarray:
        """6-DoF damped-least-squares Jacobian IK on position + orientation without mutating live state."""
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        q_cur = self.data.qpos[qpos_idx].copy()
        self.data.qpos[qpos_idx] = warm_start
        for _ in range(30):
            mujoco.mj_forward(self.model, self.data)
            cur_pos = self.data.site_xpos[site_id]
            cur_rot = self.data.site_xmat[site_id].reshape(3, 3)
            pos_err = target_world - cur_pos
            rot_err = 0.5 * (
                np.cross(cur_rot[:, 0], target_rot[:, 0])
                + np.cross(cur_rot[:, 1], target_rot[:, 1])
                + np.cross(cur_rot[:, 2], target_rot[:, 2])
            )
            err = np.concatenate([pos_err, 0.45 * rot_err])
            if float(np.linalg.norm(pos_err)) < 0.002 and float(np.linalg.norm(rot_err)) < 0.02:
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, site_id)
            j_arm = np.vstack([jacp[:, dof_idx], 0.45 * jacr[:, dof_idx]])
            jjt = j_arm @ j_arm.T + 0.005 * np.eye(6)
            dq = j_arm.T @ np.linalg.solve(jjt, err)
            dq = np.clip(dq, -0.30, 0.30)
            for k, qadr in enumerate(qpos_idx):
                j_id = int(self.model.joint(joint_names[k]).id)
                lo, hi = self.model.jnt_range[j_id]
                self.data.qpos[qadr] = float(np.clip(self.data.qpos[qadr] + 0.70 * dq[k], lo, hi))
        target_q = self.data.qpos[qpos_idx].copy()
        for k, name in enumerate(joint_names):
            j_id = int(self.model.joint(name).id)
            lo, hi = self.model.jnt_range[j_id]
            step_lo = max(float(lo), float(warm_start[k]) - MAX_ARM_JOINT_STEP_RAD)
            step_hi = min(float(hi), float(warm_start[k]) + MAX_ARM_JOINT_STEP_RAD)
            target_q[k] = float(np.clip(target_q[k], step_lo, step_hi))
        self.data.qpos[qpos_idx] = q_cur
        mujoco.mj_forward(self.model, self.data)
        return target_q

    def _apply_finger_ctrl(self, side: str, grip: float) -> None:
        g = float(np.clip(grip, 0.0, 1.0))
        if self._contact_grasp_mode and side == "left":
            # Match `grasp_task.py`: +0.0245 open, -0.020 closed clamp.
            target = FINGER_OPEN_POS * (1.0 - g) + FINGER_CLOSE_POS * g
        else:
            target = 0.022 * (1.0 - g) - 0.015 * g
        for suffix in ("1", "2"):
            act = self._act_id.get(f"{side}_dex1_finger_joint_{suffix}")
            if act is not None:
                self.data.ctrl[act] = target

    def _apply_contact_arm_control(self, dt: float) -> None:
        error = self._left_desired_q - self.data.qpos[self._left_qpos_idx]
        self._left_integral = np.clip(self._left_integral + 0.4 * dt * error, -0.1, 0.1)
        ff = np.clip(self.data.qfrc_bias[self._left_dof_idx] / np.maximum(self._left_kp, 1.0), -0.2, 0.2)
        for k, name in enumerate(self._left_arm_joints):
            act = self._act_id.get(name)
            if act is None:
                continue
            j_id = int(self.model.joint(name).id)
            lo, hi = self.model.jnt_range[j_id]
            self.data.ctrl[act] = float(np.clip(self._left_desired_q[k] + ff[k] + self._left_integral[k], lo, hi))
        waist_act = self._act_id.get("waist_pitch_joint")
        if waist_act is not None:
            self.data.ctrl[waist_act] = FIXED_CONTROLLER_TARGETS["waist_pitch_joint"]

    def _inspect_block_finger_contacts(self) -> list[str]:
        block_bid = self._primary_dyn["body_id"]
        fingers: set[str] = set()
        for idx in range(int(self.data.ncon)):
            con = self.data.contact[idx]
            b1 = int(self.model.geom_bodyid[int(con.geom1)])
            b2 = int(self.model.geom_bodyid[int(con.geom2)])
            if b1 == block_bid and b2 in self._finger_body_map:
                fingers.add(self._finger_body_map[b2])
            elif b2 == block_bid and b1 in self._finger_body_map:
                fingers.add(self._finger_body_map[b1])
        return sorted(fingers)

    def _apply_commands_and_step(self, substeps: int) -> None:
        if self._reset_pending:
            self._reset_pending = False
            self._apply_home_stance()
            self._sim_tick = 0
            self._last_time_ns = 0

        vr_pose_fresh_held = False
        if self._pending_vr_pose is not None:
            p = self._pending_vr_pose
            stale = (time.monotonic() - self._pending_vr_pose_at) > 0.5
            vr_pose_fresh_held = (not stale) and bool(p.get("left_grip_held") or p.get("right_grip_held"))

        if self._pending_joint_cmd is not None:
            jmap = self._pending_joint_cmd
            self._pending_joint_cmd = None
            if not vr_pose_fresh_held:
                for name, val in jmap.items():
                    if not math.isfinite(val):
                        continue
                    act = self._act_id.get(name) or self._act_id.get(f"{name}_joint")
                    if act is not None:
                        self.data.ctrl[act] = float(val)

        if self._pending_vr_pose is not None:
            pose = self._pending_vr_pose
            stale_watchdog = (time.monotonic() - self._pending_vr_pose_at) > 0.5
            left_held = False if stale_watchdog else bool(pose.get("left_grip_held"))
            right_held = False if stale_watchdog else bool(pose.get("right_grip_held"))
            left_site = self._left_grasp_site_id if self._contact_grasp_mode else self._left_site_id
            base_z_lo = 0.735 if self._contact_grasp_mode else self._table_top_z + 0.025
            base_z_hi = 1.05 if self._contact_grasp_mode else self._table_top_z + 0.55

            if left_held:
                cur_l_pose = self._robot_to_world_xyz(pose.get("left_xyz", [0.30, 0.20, 1.00]))
                if not self._prev_left_grip_held or self._left_fk_anchor_world is None or self._left_pose_anchor_world is None:
                    # Rising edge: anchor at measured FK wrist pose so delta=0 produces zero lunge.
                    self._left_fk_anchor_world = self.data.site_xpos[left_site].copy()
                    self._left_pose_anchor_world = cur_l_pose.copy()
                    if self._contact_grasp_mode:
                        self._left_integral[:] = 0.0
                else:
                    delta_l = cur_l_pose - self._left_pose_anchor_world
                    if float(np.linalg.norm(delta_l)) >= 1e-3:
                        l_world = self._left_fk_anchor_world + delta_l
                        anchor_lz = float(self._left_fk_anchor_world[2])
                        l_world[2] = float(np.clip(l_world[2], min(base_z_lo, anchor_lz), max(base_z_hi, anchor_lz)))
                        if self._contact_grasp_mode:
                            self._left_desired_q = self._solve_arm_ik_6dof(
                                self._left_grasp_site_id,
                                self._left_qpos_idx,
                                self._left_dof_idx,
                                self._left_arm_joints,
                                l_world,
                                ROTATION_YAW_MINUS90,
                                self._left_desired_q,
                            )
                        else:
                            self._solve_arm_ik_to_ctrl(
                                self._left_site_id, self._left_qpos_idx, self._left_dof_idx, self._left_arm_joints, l_world
                            )
            elif self._prev_left_grip_held:
                # Release-stop: immediately halt left arm at measured qpos instead of chasing stale desired.
                self._left_fk_anchor_world = None
                self._left_pose_anchor_world = None
                self._left_desired_q = self.data.qpos[self._left_qpos_idx].copy()
                self._left_integral[:] = 0.0
                for name, qadr in zip(self._left_arm_joints, self._left_qpos_idx):
                    act = self._act_id.get(name)
                    if act is not None:
                        self.data.ctrl[act] = float(self.data.qpos[qadr])

            if right_held:
                cur_r_pose = self._robot_to_world_xyz(pose.get("right_xyz", [0.30, -0.20, 1.00]))
                if not self._prev_right_grip_held or self._right_fk_anchor_world is None or self._right_pose_anchor_world is None:
                    self._right_fk_anchor_world = self.data.site_xpos[self._right_site_id].copy()
                    self._right_pose_anchor_world = cur_r_pose.copy()
                else:
                    delta_r = cur_r_pose - self._right_pose_anchor_world
                    if float(np.linalg.norm(delta_r)) >= 1e-3:
                        r_world = self._right_fk_anchor_world + delta_r
                        anchor_rz = float(self._right_fk_anchor_world[2])
                        r_world[2] = float(np.clip(r_world[2], min(base_z_lo, anchor_rz), max(base_z_hi, anchor_rz)))
                        self._solve_arm_ik_to_ctrl(
                            self._right_site_id, self._right_qpos_idx, self._right_dof_idx, self._right_arm_joints, r_world
                        )
            elif self._prev_right_grip_held:
                self._right_fk_anchor_world = None
                self._right_pose_anchor_world = None
                for name, qadr in zip(self._right_arm_joints, self._right_qpos_idx):
                    act = self._act_id.get(name)
                    if act is not None:
                        self.data.ctrl[act] = float(self.data.qpos[qadr])
            self._prev_left_grip_held = left_held
            self._prev_right_grip_held = right_held
            l_grip = float(np.clip(pose.get("left_gripper", 0.0), 0.0, 1.0))
            r_grip = float(np.clip(pose.get("right_gripper", 0.0), 0.0, 1.0))
            self._apply_finger_ctrl("left", l_grip)
            self._apply_finger_ctrl("right", r_grip)

            if not self._contact_grasp_mode:
                if self._grasped_by is None:
                    best = None
                    for side, held, grip, site_id in (
                        ("left", bool(pose.get("left_grip_held")), l_grip, self._left_site_id),
                        ("right", bool(pose.get("right_grip_held")), r_grip, self._right_site_id),
                    ):
                        if held and grip >= 0.65:
                            tcp = self.data.site_xpos[site_id]
                            for dyn in self._dynamic_bodies:
                                bpos = self.data.xpos[dyn["body_id"]]
                                dist = float(np.linalg.norm(tcp - bpos))
                                if dist <= 0.14 and (best is None or dist < best[0]):
                                    best = (dist, side, dyn)
                    if best is not None:
                        _, self._grasped_by, self._grasped_body = best
                else:
                    grip_val = l_grip if self._grasped_by == "left" else r_grip
                    if grip_val < 0.35:
                        self._grasped_by = None
                        self._grasped_body = None

        if self._estop_latched:
            for name, act in self._act_id.items():
                if "finger" in name:
                    continue
                qadr = self._joint_qpos_map.get(name)
                if qadr is not None:
                    self.data.ctrl[act] = float(self.data.qpos[qadr])

        dt_total = substeps * float(self.model.opt.timestep)
        if self._contact_grasp_mode and not self._estop_latched:
            self._apply_contact_arm_control(dt_total)

        for _ in range(substeps):
            if (
                not self._contact_grasp_mode
                and self._grasped_by is not None
                and self._grasped_body is not None
                and not self._estop_latched
            ):
                site_id = self._left_site_id if self._grasped_by == "left" else self._right_site_id
                tcp = self.data.site_xpos[site_id].copy()
                tcp[2] = max(self._table_top_z + 0.025, float(tcp[2]))
                qadr = self._grasped_body["qpos_adr"]
                dadr = self._grasped_body["dof_adr"]
                self.data.qpos[qadr : qadr + 3] = tcp
                self.data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_step(self.model, self.data)

        self._sim_tick += 1
        if self._phase == "recording":
            self._recorded_frames += 1

        bpos = self.data.xpos[self._primary_dyn["body_id"]]
        bspeed = float(np.linalg.norm(self.data.qvel[self._primary_dyn["dof_adr"] : self._primary_dyn["dof_adr"] + 3]))
        xy_dist = float(np.linalg.norm(bpos[:2] - self._target_world[:2]))
        self._target_dist_m = xy_dist
        if self._contact_grasp_mode:
            fingers = self._inspect_block_finger_contacts()
            self._contact_fingers = fingers
            self._bilateral_contact = len(fingers) == 2
            if self._bilateral_contact:
                self._ever_bilateral_contact = True
            self._lift_m = float(bpos[2] - self._initial_block_z)
            self._max_lift_m = max(self._max_lift_m, self._lift_m)
            if self._bilateral_contact and self._lift_m >= 0.025:
                self._lift_verified = True
            left_f1 = float(self.data.qpos[self._joint_qpos_map["left_dex1_finger_joint_1"]])
            left_f2 = float(self.data.qpos[self._joint_qpos_map["left_dex1_finger_joint_2"]])
            left_finger_open = min(left_f1, left_f2) > 0.015
            self._task_success = bool(
                self._lift_verified
                and not fingers
                and xy_dist <= 0.035
                and abs(float(bpos[2]) - 0.74) <= 0.012
                and bspeed < 0.05
                and left_finger_open
            )
        else:
            self._task_success = bool(
                self._grasped_by is None
                and xy_dist <= 0.13
                and abs(float(bpos[2]) - (self._table_top_z + 0.02)) <= 0.06
                and bspeed < 0.25
            )

    def _collect_joint_vectors(self) -> tuple[list[float], list[float]]:
        positions: list[float] = []
        velocities: list[float] = []
        for name in self._joint_names:
            if name == "left_dex1_gripper":
                raw = float(self.data.qpos[self._joint_qpos_map["left_dex1_finger_joint_1"]])
                positions.append(float(np.clip((0.022 - raw) / 0.037, 0.0, 1.0)))
                velocities.append(0.0)
            elif name == "right_dex1_gripper":
                raw = float(self.data.qpos[self._joint_qpos_map["right_dex1_finger_joint_1"]])
                positions.append(float(np.clip((0.022 - raw) / 0.037, 0.0, 1.0)))
                velocities.append(0.0)
            else:
                jkey = name if name in self._joint_qpos_map else f"{name}_joint"
                if jkey in self._joint_qpos_map:
                    positions.append(float(self.data.qpos[self._joint_qpos_map[jkey]]))
                    velocities.append(float(self.data.qvel[self._joint_qvel_map[jkey]]))
                else:
                    positions.append(0.0)
                    velocities.append(0.0)
        return positions, velocities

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
                target=self._client_reader_loop, args=(conn,), name="dsim-mujoco-rx", daemon=True
            )
            t.start()

    def _resolve_mj_camera(self, logical_name: str, active_cam: str | None = None) -> str:
        if logical_name in self._available_cameras:
            return logical_name
        if logical_name == "overview" and "studio_workstation" in self._available_cameras:
            return "studio_workstation"
        if logical_name == "overview" and "studio_overview" in self._available_cameras:
            return "studio_overview"
        return active_cam if active_cam is not None else self._active_camera

    def _sim_render_loop(self) -> None:
        renderer_main = None
        renderer_wrist = None
        try:
            renderer_main = mujoco.Renderer(self.model, height=self.height, width=self.width)
            renderer_wrist = (
                mujoco.Renderer(self.model, height=240, width=320) if self._stream_cameras else None
            )
            render_data = mujoco.MjData(self.model)
            free_cam = mujoco.MjvCamera()
            sensor_cameras = ("head", "left_wrist", "right_wrist")
            overview_cameras = ("overview", "studio_workstation", "studio_overview")
            self._render_ready.set()
            next_tick = time.monotonic()
            while not self._stop_event.is_set():
                img_frames: list[bytes] = []
                with self._camera_lock:
                    free_orbit = dict(self._free_orbit) if self._free_orbit is not None else None
                    active_cam_snap = self._active_camera
                    cam_gen = self._camera_gen
                # Hold self._lock ONLY for physics stepping + snapshot copy, never across 4-camera rendering.
                with self._lock:
                    should_step = (not self._paused) or (self._manual_steps_pending > 0) or self._reset_pending
                    if self._manual_steps_pending > 0:
                        self._manual_steps_pending -= 1
                    if should_step:
                        self._apply_commands_and_step(self.substeps_per_frame)
                        sim_ns = max(self._last_time_ns + 1, int(round(self.data.time * 1e9)))
                        self._last_time_ns = sim_ns
                    else:
                        sim_ns = self._last_time_ns
                    positions, velocities = self._collect_joint_vectors()
                    render_data.time = float(self.data.time)
                    render_data.qpos[:] = self.data.qpos
                    render_data.qvel[:] = self.data.qvel
                    if self.model.nmocap > 0:
                        render_data.mocap_pos[:] = self.data.mocap_pos
                        render_data.mocap_quat[:] = self.data.mocap_quat
                    if self.model.nu > 0:
                        render_data.ctrl[:] = self.data.ctrl
                    if self.model.na > 0:
                        render_data.act[:] = self.data.act
                    mujoco.mj_kinematics(self.model, render_data)
                    mujoco.mj_comPos(self.model, render_data)
                    if self.model.ntendon > 0:
                        mujoco.mj_tendon(self.model, render_data)
                    mujoco.mj_camlight(self.model, render_data)

                if free_orbit is not None:
                    free_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    free_cam.fixedcamid = -1
                    free_cam.trackbodyid = -1
                    free_cam.azimuth = float(free_orbit["azimuth"])
                    free_cam.elevation = float(free_orbit["elevation"])
                    free_cam.distance = float(free_orbit["distance"])
                    free_cam.lookat[0] = float(free_orbit["lookat"][0])
                    free_cam.lookat[1] = float(free_orbit["lookat"][1])
                    free_cam.lookat[2] = float(free_orbit["lookat"][2])
                if self._stream_cameras:
                    for logical_cam in self._stream_cameras:
                        mj_cam = self._resolve_mj_camera(logical_cam, active_cam_snap) if logical_cam != "overview" else (
                            active_cam_snap if active_cam_snap not in sensor_cameras else self._resolve_mj_camera(logical_cam, active_cam_snap)
                        )
                        is_wrist = logical_cam in ("left_wrist", "right_wrist")
                        ren = renderer_wrist if (is_wrist and renderer_wrist is not None) else renderer_main
                        cw, ch = (320, 240) if (is_wrist and renderer_wrist is not None) else (self.width, self.height)
                        if free_orbit is not None and logical_cam in overview_cameras:
                            ren.update_scene(render_data, camera=free_cam)
                        else:
                            ren.update_scene(render_data, camera=mj_cam)
                        rgb = ren.render()
                        blob = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
                        img_frames.append(
                            pack_dsim_frame(
                                TAG_IMAGE,
                                encode_wire_image_meta(sim_ns, logical_cam, cw, ch, IMAGE_ENCODING_RGB8),
                                blob,
                            )
                        )
                else:
                    cam_name = active_cam_snap
                    if free_orbit is not None and cam_name not in sensor_cameras:
                        renderer_main.update_scene(render_data, camera=free_cam)
                    else:
                        renderer_main.update_scene(render_data, camera=cam_name)
                    rgb = renderer_main.render()
                    blob = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
                    img_frames.append(
                        pack_dsim_frame(
                            TAG_IMAGE,
                            encode_wire_image_meta(sim_ns, cam_name, self.width, self.height, IMAGE_ENCODING_RGB8),
                            blob,
                        )
                    )
                time_frame = pack_dsim_frame(TAG_TIME, encode_wire_time(sim_ns))
                js_frame = pack_dsim_frame(
                    TAG_JOINT_STATE,
                    encode_wire_joint_state(sim_ns, "g1_base", self._joint_names, positions, velocities),
                )
                self._broadcast(time_frame + js_frame + b"".join(img_frames))
                with self._camera_lock:
                    self._rendered_camera_gen = cam_gen
                with self._lock:
                    self._frames_published += 1
                next_tick += self.frame_period_s
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0:
                    self._stop_event.wait(sleep_s)
                else:
                    next_tick = time.monotonic()
        except BaseException as exc:
            self._render_error = exc
            self._stop_event.set()
            self._render_ready.set()
            with self._clients_lock:
                for conn in list(self._clients):
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._clients.clear()
        finally:
            if renderer_wrist is not None:
                renderer_wrist.close()
            if renderer_main is not None:
                renderer_main.close()
            self._render_ready.set()
            with self._clients_lock:
                for conn in list(self._clients):
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._clients.clear()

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
                    if server_ref._render_error is not None:
                        self._send_json(503, {"ok": False, "error": str(server_ref._render_error)})
                        return
                    with server_ref._camera_lock:
                        active_cam_h = server_ref._active_camera
                        default_orbit_h = dict(server_ref._default_orbit)
                    with server_ref._lock:
                        snap = server_ref._snapshot_locked()
                        bpos = server_ref.data.xpos[server_ref._primary_dyn["body_id"]]
                        stats = {
                            "ok": True,
                            "profile_id": server_ref.profile_id,
                            "backend": "mujoco-g1-studio" if server_ref._is_real_g1 else "mujoco-g1-fallback",
                            "model_kind": server_ref._scene_meta["model_kind"],
                            "scene_id": server_ref._scene_meta["scene_id"],
                            "scene_title": server_ref._scene_meta["scene_title"],
                            "camera": active_cam_h,
                            "available_cameras": server_ref._available_cameras,
                            "default_orbit": default_orbit_h,
                            "publish_hz": server_ref.publish_hz,
                            "substeps_per_frame": server_ref.substeps_per_frame,
                            "sim_dt_per_frame_s": round(server_ref.sim_dt_per_frame_s, 6),
                            "nmesh": int(server_ref.model.nmesh),
                            "nbody": int(server_ref.model.nbody),
                            "mujoco_version": mujoco.__version__,
                            "control_port": server_ref.control_port,
                            "data_port": server_ref.data_port,
                            "frames_published": server_ref._frames_published,
                            "commands_received": server_ref._commands_received,
                            "primary_object": server_ref._primary_dyn["name"],
                            "cube_xyz": [round(float(v), 4) for v in bpos],
                            "cube_robot_xyz": server_ref._world_to_robot_xyz(bpos),
                            "grasped_by": server_ref._grasped_by,
                            "physics_mode": "contact_real" if server_ref._contact_grasp_mode else "kinematic_assist",
                            "sim_time": round(float(server_ref.data.time), 4),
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
                    self._send_json(200, stats)
                elif path == "/capabilities":
                    self._send_json(200, server_ref.capabilities())
                elif path == "/camera":
                    with server_ref._camera_lock:
                        free = dict(server_ref._free_orbit) if server_ref._free_orbit is not None else None
                        cam_info = {
                            "ok": True,
                            "camera": server_ref._active_camera,
                            "mode": "free" if free is not None else "preset",
                            "available": list(server_ref._available_cameras),
                            "default_orbit": dict(server_ref._default_orbit),
                            "orbit": free if free is not None else dict(server_ref._default_orbit),
                            "publish_hz": server_ref.publish_hz,
                            "camera_gen": server_ref._camera_gen,
                            "rendered_camera_gen": server_ref._rendered_camera_gen,
                        }
                    self._send_json(200, cam_info)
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
                    if payload.get("reset_orbit") is True:
                        cam = str(payload.get("camera") or "").strip()
                        with server_ref._camera_lock:
                            if cam:
                                if cam not in server_ref._available_cameras:
                                    self._send_json(
                                        400,
                                        {"ok": False, "error": f"Unknown camera {cam!r}", "available": server_ref._available_cameras},
                                    )
                                    return
                                server_ref._active_camera = cam
                            server_ref._free_orbit = None
                            server_ref._camera_gen += 1
                            cam_gen = server_ref._camera_gen
                            active = server_ref._active_camera
                            default_orbit = dict(server_ref._default_orbit)
                        self._send_json(200, {"ok": True, "mode": "preset", "camera": active, "default_orbit": default_orbit, "camera_gen": cam_gen})
                        return
                    if "orbit" in payload:
                        try:
                            validated = _validate_orbit_payload(payload["orbit"])
                        except ValueError as exc:
                            self._send_json(400, {"ok": False, "error": str(exc)})
                            return
                        with server_ref._camera_lock:
                            server_ref._free_orbit = validated
                            server_ref._camera_gen += 1
                            cam_gen = server_ref._camera_gen
                            active = server_ref._active_camera
                        self._send_json(200, {"ok": True, "mode": "free", "camera": active, "orbit": validated, "camera_gen": cam_gen})
                        return
                    cam = str(payload.get("camera") or "").strip()
                    with server_ref._camera_lock:
                        if cam not in server_ref._available_cameras:
                            self._send_json(
                                400,
                                {"ok": False, "error": f"Unknown camera {cam!r}", "available": server_ref._available_cameras},
                            )
                            return
                        server_ref._active_camera = cam
                        server_ref._free_orbit = None
                        server_ref._camera_gen += 1
                        cam_gen = server_ref._camera_gen
                    self._send_json(200, {"ok": True, "mode": "preset", "camera": cam, "camera_gen": cam_gen})
                    return
                if path in ("/control", "/command"):
                    self._send_json(200, server_ref.handle_control(payload))
                    return
                self._send_json(404, {"error": f"Unknown path {path}"})

        return Handler

    def start(self, wait_ready_timeout: float = 15.0) -> None:
        self._stop_event.clear()
        self._render_ready.clear()
        self._render_error = None
        self._data_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._data_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._data_sock.bind((self.host, self.requested_data_port))
        self._data_sock.listen(8)
        self.data_port = int(self._data_sock.getsockname()[1])

        self._http_server = ThreadingHTTPServer((self.host, self.requested_control_port), self._make_handler())
        self.control_port = int(self._http_server.server_address[1])

        http_t = threading.Thread(target=self._http_server.serve_forever, name="dsim-mujoco-http", daemon=True)
        acc_t = threading.Thread(target=self._accept_loop, name="dsim-mujoco-accept", daemon=True)
        sim_t = threading.Thread(target=self._sim_render_loop, name="dsim-mujoco-sim", daemon=True)
        self._threads = [http_t, acc_t, sim_t]
        for t in self._threads:
            t.start()
        ready = self._render_ready.wait(timeout=wait_ready_timeout)
        if self._render_error is not None:
            err = self._render_error
            self.stop()
            raise RuntimeError(f"MuJoCo render thread failed to start: {err}") from err
        if not ready:
            self.stop()
            raise TimeoutError(f"MuJoCo render thread did not become ready within {wait_ready_timeout}s")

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
            t.join(timeout=3.0)
        self._threads.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Unitree G1 + Studio workshop MuJoCo DSIM server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=18510)
    parser.add_argument("--data-port", type=int, default=18511)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--profile", default="unitree_g1_23dof_dex1")
    parser.add_argument("--scene", "--scene-id", dest="scene", default=DEFAULT_SCENE_ID)
    parser.add_argument("--mjcf-path", dest="mjcf_path", default=None)
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument(
        "--stream-cameras",
        default="studio_workstation,head,left_wrist,right_wrist",
        help="Comma-separated cameras to stream each tick ('none' for single active camera)",
    )
    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument(
        "--parent-watchdog-stdin",
        action="store_true",
        help="Exit cleanly when stdin reaches EOF (parent Studio terminated)",
    )
    args = parser.parse_args()
    raw_stream = (args.stream_cameras or "").strip()
    stream_cams = (
        None
        if (not raw_stream or raw_stream.lower() == "none")
        else ([c.strip() for c in raw_stream.split(",") if c.strip()] or None)
    )

    srv = DsimMujocoServer(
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
        mjcf_path=args.mjcf_path,
    )
    shutdown_evt = threading.Event()

    def _request_shutdown(_signum: int | None = None, _frame: Any = None) -> None:
        shutdown_evt.set()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _request_shutdown)
            except (OSError, ValueError):
                pass

    srv.start()
    if args.parent_watchdog_stdin:
        def _watch_stdin() -> None:
            try:
                fd = sys.stdin.fileno()
                while os.read(fd, 4096):
                    pass
            except Exception:
                pass
            shutdown_evt.set()
            _force_exit = threading.Timer(2.0, lambda: os._exit(0))
            _force_exit.daemon = True
            _force_exit.start()
            try:
                srv.stop()
            finally:
                os._exit(0)

        threading.Thread(target=_watch_stdin, name="dsim-parent-watchdog", daemon=True).start()

    print(
        f"MuJoCo {mujoco.__version__} DSIM server ready | "
        f"model={srv._scene_meta['model_kind']} (nmesh={srv.model.nmesh}) | "
        f"scene={srv._scene_meta['scene_id']} | cam={srv._active_camera} | "
        f"control=http://{args.host}:{srv.control_port} | "
        f"data=tcp://{args.host}:{srv.data_port} | "
        f"{args.width}x{args.height} rgb8 @ {args.hz:.0f} Hz",
        flush=True,
    )
    try:
        while not shutdown_evt.is_set():
            if srv._render_error is not None:
                raise RuntimeError(f"MuJoCo render thread exited: {srv._render_error}") from srv._render_error
            shutdown_evt.wait(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
