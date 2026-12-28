"""One finite Octos kernel run, with real Dora transport to the existing Owner.

The Owner executor pumps authenticated IPC on its own thread. Neither Dora node
constructs another Owner, engine, controller, model, or agent loop.
"""
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid

from octos_nodes.common import MAX_BYTES, encode, receive

PROJECT = Path(__file__).resolve().parents[2]
TIERS = ('observe', 'safe_motion', 'full_actuation', 'emergency_override')
OCTOS_BUILD_COMMAND = (
    'cargo build --manifest-path crates/dorobot-octos-runtime/Cargo.toml '
    '--release --target-dir target/octos'
)
STILLNESS_MIN_WINDOW_NS = 200 * 1_000_000
STILLNESS_MIN_SAMPLES = 11
STILLNESS_MAX_GAP_NS = 40 * 1_000_000
STILLNESS_MAX_JOINT_DELTA_RAD = 0.015
CAPABILITY_SLOTS = ('locomotion', 'navigation', 'manipulation')


def probe_octos_runtime(project_root=PROJECT):
    """Probe the standalone `dorobot-octos-runtime` binary and return actionable build guidance."""
    env_bin = os.environ.get('DOROBOT_OCTOS_RUNTIME_BIN', '').strip()
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file():
            return dict(available=True, binary_path=str(candidate), build_command=OCTOS_BUILD_COMMAND)
    exe = 'dorobot-octos-runtime.exe' if os.name == 'nt' else 'dorobot-octos-runtime'
    binary = Path(project_root) / 'target' / 'octos' / 'release' / exe
    return dict(available=binary.is_file(), binary_path=str(binary), build_command=OCTOS_BUILD_COMMAND)


def check_stillness_samples(samples, now_ns, *, since_ns=None, expected_joints=None):
    """C3 stillness predicate aligned with `dorobot/nodes/robot_gate/core.py`."""
    filtered = []
    for s in (samples or []):
        if not isinstance(s, dict):
            continue
        ts_raw = s.get('timestamp_ns')
        q_raw = s.get('joint_positions')
        if isinstance(ts_raw, bool) or not isinstance(ts_raw, int):
            continue
        if not isinstance(q_raw, (list, tuple)):
            return False, 'STOP_UNVERIFIED'
        if ts_raw <= now_ns and (since_ns is None or ts_raw > since_ns):
            if any(isinstance(v, bool) for v in q_raw):
                return False, 'STOP_UNVERIFIED'
            try:
                q_vec = [float(v) for v in q_raw]
            except (TypeError, ValueError):
                return False, 'STOP_UNVERIFIED'
            filtered.append((ts_raw, q_vec))
    if not filtered or now_ns - filtered[-1][0] > STILLNESS_MAX_GAP_NS:
        return False, 'STOP_UNVERIFIED'
    if len(filtered) < STILLNESS_MIN_SAMPLES:
        return False, 'HANDOFF_NOT_STILL'
    if filtered[-1][0] - filtered[0][0] < STILLNESS_MIN_WINDOW_NS:
        return False, 'HANDOFF_NOT_STILL'
    for prev, curr in zip(filtered, filtered[1:]):
        if curr[0] - prev[0] > STILLNESS_MAX_GAP_NS:
            return False, 'STOP_UNVERIFIED'
    q0 = filtered[0][1]
    if not q0:
        return False, 'STOP_UNVERIFIED'
    if expected_joints is not None and (expected_joints <= 0 or len(q0) != expected_joints):
        return False, 'STOP_UNVERIFIED'
    for _, q in filtered:
        if not q or len(q) != len(q0) or not all(math.isfinite(v) for v in q):
            return False, 'STOP_UNVERIFIED'
        if max(abs(a - b) for a, b in zip(q, q0)) > STILLNESS_MAX_JOINT_DELTA_RAD:
            return False, 'HANDOFF_NOT_STILL'
    return True, None


def _wrap_angle(rad):
    while rad > math.pi:
        rad -= 2.0 * math.pi
    while rad < -math.pi:
        rad += 2.0 * math.pi
    return rad


def compute_nav_to_locomotion_cmd_vel(current_xy_yaw, goal_xy_yaw, max_v=0.5, max_w=0.6):
    """Bridge navigation error into bounded `zealot-g1-walk23` locomotion RL velocity commands."""
    dx = float(goal_xy_yaw[0]) - float(current_xy_yaw[0])
    dy = float(goal_xy_yaw[1]) - float(current_xy_yaw[1])
    dist = math.hypot(dx, dy)
    yaw_err = _wrap_angle(float(goal_xy_yaw[2]) - float(current_xy_yaw[2]))
    v_lim = min(abs(float(max_v)), 0.6)
    w_lim = min(abs(float(max_w)), 0.8)
    if dist < 0.08 and abs(yaw_err) < 0.10:
        return dict(vx_mps=0.0, vy_mps=0.0, wz_radps=0.0), True
    c = math.cos(float(current_xy_yaw[2]))
    s = math.sin(float(current_xy_yaw[2]))
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    vx = max(-v_lim, min(v_lim, lx * 0.8))
    vy = max(-v_lim * 0.5, min(v_lim * 0.5, ly * 0.6))
    heading_err = _wrap_angle(math.atan2(dy, dx) - float(current_xy_yaw[2])) if dist >= 0.08 else yaw_err
    wz = max(-w_lim, min(w_lim, heading_err * 1.2))
    return dict(vx_mps=round(vx, 4), vy_mps=round(vy, 4), wz_radps=round(wz, 4)), False


def validate_policy_execution_target(target):
    """Gate C validation matching `dorobot_studio_core::api::robotics::PolicyExecutionTarget`."""
    if not isinstance(target, dict):
        return 'local_workbench_sim', None
    kind = target.get('kind', 'local_workbench_sim')
    if kind == 'local_workbench_sim':
        return kind, None
    if kind == 'remote_sim_protocol':
        ep = str(target.get('control_endpoint') or '').strip()
        if not ep:
            raise ValueError('E_EXEC_TARGET_INVALID: control_endpoint must not be empty')
        return kind, None
    if kind == 'arp_live_robot':
        from urllib.parse import urlsplit
        robot_id = str(target.get('robot_id') or '').strip()
        signoff = str(target.get('c3_signoff_sha256') or '').strip()
        if not robot_id:
            raise ValueError('E_EXEC_TARGET_INVALID: robot_id must not be empty')
        if len(signoff) != 64 or not all(ch in '0123456789abcdefABCDEF' for ch in signoff):
            raise ValueError('E_C3_SIGNOFF_REQUIRED: arp_live_robot requires a 64-hex c3_signoff_sha256')
        for field_name, allowed_insecure in (('arp_ws_url', 'ws'), ('vla_server_url', 'http')):
            raw = str(target.get(field_name) or '').strip()
            if raw.startswith(allowed_insecure + '://'):
                host = (urlsplit(raw).hostname or '').lower()
                if host not in ('localhost', '127.0.0.1', '::1'):
                    raise ValueError(f'E_GATE_C_INSECURE_ENDPOINT: non-loopback {field_name} requires TLS')
        if not target.get('mac_confirmed'):
            return kind, 'WAIT_DEVICE: R1 MAC address is not confirmed for arp_live_robot'
        if not target.get('online'):
            return kind, 'WAIT_DEVICE: physical robot link offline'
        return kind, None
    raise ValueError(f'E_EXEC_TARGET_INVALID: unknown target kind {kind!r}')


def build_readonly_sensor_tools(sensor_bus=None):
    """Uniform sim/real read-only sensor tools at `observe` tier (zero actuator mutation)."""
    if isinstance(sensor_bus, dict) and sensor_bus.get('enable_readonly_sensors') is False:
        return []
    empty_obj = dict(type='object', properties={}, additionalProperties=False)
    specs = [
        ('pose_odometry', 'sensor_get_pose', 'Query current robot pose, odometry, clock_domain and sim_epoch (read-only).', empty_obj),
        ('map_waypoints', 'sensor_list_waypoints', 'List named navigation waypoints in the active scene/map (read-only).', empty_obj),
        ('camera_keyframes', 'sensor_get_camera_keyframes', 'Fetch latest multi-camera keyframe metadata and timestamps (read-only).',
         dict(type='object', properties=dict(cameras=dict(type='array', items=dict(type='string'))), additionalProperties=False)),
        ('object_detection', 'sensor_detect_target_objects', 'Run read-only visual object detection returning poses and confidence.',
         dict(type='object', properties=dict(query=dict(type='string')), additionalProperties=False)),
        ('joint_gripper_stillness', 'sensor_get_joint_gripper_state', 'Read measured joint positions, gripper state, and stillness status.', empty_obj),
    ]
    out = []
    for flag, name, desc, schema in specs:
        if isinstance(sensor_bus, dict) and not sensor_bus.get(flag, True):
            continue
        out.append(dict(
            name=name, description=desc, input_schema=schema, skill_ref=None, safety_tier='observe',
            readonly_sensor=True, capability_slot=None,
        ))
    return out


def make_readable_skill_tool_name(reference, definition, slot=None, used_names=None):
    """Generate a readable, collision-safe ASCII `[a-zA-Z0-9_-]` tool name <= 64 chars."""
    raw_id = str((reference or {}).get('id') or (definition or {}).get('meta', {}).get('name') or 'action')
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', raw_id).strip('_-').lower() or 'action'
    slug = slug.replace('-', '_')
    prefix = f"skill_{slug}" if not slug.startswith('skill_') else slug
    base = prefix[:64].rstrip('_-') or 'skill_action'
    used = used_names if used_names is not None else set()
    candidate = base
    suffix_idx = 2
    while candidate in used:
        suffix = f"_{suffix_idx}"
        candidate = base[:64 - len(suffix)].rstrip('_-') + suffix
        suffix_idx += 1
    used.add(candidate)
    return candidate


def project_sidecar_tools(tools):
    """Strict 5-field projection matching `dorobot-octos-runtime` `SkillTool` (`deny_unknown_fields`)."""
    projected = []
    for tool in tools:
        skill_ref = tool.get('skill_ref')
        if skill_ref is None:
            skill_ref = dict(id='readonly.' + tool['name'], version=1)
        projected.append(dict(
            name=tool['name'],
            description=tool['description'],
            input_schema=tool['input_schema'],
            skill_ref=skill_ref,
            safety_tier=tool['safety_tier'],
        ))
    return projected


def dora_arguments(*arguments):
    """Dora splits args with shell words on every OS, not Win32 quoting.

    Quote each literal argument, retaining extended/UNC paths and POSIX names
    without interpreting or changing the already selected filesystem target.
    """
    return shlex.join([os.fspath(argument) for argument in arguments])


def fingerprint(resources):
    return hashlib.sha256(json.dumps(resources, sort_keys=True, ensure_ascii=False, allow_nan=False,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def validate_schema(schema, arguments):
    # The sidecar advertises the original skill schema. Validation at the
    # physical execution boundary remains authoritative, including nested rules.
    check_local_schema(schema)
    from jsonschema.validators import validator_for
    validator = validator_for(schema)
    validator.check_schema(schema)
    validator(schema).validate(arguments)
    if not isinstance(arguments, dict):
        raise ValueError('Skill arguments must be an object')


def check_local_schema(schema):
    """Skill validation may resolve only in-document schema references."""
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in ('$ref', '$dynamicRef', '$recursiveRef') and (not isinstance(value, str) or not value.startswith('#')):
                raise ValueError('Skill schema references must stay within this document')
            if key == '$id' and isinstance(value, str) and not value.startswith('#'):
                raise ValueError('Skill schema $id must stay within this document')
            check_local_schema(value)
    elif isinstance(schema, list):
        for value in schema:
            check_local_schema(value)


def build_tools(owner, context, agent, *, include_readonly_sensors=False):
    from studio_runtime import ref_key, resource
    tools = []
    used_names = set()
    for reference in agent['skills']:
        if ref_key(reference) not in owner.loaded_skills:
            continue
        skill = resource(context['resources'], 'skill_instances', reference)
        definition = resource(context['resources'], 'skill_definitions', skill['definition'])
        task = resource(context['resources'], 'tasks', definition['task'])
        if (task.get('configuration') or {}).get('native_operation') in ('prepare_fixed_example','prepare_task_initial_state'):
            raise ValueError('Fixed-example scene preparation cannot be registered as an Agent tool')
        tier = (definition.get('parameters') or {}).get('safety_tier', 'safe_motion')
        if tier not in TIERS:
            raise ValueError('Unknown skill safety tier')
        slot = (
            (definition.get('parameters') or {}).get('capability_slot')
            or (skill.get('arguments') or {}).get('capability_slot')
        )
        if slot is not None and slot not in CAPABILITY_SLOTS:
            raise ValueError('Unknown skill capability_slot')
        tool_name = make_readable_skill_tool_name(reference, definition, slot=slot, used_names=used_names)
        desc = definition['meta'].get('description') or definition['meta']['name']
        if slot and not desc.startswith('[Slot:'):
            desc = f"[Slot: {slot}] {desc}"
        tools.append(dict(
            name=tool_name,
            description=desc,
            input_schema=definition['call_schema'],
            skill_ref=reference,
            safety_tier=tier,
            capability_slot=slot,
        ))
    params = agent.get('parameters') or {}
    if include_readonly_sensors or params.get('enable_readonly_sensors'):
        tools.extend(build_readonly_sensor_tools(sensor_bus=params.get('sensor_bus')))
    return tools


def require_idle_controller(owner):
    runtime = owner.runtime
    if runtime is not None and (getattr(runtime, 'running', False) or getattr(runtime, 'collection', None)
            or getattr(getattr(runtime, 'store', None), 'active', None)
            or getattr(getattr(runtime, 'modules', None), 'active', None)
            or getattr(runtime, 'native_motion', None)):
        raise ValueError('Another controller or capture owns this robot')


def measured_observations(receipts):
    observations = {}
    for receipt in receipts:
        if 'evidence' in receipt.get('result', {}):
            observations['task_observation'] = receipt['result']['evidence']
    return observations


class OwnerRun:
    """Run-scoped capability, replay cache, and irreversible failure/cancel gate."""
    def __init__(self, owner, context, tools, run_id, nonce, deadline_unix, allowed_safety_tier='safe_motion'):
        if allowed_safety_tier not in TIERS:
            raise ValueError('Unknown Agent allowed_safety_tier')
        self.owner, self.context = owner, context
        self.tools = {item['name']: item for item in tools}
        self.run_id, self.nonce = run_id, nonce
        self.revision = fingerprint(context['resources'])
        self.deadline_unix = deadline_unix
        self.allowed_safety_tier = allowed_safety_tier
        self.receipts, self.cache = [], {}
        self.failed = False
        self.closed = False
        self.fault = None
        self.stop_unverified = False
        self.active_slot = None
        self.last_slot = None
        self.slot_stopped_ns = None
        self.execution_target = dict(kind='local_workbench_sim')

    def trigger_host_estop(self, reason='host_estop'):
        """Immediately latch OwnerRun as RUN_LATCHED and propagate stop to controls."""
        self.closed = True
        receipt = self.stop_controls(reason)
        if not isinstance(receipt, dict) or receipt.get('stopped') is not True:
            self.stop_unverified = True
            return dict(code='STOP_UNVERIFIED', stopped=False, receipt=receipt)
        return dict(code='RUN_LATCHED', stopped=True, receipt=receipt)

    def envelope(self, message, *, ok=False, code='OWNER_REJECTED', msg='', data=None):
        return dict(run_id=self.run_id, call_id=message.get('call_id'), correlation_id=message.get('correlation_id'),
            resource_revision=self.revision, ok=ok, code=code, msg=msg, data=data)

    def handle(self, message):
        from studio_runtime import json_copy, ref_key, resource
        from studio_skill_gate import skill_is_enabled
        if (not isinstance(message, dict) or message.get('protocol_version') != 1
                or message.get('run_id') != self.run_id or message.get('resource_revision') != self.revision
                or not hmac.compare_digest(str(message.get('nonce', '')), self.nonce)):
            raise ValueError('Owner IPC identity mismatch')
        call_id = message.get('call_id')
        if (not isinstance(call_id, str) or not 1 <= len(call_id) <= 128
                or message.get('correlation_id') != call_id):
            raise ValueError('Invalid Dora call/correlation identity')
        digest = hashlib.sha256(encode(message)).hexdigest()
        if call_id in self.cache:
            previous, response = self.cache[call_id]
            if previous != digest:
                raise ValueError('Replayed call_id changed its request')
            return response
        if len(self.cache) >= 256:
            raise ValueError('Owner run call budget exceeded')
        if self.closed or self.failed or self.fault:
            response = self.envelope(message, code='RUN_LATCHED', msg='No new controls after failure, cancellation, or uncertainty',
                data=dict(success=None, status='not_executed', skipped=True))
            self.cache[call_id] = (digest, response)
            return response
        self.owner.check()
        if time.time() >= min(self.deadline_unix, float(message.get('deadline_unix', 0))):
            raise TimeoutError('Owner request deadline expired before dispatch')
        if fingerprint(self.context['resources']) != self.revision:
            raise ValueError('Run resource revision changed')
        active = getattr(self.owner, 'active', None)
        if active is not None and any(active.get(key) != self.context.get(key) for key in ('job_id', 'generation')):
            raise ValueError('Another job owns the Studio controller')
        tool = self.tools.get(message.get('tool_name'))
        if tool is None:
            raise ValueError('Tool is outside the frozen Agent allowed skill set')
        if TIERS.index(tool['safety_tier']) > TIERS.index(self.allowed_safety_tier):
            raise ValueError('Agent safety tier does not authorize this skill')
        arguments = message.get('arguments')
        validate_schema(tool['input_schema'], arguments)
        if tool.get('readonly_sensor'):
            query_fn = getattr(self.owner, 'query_sensor', None)
            if query_fn is not None:
                sensor_data = query_fn(tool['name'], arguments)
            else:
                sensor_data = dict(
                    tool=tool['name'],
                    clock_domain='simulation' if getattr(self.owner, 'runtime', None) else 'edge_monotonic',
                    sim_epoch=0,
                    available=True,
                )
            receipt = dict(success=True, readonly=True, sensor_data=sensor_data, message='Read-only sensor snapshot')
            record = dict(call_id=call_id, correlation_id=call_id, tool_name=message['tool_name'],
                skill=None, arguments=arguments, resource_revision=self.revision, result=receipt)
            self.receipts.append(record)
            if hasattr(self.owner, 'emit'):
                self.owner.emit(self.context, 'progress', progress=None,
                    message=f"[READ] {message['tool_name']} snapshot returned")
            response = self.envelope(message, ok=True, code='0', msg='Read-only sensor snapshot', data=receipt)
            self.cache[call_id] = (digest, response)
            return response
        reference = tool['skill_ref']
        if not skill_is_enabled(self.context['resources'], reference):
            raise ValueError('Skill is disabled by its canonical activation gate')
        if ref_key(reference) not in self.owner.loaded_skills:
            raise ValueError('Skill is no longer loaded')
        skill = resource(self.context['resources'], 'skill_instances', reference)
        definition = resource(self.context['resources'], 'skill_definitions', skill['definition'])
        if definition['call_schema'] != tool['input_schema']:
            raise ValueError('Frozen skill input schema changed')
        target = arguments.get('execution_target') or self.execution_target
        if arguments.get('real_hardware') and not (isinstance(target, dict) and target.get('kind') == 'arp_live_robot'):
            raise ValueError('Only simulation operations are supported')
        _, wait_reason = validate_policy_execution_target(target)
        if wait_reason is not None:
            response = self.envelope(message, ok=False, code='WAIT_DEVICE', msg=wait_reason,
                data=dict(success=None, status='wait_device'))
            self.cache[call_id] = (digest, response)
            return response
        req_slot = tool.get('capability_slot')
        if req_slot is not None and self.last_slot is not None and req_slot != self.last_slot:
            is_mobile_prev = self.last_slot in ('locomotion', 'navigation')
            is_mobile_next = req_slot in ('locomotion', 'navigation')
            if is_mobile_prev != is_mobile_next:
                samples_fn = getattr(self.owner, 'get_joint_samples', None)
                now_fn = getattr(self.owner, 'now_ns', None)
                try:
                    samples = samples_fn(since_ns=self.slot_stopped_ns) if samples_fn is not None else []
                except TypeError:
                    samples = samples_fn() if samples_fn is not None else []
                now_ns = now_fn() if now_fn is not None else int(time.monotonic_ns())
                still, reason = check_stillness_samples(samples, now_ns, since_ns=self.slot_stopped_ns)
                if not still:
                    if reason == 'STOP_UNVERIFIED':
                        self.stop_unverified = True
                        self.closed = True
                    response = self.envelope(message, ok=False, code=reason,
                        msg=f'Cross-domain handoff {self.last_slot} -> {req_slot} blocked: {reason}',
                        data=dict(success=None, status=reason.lower()))
                    self.cache[call_id] = (digest, response)
                    return response
        require_idle_controller(self.owner)
        nested = json_copy(self.context)
        exec_params = dict(arguments=arguments)
        if req_slot == 'navigation':
            query_fn = getattr(self.owner, 'query_sensor', None)
            goal_raw = arguments.get('goal_xy_yaw') or arguments.get('goal')
            if isinstance(goal_raw, (list, tuple)) and len(goal_raw) == 3:
                goal_xy_yaw = [float(goal_raw[0]), float(goal_raw[1]), float(goal_raw[2])]
            elif 'x' in arguments and 'y' in arguments:
                goal_xy_yaw = [float(arguments['x']), float(arguments['y']), float(arguments.get('yaw', 0.0))]
            elif isinstance(arguments.get('waypoint'), str) and arguments['waypoint'].strip() and query_fn is not None:
                wp_target = arguments['waypoint'].strip().lower().replace('_', '-')
                wp_resp = query_fn('sensor_list_waypoints', {})
                waypoints = wp_resp.get('waypoints', {}) if isinstance(wp_resp, dict) else {}
                goal_xy_yaw = None
                for k, v in waypoints.items():
                    if str(k).strip().lower().replace('_', '-') == wp_target and isinstance(v, (list, tuple)) and len(v) == 3:
                        goal_xy_yaw = [float(v[0]), float(v[1]), float(v[2])]
                        break
            else:
                goal_xy_yaw = None
            if goal_xy_yaw is not None:
                pose_data = query_fn('sensor_get_pose', {}) if query_fn is not None else {}
                cur_xy_yaw = pose_data.get('xy_yaw', [0.0, 0.0, 0.0]) if isinstance(pose_data, dict) else [0.0, 0.0, 0.0]
                vel, arrived = compute_nav_to_locomotion_cmd_vel(cur_xy_yaw, goal_xy_yaw)
                exec_params['locomotion_cmd_vel'] = vel
                exec_params['nav_arrived'] = arrived
        nested['request'].update(operation='invoke_skill', skill=reference, parameters=exec_params)
        # Reserve before invoking. An exception is terminal uncertainty, never a
        # reason to execute a duplicate again or manufacture a measured failure.
        self.cache[call_id] = (digest, self.envelope(message, code='CALL_IN_PROGRESS', msg='Call already dispatched'))
        record = dict(call_id=call_id, correlation_id=call_id, tool_name=message['tool_name'], skill=reference,
            capability_slot=req_slot, arguments=arguments, resource_revision=self.revision)
        try:
            if req_slot is not None:
                self.active_slot = req_slot
            success, evidence, summary = self.owner.execute(nested)
            if req_slot is not None:
                self.last_slot = req_slot
                self.active_slot = None
                now_fn = getattr(self.owner, 'now_ns', None)
                self.slot_stopped_ns = now_fn() if now_fn is not None else int(time.monotonic_ns())
            if success is not None and type(success) is not bool:
                raise ValueError('Owner returned an invalid measured success value')
            receipt = dict(success=success, evidence=evidence, message=summary)
            record['result'] = receipt
            if success is False:
                self.failed = True
            response = self.envelope(message, ok=success is not False, code='TASK_FAILED' if success is False else '0',
                msg=summary, data=receipt)
            self.cache[call_id] = (digest, response)
            self.receipts.append(record)
            if hasattr(self.owner, 'emit'):
                slot_tag = f" [{req_slot}]" if req_slot else ""
                extra = ""
                if 'locomotion_cmd_vel' in exec_params:
                    vel = exec_params['locomotion_cmd_vel']
                    extra = (
                        f" cmd_vel=(vx={vel['vx_mps']}, vy={vel['vy_mps']}, wz={vel['wz_radps']})"
                        f" arrived={exec_params.get('nav_arrived')}"
                    )
                self.owner.emit(self.context, 'progress', progress=None,
                    message=f"[SKILL]{slot_tag} {message['tool_name']}: {summary}{extra}")
            self.owner.check()
            return response
        except Exception as error:
            self.fault = error
            record.setdefault('result', dict(success=None, status='unknown', error=str(error), error_type=type(error).__name__))
            if record not in self.receipts:
                self.receipts.append(record)
            response = self.envelope(message, code='OWNER_ERROR', msg=str(error), data=record['result'])
            self.cache[call_id] = (digest, response)
            return response

    def stop_controls(self, reason):
        self.closed = True
        runtime = self.owner.runtime
        if runtime is None:
            return dict(stopped=True, resident=False)
        receipt = None
        if not getattr(runtime, 'stop', threading.Event()).is_set():
            try:
                receipt = runtime.request('studio/stop', dict(reason=reason))
            except Exception:
                # A broken request channel cannot acknowledge physical stop.
                # Existing Owner closure still joins the resident controller.
                pass
        if not isinstance(receipt, dict) or receipt.get('stopped') is not True:
            # Existing Owner shutdown joins its controller and must acknowledge
            # closure before this operation releases ownership.
            self.owner._close_runtime()
            return dict(stopped=True, resident=False, shutdown_required=True)
        return receipt


def _read_sidecar(process, events):
    try:
        for line in iter(lambda: process.stdout.readline(MAX_BYTES + 2), b''):
            if len(line) > MAX_BYTES or not line.endswith(b'\n'):
                raise ValueError('Invalid or oversized Octos protocol frame')
            events.put(json.loads(line))
    except Exception as error:
        events.put(error)
    finally:
        events.put(None)


def _finish_process(process, *, timeout=3):
    if process is None:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == 'nt':
            # Only the exact Popen-owned process tree may be reaped.
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=5, check=False,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        else:
            import signal
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            if os.name != 'nt':
                import signal
                os.killpg(process.pid, signal.SIGKILL)
            process.kill()
            process.wait(timeout=3)


def run_octos_agent(owner, context, agent):
    """Delegate to the real Octos loop and derive outcome solely from Owner receipts."""
    from studio_agent import _validate_vlm_endpoint, evaluate_rules, validate_rules
    parameters = agent.get('parameters') or {}
    api_key_env = parameters.get('api_key_env')
    if api_key_env is not None:
        if not isinstance(api_key_env, str):
            raise ValueError('Agent api_key_env must be text or null')
        api_key_env = api_key_env.strip() or None
        if api_key_env is not None and api_key_env != 'DOROBOT_ROBOTICS_LLM_API_KEY' and not api_key_env.startswith('DOROBOT_VLM_'):
            raise ValueError('VLM credential env var must use DOROBOT_VLM_* prefix or default DOROBOT_ROBOTICS_LLM_API_KEY')
    _validate_vlm_endpoint(agent['endpoint'])
    from urllib.parse import urlsplit
    _ep_host = (urlsplit(agent['endpoint']).hostname or '').strip().lower()
    if (
        _ep_host in ('localhost', '127.0.0.1', '::1')
        and api_key_env == 'DOROBOT_ROBOTICS_LLM_API_KEY'
        and not os.environ.get(api_key_env)
    ):
        api_key_env = None
    rules = parameters.get('rules')
    validate_rules(rules)
    owner.check()
    require_idle_controller(owner)
    timeout = float(parameters.get('timeout_seconds', 120))
    if not math.isfinite(timeout) or not 1 <= timeout <= 3600:
        raise ValueError('Agent timeout_seconds must be in 1..3600')
    rounds = parameters.get('maximum_tool_rounds', 8)
    if type(rounds) is not int or not 1 <= rounds <= 16:
        raise ValueError('Agent maximum_tool_rounds must be in 1..16')
    sim_budget = parameters.get('timeout_sim_s', 30)
    if type(sim_budget) not in (int, float) or not math.isfinite(sim_budget) or not 0 < sim_budget <= 3600:
        raise ValueError('Agent timeout_sim_s must be positive and at most 3600')
    allowed_tier = parameters.get('allowed_safety_tier', 'safe_motion')
    if allowed_tier not in TIERS:
        raise ValueError('Unknown Agent allowed_safety_tier')
    tools = build_tools(owner, context, agent)
    # Validate before any child processes start; no weaker schema fallback.
    for tool in tools:
        from jsonschema.validators import validator_for
        check_local_schema(tool['input_schema'])
        validator_for(tool['input_schema']).check_schema(tool['input_schema'])
    runtime_probe = probe_octos_runtime(PROJECT)
    binary = Path(runtime_probe['binary_path'])
    if not runtime_probe['available']:
        raise FileNotFoundError(
            'Build the Studio Octos runtime first: '
            + runtime_probe['build_command']
            + ' (expected binary: '
            + str(binary)
            + ')'
        )
    # All job material is inside this checkout; bind port zero so existing
    # local services and their ports remain untouched.
    run_id = uuid.uuid4().hex
    job_dir = PROJECT / 'tmp' / 'robotics' / 'octos' / run_id
    job_dir.mkdir(parents=True, exist_ok=False)
    nonce = secrets.token_hex(32)
    deadline = time.time() + timeout
    deadline_monotonic = time.monotonic() + timeout
    run = OwnerRun(owner, context, tools, run_id, nonce, deadline, allowed_tier)
    session_path = job_dir / 'session.json'
    stop_path = job_dir / 'stop'
    logs, dora, sidecar, terminal = [], None, None, None
    event_queue = queue.Queue()
    reader = None
    old_budget = owner.execution_budget
    owner.execution_budget = dict(started_sim=float(owner.runtime.sim.time) if owner.runtime else 0.,
        timeout_sim_s=sim_budget, deadline_monotonic=deadline_monotonic)
    stop_receipt = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen(4)
            listener.settimeout(.025)
            settings = dict(protocol_version=1, run_id=run_id, resource_revision=run.revision, nonce=nonce,
                deadline_unix=deadline, ipc_port=listener.getsockname()[1], tools=tools)
            config_path = job_dir / 'config.json'
            config_path.write_bytes(encode(settings))
            if os.name != 'nt':
                config_path.chmod(0o600)
            nodes_dir = Path(__file__).resolve().parent / 'octos_nodes'
            nodes = [dict(id='http_bridge', path=sys.executable, args=dora_arguments(nodes_dir / 'bridge.py'),
                inputs=dict(response='owner_adapter/response'), outputs=['request']),
                dict(id='owner_adapter', path=sys.executable, args=dora_arguments(nodes_dir / 'owner_adapter.py'),
                    inputs=dict(request='http_bridge/request'), outputs=['response'])]
            for node in nodes:
                node['env'] = dict(DOROBOT_OCTOS_CONFIG=str(config_path), PYTHONUNBUFFERED='1')
            dataflow = job_dir / 'dataflow.yml'
            # JSON is a YAML subset and preserves Windows backslashes exactly.
            dataflow.write_text(json.dumps(dict(nodes=nodes)), encoding='utf-8')
            creation = dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) if os.name == 'nt' else dict(start_new_session=True)
            dora_log = (job_dir / 'dora.log').open('wb')
            logs.append(dora_log)
            dora = subprocess.Popen(['mise', 'exec', 'github:dora-rs/dora@1.0.1', '--', 'dora', 'run', str(dataflow),
                '--stop-after', str(int(math.ceil(timeout))) + 's', '--exit-when-nodes-finish'],
                cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=dora_log, stderr=subprocess.STDOUT, **creation)
            ready_path = job_dir / 'bridge-ready.json'
            adapter_ready_path = job_dir / 'owner-adapter-ready.json'
            while not (ready_path.is_file() and adapter_ready_path.is_file()):
                owner.check()
                if dora.poll() is not None:
                    raise RuntimeError('Dora bridge exited before ready; inspect ' + str(job_dir / 'dora.log'))
                if time.monotonic() >= min(deadline_monotonic, deadline_monotonic - timeout + 20):
                    raise TimeoutError('Dora bridge did not become ready')
                time.sleep(.025)
            ready = json.loads(ready_path.read_text(encoding='utf-8'))
            adapter_ready = json.loads(adapter_ready_path.read_text(encoding='utf-8'))
            if ready.get('run_id') != run_id or adapter_ready.get('run_id') != run_id:
                raise ValueError('Dora bridge ready identity mismatch')
            base_url = agent['endpoint'].rstrip('/')
            if base_url.endswith('/chat/completions'):
                base_url = base_url[:-len('/chat/completions')]
            startup = dict(protocol_version=1, run_id=run_id, session_id=run_id,
                request=dict(message=(context['request'].get('parameters') or {}).get('message', 'Describe available simulation capabilities.'),
                    system_prompt=agent.get('system_prompt', 'Use only available tools; never invent task completion.'),
                    provider=agent.get('provider') or parameters.get('provider', 'openai-compatible'), model=agent['model'], base_url=base_url,
                    api_key_env=api_key_env, max_iterations=rounds,
                    timeout_seconds=min(1800, max(1, int(deadline_monotonic - time.monotonic()))), allowed_safety_tier=allowed_tier),
                tools=project_sidecar_tools(tools), bridge_base_url=ready['base_url'], session_path=str(session_path), resource_revision=run.revision)
            sidecar_log = (job_dir / 'octos-stderr.log').open('wb')
            logs.append(sidecar_log)
            sidecar = subprocess.Popen([str(binary)], cwd=PROJECT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=sidecar_log, **creation)
            sidecar.stdin.write(encode(startup) + b'\n')
            sidecar.stdin.flush()
            reader = threading.Thread(target=_read_sidecar, args=(sidecar, event_queue), daemon=True)
            reader.start()
            while terminal is None:
                owner.check()
                if run.fault:
                    raise run.fault
                if time.monotonic() >= deadline_monotonic:
                    raise TimeoutError('Octos/Dora Agent run budget ended')
                if dora.poll() is not None:
                    raise RuntimeError('Dora dataflow exited before the Agent terminal receipt')
                try:
                    connection, _ = listener.accept()
                except socket.timeout:
                    connection = None
                if connection:
                    with connection:
                        message = {}
                        try:
                            message = receive(connection, min(1, max(.001, deadline_monotonic - time.monotonic())))
                            response = run.handle(message)
                        except (ValueError, KeyError, TypeError, OSError) as error:
                            response = run.envelope(message,
                                code='OWNER_REJECTED', msg=str(error),
                                data=dict(success=None, status='not_executed', skipped=True))
                        try:
                            connection.sendall(encode(response) + b'\n')
                        except OSError:
                            # The actual receipt remains cached. A disconnected
                            # caller may not cause the physical action to repeat.
                            run.closed = True
                            raise ConnectionError('Owner result consumer disconnected; run closed')
                while True:
                    try:
                        event = event_queue.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(event, Exception):
                        raise event
                    if event is None:
                        if terminal is None:
                            raise RuntimeError('Octos sidecar closed without terminal receipt')
                        break
                    if event.get('protocol_version') != 1 or event.get('run_id') != run_id:
                        raise ValueError('Octos sidecar protocol identity mismatch')
                    if event.get('type') == 'terminal':
                        terminal = event
                    elif event.get('type') == 'ready':
                        owner.emit(context, 'progress', progress=None, message='Octos Agent connected through the Dora dataflow')
                    elif event.get('type') == 'progress':
                        owner.emit(context, 'progress', progress=None, message='Octos Agent is evaluating measured skill feedback')
                    else:
                        raise ValueError('Unknown Octos sidecar protocol event')
            if run.fault:
                raise run.fault
            owner.check()
            if terminal.get('status') != 'completed':
                raise RuntimeError('Octos Agent ended ' + str(terminal.get('status')) + ': ' + str(terminal.get('error', '')))
            observations = measured_observations(run.receipts)
            outcome = evaluate_rules(rules, observations)
            evidence = dict(engine='octos', transport='dora-rs', run_id=run_id, resource_revision=run.revision,
                trace=run.receipts, reply=terminal.get('reply'), rules=rules, observations=observations,
                outcome='success' if outcome is True else 'not_met' if outcome is False else 'unassessed',
                simulation_only=True, session_path=str(session_path), transport_evidence_dir=str(job_dir),
                provider_metadata=terminal.get('provider_metadata'), token_usage=terminal.get('token_usage'))
            (job_dir / 'receipt.json').write_text(json.dumps(evidence, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            return outcome, evidence, 'Octos Agent finished; outcome evaluated from measured Owner task observations'
    except BaseException as error:
        # Persist actual receipts before attempting stop, including when the
        # stop channel is broken and controller ownership must remain locked.
        failure_evidence = dict(getattr(error, 'evidence', {}), engine='octos', transport='dora-rs', run_id=run_id,
            trace=run.receipts, resource_revision=run.revision, outcome='unassessed', simulation_only=True,
            transport_evidence_dir=str(job_dir), session_path=str(session_path), error=str(error),
            error_type=type(error).__name__, stop_confirmed=False)
        observations = measured_observations(run.receipts)
        measured_outcome = evaluate_rules(rules, observations)
        failure_evidence.update(observations=observations, rules=rules,
            outcome='not_met' if measured_outcome is False else 'unassessed')
        receipt_path = job_dir / 'receipt.json'
        receipt_path.write_text(json.dumps(failure_evidence, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        try:
            estop_res = run.trigger_host_estop('Octos/Dora run cancelled or failed; stop controls before release')
            stop_receipt = estop_res.get('receipt')
            stop_confirmed = estop_res.get('stopped') is True
        except Exception as stop_error:
            failure_evidence['stop_error'] = str(stop_error)
            receipt_path.write_text(json.dumps(failure_evidence, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            failure = RuntimeError(str(error) + '; Owner stop remains unconfirmed: ' + str(stop_error)
                + '; restart the Studio runtime before another operation')
            failure.evidence = failure_evidence
            raise failure from error
        failure_evidence.update(stop_receipt=stop_receipt, stop_confirmed=stop_confirmed)
        error.evidence = failure_evidence
        receipt_path.write_text(json.dumps(failure_evidence, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        if (run.failed and measured_outcome is False and isinstance(error, Exception)
                and not isinstance(error, InterruptedError)):
            return False, failure_evidence, 'Measured task failed; Octos feedback ended before completion and Owner confirmed stopped control'
        raise
    finally:
        run.closed = True
        stop_path.touch()
        if sidecar and sidecar.poll() is None and sidecar.stdin:
            try:
                sidecar.stdin.write(encode(dict(type='cancel', run_id=run_id)) + b'\n')
                sidecar.stdin.flush()
                sidecar.stdin.close()
            except OSError:
                pass
        _finish_process(sidecar)
        _finish_process(dora)
        if reader:
            reader.join(timeout=1)
        for stream in logs:
            stream.close()
        owner.execution_budget = old_budget
