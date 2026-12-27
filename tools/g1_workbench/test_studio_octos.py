"""CPU boundary checks. These tests do not claim a live Dora transport pass."""
import copy
from contextlib import nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from octos_nodes.common import MAX_BYTES, encode, receive
from octos_nodes.bridge import decode_tool_route
from studio_octos import (
    OwnerRun,
    PROJECT,
    build_readonly_sensor_tools,
    build_tools,
    check_local_schema,
    dora_arguments,
    fingerprint,
    make_readable_skill_tool_name,
    project_sidecar_tools,
    run_octos_agent,
    validate_schema,
)


class DoraArguments(unittest.TestCase):
    def test_literal_paths_and_quotes_roundtrip_without_platform_reinterpretation(self):
        for path in [r'\\?\C:\robot workspace\中文\bridge.py',r'C:\robot workspace\bridge.py',
            r'\\server\robot share\bridge.py',r'\\?\UNC\server\robot share\bridge.py',
            "/opt/robot workspace/owner's bridge.py",'/tmp/a"b/bridge.py']:
            arguments=[path,'--label',"中文 'quoted' $literal; `data`"]
            self.assertEqual(shlex.split(dora_arguments(*arguments)),arguments)
        broken='"'+r'\\?\C:\robot workspace\bridge.py'+'"'
        self.assertNotEqual(shlex.split(broken),[r'\\?\C:\robot workspace\bridge.py'])

    def test_decoded_script_path_runs_as_a_finite_real_child_with_spaces_unicode_and_apostrophe(self):
        scratch=PROJECT/'tmp/robotics/tests';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="octos argv 中文 ' ",dir=scratch) as directory:
            script=Path(directory)/"owner's fixture.py"
            script.write_text('import json,sys;print(json.dumps(sys.argv[1:],ensure_ascii=False))',encoding='utf-8')
            path=str(script.resolve())
            if os.name=='nt' and not path.startswith('\\\\?\\'):path='\\\\?\\'+path
            expected=['中文 label',"a'b",r'\\server\share\literal']
            decoded=shlex.split(dora_arguments(path,*expected))
            result=subprocess.run([sys.executable,*decoded],capture_output=True,timeout=5,
                env=dict(os.environ,PYTHONIOENCODING='utf-8'))
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout.decode('utf-8')),expected)


def fixture():
    reference = dict(id='home', version=1)
    definition = dict(id='definition', version=1)
    resources = dict(skill_instances={'home@1':dict(meta=dict(reference=reference), definition=definition, enabled=True)},
        skill_definitions={'definition@1':dict(meta=dict(reference=definition, name='Home'), task=dict(id='task',version=1),call_schema=dict(
            type='object', properties={}, additionalProperties=False))},
        tasks={'task@1':dict(meta=dict(reference=dict(id='task',version=1)),configuration=dict(native_operation='home'))})
    context = dict(job_id='job', generation=1, resources=resources, request=dict(operation='test_agent'))
    owner = SimpleNamespace(loaded_skills={'home@1':{}}, runtime=None, active=context,
        check=Mock(), execute=Mock(return_value=(True, dict(assessment=dict(success=True)), 'Measured done')),
        _close_runtime=Mock())
    tools = build_tools(owner, context, dict(skills=[reference]))
    run = OwnerRun(owner, context, tools, 'run', 'secret', time.time() + 60)
    message = dict(protocol_version=1, run_id='run', call_id='call', correlation_id='call', resource_revision=run.revision,
        nonce='secret', tool_name=tools[0]['name'], arguments={}, deadline_unix=run.deadline_unix)
    return owner, context, run, message


class OwnerBoundary(unittest.TestCase):
    def handle(self, run, message):
        with patch('studio_octos.validate_schema'):
            return run.handle(message)

    def test_explicit_scene_preparation_cannot_be_registered_as_a_tool(self):
        owner, context, _, _ = fixture()
        for operation in ('prepare_fixed_example','prepare_task_initial_state'):
            context['resources']['tasks']['task@1']['configuration']['native_operation'] = operation
            with self.assertRaisesRegex(ValueError, 'cannot be registered'):
                build_tools(owner, context, dict(skills=[dict(id='home',version=1)]))
        owner.execute.assert_not_called()

    def test_valid_dispatch_uses_original_owner_and_exact_reference(self):
        owner, context, run, message = fixture()
        result = self.handle(run, message)
        self.assertTrue(result['ok'])
        nested = owner.execute.call_args.args[0]
        self.assertEqual(nested['request']['operation'], 'invoke_skill')
        self.assertEqual(nested['request']['skill'], dict(id='home', version=1))
        self.assertEqual(nested['job_id'], context['job_id'])
        self.assertIsNot(nested, context)
        self.assertEqual(result['data']['evidence']['assessment']['success'], True)

    def test_identical_call_replay_returns_receipt_without_second_action(self):
        owner, _, run, message = fixture()
        first = self.handle(run, message)
        self.assertEqual(self.handle(run, copy.deepcopy(message)), first)
        owner.execute.assert_called_once()

    def test_distinct_octos_call_ids_may_repeat_identical_arguments(self):
        owner, _, run, message = fixture()
        self.handle(run, message)
        self.handle(run, dict(message, call_id='different', correlation_id='different'))
        self.assertEqual(owner.execute.call_count, 2)

    def test_call_id_with_changed_payload_cannot_repeat_action(self):
        owner, _, run, message = fixture()
        self.handle(run, message)
        message['arguments'] = dict(changed=True)
        with self.assertRaisesRegex(ValueError, 'changed'):self.handle(run, message)
        owner.execute.assert_called_once()

    def test_failure_latch_spans_all_later_provider_rounds(self):
        owner, _, run, message = fixture()
        owner.execute.return_value = (False, dict(assessment=dict(success=False)), 'Measured failed')
        first = self.handle(run, message)
        for index in range(3):
            next_call = dict(message, call_id='next' + str(index), correlation_id='next' + str(index))
            result = self.handle(run, next_call)
            self.assertEqual(result['code'], 'RUN_LATCHED')
            self.assertIsNone(result['data']['success'])
            self.assertTrue(result['data']['skipped'])
        self.assertFalse(first['data']['success'])
        owner.execute.assert_called_once()

    def test_unknown_exception_never_becomes_measured_false(self):
        owner, _, run, message = fixture()
        error = RuntimeError('Control acknowledgement unknown')
        owner.execute.side_effect = error
        response = self.handle(run, message)
        self.assertIs(run.fault, error)
        self.assertIsNone(response['data']['success'])
        self.assertEqual(response['data']['status'], 'unknown')
        self.assertFalse(run.failed)
        self.handle(run, dict(message, call_id='later', correlation_id='later'))
        owner.execute.assert_called_once()

    def test_unassessed_owner_result_stays_unassessed(self):
        owner, _, run, message = fixture()
        owner.execute.return_value = (None, dict(assessment=dict(success=None)), 'Unknown')
        result = self.handle(run, message)
        self.assertIsNone(result['data']['success'])
        self.assertIsNone(result['data']['evidence']['assessment']['success'])

    def test_cancellation_before_dispatch_does_not_act(self):
        owner, _, run, message = fixture()
        owner.check.side_effect = InterruptedError('Cancelled')
        with self.assertRaises(InterruptedError):self.handle(run, message)
        owner.execute.assert_not_called()

    def test_identity_revision_and_correlation_rejected(self):
        for field, value in [('nonce', 'wrong'), ('run_id', 'old'), ('resource_revision', 'old'),
                ('protocol_version', 2), ('correlation_id', 'other')]:
            with self.subTest(field=field):
                owner, _, run, message = fixture()
                message[field] = value
                with self.assertRaises(ValueError):self.handle(run, message)
                owner.execute.assert_not_called()

    def test_changed_resources_unloaded_and_disabled_rejected(self):
        for change in ('revision', 'unloaded', 'disabled'):
            with self.subTest(change=change):
                owner, context, run, message = fixture()
                if change == 'revision':context['resources']['new'] = {}
                if change == 'unloaded':owner.loaded_skills.clear()
                if change == 'disabled':
                    context['resources']['skill_activation'] = dict(home=False)
                    run.revision = message['resource_revision'] = fingerprint(context['resources'])
                with self.assertRaises(ValueError):self.handle(run, message)
                owner.execute.assert_not_called()

    def test_allowed_set_safety_and_control_ownership_rejected(self):
        for change in ('tool', 'safety', 'owner', 'controller', 'hardware'):
            with self.subTest(change=change):
                owner, _, run, message = fixture()
                if change == 'tool':message['tool_name'] = 'unlisted'
                if change == 'safety':run.tools[message['tool_name']]['safety_tier'] = 'full_actuation'
                if change == 'owner':owner.active = dict(job_id='other', generation=1)
                if change == 'controller':owner.runtime = SimpleNamespace(running=True)
                if change == 'hardware':message['arguments'] = dict(real_hardware=True)
                with self.assertRaises(ValueError):self.handle(run, message)
                owner.execute.assert_not_called()

    def test_deadline_is_checked_before_physical_dispatch(self):
        owner, _, run, message = fixture()
        message['deadline_unix'] = time.time() - 1
        with self.assertRaises(TimeoutError):self.handle(run, message)
        owner.execute.assert_not_called()

    def test_cancel_requires_owner_stop_receipt_before_closing(self):
        owner, _, run, message = fixture()
        owner.runtime = SimpleNamespace(stop=threading.Event(), request=Mock(return_value=dict(stopped=True)))
        receipt = run.stop_controls('cancelled')
        self.assertTrue(receipt['stopped']);self.assertTrue(run.closed)
        owner.runtime.request.assert_called_once_with('studio/stop', dict(reason='cancelled'))
        self.assertEqual(self.handle(run, message)['code'], 'RUN_LATCHED')
        owner.execute.assert_not_called()

    def test_unconfirmed_stop_requires_existing_owner_shutdown(self):
        owner, _, run, _ = fixture()
        owner.runtime = SimpleNamespace(stop=threading.Event(), request=Mock(return_value={}))
        self.assertTrue(run.stop_controls('cancel')['shutdown_required'])
        owner._close_runtime.assert_called_once()

    def test_broken_stop_channel_requires_controller_join(self):
        owner, _, run, _ = fixture()
        owner.runtime = SimpleNamespace(stop=threading.Event(), request=Mock(side_effect=ConnectionError('lost')))
        self.assertTrue(run.stop_controls('cancel')['shutdown_required'])
        owner._close_runtime.assert_called_once()

    def test_stop_flag_alone_is_not_a_shutdown_acknowledgement(self):
        owner, _, run, _ = fixture()
        stopped = threading.Event();stopped.set()
        owner.runtime = SimpleNamespace(stop=stopped, request=Mock())
        self.assertTrue(run.stop_controls('cancel')['shutdown_required'])
        owner.runtime.request.assert_not_called();owner._close_runtime.assert_called_once()

    def test_cancel_after_result_retains_actual_receipt(self):
        owner, _, run, message = fixture()
        owner.check.side_effect = [None, InterruptedError('cancelled after completion')]
        response = self.handle(run, message)
        self.assertIsInstance(run.fault, InterruptedError)
        self.assertTrue(run.receipts[0]['result']['success'])
        self.assertTrue(response['data']['success'])
        self.assertEqual(response['code'], 'OWNER_ERROR')


class LocalSchema(unittest.TestCase):
    def test_external_reference_cannot_fetch_network_or_files(self):
        for reference in ('https://example.invalid/schema', 'file:///private/schema', 'other.json', ''):
            with self.subTest(reference=reference):
                with self.assertRaises(ValueError):check_local_schema(dict(properties=dict(x={'$ref':reference})))
        check_local_schema({'$defs':dict(x=dict(type='integer')), 'properties':dict(x={'$ref':'#/$defs/x'})})

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_actual_jsonschema_enforces_nested_types_and_local_refs(self):
        schema = dict(type='object', required=['pose'], additionalProperties=False,
            properties=dict(pose={'$ref':'#/$defs/pose'}),
            **{'$defs':dict(pose=dict(type='object', required=['x'], additionalProperties=False,
                properties=dict(x=dict(type='number', minimum=0, maximum=1))))})
        validate_schema(schema, dict(pose=dict(x=.5)))
        for arguments in (dict(pose=dict(x=2)), dict(pose=dict(x=True)), dict(pose={}), dict(pose=dict(x=.5), extra=1)):
            with self.subTest(arguments=arguments):
                with self.assertRaises(Exception):validate_schema(schema, arguments)


class BoundedIPC(unittest.TestCase):
    def test_wall_budget_stops_original_owner_while_waiting_inside_skill(self):
        from studio_runtime import Owner
        owner = Owner.__new__(Owner)
        owner.stop = threading.Event();owner.cancel = threading.Event()
        owner.runtime = SimpleNamespace(stop=threading.Event(), sim=SimpleNamespace(time=0),
            request=Mock(return_value=dict(stopped=True)))
        owner.execution_budget = dict(started_sim=0, timeout_sim_s=300, deadline_monotonic=time.monotonic() - 1)
        with self.assertRaisesRegex(TimeoutError, 'confirmed stopped'):owner.check()
        owner.runtime.request.assert_called_once_with('studio/stop', dict(reason='Agent wall-clock budget exhausted'))

    def test_receives_utf8_json_without_pickle(self):
        first, second = socket.socketpair()
        with first, second:
            first.sendall(encode(dict(message='测量')) + b'\n')
            self.assertEqual(receive(second, .1), dict(message='测量'))

    def test_disconnect_timeout_and_extra_frames_are_bounded(self):
        first, second = socket.socketpair()
        with first, second:
            with self.assertRaises(TimeoutError):receive(second, .01)
            first.sendall(b'{}\n{}\n')
            with self.assertRaises(ValueError):receive(second, .1)
        first, second = socket.socketpair()
        first.close()
        with second:
            with self.assertRaises(ConnectionError):receive(second, .1)

    def test_oversized_and_nonfinite_payloads_rejected(self):
        with self.assertRaises(ValueError):encode(dict(x='x' * MAX_BYTES))
        with self.assertRaises(ValueError):encode(dict(x=float('nan')))

    def test_official_tool_call_identity_survives_http_path(self):
        call_id = 'call_owner_123'
        self.assertEqual(decode_tool_route('/tools/home/' + call_id.encode().hex()), ('home', call_id))
        for route in ('/tools/home', '/tools/home/', '/tools/home/ZZ', '/tools/home/00/extra'):
            with self.subTest(route=route):
                with self.assertRaises(ValueError):decode_tool_route(route)


class ParentLifecycle(unittest.TestCase):
    def capture_actual_startup(self, parameters):
        """Exercise production startup construction, intercepting its child stdin."""
        owner, context, _, _ = fixture()
        owner.execution_budget = None
        agent = dict(skills=[dict(id='home', version=1)], endpoint='https://model.invalid/v1', model='fixture',
            parameters=dict(rules=dict(source='task_observation', path='assessment.success', operator='eq', value=True), **parameters))
        captured = []
        class CaptureStdin:
            def write(self, frame):
                payload = json.loads(frame)
                if 'request' in payload:captured.append(payload)
                raise BrokenPipeError('CPU startup frame captured; no sidecar executed')
            def flush(self):pass
            def close(self):pass
        class FakeProcess:
            def __init__(self):self.returncode=None;self.stdin=CaptureStdin()
            def poll(self):return self.returncode
            def wait(self, timeout=None):self.returncode=0;return 0
        temp_root = PROJECT / 'tmp' / 'robotics'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='octos-startup-cpu-', dir=temp_root) as directory:
            project = Path(directory)
            binary = project/'target'/'octos'/'release'/('dorobot-octos-runtime.exe' if __import__('os').name=='nt' else 'dorobot-octos-runtime')
            binary.parent.mkdir(parents=True);binary.touch()
            def popen(command, **kwargs):
                if command[0]=='mise':
                    dataflow=Path(next(value for value in command if value.endswith('dataflow.yml')))
                    settings=json.loads((dataflow.parent/'config.json').read_text())
                    (dataflow.parent/'bridge-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'],base_url='http://127.0.0.1:1/cpu-fixture')))
                    (dataflow.parent/'owner-adapter-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'])))
                return FakeProcess()
            with patch('studio_octos.PROJECT',project),patch('studio_octos.subprocess.Popen',side_effect=popen):
                with self.assertRaisesRegex(BrokenPipeError,'startup frame captured'):run_octos_agent(owner,context,agent)
        owner.execute.assert_not_called()
        self.assertEqual(len(captured),1)
        return captured[0]

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_unconfigured_api_key_env_is_none_in_actual_startup(self):
        self.assertIsNone(self.capture_actual_startup({})['request']['api_key_env'])

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_actual_ui_empty_key_payload_and_whitespace_are_none_in_startup(self):
        ui_parameters=dict(scene=dict(id='scene-fixture',version=1),task=dict(id='task',version=1),
            device=dict(id='robot-fixture',version=1),instruction='Return Home',api_key_env='',arguments={},
            timeout_seconds=120,maximum_tool_rounds=8,timeout_sim_s=30,allowed_safety_tier='safe_motion')
        self.assertIsNone(self.capture_actual_startup(ui_parameters)['request']['api_key_env'])
        for value in (None,' ','\t\r\n'):
            with self.subTest(value=value):
                self.assertIsNone(self.capture_actual_startup(dict(api_key_env=value))['request']['api_key_env'])
        self.assertEqual(ui_parameters['api_key_env'],'')

    def test_invalid_optional_key_types_fail_before_any_child_starts(self):
        for value in (False,0,[],{}):
            with self.subTest(value=value):
                owner,context,_,_=fixture()
                agent=dict(skills=[],parameters=dict(api_key_env=value))
                with patch('studio_octos.subprocess.Popen') as popen:
                    with self.assertRaisesRegex(ValueError,'api_key_env must be text or null'):
                        run_octos_agent(owner,context,agent)
                    popen.assert_not_called()
                owner.execute.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_explicit_key_name_is_trimmed_in_startup_without_environment_lookup(self):
        name='DOROBOT_VLM_TEST_EXPLICIT_MISSING_KEY_719'
        self.assertEqual(self.capture_actual_startup(dict(api_key_env='  '+name+'\t'))['request']['api_key_env'],name)

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_explicit_missing_api_key_env_is_preserved_for_rust_strict_check(self):
        name='DOROBOT_VLM_TEST_EXPLICIT_MISSING_KEY_719'
        with patch.dict('os.environ',{},clear=True):
            self.assertEqual(self.capture_actual_startup(dict(api_key_env=name))['request']['api_key_env'],name)

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_feedback_error_retains_measured_failure_and_reaps_both_owned_processes(self):
        self.feedback_error_fixture()

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_unconfirmed_stop_preserves_exception_evidence_and_durable_receipt(self):
        self.feedback_error_fixture(RuntimeError('Resident engine did not acknowledge shutdown'))

    def feedback_error_fixture(self, stop_error=None):
        """CPU parent lifecycle only: mocked Popen, no Dora or model is launched."""
        owner, context, _, _ = fixture()
        owner.execution_budget = None
        owner.emit = Mock()
        owner.execute.return_value = (False, dict(assessment=dict(success=False), residual=.03), 'Measured failure')
        agent = dict(skills=[dict(id='home', version=1)], endpoint='https://model.invalid/v1', model='fixture',
            parameters=dict(rules=dict(source='task_observation', path='assessment.success', operator='eq', value=True)))
        done = threading.Event()
        client_errors, processes, clients = [], [], []

        class FakeProcess:
            def __init__(self, output=None):
                self.returncode = None
                self.stdin = io.BytesIO()
                self.stdout = output
            def poll(self):return self.returncode
            def wait(self, timeout=None):self.returncode = 0;return 0

        class ProtocolReader:
            def __init__(self, settings):self.count = 0;self.settings = settings
            def readline(self, limit):
                self.count += 1
                if self.count == 1:kind, fields = 'ready', {}
                elif self.count == 2:
                    if not done.wait(3):raise TimeoutError('CPU fixture IPC did not complete')
                    kind, fields = 'terminal', dict(status='error', error='Provider feedback timed out')
                else:return b''
                return encode(dict(protocol_version=1, run_id=self.settings['run_id'], type=kind, **fields)) + b'\n'

        temp_root = PROJECT / 'tmp' / 'robotics'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='octos-parent-cpu-', dir=temp_root) as directory:
            project = Path(directory)
            binary = project / 'target' / 'octos' / 'release' / ('dorobot-octos-runtime.exe' if __import__('os').name == 'nt' else 'dorobot-octos-runtime')
            binary.parent.mkdir(parents=True);binary.touch()
            settings_holder = {}
            def popen(command, **kwargs):
                if command[0] == 'mise':
                    dataflow = Path(next(value for value in command if value.endswith('dataflow.yml')))
                    settings = json.loads((dataflow.parent / 'config.json').read_text())
                    settings_holder.update(settings)
                    (dataflow.parent / 'bridge-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'], base_url='http://127.0.0.1:1/cpu-fixture')))
                    (dataflow.parent / 'owner-adapter-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'])))
                    process = FakeProcess()
                else:
                    settings = settings_holder
                    def invoke_once():
                        try:
                            message = dict(protocol_version=1, run_id=settings['run_id'], resource_revision=settings['resource_revision'],
                                nonce=settings['nonce'], call_id='cpu-call', correlation_id='cpu-call', tool_name=settings['tools'][0]['name'],
                                arguments={}, deadline_unix=settings['deadline_unix'])
                            with socket.create_connection(('127.0.0.1', settings['ipc_port']), timeout=2) as connection:
                                connection.sendall(encode(message) + b'\n')
                                receive(connection, 2)
                        except Exception as error:client_errors.append(error)
                        finally:done.set()
                    client = threading.Thread(target=invoke_once);clients.append(client);client.start()
                    process = FakeProcess(ProtocolReader(settings))
                processes.append(process)
                return process
            stop_patch = patch('studio_octos.OwnerRun.stop_controls',side_effect=stop_error) if stop_error else nullcontext()
            with patch('studio_octos.PROJECT', project), patch('studio_octos.subprocess.Popen', side_effect=popen), stop_patch:
                if stop_error:
                    with self.assertRaisesRegex(RuntimeError,'restart the Studio runtime') as raised:
                        run_octos_agent(owner, context, agent)
                    evidence=raised.exception.evidence
                    self.assertIsInstance(raised.exception.__cause__,RuntimeError)
                    self.assertEqual(evidence['stop_error'],str(stop_error))
                    success=False
                else:
                    success, evidence, _ = run_octos_agent(owner, context, agent)
            for client in clients:client.join(timeout=1)
            self.assertEqual(client_errors, [])
            self.assertFalse(success)
            self.assertEqual(evidence['outcome'], 'not_met')
            self.assertEqual(evidence['stop_confirmed'],stop_error is None)
            self.assertEqual(evidence['observations']['task_observation']['residual'], .03)
            self.assertIn('Provider feedback timed out', evidence['error'])
            self.assertEqual([process.returncode for process in processes], [0, 0])
            self.assertIsNone(owner.execution_budget)
            owner.execute.assert_called_once()
            receipt = json.loads((Path(evidence['transport_evidence_dir']) / 'receipt.json').read_text())
            self.assertEqual(receipt,evidence)
            self.assertEqual(receipt['outcome'], 'not_met')
            self.assertFalse(receipt['trace'][0]['result']['success'])


class OctosRuntimeSeamsG57(unittest.TestCase):
    def test_project_sidecar_tools_matches_octos_runtime_strict_schema(self):
        owner, context, _, _ = fixture()
        context['resources']['skill_instances']['home@1']['arguments'] = dict(capability_slot='manipulation')
        tools = build_tools(
            owner,
            context,
            dict(
                skills=[dict(id='home', version=1)],
                parameters=dict(
                    enable_readonly_sensors=True,
                    sensor_bus=dict(
                        enable_readonly_sensors=True,
                        pose_odometry=True,
                        map_waypoints=False,
                        camera_keyframes=True,
                        object_detection=False,
                        joint_gripper_stillness=True,
                    ),
                ),
            ),
        )
        # Readable ASCII tool names <= 64 chars with [Slot: ...] prefix.
        skill_tool = tools[0]
        self.assertEqual(skill_tool['name'], 'skill_home')
        self.assertLessEqual(len(skill_tool['name']), 64)
        self.assertTrue(skill_tool['description'].startswith('[Slot: manipulation] '))
        # Collision-safe suffix check.
        used = set()
        n1 = make_readable_skill_tool_name(dict(id='g1-walk23', version=1), {}, used_names=used)
        n2 = make_readable_skill_tool_name(dict(id='g1_walk23', version=1), {}, used_names=used)
        self.assertEqual(n1, 'skill_g1_walk23')
        self.assertEqual(n2, 'skill_g1_walk23_2')
        # Sensor bus filtering honored.
        sensor_names = [t['name'] for t in tools if t.get('readonly_sensor')]
        self.assertEqual(
            sensor_names,
            ['sensor_get_pose', 'sensor_get_camera_keyframes', 'sensor_get_joint_gripper_state'],
        )
        self.assertEqual(len(build_readonly_sensor_tools()), 5)
        self.assertEqual(build_readonly_sensor_tools(dict(enable_readonly_sensors=False)), [])
        # Strict 5-key projection matching main.rs SkillTool deny_unknown_fields + non-null skill_ref.
        projected = project_sidecar_tools(tools)
        expected_keys = {'name', 'description', 'input_schema', 'skill_ref', 'safety_tier'}
        for item in projected:
            self.assertEqual(set(item.keys()), expected_keys)
            self.assertIsNotNone(item['skill_ref'])
            if item['name'].startswith('sensor_'):
                self.assertEqual(item['skill_ref'], dict(id='readonly.' + item['name'], version=1))

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'jsonschema installed by --agent setup')
    def test_loopback_default_api_key_env_downgrades_to_none_while_custom_vlm_stays_strict(self):
        helper = ParentLifecycle('test_unconfigured_api_key_env_is_none_in_actual_startup')

        def capture(endpoint, parameters):
            owner, context, _, _ = fixture()
            owner.execution_budget = None
            agent = dict(
                skills=[dict(id='home', version=1)],
                endpoint=endpoint,
                model='qwen2.5:3b-instruct',
                parameters=dict(
                    rules=dict(source='task_observation', path='assessment.success', operator='eq', value=True),
                    **parameters,
                ),
            )
            captured = []

            class CaptureStdin:
                def write(self, frame):
                    payload = json.loads(frame)
                    if 'request' in payload:
                        captured.append(payload)
                    raise BrokenPipeError('startup frame captured')

                def flush(self):
                    pass

                def close(self):
                    pass

            class FakeProcess:
                def __init__(self):
                    self.returncode = None
                    self.stdin = CaptureStdin()

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    self.returncode = 0
                    return 0

            temp_root = PROJECT / 'tmp' / 'robotics'
            temp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='octos-loopback-', dir=temp_root) as directory:
                project = Path(directory)
                binary = project / 'target' / 'octos' / 'release' / ('dorobot-octos-runtime.exe' if __import__('os').name == 'nt' else 'dorobot-octos-runtime')
                binary.parent.mkdir(parents=True)
                binary.touch()

                def popen(command, **kwargs):
                    if command[0] == 'mise':
                        dataflow = Path(next(value for value in command if value.endswith('dataflow.yml')))
                        settings = json.loads((dataflow.parent / 'config.json').read_text())
                        (dataflow.parent / 'bridge-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'], base_url='http://127.0.0.1:1/cpu-fixture')))
                        (dataflow.parent / 'owner-adapter-ready.json').write_text(json.dumps(dict(run_id=settings['run_id'])))
                    return FakeProcess()

                with patch('studio_octos.PROJECT', project), patch('studio_octos.subprocess.Popen', side_effect=popen):
                    with self.assertRaisesRegex(BrokenPipeError, 'startup frame captured'):
                        run_octos_agent(owner, context, agent)
            return captured[0]

        with patch.dict('os.environ', {}, clear=True):
            lb = capture('http://127.0.0.1:11434/v1', dict(api_key_env='DOROBOT_ROBOTICS_LLM_API_KEY', timeout_seconds=3600))
            self.assertIsNone(lb['request']['api_key_env'])
            self.assertLessEqual(lb['request']['timeout_seconds'], 1800)
            custom = capture('http://127.0.0.1:11434/v1', dict(api_key_env='DOROBOT_VLM_CUSTOM'))
            self.assertEqual(custom['request']['api_key_env'], 'DOROBOT_VLM_CUSTOM')
        del helper

    def test_owner_run_emits_realtime_progress_for_sensor_and_nav_cmd_vel(self):
        nav_ref = dict(id='nav-to', version=1)
        nav_def = dict(id='nav-def', version=1)
        resources = dict(
            skill_instances={'nav-to@1': dict(meta=dict(reference=nav_ref), definition=nav_def, enabled=True, arguments=dict(capability_slot='navigation'))},
            skill_definitions={'nav-def@1': dict(meta=dict(reference=nav_def, name='Navigate To'), task=dict(id='t_nav', version=1), call_schema=dict(type='object', properties=dict(goal=dict(type='array')), additionalProperties=True))},
            tasks={'t_nav@1': dict(meta=dict(reference=dict(id='t_nav', version=1)), configuration={})},
        )
        context = dict(job_id='job-g57', generation=1, resources=resources, request=dict(operation='test_agent'))
        emitted = []
        owner = SimpleNamespace(
            loaded_skills={'nav-to@1': {}},
            runtime=None,
            active=context,
            check=Mock(),
            emit=lambda ctx, kind, progress=None, message='': emitted.append((kind, message)),
            query_sensor=lambda name, args: dict(xy_yaw=[0.0, 0.0, 0.0], available=True),
            execute=Mock(return_value=(True, dict(assessment=dict(success=True)), 'step ok')),
            _close_runtime=Mock(),
        )
        tools = build_tools(owner, context, dict(skills=[nav_ref], parameters=dict(enable_readonly_sensors=True)))
        nav_name = [t['name'] for t in tools if not t.get('readonly_sensor')][0]
        run = OwnerRun(owner, context, tools, 'run-g57', 'sec', time.time() + 60)
        with patch('studio_octos.validate_schema'):
            run.handle(dict(protocol_version=1, run_id='run-g57', call_id='c1', correlation_id='c1', resource_revision=run.revision, nonce='sec', tool_name='sensor_get_pose', arguments={}, deadline_unix=run.deadline_unix))
            run.handle(dict(protocol_version=1, run_id='run-g57', call_id='c2', correlation_id='c2', resource_revision=run.revision, nonce='sec', tool_name=nav_name, arguments=dict(goal=[1.0, 0.0, 0.0]), deadline_unix=run.deadline_unix))
        self.assertEqual(len(emitted), 2)
        self.assertIn('[READ] sensor_get_pose', emitted[0][1])
        self.assertIn('[navigation]', emitted[1][1])
        self.assertIn('cmd_vel=', emitted[1][1])

    def test_red_green_g59_owner_sensors_stillness_and_builtin_waypoint_nav_grasp(self):
        from studio_runtime import Owner
        from studio_octos import check_stillness_samples

        # Build a lightweight Owner instance without starting background runtime threads.
        owner = object.__new__(Owner)
        owner.runtime = SimpleNamespace(running=False, collection=None, store=None, modules=None, native_motion=None, policy=None, stop=__import__('threading').Event())
        owner.snapshot = lambda: dict(sim_time=1.0, sequence=10, joint_positions={})
        owner.role = 'manipulation'
        owner.scene_ref = dict(id='g1-warehouse-nav-pick', version=1)
        owner.model_ref = None
        owner.loaded_skills = {}
        owner.slot_models = {}
        owner.sim_base_pose = [0.0, 0.0, 0.0]
        owner.scene_waypoints = dict(home=[0.0, 0.0, 0.0], pick_zone=[1.2, 0.35, 0.0])
        owner.scene_objects = [dict(id='red-cube', position=[1.48, 0.32, 0.82], rpy=[0.0, 0.0, 0.2], semantic='prop')]
        owner._last_motion_end_ns = 0
        owner.stop = __import__('threading').Event()
        owner.check = lambda: None
        owner.emit = lambda *args, **kwargs: None

        nav_ref = dict(id='skill-g1-nav', version=1)
        nav_def = dict(id='task.g1-walk-and-place-box', version=1)
        grasp_ref = dict(id='skill-g1-warehouse-grasp', version=1)
        grasp_def = dict(id='task.g1-warehouse-grasp-cube', version=1)
        scene_ref = dict(id='g1-warehouse-nav-pick', version=1)
        resources = dict(
            skill_instances={
                'skill-g1-nav@1': dict(meta=dict(reference=nav_ref), definition=nav_def, model=dict(id='g1-nav-waypoint-ctrl', version=1), enabled=True, arguments=dict(capability_slot='navigation', builtin_sample=True)),
                'skill-g1-warehouse-grasp@1': dict(meta=dict(reference=grasp_ref), definition=grasp_def, model=dict(id='g1-act-cube-grasp-ckpt', version=1), enabled=True, arguments=dict(capability_slot='manipulation', builtin_sample=True)),
            },
            skill_definitions={
                'task.g1-walk-and-place-box@1': dict(meta=dict(reference=nav_def, name='Nav'), task=dict(id='t_nav', version=1), call_schema=dict(type='object', properties=dict(waypoint=dict(type='string')), additionalProperties=False)),
                'task.g1-warehouse-grasp-cube@1': dict(meta=dict(reference=grasp_def, name='Grasp'), task=dict(id='t_grasp', version=1), call_schema=dict(type='object', properties=dict(target_object=dict(type='string')), additionalProperties=False)),
            },
            tasks={
                't_nav@1': dict(meta=dict(reference=dict(id='t_nav', version=1)), scene=scene_ref, configuration={}),
                't_grasp@1': dict(meta=dict(reference=dict(id='t_grasp', version=1)), scene=scene_ref, configuration={}),
            },
            models={
                'g1-nav-waypoint-ctrl@1': dict(provenance=dict(builtin_sample=True)),
                'g1-act-cube-grasp-ckpt@1': dict(provenance=dict(builtin_sample=True)),
            },
        )
        owner.loaded_skills['skill-g1-nav@1'] = resources['skill_instances']['skill-g1-nav@1']
        owner.loaded_skills['skill-g1-warehouse-grasp@1'] = resources['skill_instances']['skill-g1-warehouse-grasp@1']

        # Read-only sensors resolve real waypoints & fuzzy object detection (underscore/hyphen).
        wps = owner.query_sensor('sensor_list_waypoints', {})
        self.assertIn('pick_zone', wps['waypoints'])
        dets = owner.query_sensor('sensor_detect_target_objects', dict(query='red_cube'))
        self.assertEqual(dets['detections'][0]['id'], 'red-cube')

        # Builtin navigation updates pose & emits cmd_vel; stillness window passes for grasp handoff.
        nav_ctx = dict(job_id='j-nav', generation=1, resources=resources, request=dict(operation='invoke_skill', skill=nav_ref, scene=scene_ref, parameters=dict(arguments=dict(waypoint='pick_zone'))))
        ok, ev, _ = Owner.execute(owner, nav_ctx)
        self.assertTrue(ok)
        self.assertEqual(owner.sim_base_pose, [1.2, 0.35, 0.0])
        self.assertIn('locomotion_cmd_vel', ev['assessment'])

        # Check OwnerRun resolves named waypoint into progress cmd_vel and completes handoff cleanly
        # using a controllable clock and explicit advancing independent joint observations.
        emitted = []
        owner.emit = lambda ctx, kind, progress=None, message='': emitted.append((kind, message))
        owner.active = nav_ctx
        clock = {'ns': 1_000_000_000}
        seq = {'n': 0}

        def fake_monotonic_ns():
            return clock['ns']

        def fake_wait_tick(_stop, _deadline):
            clock['ns'] += 20_000_000
            seq['n'] += 1

        owner.now_ns = fake_monotonic_ns
        owner.snapshot = lambda: dict(
            sequence=seq['n'],
            timestamp_ns=clock['ns'],
            joint_positions=[0.0, 0.1, -0.05, 0.02],
        )

        tools = build_tools(owner, nav_ctx, dict(skills=[nav_ref, grasp_ref], parameters=dict(enable_readonly_sensors=True)))
        nav_tool = [t['name'] for t in tools if t.get('capability_slot') == 'navigation'][0]
        grasp_tool = [t['name'] for t in tools if t.get('capability_slot') == 'manipulation'][0]
        run = OwnerRun(owner, nav_ctx, tools, 'run-g59', 'sec', time.time() + 60)
        with patch('studio_runtime.time.monotonic_ns', side_effect=fake_monotonic_ns), \
             patch('studio_runtime.wait_tick', side_effect=fake_wait_tick), \
             patch('studio_octos.validate_schema'):
            owner._last_motion_end_ns = clock['ns']
            seq['n'] += 1
            clock['ns'] += 20_000_000
            samples = owner.get_joint_samples(since_ns=owner._last_motion_end_ns)
            still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=owner._last_motion_end_ns)
            self.assertTrue(still, err)
            r1 = run.handle(dict(protocol_version=1, run_id='run-g59', call_id='n1', correlation_id='n1', resource_revision=run.revision, nonce='sec', tool_name=nav_tool, arguments=dict(waypoint='pick_zone'), deadline_unix=run.deadline_unix))
            self.assertTrue(r1['ok'])
            run.slot_stopped_ns = owner._last_motion_end_ns
            seq['n'] += 1
            clock['ns'] += 20_000_000
            r2 = run.handle(dict(protocol_version=1, run_id='run-g59', call_id='g1', correlation_id='g1', resource_revision=run.revision, nonce='sec', tool_name=grasp_tool, arguments=dict(target_object='red_cube'), deadline_unix=run.deadline_unix))
            self.assertTrue(r2['ok'], r2)
        self.assertTrue(any('cmd_vel=' in m for _, m in emitted), emitted)

    def test_red_green_g59b_owner_get_joint_samples_normal_delay_and_timeout(self):
        from studio_octos import check_stillness_samples
        from studio_runtime import Owner

        def make_owner(clock, seq):
            owner = object.__new__(Owner)
            owner.runtime = None
            owner.stop = threading.Event()
            owner.check = lambda: None
            owner._last_motion_end_ns = clock['ns'] - 5_000_000
            owner.now_ns = lambda: clock['ns']
            owner.snapshot = lambda: dict(
                sequence=seq['n'],
                timestamp_ns=clock['ns'],
                joint_positions=[0.0, 0.1, -0.05, 0.02],
            )
            return owner

        # 1. Normal 20ms independent advancing observations pass stillness gate.
        with self.subTest(case='normal'):
            clock = {'ns': 1_000_000_000}
            seq = {'n': 1}
            owner = make_owner(clock, seq)
            slot_stopped_ns = clock['ns'] - 4_000_000

            def fake_wait_tick(_stop, _deadline):
                clock['ns'] += 20_000_000
                seq['n'] += 1

            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
                samples = owner.get_joint_samples(since_ns=slot_stopped_ns)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=slot_stopped_ns)
            self.assertTrue(still, err)
            self.assertGreaterEqual(len(samples), 11)
            self.assertGreaterEqual(samples[-1]['timestamp_ns'] - samples[0]['timestamp_ns'], 200_000_000)

        # 2. Scheduler delay (45ms gap mid-window) resets window and recovers cleanly.
        with self.subTest(case='scheduler_delay'):
            clock = {'ns': 1_000_000_000}
            seq = {'n': 1}
            ticks = {'n': 0}
            owner = make_owner(clock, seq)
            slot_stopped_ns = clock['ns'] - 4_000_000

            def fake_wait_tick(_stop, _deadline):
                ticks['n'] += 1
                clock['ns'] += 45_000_000 if ticks['n'] == 4 else 20_000_000
                seq['n'] += 1

            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
                samples = owner.get_joint_samples(since_ns=slot_stopped_ns)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=slot_stopped_ns)
            self.assertTrue(still, err)
            for prev, curr in zip(samples, samples[1:]):
                self.assertLessEqual(curr['timestamp_ns'] - prev['timestamp_ns'], 40_000_000)

        # 3. Persistent 50ms gaps hit timeout and fail closed.
        with self.subTest(case='timeout'):
            clock = {'ns': 1_000_000_000}
            seq = {'n': 1}
            owner = make_owner(clock, seq)
            slot_stopped_ns = clock['ns'] - 4_000_000

            def fake_wait_tick(_stop, _deadline):
                clock['ns'] += 50_000_000
                seq['n'] += 1

            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
                samples = owner.get_joint_samples(since_ns=slot_stopped_ns, timeout_ns=400_000_000)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=slot_stopped_ns)
            self.assertFalse(still)
            self.assertIn(err, ('HANDOFF_NOT_STILL', 'STOP_UNVERIFIED'))

    def test_red_green_g59c_stillness_sampling_recovers_after_os_scheduler_gap(self):
        from studio_octos import check_stillness_samples
        from studio_runtime import Owner

        owner = object.__new__(Owner)
        owner.runtime = None
        owner.stop = threading.Event()
        owner.check = lambda: None

        # Simulate a 45ms OS scheduler pause mid-window (exceeds 40ms STILLNESS_MAX_GAP_NS),
        # followed by clean 10ms independent timestamped joint observations spanning >=200ms.
        base_ns = 1_000_000_000
        owner._last_motion_end_ns = base_ns - 5_000_000
        slot_stopped_ns = base_ns - 4_000_000
        clock = {'ns': base_ns}
        seq = {'n': 1}
        ticks = {'n': 0}
        owner.snapshot = lambda: dict(
            sequence=seq['n'],
            timestamp_ns=clock['ns'],
            joint_positions=[0.0, 0.05, -0.02],
        )

        def fake_monotonic_ns():
            return clock['ns']

        def fake_wait_tick(_stop, _deadline):
            ticks['n'] += 1
            if ticks['n'] == 3:
                clock['ns'] += 45_000_000
            else:
                clock['ns'] += 10_000_000
            seq['n'] += 1

        with patch('studio_runtime.time.monotonic_ns', side_effect=fake_monotonic_ns), \
             patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
            samples = owner.get_joint_samples(since_ns=slot_stopped_ns)
            still, err = check_stillness_samples(samples, clock['ns'], since_ns=slot_stopped_ns)
        self.assertTrue(still, err)
        self.assertGreaterEqual(len(samples), 11)
        for prev, curr in zip(samples, samples[1:]):
            self.assertLessEqual(curr['timestamp_ns'] - prev['timestamp_ns'], 40_000_000)

    def test_red_green_g59d_stillness_sampling_survives_repeated_macos_scheduler_gaps(self):
        from studio_octos import check_stillness_samples
        from studio_runtime import Owner

        owner = object.__new__(Owner)
        owner.runtime = None
        owner.stop = threading.Event()
        owner.check = lambda: None

        # Simulate repeated 45ms OS scheduler stalls on a loaded VM pushing past the old 650ms budget
        # (ticks 18, 36, 54 reset the window at ~215ms, ~430ms, ~645ms), followed by clean 10ms observations.
        base_ns = 1_000_000_000
        owner._last_motion_end_ns = base_ns - 5_000_000
        slot_stopped_ns = base_ns - 4_000_000
        clock = {'ns': base_ns}
        seq = {'n': 1}
        ticks = {'n': 0}
        owner.snapshot = lambda: dict(
            sequence=seq['n'],
            timestamp_ns=clock['ns'],
            joint_positions=[0.0, 0.05, -0.02],
        )

        def fake_monotonic_ns():
            return clock['ns']

        def fake_wait_tick(_stop, _deadline):
            ticks['n'] += 1
            if ticks['n'] in (18, 36, 54):
                clock['ns'] += 45_000_000
            else:
                clock['ns'] += 10_000_000
            seq['n'] += 1

        with patch('studio_runtime.time.monotonic_ns', side_effect=fake_monotonic_ns), \
             patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
            samples = owner.get_joint_samples(since_ns=slot_stopped_ns)
            still, err = check_stillness_samples(samples, clock['ns'], since_ns=slot_stopped_ns)
        self.assertTrue(still, err)
        self.assertGreaterEqual(len(samples), 11)
        for prev, curr in zip(samples, samples[1:]):
            self.assertLessEqual(curr['timestamp_ns'] - prev['timestamp_ns'], 40_000_000)

    def test_red_green_g59e_missing_duplicate_stale_and_demo_observations_block_handoff(self):
        from studio_octos import check_stillness_samples
        from studio_runtime import Owner

        def make_owner(snapshot_fn, runtime=None, clock=None):
            owner = object.__new__(Owner)
            owner.runtime = runtime
            owner.stop = threading.Event()
            owner.check = lambda: None
            owner.snapshot = snapshot_fn
            owner.loaded_skills = {'skill-g1-nav@1': {}, 'skill-g1-warehouse-grasp@1': {}}
            owner.active = None
            owner.sim_base_pose = [0.0, 0.0, 0.0]
            owner.scene_waypoints = {'pick_zone': [1.2, 0.35, 0.0]}
            owner.scene_objects = []
            owner.emit = lambda *a, **k: None
            owner._last_motion_end_ns = 0
            if clock is not None:
                owner.now_ns = lambda: clock['ns']
            return owner

        # (a) Missing joint data, even 300ms after last motion -> returns [], blocks OwnerRun with STOP_UNVERIFIED.
        with self.subTest(case='missing_joints_blocks_handoff'):
            clock = {'ns': 2_000_000_000}
            owner = make_owner(lambda: {}, clock=clock)
            owner._last_motion_end_ns = clock['ns'] - 300_000_000

            def fake_wait_tick(_stop, _deadline):
                clock['ns'] += 20_000_000

            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
                samples = owner.get_joint_samples(since_ns=owner._last_motion_end_ns, timeout_ns=120_000_000)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=owner._last_motion_end_ns)
            self.assertEqual(samples, [])
            self.assertFalse(still)
            self.assertEqual(err, 'STOP_UNVERIFIED')

            nav_ref = dict(id='skill-g1-nav', version=1)
            grasp_ref = dict(id='skill-g1-warehouse-grasp', version=1)
            nav_def = dict(id='task.nav', version=1)
            grasp_def = dict(id='task.grasp', version=1)
            scene_ref = dict(id='s1', version=1)
            resources = dict(
                scenes={'s1@1': dict(meta=dict(reference=scene_ref))},
                skill_instances={
                    'skill-g1-nav@1': dict(meta=dict(reference=nav_ref), definition=nav_def, model=dict(id='m-nav', version=1), enabled=True, arguments=dict(capability_slot='navigation', builtin_sample=True)),
                    'skill-g1-warehouse-grasp@1': dict(meta=dict(reference=grasp_ref), definition=grasp_def, model=dict(id='m-grasp', version=1), enabled=True, arguments=dict(capability_slot='manipulation', builtin_sample=True)),
                },
                skill_definitions={
                    'task.nav@1': dict(meta=dict(reference=nav_def, name='Nav'), task=dict(id='t1', version=1), call_schema=dict(type='object')),
                    'task.grasp@1': dict(meta=dict(reference=grasp_def, name='Grasp'), task=dict(id='t2', version=1), call_schema=dict(type='object')),
                },
                tasks={
                    't1@1': dict(meta=dict(reference=dict(id='t1', version=1)), scene=scene_ref, configuration={}),
                    't2@1': dict(meta=dict(reference=dict(id='t2', version=1)), scene=scene_ref, configuration={}),
                },
                models={
                    'm-nav@1': dict(provenance=dict(builtin_sample=True)),
                    'm-grasp@1': dict(provenance=dict(builtin_sample=True)),
                },
            )
            ctx = dict(job_id='j-neg', generation=1, resources=resources, request=dict(operation='invoke_skill', skill=nav_ref, scene=scene_ref, parameters={}))
            owner.active = ctx
            owner.execute = lambda _c: (True, dict(assessment=dict(success=True)), 'ok')
            tools = build_tools(owner, ctx, dict(skills=[nav_ref, grasp_ref]))
            nav_tool = [t['name'] for t in tools if t.get('capability_slot') == 'navigation'][0]
            grasp_tool = [t['name'] for t in tools if t.get('capability_slot') == 'manipulation'][0]
            run = OwnerRun(owner, ctx, tools, 'run-neg', 'sec', time.time() + 60)
            with patch('studio_octos.validate_schema'), \
                 patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=fake_wait_tick):
                r1 = run.handle(dict(protocol_version=1, run_id='run-neg', call_id='n1', correlation_id='n1', resource_revision=run.revision, nonce='sec', tool_name=nav_tool, arguments={}, deadline_unix=run.deadline_unix))
                self.assertTrue(r1['ok'])
                # Keep timeout fast inside test double by forcing get_joint_samples timeout_ns.
                orig_gjs = owner.get_joint_samples
                owner.get_joint_samples = lambda *, since_ns=None: orig_gjs(since_ns=since_ns, timeout_ns=100_000_000)
                r2 = run.handle(dict(protocol_version=1, run_id='run-neg', call_id='g1', correlation_id='g1', resource_revision=run.revision, nonce='sec', tool_name=grasp_tool, arguments={}, deadline_unix=run.deadline_unix))
                self.assertFalse(r2['ok'])
                self.assertEqual(r2['code'], 'STOP_UNVERIFIED')

        # (b) Missing original timestamp -> returns [] -> STOP_UNVERIFIED.
        with self.subTest(case='missing_timestamp'):
            clock = {'ns': 1_000_000_000}
            owner = make_owner(lambda: dict(joint_positions=[0.0, 0.1], sequence=1), clock=clock)
            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=lambda _s, _d: clock.__setitem__('ns', clock['ns'] + 20_000_000)):
                samples = owner.get_joint_samples(since_ns=clock['ns'] - 10_000_000, timeout_ns=100_000_000)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=990_000_000)
            self.assertEqual(samples, [])
            self.assertFalse(still)
            self.assertEqual(err, 'STOP_UNVERIFIED')

        # (c) Single valid snapshot returned repeatedly -> collects at most 1 sample -> blocked.
        with self.subTest(case='single_snapshot_repeated'):
            clock = {'ns': 1_000_000_000}
            t0 = clock['ns']
            owner = make_owner(lambda: dict(joint_positions=[0.0, 0.1], sequence=7, timestamp_ns=t0), clock=clock)
            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=lambda _s, _d: clock.__setitem__('ns', clock['ns'] + 20_000_000)):
                samples = owner.get_joint_samples(since_ns=t0 - 1_000_000, timeout_ns=260_000_000)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=t0 - 1_000_000)
            self.assertEqual(len(samples), 1)
            self.assertFalse(still)
            self.assertIn(err, ('STOP_UNVERIFIED', 'HANDOFF_NOT_STILL'))

        # (d) Duplicate sequence/frame_id even when timestamp_ns advances -> rejected -> blocked.
        with self.subTest(case='duplicate_frame_id'):
            clock = {'ns': 1_000_000_000}
            owner = make_owner(lambda: dict(joint_positions=[0.0, 0.1], sequence=42, timestamp_ns=clock['ns']), clock=clock)
            with patch('studio_runtime.time.monotonic_ns', side_effect=lambda: clock['ns']), \
                 patch('studio_runtime.wait_tick', side_effect=lambda _s, _d: clock.__setitem__('ns', clock['ns'] + 20_000_000)):
                samples = owner.get_joint_samples(since_ns=clock['ns'] - 1_000_000, timeout_ns=260_000_000)
                still, err = check_stillness_samples(samples, owner.now_ns(), since_ns=999_000_000)
            self.assertEqual(len(samples), 1)
            self.assertFalse(still)
            self.assertIn(err, ('STOP_UNVERIFIED', 'HANDOFF_NOT_STILL'))

        # (e) Empty joint_positions or wrong expected_joints -> STOP_UNVERIFIED.
        with self.subTest(case='empty_and_wrong_dimension'):
            t0 = 1_000_000_000
            empty = [dict(timestamp_ns=t0 + (i + 1) * 20_000_000, joint_positions=[]) for i in range(12)]
            self.assertEqual(check_stillness_samples(empty, empty[-1]['timestamp_ns'], since_ns=t0), (False, 'STOP_UNVERIFIED'))
            two = [dict(timestamp_ns=t0 + (i + 1) * 20_000_000, joint_positions=[0.0, 0.1]) for i in range(12)]
            self.assertEqual(check_stillness_samples(two, two[-1]['timestamp_ns'], since_ns=t0, expected_joints=23), (False, 'STOP_UNVERIFIED'))
            twenty_three = [dict(timestamp_ns=t0 + (i + 1) * 20_000_000, joint_positions=[0.0] * 23) for i in range(12)]
            self.assertEqual(check_stillness_samples(twenty_three, twenty_three[-1]['timestamp_ns'], since_ns=t0, expected_joints=23), (True, None))

        # (f) Demo isolation: KinematicSampleRuntime and demo/builtin markers yield [].
        with self.subTest(case='demo_isolation'):
            clock = {'ns': 1_000_000_000}
            kin_rt = SimpleNamespace(is_kinematic_sample=True, running=False, collection=None)
            owner_kin = make_owner(lambda: dict(joint_positions=[0.0, 0.1], sequence=1, timestamp_ns=clock['ns']), runtime=kin_rt, clock=clock)
            self.assertEqual(owner_kin.get_joint_samples(since_ns=clock['ns'] - 1_000_000), [])
            for marker in (dict(state_origin='kinematic_sample'), dict(demo_sample=True), dict(builtin_sample=True)):
                seq = {'n': 1}
                def snap(m=marker, s=seq, c=clock):
                    d = dict(joint_positions=[0.0, 0.1], sequence=s['n'], timestamp_ns=c['ns'])
                    d.update(m)
                    return d
                owner_m = make_owner(snap, clock=clock)
                def step_wait(_s, _d, s=seq, c=clock):
                    c['ns'] += 20_000_000
                    s['n'] += 1
                with patch('studio_runtime.time.monotonic_ns', side_effect=lambda c=clock: c['ns']), \
                     patch('studio_runtime.wait_tick', side_effect=step_wait):
                    self.assertEqual(owner_m.get_joint_samples(since_ns=clock['ns'] - 1_000_000, timeout_ns=100_000_000), [])


if __name__ == '__main__':
    unittest.main()
