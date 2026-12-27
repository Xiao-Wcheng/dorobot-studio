"""G22 / G23 / G24 end-to-end closed-loop tests (whole-body G1, Octos probe, readonly sensors,
hierarchical nav->locomotion cmd_vel, C3 stillness handoff, PolicyExecutionTarget, and host E-STOP)."""
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from studio_agent import contracts_compatible
from studio_octos import (
    OCTOS_BUILD_COMMAND,
    OwnerRun,
    build_tools,
    compute_nav_to_locomotion_cmd_vel,
    probe_octos_runtime,
    validate_policy_execution_target,
)


def _whole_body_fixture():
    nav_ref = dict(id='nav_to', version=1)
    nav_def = dict(id='nav_def', version=1)
    grasp_ref = dict(id='grasp_place', version=1)
    grasp_def = dict(id='grasp_def', version=1)
    nav_contract = dict(robot_profile='g1_nav_v2', base_mode='floating')
    grasp_contract = dict(robot_profile='unitree_g1_23dof_dex1', base_mode='fixed')
    resources = dict(
        skill_instances={
            'nav_to@1': dict(meta=dict(reference=nav_ref), definition=nav_def, enabled=True),
            'grasp_place@1': dict(meta=dict(reference=grasp_ref), definition=grasp_def, enabled=True),
        },
        skill_definitions={
            'nav_def@1': dict(
                meta=dict(reference=nav_def, name='Navigate To'),
                task=dict(id='t_nav', version=1),
                parameters=dict(safety_tier='safe_motion', capability_slot='navigation'),
                call_schema=dict(type='object', properties=dict(goal=dict(type='array')), additionalProperties=True),
            ),
            'grasp_def@1': dict(
                meta=dict(reference=grasp_def, name='Grasp and Place'),
                task=dict(id='t_grasp', version=1),
                parameters=dict(safety_tier='safe_motion', capability_slot='manipulation'),
                call_schema=dict(type='object', properties=dict(target=dict(type='string')), additionalProperties=True),
            ),
        },
        tasks={
            't_nav@1': dict(meta=dict(reference=dict(id='t_nav', version=1)), contract=nav_contract, configuration={}),
            't_grasp@1': dict(meta=dict(reference=dict(id='t_grasp', version=1)), contract=grasp_contract, configuration={}),
        },
    )
    return resources, nav_ref, grasp_ref


class WholeBodyClosedLoopTests(unittest.TestCase):
    def test_contracts_compatible_allows_g1_whole_body_and_blocks_ur3_mix(self):
        walk = dict(robot_profile='zealot-g1-walk23', base_mode='floating')
        nav = dict(robot_profile='g1_nav_v2', base_mode='floating')
        grasp = dict(robot_profile='unitree_g1_23dof_dex1', base_mode='fixed')
        ur3 = dict(robot_profile='ur3_hand_e', base_mode='fixed')
        self.assertTrue(contracts_compatible([walk, nav, grasp]))
        self.assertFalse(contracts_compatible([walk, ur3]))

    def test_probe_octos_runtime_returns_build_command_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = probe_octos_runtime(Path(tmp))
            self.assertFalse(res['available'])
            self.assertEqual(res['build_command'], OCTOS_BUILD_COMMAND)

    def test_run_octos_agent_enforces_gate_c_https_and_vlm_env_prefix(self):
        from studio_octos import run_octos_agent
        resources, _, _ = _whole_body_fixture()
        context = dict(job_id='j', generation=1, resources=resources, request=dict(operation='test_agent'))
        owner = SimpleNamespace(loaded_skills={}, runtime=None, active=context, check=Mock(), execute=Mock(), _close_runtime=Mock())
        with self.assertRaisesRegex(ValueError, 'DOROBOT_VLM_'):
            run_octos_agent(owner, context, dict(skills=[], endpoint='https://api.invalid/v1', model='m',
                parameters=dict(api_key_env='OPENAI_API_KEY', rules=dict(source='task_observation', path='assessment.success', operator='eq', value=True))))
        with self.assertRaisesRegex(ValueError, 'HTTPS'):
            run_octos_agent(owner, context, dict(skills=[], endpoint='http://api.invalid/v1', model='m',
                parameters=dict(api_key_env='DOROBOT_VLM_KEY', rules=dict(source='task_observation', path='assessment.success', operator='eq', value=True))))

    def test_nav_to_locomotion_cmd_vel_and_policy_execution_target_gate_c(self):
        vel, arrived = compute_nav_to_locomotion_cmd_vel([0.0, 0.0, 0.0], [1.5, 0.0, 0.0], max_v=0.4, max_w=0.5)
        self.assertFalse(arrived)
        self.assertGreater(vel['vx_mps'], 0.0)
        self.assertLessEqual(vel['vx_mps'], 0.4)
        stop, done = compute_nav_to_locomotion_cmd_vel([1.5, 0.0, 0.0], [1.52, 0.01, 0.02])
        self.assertTrue(done)
        self.assertEqual(stop['vx_mps'], 0.0)

        # Gate C blocks missing C3 SHA-256 and insecure non-loopback ws://.
        with self.assertRaisesRegex(ValueError, 'E_C3_SIGNOFF_REQUIRED'):
            validate_policy_execution_target(dict(kind='arp_live_robot', robot_id='g1-01', c3_signoff_sha256='bad'))
        with self.assertRaisesRegex(ValueError, 'E_GATE_C_INSECURE_ENDPOINT'):
            validate_policy_execution_target(dict(
                kind='arp_live_robot', robot_id='g1-01',
                arp_ws_url='ws://10.0.0.5:8765', vla_server_url='https://vla.local',
                c3_signoff_sha256='a' * 64,
            ))
        _, wait = validate_policy_execution_target(dict(
            kind='arp_live_robot', robot_id='g1-01',
            arp_ws_url='wss://10.0.0.5:8765', vla_server_url='https://vla.local',
            c3_signoff_sha256='a' * 64, mac_confirmed=True, online=False,
        ))
        self.assertIn('WAIT_DEVICE', wait)

    def test_composite_nl_schedule_with_readonly_sensors_stillness_handoff_and_host_estop(self):
        resources, nav_ref, grasp_ref = _whole_body_fixture()
        clock = [1_000_000_000]
        samples = []

        def fake_query_sensor(name, args):
            if name == 'sensor_get_pose':
                return dict(xy_yaw=[0.0, 0.0, 0.0], clock_domain='simulation', sim_epoch=1)
            if name == 'sensor_detect_target_objects':
                return dict(objects=[dict(label='cube', xyz=[0.35, 0.0, 0.80], confidence=0.95)])
            return dict(ok=True)

        context = dict(job_id='j1', generation=1, resources=resources, request=dict(operation='test_agent'))
        owner = SimpleNamespace(
            loaded_skills={'nav_to@1': {}, 'grasp_place@1': {}},
            runtime=None,
            active=context,
            check=Mock(),
            execute=Mock(return_value=(True, dict(assessment=dict(success=True)), 'ok')),
            query_sensor=fake_query_sensor,
            get_joint_samples=lambda: list(samples),
            now_ns=lambda: clock[0],
            _close_runtime=Mock(),
        )
        tools = build_tools(owner, context, dict(skills=[nav_ref, grasp_ref], parameters=dict(enable_readonly_sensors=True)))
        tool_by_slot = {t['capability_slot']: t['name'] for t in tools if t.get('capability_slot')}
        sensor_names = {t['name'] for t in tools if t.get('readonly_sensor')}
        self.assertEqual(
            sensor_names,
            {'sensor_get_pose', 'sensor_list_waypoints', 'sensor_get_camera_keyframes',
             'sensor_detect_target_objects', 'sensor_get_joint_gripper_state'},
        )
        run = OwnerRun(owner, context, tools, 'r1', 'sec', time.time() + 60)

        def call(cid, name, args):
            return dict(
                protocol_version=1, run_id='r1', call_id=cid, correlation_id=cid,
                resource_revision=run.revision, nonce='sec', tool_name=name,
                arguments=args, deadline_unix=run.deadline_unix,
            )

        with patch('studio_octos.validate_schema'):
            # 1. Read-only sensor_get_pose works without executing an actuator skill.
            pose = run.handle(call('c1', 'sensor_get_pose', {}))
            self.assertTrue(pose['ok'])
            self.assertEqual(owner.execute.call_count, 0)

            # 2. Navigate (navigation slot).
            nav_res = run.handle(call('c2', tool_by_slot['navigation'], dict(goal=[1.5, 0.0, 0.0])))
            self.assertTrue(nav_res['ok'])
            self.assertEqual(owner.execute.call_count, 1)
            nav_params = owner.execute.call_args.args[0]['request']['parameters']
            self.assertGreater(nav_params['locomotion_cmd_vel']['vx_mps'], 0.0)
            self.assertIs(nav_params['nav_arrived'], False)

            # 3. Attempting grasp immediately with NO post-stop samples -> STOP_UNVERIFIED latch!
            bad = run.handle(call('c3', tool_by_slot['manipulation'], dict(target='cube')))
            self.assertEqual(bad['code'], 'STOP_UNVERIFIED')
            self.assertTrue(run.stop_unverified)
            self.assertEqual(owner.execute.call_count, 1)

            # 4. Fresh run with valid post-stop stationary window (12 samples over 220ms) succeeds!
            run2 = OwnerRun(owner, context, tools, 'r2', 'sec', time.time() + 60)
            nav2 = run2.handle(dict(call('c2', tool_by_slot['navigation'], dict(goal=[1.5, 0.0, 0.0])),
                                    run_id='r2', resource_revision=run2.revision))
            self.assertTrue(nav2['ok'])
            stop_ns = clock[0]
            for i in range(12):
                clock[0] = stop_ns + (i + 1) * 20_000_000
                samples.append(dict(timestamp_ns=clock[0], joint_positions=[0.0, 0.1]))
            det = run2.handle(dict(call('c3', 'sensor_detect_target_objects', dict(query='cube')),
                                   run_id='r2', resource_revision=run2.revision))
            self.assertTrue(det['ok'])
            grasp = run2.handle(dict(call('c4', tool_by_slot['manipulation'], dict(target='cube')),
                                     run_id='r2', resource_revision=run2.revision))
            self.assertTrue(grasp['ok'], grasp)
            self.assertEqual(owner.execute.call_count, 3)

            # 5. Host E-STOP latches RUN_LATCHED immediately.
            estop = run2.trigger_host_estop('host_topbar_estop')
            self.assertEqual(estop['code'], 'RUN_LATCHED')
            after = run2.handle(dict(call('c5', tool_by_slot['manipulation'], dict(target='cube')),
                                     run_id='r2', resource_revision=run2.revision))
            self.assertEqual(after['code'], 'RUN_LATCHED')
            self.assertEqual(owner.execute.call_count, 3)


if __name__ == '__main__':
    unittest.main()
