"""Finite CPU scene compilation and existing physics-construction boundary checks."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from environment_catalog import load_environment, environment_contract, normalize_environment_contract
from environment_runtime import EnvironmentBodies, object_matrix
from studio_scene import materialize_scene


def scene(floating=False):
    return dict(meta=dict(reference=dict(id='test-scene', version=3)),
                principal_device=dict(id='test-device', version=1),
                contract=dict(robot_profile='zealot-g1-stand23' if floating else 'g1-23dof-rev-1-0-dex1-3cam-candidate-v1',
                              base_mode='floating' if floating else 'fixed',
                              sensor_profile='zealot.head-rgb.v1' if floating else 'nexus-balanced-rgbd-v3'),
                layout=dict(environment_id='flat' if floating else 'g1-nearbench-blocks',
                            observation_profile_id='zealot.head-rgb.v1' if floating else 'nexus-balanced-rgbd-v3', instances=[]),
                props=dict(source='environment_catalog'))


def prop(kind='box', moving=True):
    geometry = dict(box=dict(size=[.04, .06, .08]), sphere=dict(radius=.03),
                    cylinder=dict(radius=.03, length=.1),
                    mesh=dict(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles=[[0, 1, 2]]))[kind]
    shape = dict(kind=kind, position=[.01, 0, 0], rpy=[0, 0, .2], **geometry)
    result = dict(id='test-prop', motion='dynamic' if moving else 'fixed',
                  position=[.6, .1, .9], rpy=[0, 0, 0], semantic='prop',
                  visuals=[dict(shape, color='#b88950')],
                  colliders=[dict(shape, friction=.7, restitution=.1)])
    if moving:
        result['mass_kg'] = .4
    return result


class StudioSceneTests(unittest.TestCase):
    def test_both_presets_keep_exact_documents_and_qualified_environment_hashes(self):
        for floating in (False, True):
            source = scene(floating)
            result = materialize_scene(source)
            expected = load_environment(source['layout']['environment_id'])
            self.assertEqual(result['environment'], expected)
            self.assertEqual(result['environment_contract'], environment_contract(expected))
            self.assertFalse(result['custom_environment'])
            self.assertEqual(normalize_environment_contract(result['environment_contract']), result['environment_contract'])

    def test_pose_patch_changes_real_object_transform_and_never_shadows_catalog(self):
        source = scene()
        original = deepcopy(source)
        object_id = load_environment('g1-nearbench-blocks')['objects'][0]['id']
        source['layout']['instances'] = [dict(id=object_id, role='prop', position=[1., 2., .3], rotation=[0, 0, math.pi/2])]
        result = materialize_scene(source)
        changed = next(item for item in result['environment']['objects'] if item['id'] == object_id)
        matrix = object_matrix(changed)
        np.testing.assert_allclose(matrix[:3, 3], [1., 2., .3])
        np.testing.assert_allclose(matrix[:3, 0], [0, 1, 0], atol=1e-12)
        self.assertTrue(result['custom_environment'])
        self.assertNotEqual(result['environment_contract'], materialize_scene(original)['environment_contract'])
        self.assertTrue(result['environment_contract']['id'].startswith('studio-scene-'))
        self.assertEqual(result['environment_contract']['version'], 3)
        normalize_environment_contract(result['environment_contract'], document=result['environment'])
        self.assertEqual(materialize_scene(source), result)
        self.assertEqual(load_environment('g1-nearbench-blocks')['id'], 'g1-nearbench-blocks')

    def test_all_engine_shapes_and_material_options_survive_compilation(self):
        for kind in ('box', 'sphere', 'cylinder', 'mesh'):
            source = scene(True)
            source['props']['objects'] = [prop(kind, moving=kind != 'mesh')]
            saved = deepcopy(source)
            result = materialize_scene(source)
            self.assertEqual(result['environment']['objects'][0]['colliders'][0]['friction'], .7)
            self.assertEqual(result['environment']['objects'][0]['visuals'][0]['kind'], kind)
            self.assertEqual(source, saved)
            before = result['environment_contract']
            source['props']['objects'][0]['colliders'][0]['friction'] = .8
            self.assertNotEqual(materialize_scene(source)['environment_contract'], before)

    def test_compiled_pose_and_mass_reach_existing_native_body_factory(self):
        source = scene(True)
        source['props']['objects'] = [prop('cylinder')]
        source['layout']['instances'] = [dict(id='test-prop', role='prop', position=[1.2, .3, .5], rotation=[0, 0, .6])]
        document = materialize_scene(source)['environment']
        body_calls, collider_calls = {}, {}

        class Builder:
            def __init__(self, record):
                self.record = record

            def __getattr__(self, name):
                def setter(*args):
                    self.record[name] = args
                    return self
                return setter

            def build(self):
                return self.record

        bodies = SimpleNamespace(dynamic=lambda: Builder(body_calls), fixed=lambda: Builder(body_calls))
        nx = SimpleNamespace(RigidBodyBuilder=bodies, Vec3=lambda *v: v, RbdCoupling=SimpleNamespace(NONE=None))
        state = SimpleNamespace(insert_body=lambda body, coupling: 'body',
                                insert_collider_in=lambda *args, **kwargs: None)
        with patch('environment_runtime.native_pose', side_effect=lambda nx, matrix: matrix), \
             patch('environment_runtime.shape_builder', return_value=Builder(collider_calls)):
            EnvironmentBodies(nx, state, document)
        np.testing.assert_allclose(body_calls['pose'][0][:3, 3], [1.2, .3, .5])
        np.testing.assert_allclose(body_calls['pose'][0][:3, 0], [math.cos(.6), math.sin(.6), 0])
        self.assertEqual(collider_calls['mass'], (.4,))
        self.assertEqual(collider_calls['friction'], (.7,))
        self.assertEqual(collider_calls['translation'][0], (.01, 0., 0.))
        self.assertTrue(np.isfinite(collider_calls['rotation'][0]).all())

    def test_identity_principal_is_accepted_but_nonidentity_or_other_devices_fail(self):
        source = scene()
        principal = dict(id='test-device', role='principal', position=[0, 0, 0], rotation=[0, 0, 0])
        source['layout']['instances'] = [principal]
        self.assertFalse(materialize_scene(source)['custom_environment'])
        for edit in (dict(position=[1, 0, 0]), dict(rotation=[0, 0, .1]),
                     dict(role='device'), dict(id='unknown-device')):
            source['layout']['instances'] = [dict(principal, **edit)]
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                materialize_scene(source)

    def test_rejects_nan_duplicate_unknown_references_paths_and_unapplied_fields(self):
        def instance(**values):
            return dict(dict(id='unknown-prop', role='prop', position=[0, 0, 0], rotation=[0, 0, 0]), **values)
        cases = []
        value = scene(True); value['props']['objects'] = [prop(), prop()]; cases.append(value)
        value = scene(); value['layout']['instances'] = [instance()]; cases.append(value)
        value = scene(); value['layout']['instances'] = [instance(position=[float('nan'), 0, 0])]; cases.append(value)
        value = scene(True); value['props']['objects'] = [prop()]
        value['layout']['instances'] = [instance(id='test-prop'), instance(id='test-prop')]; cases.append(value)
        value = scene(True); value['props']['objects'] = [prop()]; value['props']['objects'][0]['asset'] = '../../escape'; cases.append(value)
        value = scene(); value['props']['source'] = '../asset'; cases.append(value)
        value = scene(); value['layout']['devices'] = []; cases.append(value)
        value = scene(True); value['props']['objects'] = [prop('mesh')]; cases.append(value)
        value = scene(True); value['props']['objects'] = [prop()]; value['props']['objects'][0]['mass_kg'] = float('inf'); cases.append(value)
        value = scene(); value['contract']['base_mode'] = 'floating'; cases.append(value)
        value = scene(); value['layout']['observation_profile_id'] = 'unknown'; cases.append(value)
        for index, value in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                materialize_scene(value)


    def test_robot_initial_pose_defaults_and_changes_scene_contract_when_nonzero(self):
        base = scene()
        res_omitted = materialize_scene(base)
        self.assertEqual(res_omitted['robot_initial_pose'], dict(position=[0., 0., 0.], rpy_rad=[0., 0., 0.]))
        zero = deepcopy(base)
        zero['robot_initial_pose'] = dict(position=[0, 0, 0], rpy_rad=[0, 0, 0])
        res_zero = materialize_scene(zero)
        self.assertEqual(res_zero['scene_contract'], res_omitted['scene_contract'])
        self.assertFalse(res_zero['custom_environment'])

        moved = deepcopy(base)
        moved['robot_initial_pose'] = dict(position=[0.25, -0.4, 0.0], rpy_rad=[0.0, 0.0, 1.57])
        res_moved = materialize_scene(moved)
        self.assertEqual(res_moved['robot_initial_pose']['position'], [0.25, -0.4, 0.0])
        self.assertNotEqual(res_moved['scene_contract'], res_omitted['scene_contract'])
        # Environment hash remains pure prop/geometry contract
        self.assertEqual(res_moved['environment_contract'], res_omitted['environment_contract'])

        for bad in (
            dict(position=[float('nan'), 0, 0], rpy_rad=[0, 0, 0]),
            dict(position=[0, 0], rpy_rad=[0, 0, 0]),
            dict(position=[0, 0, 0], rpy_rad=[0, 0, 0], extra=1),
        ):
            invalid = deepcopy(base)
            invalid['robot_initial_pose'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                materialize_scene(invalid)

    def test_red_green_g59_builtin_warehouse_scene_schema_materializes_and_still_rejects_escapes(self):
        warehouse = dict(
            meta=dict(reference=dict(id='g1-warehouse-nav-pick', version=1)),
            principal_device=dict(id='g1-dex1-sim-device', version=1),
            contract=dict(
                robot_profile='unitree_g1_23dof_dex1',
                base_mode='fixed',
                sensor_profile='dorobot.g1-3cam-rgb.v1',
            ),
            layout=dict(
                environment_id='g1-warehouse-nav-pick',
                waypoints=dict(home=[0.0, 0.0, 0.0], pick_zone=[1.2, 0.35, 0.0], drop_zone=[1.2, -0.55, 0.0]),
                instances=[],
            ),
            props=dict(
                cameras=['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb'],
                source='builtin_sample',
                objects=[
                    dict(id='table_pick', name='Pick Table', primitive='table', position=[1.55, 0.35, 0.38], rpy_rad=[0.0, 0.0, 0.0], scale=[0.6, 0.9, 0.76], color_rgba=[0.62, 0.48, 0.34, 1.0]),
                    dict(id='red_cube', name='Red Cube', primitive='box', position=[1.48, 0.32, 0.82], rpy_rad=[0.0, 0.0, 0.2], scale=[0.08, 0.08, 0.08], color_rgba=[0.90, 0.22, 0.24, 1.0]),
                    dict(id='drop_basket', name='Drop Basket', primitive='box', position=[1.52, -0.55, 0.42], rpy_rad=[0.0, 0.0, 0.0], scale=[0.28, 0.28, 0.16], color_rgba=[0.24, 0.62, 0.42, 1.0]),
                ],
            ),
        )
        res = materialize_scene(warehouse)
        self.assertEqual(res['robot_profile_id'], 'g1u1-fixed-dex1-3cam')
        self.assertEqual(res['observation_profile_id'], 'nexus-balanced-rgbd-v3')
        self.assertEqual(res['base_environment_id'], 'g1-nearbench-blocks')
        self.assertIn('pick_zone', res['waypoints'])
        obj_ids = {o['id'] for o in res['environment']['objects']}
        self.assertTrue({'table-pick', 'red-cube', 'drop-basket'}.issubset(obj_ids))

        # Still fails closed on path traversal or unauthorized layout keys.
        bad_src = deepcopy(warehouse)
        bad_src['props']['source'] = '../asset'
        with self.assertRaises(ValueError):
            materialize_scene(bad_src)

        bad_dev = deepcopy(warehouse)
        bad_dev['layout']['devices'] = []
        with self.assertRaises(ValueError):
            materialize_scene(bad_dev)

        bad_asset = deepcopy(warehouse)
        bad_asset['props']['objects'][0]['asset'] = '../../escape'
        with self.assertRaises(ValueError):
            materialize_scene(bad_asset)

    def test_red_green_g59b_warehouse_and_isaac_scenes_pass_manipulation_scenes_registry(self):
        from pathlib import Path
        import tempfile
        import scene_runtime

        scenes = [
            dict(
                meta=dict(reference=dict(id='g1-warehouse-nav-pick', version=1)),
                principal_device=dict(id='g1-dex1-sim-device', version=1),
                contract=dict(
                    robot_profile='unitree_g1_23dof_dex1',
                    base_mode='fixed',
                    sensor_profile='dorobot.g1-3cam-rgb.v1',
                ),
                layout=dict(
                    environment_id='g1-warehouse-nav-pick',
                    waypoints=dict(home=[0.0, 0.0, 0.0], pick_zone=[1.2, 0.35, 0.0]),
                    instances=[],
                ),
                props=dict(
                    cameras=['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb'],
                    source='builtin_sample',
                    objects=[
                        dict(id='red-cube', name='Red Cube', primitive='box', position=[1.48, 0.32, 0.82], rpy_rad=[0.0, 0.0, 0.0], scale=[0.08, 0.08, 0.08], color_rgba=[0.90, 0.22, 0.24, 1.0]),
                    ],
                ),
            ),
            dict(
                meta=dict(reference=dict(id='g1-isaac-factory-line', version=1)),
                principal_device=dict(id='g1-dex1-sim-device', version=1),
                contract=dict(
                    robot_profile='unitree_g1_23dof_dex1',
                    base_mode='fixed',
                    sensor_profile='dorobot.g1-3cam-rgb.v1',
                ),
                layout=dict(environment_id='g1-isaac-factory-line', instances=[]),
                props=dict(
                    cameras=['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb'],
                    source='builtin_sample',
                    objects=[
                        dict(id='part-a', name='Part A', primitive='cylinder', position=[0.82, 0.18, 0.82], rpy_rad=[0.0, 0.0, 0.0], scale=[0.07, 0.07, 0.10], color_rgba=[0.22, 0.52, 0.92, 1.0]),
                    ],
                ),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            rt = SimpleNamespace(workspace='manipulation', root=Path(tmpdir))
            for doc in scenes:
                with self.subTest(scene_id=doc['meta']['reference']['id']):
                    res = materialize_scene(doc)
                    self.assertEqual(res['base_environment_id'], 'g1-nearbench-blocks')
                    selection = dict(
                        id=res['base_environment_id'],
                        robot_profile_id=res['robot_profile_id'],
                        operation=dict(id='req-g59b', kind='load', phase='loading', started=0.0),
                    )
                    reg = scene_runtime.Scenes(rt, selection=selection)
                    self.assertEqual(reg.initial['id'], 'g1-nearbench-blocks')
                    self.assertEqual(reg.initial_robot_profile_id, 'g1u1-fixed-dex1-3cam')

            with self.assertRaisesRegex(ValueError, 'This scene belongs to another root workspace'):
                scene_runtime.Scenes(
                    rt,
                    selection=dict(
                        id='workshop-four-stations',
                        robot_profile_id='g1u1-fixed-dex1-3cam',
                        operation=dict(id='req-bad', kind='load', phase='loading', started=0.0),
                    ),
                )


if __name__ == '__main__':
    unittest.main()
