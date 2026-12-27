"""Compile immutable Studio resources into the existing engine-neutral scene.

All positions are metres and rotation arrays are roll/pitch/yaw in radians.
Instances place entire objects, while each shape keeps its local pose.  The
principal pose is an offset from its pinned robot assembly: only identity is
currently supported by the native robot adapter. No filenames or code execute.
"""
from copy import deepcopy
import hashlib
import json
import math
import re

from environment_catalog import load_environment, validate_environment_document, environment_contract


SCHEMA = 'dorobot.studio-scene.v1'
_ID = re.compile(r'[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z')
_FIXED = {'g1u1-fixed-dex1-3cam', 'g1-23dof-rev-1-0-dex1-3cam-candidate-v1',
          'dual-ur3-hande-3cam-candidate-v1'}
_FIXED_ALIASES = {
    'unitree_g1_23dof_dex1': 'g1u1-fixed-dex1-3cam',
    'unitree_g1_23dof_dex1_real': 'g1u1-fixed-dex1-3cam',
}
_FLOATING = {'zealot-g1-stand23', 'zealot-g1-walk23', 'zealot-g1-walk23-straight'}
_SENSORS = {'nexus-balanced-v1', 'nexus-balanced-rgbd-v2', 'nexus-balanced-rgbd-v3'}
_SENSOR_ALIASES = {
    'dorobot.g1-3cam-rgb.v1': 'nexus-balanced-rgbd-v3',
    'dorobot.g1-imu-odom.v1': 'zealot.head-rgb.v1',
}
_SAMPLE_ENV_ALIASES = {
    'g1-warehouse-nav-pick': 'g1-nearbench-blocks',
    'g1-dex1-tabletop': 'g1-nearbench-blocks',
    'g1-isaac-factory-line': 'g1-nearbench-blocks',
}
_ALLOWED_PROP_SOURCES = {'environment_catalog', 'builtin_sample', 'builtin_seed'}


def _rgba_to_hex(value):
    if not isinstance(value, list) or len(value) < 3:
        return '#8892a0'
    channels = []
    for comp in value[:3]:
        if isinstance(comp, bool) or not isinstance(comp, (int, float)) or not math.isfinite(comp):
            return '#8892a0'
        channels.append(max(0, min(255, int(round(float(comp) * 255.0)))))
    return '#{:02x}{:02x}{:02x}'.format(*channels)


def _normalize_editor_prop(item):
    if not (isinstance(item, dict) and 'primitive' in item and 'visuals' not in item and 'asset' not in item):
        return item
    norm_id = re.sub(r'[^a-z0-9]+', '-', str(item.get('id', '')).strip().lower()).strip('-')
    if not _ID.fullmatch(norm_id):
        raise ValueError('Prop id must be a lower-case hyphenated identifier')
    position = _vector(item.get('position', [0., 0., 0.]), f'prop({norm_id}).position')
    rpy = _vector(item.get('rpy_rad', [0., 0., 0.]), f'prop({norm_id}).rpy_rad')
    raw_scale = _vector(item.get('scale', [0.1, 0.1, 0.1]), f'prop({norm_id}).scale')
    sx, sy, sz = (max(abs(v), 1e-3) for v in raw_scale)
    primitive = str(item.get('primitive', 'box')).strip().lower()
    if primitive in ('box', 'table'):
        geom = dict(kind='box', position=[0., 0., 0.], rpy=[0., 0., 0.], size=[sx, sy, sz])
    elif primitive == 'cylinder':
        geom = dict(kind='cylinder', position=[0., 0., 0.], rpy=[0., 0., 0.], radius=max(sx, sy) * 0.5, length=sz)
    elif primitive == 'sphere':
        geom = dict(kind='sphere', position=[0., 0., 0.], rpy=[0., 0., 0.], radius=max(sx, sy, sz) * 0.5)
    else:
        raise ValueError(f'Unsupported editor prop primitive: {primitive!r}')
    color = _rgba_to_hex(item.get('color_rgba'))
    return dict(
        id=norm_id,
        motion='fixed',
        position=position,
        rpy=rpy,
        semantic='prop',
        visuals=[dict(geom, color=color)],
        colliders=[dict(geom, friction=0.7, restitution=0.1)],
    )


def _normalize_waypoints(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError('layout.waypoints must be a mapping of waypoint names to [x, y, yaw]')
    out = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Waypoint name must be nonempty text')
        out[name] = _vector(value, f'layout.waypoints[{name}]')
    return out


def _keys(value, required, optional, label):
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(label + ' has missing or unsupported fields')


def _reference(value, label):
    _keys(value, {'id', 'version'}, set(), label)
    if not isinstance(value['id'], str) or not value['id'].strip():
        raise ValueError(label + '.id must be nonempty text')
    if type(value['version']) is not int or value['version'] < 1:
        raise ValueError(label + '.version must be a positive integer')
    return deepcopy(value)


def _vector(value, label):
    if not isinstance(value, list) or len(value) != 3 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError(label + ' must contain three finite SI numbers')
    return [float(v) if v else 0. for v in value]


def _digest(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                             allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as error:
        raise ValueError('Scene must contain finite JSON data') from error
    return hashlib.sha256(encoded).hexdigest()


def _robot_initial_pose(value):
    if value is None:
        return dict(position=[0., 0., 0.], rpy_rad=[0., 0., 0.])
    _keys(value, set(), {'position', 'rpy_rad'}, 'robot_initial_pose')
    position = _vector(value.get('position', [0., 0., 0.]), 'robot_initial_pose.position')
    rpy_rad = _vector(value.get('rpy_rad', [0., 0., 0.]), 'robot_initial_pose.rpy_rad')
    return dict(position=position, rpy_rad=rpy_rad)


def materialize_scene(scene):
    """Return detached environment/model binding; reject every unapplied edit.

    ``props.objects`` upserts complete environment objects by id. Optional
    ``layout.instances`` entries {id, role:'prop', position, rotation} override
    object world poses. A principal entry uses the principal device id and
    role:'principal'; only a zero offset is supported. Other devices fail.
    An unchanged preset returns exactly its original document/contract. Custom
    environments get a distinct content-addressed id and the SceneVersion's
    version, so they can never masquerade as an old qualified environment.
    """
    if not isinstance(scene, dict):
        raise ValueError('SceneDefinition must be an object')
    metadata = scene.get('meta')
    if not isinstance(metadata, dict):
        raise ValueError('Scene requires versioned metadata')
    source = _reference(metadata.get('reference'), 'scene reference')
    principal = _reference(scene.get('principal_device'), 'principal device')
    contract = scene.get('contract')
    if not isinstance(contract, dict):
        raise ValueError('Scene requires a robot contract')
    mode, raw_profile = contract.get('base_mode'), contract.get('robot_profile')
    profile = _FIXED_ALIASES.get(raw_profile, raw_profile) if mode == 'fixed' and isinstance(raw_profile, str) else raw_profile
    if mode not in ('fixed', 'floating') or not isinstance(profile, str) or profile not in (_FIXED if mode == 'fixed' else _FLOATING):
        raise ValueError('Unsupported or incompatible principal robot profile/base_mode')
    layout = scene.get('layout')
    if layout is None:
        layout = {}
    _keys(layout, set(), {'id', 'environment_id', 'observation_profile_id', 'instances', 'waypoints'}, 'layout')
    if 'id' in layout and 'environment_id' in layout and layout['id'] != layout['environment_id']:
        raise ValueError('Conflicting environment references')
    identifier = layout.get('environment_id', layout.get('id', 'flat' if mode == 'floating' else 'g1-nearbench-blocks'))
    base_env_id = _SAMPLE_ENV_ALIASES.get(identifier, identifier)
    base = load_environment(base_env_id)
    waypoints = _normalize_waypoints(layout.get('waypoints'))
    raw_sensor = layout.get('observation_profile_id', 'zealot.head-rgb.v1' if mode == 'floating' else 'nexus-balanced-rgbd-v3')
    sensor = _SENSOR_ALIASES.get(raw_sensor, raw_sensor) if isinstance(raw_sensor, str) else raw_sensor
    if not isinstance(sensor, str) or sensor not in ({'zealot.head-rgb.v1'} if mode == 'floating' else _SENSORS):
        raise ValueError('Unsupported observation profile for the principal robot')
    raw_contract_sensor = contract.get('sensor_profile', sensor)
    contract_sensor = _SENSOR_ALIASES.get(raw_contract_sensor, raw_contract_sensor) if isinstance(raw_contract_sensor, str) else raw_contract_sensor
    if contract_sensor != sensor:
        raise ValueError('Scene observation profile disagrees with its robot contract')

    props = scene.get('props')
    if props is None or props == []:
        props = {}
    _keys(props, set(), {'source', 'objects', 'cameras'}, 'props')
    if props.get('source', 'environment_catalog') not in _ALLOWED_PROP_SOURCES:
        raise ValueError('Unsupported prop source; asset paths and downloads are not supported')
    additions = props.get('objects', [])
    if not isinstance(additions, list):
        raise ValueError('props.objects must be a list')
    document = deepcopy(base)
    indices = {item['id']: index for index, item in enumerate(document['objects'])}
    added = set()
    for raw_item in additions:
        item = _normalize_editor_prop(raw_item)
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not _ID.fullmatch(item['id']):
            raise ValueError('Prop id must be a lower-case hyphenated identifier')
        key = item['id']
        if key in added:
            raise ValueError('Duplicate prop id: ' + key)
        if key == principal['id']:
            raise ValueError('Prop id conflicts with principal device')
        added.add(key)
        if key in indices:
            document['objects'][indices[key]] = deepcopy(item)
        else:
            indices[key] = len(document['objects'])
            document['objects'].append(deepcopy(item))

    instances = layout.get('instances', [])
    if not isinstance(instances, list):
        raise ValueError('layout.instances must be a list')
    seen = set()
    placement = dict(device=principal, position=[0., 0., 0.], rotation=[0., 0., 0.],
                     frame='pinned-assembly-offset', supported='identity-only')
    for instance in instances:
        _keys(instance, {'id', 'role', 'position', 'rotation'}, set(), 'layout instance')
        key = instance['id']
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError('Layout instance ids must be nonempty and unique')
        seen.add(key)
        position = _vector(instance['position'], 'instance.position')
        rotation = _vector(instance['rotation'], 'instance.rotation')
        if instance['role'] == 'principal':
            if key != principal['id']:
                raise ValueError('Principal instance must reference the selected principal device')
            if any(position + rotation):
                raise ValueError('Native principal robot world placement supports only the pinned assembly identity offset')
        elif instance['role'] == 'prop':
            if key not in indices:
                raise ValueError('Unknown prop instance reference: ' + key)
            document['objects'][indices[key]].update(position=position, rpy=rotation)
        else:
            raise ValueError('Unsupported device/instance role; only one principal robot and props are supported')

    robot_pose = _robot_initial_pose(scene.get('robot_initial_pose'))
    robot_pose_is_origin = not any(robot_pose['position'] + robot_pose['rpy_rad'])

    document = validate_environment_document(document)
    custom = document != base
    if custom:
        fingerprint = _digest(dict(source_ref=source, environment=document))
        document.update(id='studio-scene-' + fingerprint[:32], version=source['version'])
        document = validate_environment_document(document)
    environment_identity = environment_contract(document)
    canonical = dict(schema=SCHEMA, source_ref=source, principal_device=principal,
                     robot_contract=deepcopy(contract), principal_placement=placement,
                     observation_profile_id=sensor, environment_contract=environment_identity)
    if not robot_pose_is_origin:
        canonical['robot_initial_pose'] = robot_pose
    return dict(environment=document, environment_contract=environment_identity,
                custom_environment=custom, robot_profile_id=profile, observation_profile_id=sensor,
                base_environment_id=base_env_id, waypoints=deepcopy(waypoints),
                source_ref=source, principal_placement=placement,
                robot_initial_pose=robot_pose,
                canonical_scene=canonical, scene_contract=dict(schema=SCHEMA, sha256=_digest(canonical)))
