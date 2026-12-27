"""Prepare a verified, immutable released dataset for Studio's training worker.

The caller owns the job directory and cancellation event. No simulator, learner,
or persistent service is started here. Failed staging directories are retained.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import zipfile

from local_paths import io_path as _io_path


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
        raise ValueError('Invalid identifier')
    return value


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _check(cancelled):
    if cancelled and cancelled():
        raise InterruptedError('Training input preparation cancelled; staging retained')


def _sha(path, cancelled):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            _check(cancelled)
            digest.update(block)
    return digest.hexdigest()


def _verify(root, release_id, cancelled):
    """Use the portable runner and release validator, including all raw hashes."""
    from data_releases import DataWorkspace
    from train_bundle import verify_bundle
    root = _io_path(root).resolve(strict=True)
    _check(cancelled)
    # The portable verifier allows legacy bundles without manifests. Studio
    # training inputs require the complete manifest and an explicit release.
    manifest = _read(root / 'bundle-manifest.json')
    for name, expected in manifest['files'].items():
        relative = PurePosixPath(name)
        path = (root / relative).resolve()
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name
                or not path.is_relative_to(root)):
            raise ValueError('Bundle payload escapes its directory')
        if not path.is_file() or path.stat().st_size != expected['bytes'] or _sha(path, cancelled) != expected['sha256']:
            raise ValueError('Missing or changed bundle payload: ' + name)
    spec, warnings = verify_bundle(root)
    if spec.get('release_id') != release_id:
        raise ValueError('Selected release differs from the training bundle')
    report = DataWorkspace(root / 'workbench-data').validate_release(release_id, cancelled=cancelled)
    if not report['valid']:
        raise ValueError('Training bundle validation failed: ' + str(report['errors'][:5]))
    if (spec.get('dataset_release_sha256') != report['release_sha256']
            or manifest.get('dataset_sha256') != report['dataset_sha256']):
        raise ValueError('Training bundle release identity mismatch')
    _check(cancelled)
    return dict(release_id=release_id, dataset_release_sha256=report['release_sha256'],
                dataset_sha256=report['dataset_sha256'], verified_files=len(manifest['files']),
                manifest_sha256=_sha(root / 'bundle-manifest.json', cancelled), warnings=warnings)


def is_lerobot_v3_dataset(directory):
    root = _io_path(directory)
    return (root / 'meta' / 'info.json').is_file() and not (root / 'training-spec.json').is_file()


def prepare_training_bundle(dataset_record, job_directory, *, release_id=None, cancelled=None, progress=None):
    """Return bundle_path/release identity/receipt, or raise without publishing.

    Raw records must be validated published release records. A caller-provided
    release_id must agree with that record. Imported bundles are verified in
    place. Raw export uses a fresh job_directory, separate from learner output.
    Cancellation callbacks return bool; progress callbacks accept a string.
    """
    _check(cancelled)
    root = _io_path(dataset_record['path']).resolve(strict=True)
    notify = progress or (lambda message: None)
    if (root / 'training-spec.json').is_file():
        spec = _read(root / 'training-spec.json')
        selected = _identifier(release_id or spec.get('release_id', ''))
        notify('Verifying imported immutable training bundle')
        receipt = _verify(root, selected, cancelled)
        return dict(bundle_path=str(root), **receipt, receipt=dict(receipt, reused=True))

    if is_lerobot_v3_dataset(root):
        notify('Verifying LeRobot v3 Parquet dataset release')
        report = inspect_lerobot_v3_dataset(root)
        if not report['release_manifest_verified'] and dataset_record.get('validation') != 'validated':
            raise ValueError('LeRobot v3 training input must be validated or carry a verified dorobot_release_manifest.json')
        resolved_release_id = _identifier(release_id) if release_id else f"lerobot-v3-{report['dataset_sha256'][:12]}"
        resolved_release_sha = report['dataset_release_sha256'] or report['dataset_sha256']
        return dict(
            bundle_path=str(root),
            format='lerobot_v3',
            release_id=resolved_release_id,
            dataset_release_sha256=resolved_release_sha,
            dataset_sha256=report['dataset_sha256'],
            verified_files=len(report['files_sha256']),
            receipt=dict(report, reused=True),
        )

    if dataset_record.get('validation') != 'validated':
        raise ValueError('Raw training input must be a validated published dataset release')
    from dataset import Store, atomic_json, identifier
    from data_releases import DataWorkspace, resolve_training_snapshot
    selected = identifier(dataset_record['meta']['reference']['id'])
    if release_id and release_id != selected:
        raise ValueError('Select the published dataset record matching release_id')
    workspace = DataWorkspace(root)
    frozen = resolve_training_snapshot(root, selected)  # Never fall back to raw episodes.
    notify('Validating the selected published dataset release')
    validation = workspace.validate_release(selected, cancelled=cancelled)
    if not validation['valid']:
        raise ValueError('Published dataset validation failed: ' + str(validation['errors'][:5]))
    # vla.export retains this definition if absent. Require the already-retained
    # source asset so preparing training input cannot mutate the raw workspace.
    from environment_catalog import load_retained_environment_definition
    load_retained_environment_definition(validation['environment_contract'], root)
    _check(cancelled)
    job = _io_path(job_directory).resolve()
    if job == root or root.is_relative_to(job) or job.is_relative_to(root):
        raise ValueError('Training input job directory must be separate from the raw dataset')
    job.mkdir(parents=True, exist_ok=False)
    export_dir = job / 'export'
    export_dir.mkdir()
    staging = job / 'bundle.incomplete'
    staging.mkdir()
    config = dict(frozen, kind='export', task_id=frozen['task_snapshot']['id'], output=str(export_dir))
    stopped = threading.Event()

    def relay_cancel():
        # The existing synchronous exporter checks this canonical cancellation
        # marker between files. This finite relay ends before this call returns.
        while not stopped.wait(.025):
            if cancelled and cancelled():
                (export_dir / 'cancel').touch(exist_ok=True)
                return

    relay = threading.Thread(target=relay_cancel, name='studio-dataset-export-cancel', daemon=True)
    relay.start()
    try:
        notify('Exporting the frozen published release with the existing exporter')
        from vla import export
        export(config, Store(root), validation)
        _check(cancelled)
        archive = export_dir / 'training-bundle.zip'
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                _check(cancelled)
                relative = PurePosixPath(entry.filename)
                target = (staging / relative).resolve()
                if (relative.is_absolute() or '..' in relative.parts or '\\' in entry.filename or ':' in entry.filename
                        or not target.is_relative_to(staging)
                        or (entry.external_attr >> 16) & 0o170000 == 0o120000):
                    raise ValueError('Unsafe training bundle archive entry')
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as incoming, target.open('xb') as outgoing:
                    while block := incoming.read(1024 * 1024):
                        _check(cancelled)
                        outgoing.write(block)
        notify('Verifying the exported immutable training bundle')
        receipt = _verify(staging, selected, cancelled)
        if receipt['dataset_release_sha256'] != frozen['dataset_release_sha256']:
            raise ValueError('Published dataset release changed during preparation')
        _check(cancelled)
        bundle = job / 'bundle'
        staging.rename(bundle)
        receipt.update(reused=False, export=_read(export_dir / 'export.json'))
        atomic_json(job / 'input-receipt.json', receipt)
        # Keep one complete training input; the receipt retains archive hashes.
        archive.unlink()
        return dict(bundle_path=str(bundle), **{key: receipt[key] for key in
                    ('release_id', 'dataset_release_sha256', 'dataset_sha256')}, receipt=receipt)
    finally:
        stopped.set()
        relay.join()


def _is_sha256_hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _check_no_symlink_components(root, target):
    cur = target
    while True:
        if cur.is_symlink():
            raise ValueError(f'Symbolic links are forbidden in dataset releases: {cur}')
        if cur == root:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _validate_manifest_rel_path(rel_name):
    if (not isinstance(rel_name, str) or not rel_name or rel_name.startswith('/')
            or '\\' in rel_name or ':' in rel_name or '\0' in rel_name
            or any(ord(c) < 32 or ord(c) == 127 for c in rel_name)):
        raise ValueError(f'Unsafe relative path in release manifest: {rel_name!r}')
    for seg in rel_name.split('/'):
        if not seg or seg in ('.', '..') or seg.startswith('.') or seg.endswith('.') or seg.endswith(' '):
            raise ValueError(f'Unsafe relative path segment in release manifest: {rel_name!r}')
    return PurePosixPath(rel_name)


def _collect_release_disk_files(root, cancelled=None):
    """Collect all non-hidden files under root matching Rust RecordingReleaseAdapter."""
    disk_files = {}
    seen_lower = set()

    def _walk(cur_dir):
        is_root = cur_dir == root
        for entry in sorted(cur_dir.iterdir(), key=lambda p: p.name):
            name = entry.name
            if name.startswith('.') or (is_root and name == 'dorobot_release_manifest.json'):
                continue
            if entry.is_symlink():
                raise ValueError(f'Symbolic links are forbidden in dataset releases: {entry}')
            if entry.is_dir():
                _walk(entry)
            elif entry.is_file():
                rel = entry.relative_to(root).as_posix()
                _validate_manifest_rel_path(rel)
                low = rel.lower()
                if low in seen_lower:
                    raise ValueError(f'Duplicate normalized path after case-folding: {rel!r}')
                seen_lower.add(low)
                disk_files[rel] = _sha(entry, cancelled)

    _walk(root)
    return disk_files


def _compute_rust_bundle_sha256(manifest, disk_files):
    """Match Rust closed_loop/release.rs compute_bundle_sha256 (v5) byte-for-byte."""
    import struct

    def _upd(h, raw: bytes):
        h.update(struct.pack('<Q', len(raw)))
        h.update(raw)

    h = hashlib.sha256()
    _upd(h, b'dorobot.closed_loop.release.bundle/v5')
    _upd(h, str(manifest['schema_version']).encode('utf-8'))
    _upd(h, str(manifest['release_id']).encode('utf-8'))
    _upd(h, str(manifest['profile_id']).encode('utf-8'))
    _upd(h, str(manifest['provenance']).encode('utf-8'))
    _upd(h, str(manifest['format']).encode('utf-8'))
    cloud_records = manifest.get('cloud_records', [])
    if not isinstance(cloud_records, list):
        raise ValueError('Release manifest cloud_records must be a list')
    h.update(struct.pack('<Q', len(cloud_records)))
    for rec in cloud_records:
        if not isinstance(rec, dict):
            raise ValueError('Release manifest cloud_records entry must be an object')
        for field in ('record_id', 'project', 'scene', 'device_id', 'task_id', 'closure_sha256'):
            if not isinstance(rec.get(field), str):
                raise ValueError(f'Release manifest cloud record missing string field {field!r}')
            _upd(h, rec[field].encode('utf-8'))
    qa = manifest.get('qa')
    if not isinstance(qa, dict):
        raise ValueError('Release manifest missing qa object')
    for field in ('total_frames', 'dropped_frames', 'missing_camera_frames'):
        val = qa.get(field)
        if type(val) is not int or val < 0:
            raise ValueError(f'Release manifest qa.{field} must be a non-negative integer')
        h.update(struct.pack('<Q', val))
    for field in ('actual_hz', 'target_hz'):
        val = qa.get(field)
        if type(val) not in (int, float):
            raise ValueError(f'Release manifest qa.{field} must be numeric')
        h.update(struct.pack('<d', float(val)))
    h.update(struct.pack('<Q', len(disk_files)))
    for rel in sorted(disk_files.keys()):
        _upd(h, rel.encode('utf-8'))
        _upd(h, disk_files[rel].encode('utf-8'))
    return h.hexdigest()


def _validate_manifest_qa(qa, max_drop_pct=5.0):
    import math

    if not isinstance(qa, dict):
        raise ValueError('Release manifest missing qa object')
    total_frames = qa.get('total_frames')
    dropped_frames = qa.get('dropped_frames')
    missing_cam = qa.get('missing_camera_frames')
    actual_hz = qa.get('actual_hz')
    target_hz = qa.get('target_hz')
    if type(total_frames) is not int or total_frames <= 0:
        raise ValueError('Release manifest qa.total_frames must be > 0')
    if type(dropped_frames) is not int or dropped_frames < 0 or dropped_frames > total_frames:
        raise ValueError('Release manifest qa.dropped_frames invalid')
    drop_pct = dropped_frames * 100.0 / total_frames
    if not math.isfinite(drop_pct) or drop_pct > max_drop_pct:
        raise ValueError(f'Release manifest qa drop_rate_pct ({drop_pct:.2f}%) exceeds {max_drop_pct:.2f}%')
    if type(missing_cam) is not int or missing_cam != 0:
        raise ValueError('Release manifest qa.missing_camera_frames must be 0')
    if type(actual_hz) not in (int, float) or not math.isfinite(actual_hz) or actual_hz <= 0:
        raise ValueError('Release manifest qa.actual_hz must be finite and > 0')
    if type(target_hz) not in (int, float) or not math.isfinite(target_hz) or target_hz <= 0:
        raise ValueError('Release manifest qa.target_hz must be finite and > 0')


def inspect_lerobot_v3_dataset(dataset_root, *, skip_manifest_rehash: bool = False):
    """Read-only verification of official LeRobot v3.0 Parquet datasets and optional release manifest.

    When ``skip_manifest_rehash=True``, skips re-hashing every data file on disk (used when
    the Rust Training Gateway has already verified the archive and bundle SHA-256) while still
    validating metadata, Parquet schemas/finiteness, and manifest identity/provenance.
    """
    import math
    import pyarrow.parquet as pq

    root = _io_path(dataset_root)
    if root.is_symlink():
        raise ValueError(f'Symbolic links are forbidden in dataset root: {root}')
    root = root.resolve(strict=True)
    meta_dir = root / 'meta'
    info_path = meta_dir / 'info.json'
    tasks_path = meta_dir / 'tasks.parquet'
    episodes_dir = meta_dir / 'episodes'
    for required in (info_path, tasks_path):
        _check_no_symlink_components(root, required)
        if not required.is_file():
            raise ValueError(
                f'Missing required official LeRobot v3.0 metadata file: {required.relative_to(root).as_posix()} '
                '(legacy .jsonl-only v2.1 layouts are rejected)'
            )
    if not episodes_dir.is_dir():
        raise ValueError('Missing required official LeRobot v3.0 meta/episodes/ directory')
    _check_no_symlink_components(root, episodes_dir)
    ep_meta_files = sorted(episodes_dir.glob('chunk-*/file-*.parquet'))
    if not ep_meta_files:
        raise ValueError('No meta/episodes/chunk-*/file-*.parquet files found')

    info = _read(info_path)
    if info.get('codebase_version') != 'v3.0':
        raise ValueError(f"Unsupported codebase_version={info.get('codebase_version')!r}; expected 'v3.0'")
    total_episodes = info.get('total_episodes')
    fps = info.get('fps')
    if type(total_episodes) is not int or total_episodes < 1:
        raise ValueError(f'total_episodes must be an integer >= 1, got {total_episodes!r}')
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'fps must be a positive finite number, got {fps!r}')

    features = info.get('features') if isinstance(info.get('features'), dict) else {}
    action_names = list((features.get('action') or {}).get('names') or [])
    state_names = list((features.get('observation.state') or {}).get('names') or [])
    camera_features = {
        k: v
        for k, v in features.items()
        if isinstance(v, dict) and (k.startswith('observation.images.') or v.get('dtype') == 'image')
    }
    camera_names = sorted(camera_features.keys())

    # Validate tasks.parquet readable & non-empty.
    tasks_table = pq.read_table(tasks_path)
    if tasks_table.num_rows < 1:
        raise ValueError('meta/tasks.parquet must contain at least one task')

    files_sha256 = {
        info_path.relative_to(root).as_posix(): _sha(info_path, None),
        tasks_path.relative_to(root).as_posix(): _sha(tasks_path, None),
    }

    ep_rows = []
    for emf in ep_meta_files:
        _check_no_symlink_components(root, emf)
        files_sha256[emf.relative_to(root).as_posix()] = _sha(emf, None)
        etbl = pq.read_table(emf)
        for req_col in ('episode_index', 'length'):
            if req_col not in etbl.column_names:
                raise ValueError(f'Missing column {req_col!r} in {emf.relative_to(root).as_posix()}')
        ep_col = etbl.column('episode_index').to_pylist()
        len_col = etbl.column('length').to_pylist()
        dc_col = etbl.column('data/chunk_index').to_pylist() if 'data/chunk_index' in etbl.column_names else [0] * etbl.num_rows
        df_col = etbl.column('data/file_index').to_pylist() if 'data/file_index' in etbl.column_names else list(ep_col)
        for ep_i, ep_len, dc, df in zip(ep_col, len_col, dc_col, df_col, strict=True):
            if type(ep_i) is not int or ep_i < 0:
                raise ValueError(f'Invalid episode_index={ep_i!r}')
            if type(ep_len) is not int or ep_len < 1:
                raise ValueError(f'Invalid episode length={ep_len!r} for episode {ep_i}')
            if type(dc) is not int or dc < 0 or type(df) is not int or df < 0:
                raise ValueError(
                    f'Invalid data chunk/file index ({dc!r}, {df!r}) for episode {ep_i}'
                )
            ep_rows.append((ep_i, ep_len, dc, df))

    ep_rows.sort(key=lambda r: r[0])
    if len({r[0] for r in ep_rows}) != len(ep_rows):
        raise ValueError('Duplicate episode_index in meta/episodes')
    if len(ep_rows) != total_episodes:
        raise ValueError(f'Episode metadata count ({len(ep_rows)}) does not match total_episodes ({total_episodes})')

    data_cache = {}
    total_frames = 0
    state_dim = None
    action_dim = None
    camera_shapes: dict[str, list[int]] = {}
    episodes = []
    robot_type_str = str(info.get('robot_type') or '').strip()
    if robot_type_str and camera_names:
        from PIL import Image as _Image
        import io as _io
    else:
        _Image = None
        _io = None
    PNG_MAGIC = b'\x89PNG\r\n\x1a\n'

    def _required_cams_for_robot(rtype: str) -> list[str]:
        if not rtype:
            return []
        snap_path = Path(__file__).resolve().parent / 'dorobot_profiles_snapshot.json'
        if snap_path.is_file():
            try:
                snap = json.loads(snap_path.read_text(encoding='utf-8'))
                entry = (snap.get('profiles') or {}).get(rtype)
                if isinstance(entry, dict) and isinstance(entry.get('required_cameras'), list):
                    return [f'observation.images.{c}' for c in entry['required_cameras']]
            except Exception:
                pass
        return []

    required_cam_keys = _required_cams_for_robot(robot_type_str)
    for req_ck in required_cam_keys:
        if camera_names and req_ck not in camera_names:
            raise ValueError(
                f'Dataset missing required camera {req_ck!r} for robot_type={robot_type_str!r}'
            )

    for ep_i, ep_len, dc, df in ep_rows:
        pf = root / 'data' / f'chunk-{dc:03d}' / f'file-{df:03d}.parquet'
        _check_no_symlink_components(root, pf)
        if not pf.is_file():
            raise ValueError(f'Missing referenced episode data file: {pf.relative_to(root).as_posix()}')
        pf_key = pf.relative_to(root).as_posix()
        if pf_key not in data_cache:
            table = pq.read_table(pf)
            for col_name in ('episode_index', 'observation.state', 'action'):
                if col_name not in table.column_names:
                    raise ValueError(f'Missing required column {col_name!r} in {pf_key}')
            data_cache[pf_key] = table
            files_sha256[pf_key] = _sha(pf, None)
        table = data_cache[pf_key]
        ep_indices = table.column('episode_index').to_pylist()
        row_ids = [idx for idx, val in enumerate(ep_indices) if int(val) == ep_i]
        if len(row_ids) != ep_len:
            raise ValueError(f'Episode {ep_i} has {len(row_ids)} rows in {pf_key}, expected {ep_len}')
        frame_indices = (
            table.column('frame_index').to_pylist()
            if 'frame_index' in table.column_names
            else list(range(len(ep_indices)))
        )
        for col_name in ('observation.state', 'action'):
            all_vecs = table.column(col_name).to_pylist()
            for r_idx in row_ids:
                vec = all_vecs[r_idx]
                if not isinstance(vec, list) or not vec:
                    raise ValueError(f'Invalid {col_name} vector at {pf_key}:row={r_idx}')
                for val in vec:
                    if type(val) not in (int, float) or not math.isfinite(val):
                        raise ValueError(f'Non-finite {col_name} value at {pf_key}:row={r_idx}')
                if col_name == 'observation.state':
                    if state_dim is None:
                        state_dim = len(vec)
                    elif len(vec) != state_dim:
                        raise ValueError(f'Inconsistent state_dim in {pf_key}:row={r_idx}')
                else:
                    if action_dim is None:
                        action_dim = len(vec)
                    elif len(vec) != action_dim:
                        raise ValueError(f'Inconsistent action_dim in {pf_key}:row={r_idx}')
        for cam_key in camera_names:
            spec = camera_features.get(cam_key) or {}
            if spec.get('dtype') == 'image':
                if cam_key in table.column_names:
                    img_col = table.column(cam_key).to_pylist()
                    for r_idx in row_ids:
                        cell = img_col[r_idx]
                        raw_png = cell.get('bytes') if isinstance(cell, dict) else None
                        if not isinstance(raw_png, (bytes, bytearray)) or not bytes(raw_png).startswith(PNG_MAGIC):
                            raise ValueError(f'Invalid or missing embedded PNG bytes for {cam_key} at {pf_key}:row={r_idx}')
                        if cam_key not in camera_shapes and _Image is not None and _io is not None:
                            with _Image.open(_io.BytesIO(raw_png)) as im:
                                if im.mode != 'RGB':
                                    raise ValueError(f'Embedded PNG must be RGB for {cam_key}')
                                w, h = im.size
                                camera_shapes[cam_key] = [3, int(h), int(w)]
                else:
                    img_dir_h = root / 'images' / cam_key / f'episode-{ep_i:06d}'
                    img_dir_u = root / 'images' / cam_key / f'episode_{ep_i:06d}'
                    img_dir = img_dir_h if img_dir_h.is_dir() else img_dir_u
                    for r_idx in row_ids:
                        fidx = int(frame_indices[r_idx])
                        p_h = img_dir / f'frame-{fidx:06d}.png'
                        p_u = img_dir / f'frame_{fidx:06d}.png'
                        img_path = p_h if p_h.is_file() else p_u
                        _check_no_symlink_components(root, img_path)
                        if not img_path.is_file():
                            raise ValueError(
                                f'Missing referenced PNG frame: {img_path.relative_to(root).as_posix()}'
                            )
                        if cam_key not in camera_shapes and _Image is not None:
                            with _Image.open(img_path) as im:
                                if im.mode != 'RGB':
                                    raise ValueError(f'Camera PNG must be RGB: {img_path}')
                                w, h = im.size
                                camera_shapes[cam_key] = [3, int(h), int(w)]
        total_frames += ep_len
        episodes.append(
            dict(
                id=f'episode_{ep_i:06d}',
                episode_index=ep_i,
                length=ep_len,
                frames=ep_len,
                data_chunk=dc,
                data_file=df,
                path=str(pf),
            )
        )

    dataset_sha256 = hashlib.sha256(
        json.dumps(files_sha256, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    dataset_release_sha256 = None
    manifest_path = root / 'dorobot_release_manifest.json'
    release_manifest_verified = False
    manifest_provenance = None
    manifest_profile_id = None
    if manifest_path.exists() or manifest_path.is_symlink():
        _check_no_symlink_components(root, manifest_path)
        manifest = _read(manifest_path)
        if manifest.get('schema_version') != 'dorobot.closed_loop.release/v1':
            raise ValueError(f"Unsupported release manifest schema_version: {manifest.get('schema_version')!r}")
        if not isinstance(manifest.get('release_id'), str) or not manifest['release_id']:
            raise ValueError('Release manifest missing release_id')
        if not isinstance(manifest.get('profile_id'), str) or not manifest['profile_id'].strip():
            raise ValueError('Release manifest missing profile_id')
        if robot_type_str and manifest['profile_id'].strip() != robot_type_str:
            raise ValueError(
                f"Release manifest profile_id ({manifest['profile_id']!r}) does not match info.json robot_type ({robot_type_str!r})"
            )
        if manifest.get('provenance') not in ('sim', 'real'):
            raise ValueError(f"Release manifest invalid provenance: {manifest.get('provenance')!r}")
        if manifest.get('format') != 'lerobot_v3':
            raise ValueError(f"Release manifest format mismatch: {manifest.get('format')!r}")
        if not _is_sha256_hex(manifest.get('bundle_sha256')):
            raise ValueError('Release manifest bundle_sha256 must be 64 lowercase hex characters')
        _validate_manifest_qa(manifest.get('qa'))
        if int(manifest['qa']['total_frames']) != total_frames:
            raise ValueError(
                f"Release manifest qa.total_frames ({manifest['qa']['total_frames']}) does not match dataset total_frames ({total_frames})"
            )
        declared_files = manifest.get('files')
        if not isinstance(declared_files, dict) or not declared_files:
            raise ValueError('Release manifest files map must be a non-empty object')
        if skip_manifest_rehash:
            seen_lower = set()
            for rel_name, expected_sha in declared_files.items():
                if not _is_sha256_hex(expected_sha):
                    raise ValueError(f'Invalid SHA-256 in release manifest for {rel_name!r}')
                rel = _validate_manifest_rel_path(rel_name)
                low = rel_name.lower()
                if low in seen_lower:
                    raise ValueError(f'Duplicate normalized path after case-folding: {rel_name!r}')
                seen_lower.add(low)
                target = root / rel
                _check_no_symlink_components(root, target)
                resolved = target.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    raise ValueError(f'Declared release file missing or escapes root: {rel_name!r}')
                if rel_name in files_sha256 and files_sha256[rel_name] != expected_sha:
                    raise ValueError(
                        f'Release manifest digest mismatch for {rel_name!r}: expected {expected_sha}, got {files_sha256[rel_name]}'
                    )
        else:
            disk_files = _collect_release_disk_files(root)
            seen_lower = set()
            for rel_name, expected_sha in declared_files.items():
                if not _is_sha256_hex(expected_sha):
                    raise ValueError(f'Invalid SHA-256 in release manifest for {rel_name!r}')
                rel = _validate_manifest_rel_path(rel_name)
                low = rel_name.lower()
                if low in seen_lower:
                    raise ValueError(f'Duplicate normalized path after case-folding: {rel_name!r}')
                seen_lower.add(low)
                target = root / rel
                _check_no_symlink_components(root, target)
                resolved = target.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    raise ValueError(f'Declared release file missing or escapes root: {rel_name!r}')
                if rel_name not in disk_files:
                    raise ValueError(f'Declared release file missing from scan: {rel_name!r}')
                actual_sha = disk_files[rel_name]
                if actual_sha != expected_sha:
                    raise ValueError(
                        f'Release manifest digest mismatch for {rel_name!r}: expected {expected_sha}, got {actual_sha}'
                    )
            for disk_rel in sorted(disk_files.keys()):
                if disk_rel not in declared_files:
                    raise ValueError(f'Unexpected unlisted dataset file found on disk: {disk_rel!r}')
            computed_bundle_sha = _compute_rust_bundle_sha256(manifest, disk_files)
            if computed_bundle_sha != manifest['bundle_sha256']:
                raise ValueError(
                    f"Release manifest bundle_sha256 mismatch: expected {manifest['bundle_sha256']}, got {computed_bundle_sha}"
                )
        release_manifest_verified = True
        dataset_release_sha256 = manifest['bundle_sha256']
        manifest_provenance = manifest['provenance']
        manifest_profile_id = manifest['profile_id'].strip()

    return dict(
        valid=True,
        format='lerobot_v3',
        codebase_version='v3.0',
        fps=float(fps),
        robot_type=info.get('robot_type'),
        profile_id=manifest_profile_id or info.get('robot_type'),
        provenance=manifest_provenance,
        action_names=action_names,
        state_names=state_names,
        camera_names=camera_names,
        camera_shapes=camera_shapes,
        total_episodes=total_episodes,
        total_frames=total_frames,
        state_dim=state_dim,
        action_dim=action_dim,
        episodes=episodes,
        files_sha256=files_sha256,
        dataset_sha256=dataset_sha256,
        dataset_release_sha256=dataset_release_sha256,
        release_manifest_verified=release_manifest_verified,
    )
