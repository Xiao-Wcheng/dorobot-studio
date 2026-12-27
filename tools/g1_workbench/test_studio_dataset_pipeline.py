"""CPU-only released-data preparation, using the production release/export schemas."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import unittest
from unittest.mock import patch
import zipfile

from studio_dataset_pipeline import prepare_training_bundle, _io_path
import test_data_releases as release_fixtures


class StudioDatasetPipeline(unittest.TestCase):
    def setUp(self):
        self.fixture = release_fixtures.DatasetReleases(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.build()
        self.root = self.fixture.store.root
        self.job = self.fixture.base / 'studio-input'
        self.record = dict(path=str(self.root), validation='validated',
                           meta=dict(reference=dict(id='first', version=1)))

    def snapshot(self):
        return {p.relative_to(self.root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob('*') if p.is_file()}

    def test_production_release_export_and_import_reuse_preserve_raw_bytes(self):
        before = self.snapshot()
        result = prepare_training_bundle(self.record, self.job)
        bundle = Path(result['bundle_path'])
        self.assertEqual(bundle, _io_path(self.job / 'bundle'))
        self.assertEqual(result['release_id'], 'first')
        self.assertEqual(result['dataset_release_sha256'], self.fixture.workspace.release('first')['release_sha256'])
        self.assertEqual(before, self.snapshot())
        self.assertFalse((self.job / 'bundle.incomplete').exists())
        self.assertFalse((self.job / 'export/training-bundle.zip').exists())
        untouched = self.fixture.base / 'must-not-create'
        imported = prepare_training_bundle(dict(path=str(bundle)), untouched)
        self.assertEqual(imported['bundle_path'], str(bundle))
        self.assertTrue(imported['receipt']['reused'])
        self.assertFalse(untouched.exists())
        self.assertEqual(before, self.snapshot())

    def test_unpublished_unvalidated_and_mismatched_release_rejected(self):
        for change, release in ((dict(validation='unvalidated'), None),
                                (dict(meta=dict(reference=dict(id='missing', version=1))), None),
                                ({}, 'another')):
            with self.subTest(change=change), self.assertRaises((ValueError, FileNotFoundError)):
                prepare_training_bundle(dict(self.record, **change), self.job, release_id=release)
        self.assertFalse(self.job.exists())

    def test_changed_raw_payload_rejected_before_export(self):
        eid = self.fixture.episodes[0]['id']
        (self.root / 'episodes' / eid / '000001-head.png').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'validation failed'):
            prepare_training_bundle(self.record, self.job)
        self.assertFalse(self.job.exists())

    def test_imported_bundle_corruption_is_rejected_without_copy(self):
        result = prepare_training_bundle(self.record, self.job)
        bundle = Path(result['bundle_path'])
        spec = bundle / 'training-spec.json'
        spec.write_bytes(spec.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'changed bundle payload'):
            prepare_training_bundle(dict(path=str(bundle)), self.fixture.base / 'unused')

    def test_cancel_during_export_is_relayed_and_partial_output_retained(self):
        cancelled = threading.Event()
        def exporter(config, store, validation):
            output = Path(config['output'])
            (output / 'training-bundle.zip.incomplete').write_bytes(b'partial')
            cancelled.set()
            for _ in range(100):
                if (output / 'cancel').exists():
                    raise InterruptedError('export observed cancellation')
                threading.Event().wait(.01)
            self.fail('Exporter did not receive cancellation')
        with patch('vla.export', side_effect=exporter):
            with self.assertRaises(InterruptedError):
                prepare_training_bundle(self.record, self.job, cancelled=cancelled.is_set)
        self.assertFalse((self.job / 'bundle').exists())
        self.assertTrue((self.job / 'export/training-bundle.zip.incomplete').exists())

    def test_unsafe_export_archive_is_never_published(self):
        def exporter(config, store, validation):
            with zipfile.ZipFile(Path(config['output']) / 'training-bundle.zip', 'w') as archive:
                archive.writestr('../outside', b'escape')
        with patch('vla.export', side_effect=exporter):
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                prepare_training_bundle(self.record, self.job)
        self.assertFalse((self.job / 'outside').exists())
        self.assertFalse((self.job / 'bundle').exists())
        self.assertTrue((self.job / 'export/training-bundle.zip').exists())

    def test_real_long_path_export_verify_and_atomic_publish_remain_portable(self):
        before = self.snapshot()
        # The input, extracted payloads and final bundle all exceed MAX_PATH;
        # each individual filename remains comfortably below component limits.
        job = self.fixture.base / ('long-job-' + 'a' * 100) / ('b' * 75)
        controlled = _io_path(job).resolve()
        self.assertTrue(controlled.is_relative_to(_io_path(self.fixture.base).resolve()))
        # Only this explicitly created isolated fixture is recursively removed,
        # using extended-length IO so cleanup also works on stock Windows.
        self.addCleanup(lambda: shutil.rmtree(controlled) if controlled.exists() else None)
        result = prepare_training_bundle(self.record, job)
        bundle = Path(result['bundle_path'])
        manifest_path = bundle / 'bundle-manifest.json'
        self.assertGreater(len(str(manifest_path)), 260)
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertTrue(manifest['files'])
        self.assertFalse((controlled / 'bundle.incomplete').exists())
        for name in manifest['files']:
            self.assertFalse(Path(name).is_absolute())
            self.assertNotIn('\\', name)
            self.assertNotIn(':', name)
            self.assertTrue((bundle / name).is_file())
        # Reusing the imported result exercises the production validators and
        # hashes after the atomic rename, through the learner-facing path.
        reused = prepare_training_bundle(dict(path=str(bundle)), self.fixture.base / 'unused-long-import')
        self.assertEqual(reused['dataset_release_sha256'], result['dataset_release_sha256'])
        self.assertEqual(reused['receipt']['manifest_sha256'], result['receipt']['manifest_sha256'])
        receipt_bytes = (controlled / 'input-receipt.json').read_bytes()
        self.assertNotIn(b'\\\\?\\', receipt_bytes)
        self.assertEqual(before, self.snapshot())
        if os.name == 'nt':
            self.assertTrue(str(bundle).startswith('\\\\?\\'))

    def test_windows_style_archive_escape_and_stream_names_are_rejected(self):
        for index, name in enumerate(('..\\outside', 'C:/outside', 'payload:stream')):
            def exporter(config, store, validation):
                with zipfile.ZipFile(Path(config['output']) / 'training-bundle.zip', 'w') as archive:
                    archive.writestr(name, b'escape')
            job = self.fixture.base / f'unsafe-windows-{index}'
            with self.subTest(name=name), patch('vla.export', side_effect=exporter):
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    prepare_training_bundle(self.record, job)
            self.assertFalse((job / 'bundle').exists())

    def test_checkpoint_sha256_golden_vector_and_skip_manifest_rehash(self):
        from studio_edge_export import compute_checkpoint_sha256
        from studio_dataset_pipeline import inspect_lerobot_v3_dataset

        ckpt = self.fixture.base / 'golden-ckpt'
        ckpt.mkdir(parents=True, exist_ok=True)
        (ckpt / 'model.safetensors').write_bytes(b'fake-weights-123')
        (ckpt / 'config.json').write_bytes(b'{"type":"act"}')
        (ckpt / 'act-contract.json').write_bytes(b'{"dataset_release_sha256":"0000"}')
        self.assertEqual(
            compute_checkpoint_sha256(ckpt),
            '32ede17426a2e1e63c57ab7533de242d2c8bd8e63513085fceeea8909373e8cb',
        )

        # P1-6: Incomplete weightless checkpoint missing model.safetensors MUST fail.
        partial_ckpt = self.fixture.base / 'partial-ckpt'
        partial_ckpt.mkdir(parents=True, exist_ok=True)
        (partial_ckpt / 'act-contract.json').write_bytes(b'{}')
        with self.assertRaises(RuntimeError):
            compute_checkpoint_sha256(partial_ckpt)

        # Verify skip_manifest_rehash=True skips PNG re-hash yet catches tampered metadata/parquet digests.
        import hashlib, json, pyarrow as pa, pyarrow.parquet as pq
        def _fsha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        ds = self.fixture.base / 'v3-skip-rehash'
        (ds / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True, exist_ok=True)
        (ds / 'data' / 'chunk-000').mkdir(parents=True, exist_ok=True)
        (ds / 'images' / 'head').mkdir(parents=True, exist_ok=True)
        (ds / 'meta' / 'info.json').write_text(
            json.dumps({
                'codebase_version': 'v3.0',
                'robot_type': 'unitree_g1_23dof_dex1',
                'fps': 20.0,
                'total_episodes': 1,
                'total_frames': 1,
                'features': {
                    'observation.state': {'dtype': 'float32', 'shape': [2]},
                    'action': {'dtype': 'float32', 'shape': [2]},
                },
            }),
            encoding='utf-8',
        )
        pq.write_table(pa.table({'task': ['pick']}), ds / 'meta' / 'tasks.parquet')
        pq.write_table(
            pa.table({'episode_index': [0], 'length': [1]}),
            ds / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet',
        )
        pq.write_table(
            pa.table({
                'episode_index': [0],
                'frame_index': [0],
                'observation.state': [[0.1, 0.2]],
                'action': [[0.3, 0.4]],
            }),
            ds / 'data' / 'chunk-000' / 'file-000.parquet',
        )
        (ds / 'images' / 'head' / 'ep0_0.png').write_bytes(b'\x89PNG\r\n\x1a\nstub')
        good_files = {
            'meta/info.json': _fsha(ds / 'meta' / 'info.json'),
            'meta/tasks.parquet': _fsha(ds / 'meta' / 'tasks.parquet'),
            'meta/episodes/chunk-000/file-000.parquet': _fsha(ds / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet'),
            'data/chunk-000/file-000.parquet': _fsha(ds / 'data' / 'chunk-000' / 'file-000.parquet'),
            'images/head/ep0_0.png': 'e' * 64,
        }
        manifest = {
            'schema_version': 'dorobot.closed_loop.release/v1',
            'release_id': 'rel-skip-test',
            'profile_id': 'unitree_g1_23dof_dex1',
            'provenance': 'sim',
            'format': 'lerobot_v3',
            'bundle_sha256': 'a' * 64,
            'qa': {
                'drop_rate_pct': 0.0,
                'total_frames': 1,
                'dropped_frames': 0,
                'missing_camera_frames': 0,
                'actual_hz': 20.0,
                'target_hz': 20.0,
            },
            'files': good_files,
        }
        (ds / 'dorobot_release_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        report = inspect_lerobot_v3_dataset(ds, skip_manifest_rehash=True)
        self.assertTrue(report['release_manifest_verified'])
        self.assertEqual(report['dataset_release_sha256'], 'a' * 64)
        with self.assertRaises(ValueError):
            inspect_lerobot_v3_dataset(ds, skip_manifest_rehash=False)

        # P1-7: Tampering already-hashed meta/info.json MUST fail even with skip_manifest_rehash=True.
        bad_manifest = dict(manifest)
        bad_files = dict(good_files)
        bad_files['meta/info.json'] = hashlib.sha256(b'stale').hexdigest()
        bad_manifest['files'] = bad_files
        (ds / 'dorobot_release_manifest.json').write_text(json.dumps(bad_manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            inspect_lerobot_v3_dataset(ds, skip_manifest_rehash=True)

        # P1-7 & P1-9: train_worker respects preverified_by_rust=False and arms process-group force-exit once.
        import train_worker
        from unittest.mock import patch as _patch
        with _patch('studio_training.run_training', side_effect=InterruptedError('stop')) as mock_run:
            cfg = self.fixture.base / 'tw-cfg.json'
            cfg.write_text(
                json.dumps({
                    'job_id': 'j-tw',
                    'dataset_release_sha256': 'a' * 64,
                    'dataset_path': str(ds),
                    'output_dir': str(self.fixture.base / 'tw-out'),
                    'parameters': {'provider': 'act', 'steps': 1, 'preverified_by_rust': False},
                }),
                encoding='utf-8',
            )
            rc = train_worker._run_job(cfg, False)
            self.assertEqual(rc, 0)
            self.assertFalse(mock_run.call_args.args[2]['preverified_by_rust'])


if __name__ == '__main__':
    unittest.main()
