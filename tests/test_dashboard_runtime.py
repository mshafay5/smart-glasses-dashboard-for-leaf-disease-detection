"""Dashboard adapter, worker boundaries, and loopback HTTP tests without a GPU.

Only temporary directories and ephemeral localhost ports are used. Readers and
detectors are fakes; these tests never open the glasses stream or load weights.
"""
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from dashboard_detector import DashboardDetector, positive_matches
from dashboard_server import DashboardHTTPServer, DashboardRuntime, draw_leaf_box
from dashboard_state import ScanManager
import dashboard_server


def config():
    return json.loads((ROOT / 'dashboard/config.json').read_text('utf-8'))


def detection(box, label='a leaf', score=.8):
    return {'box': list(box), 'label': label, 'score': score}


class PositiveClassificationTests(unittest.TestCase):
    def setUp(self):
        self.leaves = [detection((0, 0, 100, 100)), detection((200, 0, 300, 100))]
        self.healthy_terms = ['healthy', 'green']
        self.unhealthy_terms = ['unhealthy', 'brown', 'abnormal']

    def matches(self, healthy=(), unhealthy=(), leaves=None):
        return positive_matches(self.leaves if leaves is None else leaves, healthy, unhealthy,
                                self.healthy_terms, self.unhealthy_terms)

    def test_missing_class_matches_never_become_healthy(self):
        self.assertEqual(self.matches(), [])

    def test_bare_leaf_text_from_both_class_passes_is_ignored(self):
        self.assertEqual(self.matches([detection((0, 0, 100, 100))],
                                      [detection((200, 0, 300, 100), '')]), [])

    def test_positive_classes_must_both_match_a_leaf(self):
        result = self.matches([detection((1, 1, 101, 101), 'Healthy green leaf', .61)],
                              [detection((201, 1, 301, 101), 'brown abnormal leaf', .72),
                               detection((400, 400, 500, 500), 'unhealthy leaf', .99)])
        self.assertEqual([(item['status'], item['box'], item['score']) for item in result],
                         [('healthy', [0, 0, 100, 100], .61),
                          ('unhealthy', [200, 0, 300, 100], .72)])

    def test_conflicting_positive_class_evidence_excludes_the_leaf(self):
        result = self.matches([detection((0, 0, 100, 100), 'healthy leaf')],
                              [detection((0, 0, 100, 100), 'unhealthy leaf')])
        self.assertEqual(result, [])

    def test_class_terms_match_whole_words_case_insensitively(self):
        self.assertEqual(self.matches([detection((0, 0, 100, 100), 'unhealthy leaf')]), [])
        self.assertEqual(self.matches([detection((0, 0, 100, 100), 'greenhouse')]), [])
        self.assertEqual(self.matches([detection((0, 0, 100, 100), 'HEALTHY leaf')])[0]['status'], 'healthy')

    def test_unmatched_class_box_without_any_leaf_is_not_a_detection(self):
        self.assertEqual(self.matches(unhealthy=[detection((0, 0, 100, 100), 'brown leaf')], leaves=[]), [])

    def test_three_passes_use_one_frozen_source_with_independent_thresholds(self):
        cfg = config()
        cfg['model']['engine'] = 'grounding_dino'
        source = np.full((24, 40, 3), 17, dtype=np.uint8)
        captured = []

        def predict(frame, **kwargs):
            captured.append((frame, frame.copy(), kwargs))
            # Simulate a new camera image replacing the caller's original image.
            # The adapter's frozen copy must remain identical for all three passes.
            source[:] = 99
            return {'detections': [], 'inference_ms': 5.}

        backend = Mock(predict=Mock(side_effect=predict))
        result = DashboardDetector(cfg, detector=backend).predict(source)
        self.assertEqual(len(captured), 3)
        self.assertIsNot(captured[0][0], source)
        self.assertTrue(all(entry[0] is captured[0][0] for entry in captured))
        self.assertTrue(all(np.all(entry[1] == 17) for entry in captured))
        for (name, entry) in zip(('leaf', 'healthy', 'unhealthy'), captured):
            self.assertEqual(entry[2]['prompt'], cfg['classification'][name + '_prompt'])
            self.assertEqual(entry[2]['box_threshold'], cfg['classification'][name + '_threshold'])
        self.assertEqual(result['inference_ms'], 15.)
        self.assertEqual(result['counts'], {'healthy': 0, 'unhealthy': 0})


class BoxStyleTests(unittest.TestCase):
    def test_healthy_border_is_solid_and_unhealthy_border_has_clear_gaps(self):
        healthy = np.zeros((120, 120, 3), dtype=np.uint8)
        unhealthy = healthy.copy()
        draw_leaf_box(healthy, {'box': [10, 10, 100, 100], 'status': 'healthy', 'label': 'Do not draw this'})
        draw_leaf_box(unhealthy, {'box': [10, 10, 100, 100], 'status': 'unhealthy', 'label': 'Do not draw this'})
        self.assertTrue(np.all(healthy[10, 20:90] == (82, 182, 43)))
        self.assertEqual(tuple(unhealthy[10, 15]), (71, 70, 231))
        self.assertEqual(tuple(unhealthy[10, 25]), (0, 0, 0))
        self.assertEqual(tuple(unhealthy[10, 35]), (71, 70, 231))
        self.assertEqual(tuple(unhealthy[10, 45]), (0, 0, 0))
        # Label-free interiors and space above the border stay untouched.
        self.assertFalse(healthy[15:95, 15:95].any())
        self.assertFalse(unhealthy[15:95, 15:95].any())
        self.assertFalse(healthy[:7].any())
        self.assertFalse(unhealthy[:7].any())

    def test_unhealthy_dash_cue_is_present_on_all_four_sides(self):
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        draw_leaf_box(frame, {'box': [10, 10, 100, 100], 'status': 'unhealthy'})
        for row, column in ((10, 15), (100, 15), (15, 10), (15, 100)):
            self.assertEqual(tuple(frame[row, column]), (71, 70, 231))
        for row, column in ((10, 25), (100, 25), (25, 10), (25, 100)):
            self.assertEqual(tuple(frame[row, column]), (0, 0, 0))

    def test_outside_coordinates_are_clipped_before_generating_dashes(self):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        with patch.object(dashboard_server.cv2, 'line', wraps=dashboard_server.cv2.line) as line:
            draw_leaf_box(frame, {'box': [-1e9, -1e9, 1e9, 1e9], 'status': 'unhealthy'})
        self.assertGreater(line.call_count, 0)
        self.assertLess(line.call_count, 40)
        for call in line.call_args_list:
            for x, y in call.args[1:3]:
                self.assertTrue(0 <= x < 96 and 0 <= y < 64)
        self.assertFalse(frame[4:-4, 4:-4].any())

    def test_invalid_or_nonclass_boxes_do_not_change_the_frame(self):
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        bad_boxes = ([10, 10, 10, 20], [30, 30, 10, 10], [50, 50, 60, 60],
                     [0, 0, float('nan'), 30], [0, 0, float('inf'), 30],
                     [1, 2, 3], ['bad', 1, 2, 3], 42, None)
        for box in bad_boxes:
            draw_leaf_box(frame, {'box': box, 'status': 'unhealthy'})
        for malformed in (None, [], 42):
            draw_leaf_box(frame, malformed)
        draw_leaf_box(frame, {'box': [10, 10, 30, 30], 'status': 'leaf'})
        self.assertFalse(frame.any())


class RuntimeBoundaryTests(unittest.TestCase):
    def make_runtime(self, change=None, current='fresh', submit=True):
        clock = [100.]
        frame = np.full((32, 32, 3), 17, dtype=np.uint8)
        manager = Mock()
        manager.context.return_value = (4, 'Plant A')
        manager.submit_analysis.return_value = submit
        reader = Mock()
        detector = Mock()
        encoded = []
        runtime = DashboardRuntime(manager, config(), reader=reader,
                                   detector_factory=lambda ignored: detector)
        runtime.connected = True
        reads = [0]

        def latest(after_count=None):
            reads[0] += 1
            if reads[0] == 1:
                return frame.copy(), 99.9, 'LIVE', 10
            if reads[0] == 2:
                if current == 'missing':
                    return None, 99.9, 'Connecting', 10
                received = 99.9 if current == 'stale' else clock[0]
                return np.full_like(frame, 99), received, 'LIVE', 11
            runtime.stop.set()
            return None, clock[0], 'Connecting', 11

        def predict(image):
            if change:
                change(runtime, manager, clock)
            return {'detections': [{'box': [8, 8, 20, 20], 'status': 'healthy', 'score': .7}],
                    'pipeline_ms': 40, 'counts': {'healthy': 1, 'unhealthy': 0}}

        def encode(image):
            encoded.append(image.copy())
            return b'jpeg-for-exact-frame'

        reader.latest.side_effect = latest
        detector.predict.side_effect = predict
        runtime._encode = encode
        return runtime, manager, detector, encoded, clock

    def run_analysis(self, runtime, clock):
        with patch.object(dashboard_server.time, 'monotonic', side_effect=lambda: clock[0]):
            runtime._analysis_loop()

    def test_success_submits_original_frame_and_overlays_that_same_frame(self):
        runtime, manager, detector, encoded, clock = self.make_runtime()
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_called_once()
        submitted = manager.submit_analysis.call_args.args
        self.assertEqual(submitted[:2], (4, 'Plant A'))
        self.assertTrue(np.all(submitted[2] == 17))
        self.assertEqual(tuple(encoded[0][0, 0]), (17, 17, 17))
        self.assertEqual(runtime.analysis_frame[0], 10)
        self.assertEqual(runtime.analysis_frame[3], (4, 'Plant A'))

    def test_inflight_result_for_replaced_scan_is_discarded(self):
        runtime, manager, _, encoded, clock = self.make_runtime(
            change=lambda runtime, manager, clock: setattr(manager.context, 'return_value', (5, 'Plant B')))
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])
        self.assertIsNone(runtime.analysis_frame)

    def test_finish_during_inflight_prediction_discards_its_result(self):
        runtime, manager, detector, encoded, clock = self.make_runtime(
            change=lambda runtime, manager, clock: setattr(manager.context, 'return_value', (5, None)))
        self.run_analysis(runtime, clock)
        detector.predict.assert_called_once()
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])
        self.assertIsNone(runtime.analysis_frame)
        self.assertEqual(runtime.analyzer_state, 'ready')

    def test_disconnect_during_inference_discards_result(self):
        runtime, manager, _, encoded, clock = self.make_runtime(
            change=lambda runtime, manager, clock: setattr(runtime, 'connected', False))
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])

    def test_missing_current_stream_discards_result(self):
        runtime, manager, _, encoded, clock = self.make_runtime(current='missing')
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])

    def test_stale_current_stream_discards_result_even_if_connection_flag_lags(self):
        runtime, manager, _, encoded, clock = self.make_runtime(
            change=lambda runtime, manager, clock: clock.__setitem__(0, 102.), current='stale')
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])

    def test_analysis_older_than_display_limit_is_discarded(self):
        runtime, manager, _, encoded, clock = self.make_runtime(
            change=lambda runtime, manager, clock: clock.__setitem__(0, 106.))
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_not_called()
        self.assertEqual(encoded, [])

    def test_manager_rejection_prevents_display_of_rejected_evidence(self):
        runtime, manager, _, encoded, clock = self.make_runtime(submit=False)
        self.run_analysis(runtime, clock)
        manager.submit_analysis.assert_called_once()
        self.assertEqual(encoded, [])
        self.assertIsNone(runtime.analysis_frame)

    def test_frame_endpoint_rejects_expired_and_wrong_generation_frames(self):
        runtime, manager, _, _, clock = self.make_runtime()
        runtime.raw_frame = (1, 99.9, b'raw')
        runtime.analysis_frame = (1, 99.9, b'analyzed', (4, 'Plant A'))
        with patch.object(dashboard_server.time, 'monotonic', return_value=100.):
            self.assertEqual(runtime.frame('raw'), (1, b'raw'))
            self.assertEqual(runtime.frame('analyzed'), (1, b'analyzed'))
            manager.context.return_value = (5, 'Plant A')
            self.assertIsNone(runtime.frame('analyzed'))
        with patch.object(dashboard_server.time, 'monotonic', return_value=110.):
            self.assertIsNone(runtime.frame('raw'))
            self.assertIsNone(runtime.frame('analyzed'))

    def test_initial_loading_cannot_report_analyzer_ready(self):
        runtime, _, _, _, _ = self.make_runtime()
        self.assertFalse(runtime.status()['analyzer']['ready'])
        self.assertIsNone(runtime.status()['analyzer']['frame_age_seconds'])

    def test_idle_context_rejects_even_matching_cached_analysis_but_keeps_raw(self):
        runtime, manager, _, _, _ = self.make_runtime()
        manager.context.return_value = (4, None)
        runtime.analyzer_state = 'ready'
        runtime.raw_frame = (10, 99.9, b'raw')
        runtime.analysis_frame = (10, 99.9, b'analyzed', (4, None))
        with patch.object(dashboard_server.time, 'monotonic', return_value=100.):
            self.assertEqual(runtime.frame('raw'), (10, b'raw'))
            self.assertIsNone(runtime.frame('analyzed'))
            status = runtime.status()
        self.assertTrue(status['stream']['connected'])
        self.assertTrue(status['analyzer']['ready'])
        self.assertFalse(status['analyzer']['has_frame'])
        self.assertIsNone(status['analyzer']['frame_age_seconds'])

    def test_analyzed_age_includes_inference_delay_and_ignores_new_raw_frame_age(self):
        runtime, _, _, _, clock = self.make_runtime(
            change=lambda runtime, manager, clock: clock.__setitem__(0, 102.))
        self.run_analysis(runtime, clock)
        runtime.raw_frame = (50, 102.2, b'new-raw')
        with patch.object(dashboard_server.time, 'monotonic', return_value=102.4):
            status = runtime.status()
        self.assertTrue(status['analyzer']['has_frame'])
        # Source received at 99.9; result finished at 102.0; newest raw at 102.2.
        self.assertAlmostEqual(status['analyzer']['frame_age_seconds'], 2.5)
        runtime.raw_frame = (51, 102.7, b'newer-raw')
        with patch.object(dashboard_server.time, 'monotonic', return_value=102.9):
            self.assertAlmostEqual(runtime.status()['analyzer']['frame_age_seconds'], 3.)

    def test_analyzed_age_obeys_the_same_context_connection_and_ttl_gates_as_image(self):
        runtime, manager, _, _, _ = self.make_runtime()
        original = (1, 99., b'analyzed', (4, 'Plant A'))
        for reason in ('missing', 'disconnected', 'wrong_context', 'expired', 'future'):
            with self.subTest(reason=reason):
                runtime.connected = reason != 'disconnected'
                runtime.analysis_frame = None if reason == 'missing' else original
                manager.context.return_value = (5, 'Plant A') if reason == 'wrong_context' else (4, 'Plant A')
                now = 110. if reason == 'expired' else 98. if reason == 'future' else 100.
                with patch.object(dashboard_server.time, 'monotonic', return_value=now):
                    self.assertIsNone(runtime.frame('analyzed'))
                    status = runtime.status()
                self.assertFalse(status['analyzer']['has_frame'])
                self.assertIsNone(status['analyzer']['frame_age_seconds'])

    def test_analyzed_age_keeps_the_existing_analysis_display_window(self):
        runtime, _, _, _, _ = self.make_runtime()
        runtime.raw_frame = (1, 98., b'old-raw')
        runtime.analysis_frame = (1, 98., b'analyzed', (4, 'Plant A'))
        with patch.object(dashboard_server.time, 'monotonic', return_value=100.):
            status = runtime.status()
            self.assertIsNone(runtime.frame('raw'))
            self.assertIsNotNone(runtime.frame('analyzed'))
        self.assertFalse(status['stream']['connected'])
        self.assertTrue(status['analyzer']['has_frame'])
        self.assertEqual(status['analyzer']['frame_age_seconds'], 2.)

    def test_preview_failure_notifies_manager_so_active_scan_is_interrupted(self):
        runtime, manager, _, _, clock = self.make_runtime()
        runtime.analyzer_state = 'ready'
        runtime._encode = Mock(side_effect=RuntimeError('mock JPEG failure'))
        runtime.stop = Mock(is_set=Mock(side_effect=[False, True]), wait=Mock())
        with patch.object(dashboard_server.time, 'monotonic', return_value=100.), self.assertLogs('plantai.dashboard', level='ERROR'):
            runtime._preview_loop()
        self.assertFalse(runtime.connected)
        self.assertIsNone(runtime.raw_frame)
        self.assertIsNone(runtime.analysis_frame)
        manager.set_connection.assert_called_with(False)

    def test_qr_and_finish_gate_predictions_across_two_real_plant_scans(self):
        """Drive the worker with fresh frames at each workflow boundary, without sleeps."""
        clock = [100.]
        frame = np.full((48, 64, 3), 70, dtype=np.uint8)
        predictions, step = [], [-1]
        with tempfile.TemporaryDirectory() as directory:
            manager = ScanManager(storage_root=Path(directory), completion_mode='manual',
                                  clock=lambda: clock[0])
            manager.set_connection(True)
            reader, detector = Mock(), Mock()
            factory = Mock(return_value=detector)
            runtime = DashboardRuntime(manager, config(), reader=reader, detector_factory=factory)
            runtime.connected = True
            runtime._encode = Mock(return_value=b'analyzed')

            def register(plant_id, number):
                for offset in (2, 1):
                    manager.observe_qr([plant_id], number - offset, clock[0] - offset * .01)
                self.assertEqual(manager.context()[1], plant_id)

            def finish():
                state = manager.snapshot()
                self.assertTrue(state['workflow']['can_finish'])
                manager.finish_plant(state['session']['id'], state['workflow']['active_scan_token'])
                self.assertIsNone(manager.context()[1])
                self.assertIsNone(runtime.frame('analyzed'))

            def assert_idle(expected_predictions):
                self.assertEqual(len(predictions), expected_predictions)
                self.assertIsNone(runtime.analysis_frame)
                self.assertIsNotNone(runtime.frame('raw'))
                status = runtime.status()
                self.assertTrue(status['analyzer']['ready'])
                self.assertFalse(status['analyzer']['has_frame'])
                self.assertIsNone(status['analyzer']['frame_age_seconds'])

            def latest(after_count=None):
                if after_count is None:
                    # The post-inference freshness check sees the same live camera.
                    return frame.copy(), clock[0], 'LIVE', (step[0] + 1) * 10
                step[0] += 1
                clock[0] += .1
                number = (step[0] + 1) * 10
                runtime.raw_frame = (number, clock[0], b'raw')
                if step[0] == 1:
                    assert_idle(0)
                    manager.create_session(2)
                elif step[0] == 2:
                    assert_idle(0)
                    register('Plant A', number)
                elif step[0] == 4:
                    self.assertEqual(predictions, ['Plant A', 'Plant A'])
                    self.assertIsNotNone(runtime.frame('analyzed'))
                    finish()
                elif step[0] == 5:
                    assert_idle(2)
                    self.assertEqual(manager.snapshot()['session']['status'], 'awaiting_qr')
                elif step[0] == 6:
                    assert_idle(2)
                    register('Plant B', number)
                elif step[0] == 8:
                    self.assertEqual(predictions, ['Plant A', 'Plant A', 'Plant B', 'Plant B'])
                    finish()
                elif step[0] == 9:
                    assert_idle(4)
                    self.assertEqual(manager.snapshot()['session']['status'], 'complete')
                elif step[0] == 10:
                    assert_idle(4)
                    runtime.stop.set()
                    return None, clock[0], 'Connecting', number
                elif step[0] > 10:
                    self.fail('The analysis worker did not stop at the scripted boundary.')
                return frame.copy(), clock[0], 'LIVE', number

            def predict(image):
                predictions.append(manager.context()[1])
                return {'detections': [{'box': [8, 8, 32, 36], 'status': 'healthy', 'score': .85}],
                        'pipeline_ms': 10., 'counts': {'healthy': 1, 'unhealthy': 0}}

            reader.latest.side_effect = latest
            detector.predict.side_effect = predict
            self.run_analysis(runtime, clock)
            self.assertEqual(step[0], 10)
            self.assertEqual(runtime.analyzer_state, 'ready')
            factory.assert_called_once()
            self.assertEqual(detector.predict.call_count, 4)
            self.assertEqual(runtime._encode.call_count, 4)
            completed = manager.snapshot()['session']
            self.assertEqual(completed['completed_count'], 2)
            self.assertEqual([plant['healthy_count'] for plant in completed['plants']], [1, 1])


class HTTPBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.web = self.base / 'web'
        self.web.mkdir()
        (self.web / 'index.html').write_text('<h1>Demo</h1>', 'utf-8')
        (self.base / 'config.json').write_text('PRIVATE-CONFIG-CONTENT', 'utf-8')
        self.storage = self.base / 'storage'
        self.manager = ScanManager(storage_root=self.storage,
                                   completion_mode=getattr(self, 'completion_mode', 'qr'),
                                   clock=getattr(self, 'now', time.monotonic))
        self.manager.set_connection(True)
        self.runtime = Mock()
        self.runtime.stop = threading.Event()
        self.runtime.status.return_value = {'stream': {'connected': True},
                                           'analyzer': {'ready': True, 'state': 'ready', 'has_frame': False}}
        self.server = DashboardHTTPServer(('127.0.0.1', 0), self.runtime, self.manager,
                                          self.web, self.storage)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.runtime.stop.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temporary.cleanup()

    def request(self, path, method='GET', body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def post(self, path, value, **extra_headers):
        headers = {'Content-Type': 'application/json', 'X-PlantAI': 'dashboard'}
        headers.update(extra_headers)
        return self.request(path, 'POST', json.dumps(value).encode(), headers)

    def test_public_state_does_not_expose_config_paths_or_prompts(self):
        status, headers, body = self.request('/api/state')
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertIn('stream', state)
        self.assertIn('analyzer', state)
        self.assertNotIn('classification', state)
        for internal in ('leaf_prompt', 'model', 'storage_root', 'PRIVATE-CONFIG-CONTENT', str(self.base)):
            self.assertNotIn(internal.encode(), body)
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')

    def test_public_state_exposes_age_of_the_exact_analyzed_image(self):
        self.manager.create_session(1)
        self.manager.observe_qr(['Plant A'], 1, 99., now=99.)
        self.manager.observe_qr(['Plant A'], 2, 99.25, now=99.25)
        runtime = DashboardRuntime(self.manager, config(), reader=Mock())
        runtime.connected, runtime.analyzer_state = True, 'ready'
        runtime.raw_frame = (8, 100., b'raw')
        runtime.analysis_frame = (6, 98.5, b'analyzed', self.manager.context())
        self.server.runtime = runtime
        with patch.object(dashboard_server.time, 'monotonic', return_value=100.5):
            code, _, body = self.request('/api/state')
        self.assertEqual(code, 200)
        analyzer = json.loads(body)['analyzer']
        self.assertTrue(analyzer['has_frame'])
        self.assertEqual(analyzer['frame_age_seconds'], 2.)

    def test_static_and_encoded_path_traversal_cannot_read_configuration(self):
        for path in ('/../config.json', '/%2e%2e/config.json', '/%2e%2e%5cconfig.json', '/config.json', '/api/config'):
            with self.subTest(path=path):
                status, _, body = self.request(path)
                self.assertEqual(status, 404)
                self.assertNotIn(b'PRIVATE-CONFIG-CONTENT', body)
        self.assertEqual(self.request('/')[0], 200)

    def test_crop_route_only_serves_jpegs_inside_storage(self):
        crop = self.storage / 'session' / 'plant' / 'crop.jpg'
        crop.parent.mkdir(parents=True)
        crop.write_bytes(b'jpeg-crop')
        (self.storage / 'session' / 'session.json').write_text('private-session', 'utf-8')
        self.assertEqual(self.request('/crops/session/plant/crop.jpg')[2], b'jpeg-crop')
        for path in ('/crops/session/session.json', '/crops/session/plant/../session.json',
                     '/crops/session/%2e%2e/%2e%2e%2fconfig.json',
                     '/crops/session/plant/%2e%2e%2f%2e%2e%2f%2e%2e%2fconfig.json.jpg'):
            with self.subTest(path=path):
                self.assertEqual(self.request(path)[0], 404)

    def test_foreign_host_or_origin_cannot_read_or_mutate(self):
        self.assertEqual(self.request('/api/state', headers={'Host': 'other.example'})[0], 403)
        self.assertEqual(self.post('/api/sessions', {'plant_count': 2}, Origin='https://other.example')[0], 403)
        self.assertIsNone(self.manager.snapshot()['session'])

    def test_mutations_require_json_and_custom_request_header(self):
        body = json.dumps({'plant_count': 2}).encode()
        self.assertEqual(self.request('/api/sessions', 'POST', body, {'Content-Type': 'application/json'})[0], 403)
        self.assertEqual(self.request('/api/sessions', 'POST', body, {'X-PlantAI': 'dashboard'})[0], 403)
        self.assertIsNone(self.manager.snapshot()['session'])

    def test_create_session_requires_fresh_stream_and_ready_analyzer(self):
        for stream, analyzer in ((False, True), (True, False)):
            with self.subTest(stream=stream, analyzer=analyzer):
                self.runtime.status.return_value = {'stream': {'connected': stream}, 'analyzer': {'ready': analyzer}}
                self.assertEqual(self.post('/api/sessions', {'plant_count': 2})[0], 409)
                self.assertIsNone(self.manager.snapshot()['session'])

    def test_create_reset_and_detail_work_without_exposing_internal_errors(self):
        status, _, body = self.post('/api/sessions', {'plant_count': 2})
        self.assertEqual(status, 201)
        created = json.loads(body)
        self.assertEqual(created['expected_count'], 2)
        self.assertEqual(self.request('/api/sessions/' + created['id'])[0], 200)
        self.assertEqual(self.post('/api/plants/reset', {'session_id': 'different', 'slot': 1})[0], 409)
        self.assertEqual(self.post('/api/plants/reset', {'session_id': created['id'], 'slot': 1})[0], 200)
        status, _, body = self.post('/api/sessions', {'plant_count': 1000})
        self.assertEqual(status, 400)
        self.assertNotIn(b'1000', body)
        self.assertNotIn(b'Traceback', body)
        self.assertEqual(self.manager.snapshot()['session']['id'], created['id'])

    def test_invalid_json_and_oversized_mutations_do_not_change_state(self):
        headers = {'Content-Type': 'application/json', 'X-PlantAI': 'dashboard'}
        for body in (b'{broken', b'[]', b'x' * 4097):
            with self.subTest(size=len(body)):
                self.assertEqual(self.request('/api/sessions', 'POST', body, headers)[0], 400)
                self.assertIsNone(self.manager.snapshot()['session'])


class ManualFinishHTTPTests(unittest.TestCase):
    completion_mode = 'manual'
    request = HTTPBoundaryTests.request
    post = HTTPBoundaryTests.post
    tearDown = HTTPBoundaryTests.tearDown

    def setUp(self):
        self.fake_time = 100.
        self.frame_number = 0
        self.now = lambda: self.fake_time
        HTTPBoundaryTests.setUp(self)

    def advance(self):
        self.fake_time += .25
        self.frame_number += 1
        return self.frame_number, self.fake_time

    def start_scan(self, observations=True, plant_count=1):
        status, _, body = self.post('/api/sessions', {'plant_count': plant_count})
        self.assertEqual(status, 201)
        created = json.loads(body)
        for _ in range(2):
            number, received = self.advance()
            self.manager.observe_qr(['QA HTTP Plant01'], number, received)
        self.assertEqual(self.manager.context()[1], 'QA HTTP Plant01')
        if observations:
            generation, plant_id = self.manager.context()
            frame = np.full((48, 64, 3), 70, dtype=np.uint8)
            matches = [{'box': [8, 8, 32, 36], 'status': 'healthy', 'score': .85}]
            for _ in range(2):
                number, received = self.advance()
                self.assertTrue(self.manager.submit_analysis(generation, plant_id, frame,
                                                             matches, received, number))
        workflow = self.manager.snapshot()['workflow']
        return {'session_id': created['id'], 'scan_token': workflow['active_scan_token']}

    def test_workflow_state_enables_finish_only_after_accepted_observation(self):
        status, _, body = self.request('/api/state')
        self.assertEqual(status, 200)
        workflow = json.loads(body)['workflow']
        self.assertEqual(workflow['completion_mode'], 'manual')
        self.assertFalse(workflow['can_finish'])
        self.assertIsNone(workflow['active_scan_token'])
        payload = self.start_scan(observations=False)
        status, _, body = self.request('/api/state')
        self.assertEqual(status, 200)
        workflow = json.loads(body)['workflow']
        self.assertEqual(workflow['active_scan_token'], payload['scan_token'])
        self.assertFalse(workflow['can_finish'])

    def test_finish_persists_observed_counts_and_disables_token(self):
        payload = self.start_scan()
        self.assertTrue(self.manager.snapshot()['workflow']['can_finish'])
        status, _, body = self.post('/api/plants/finish', payload)
        self.assertEqual(status, 200)
        session = json.loads(body)
        self.assertEqual(session['id'], payload['session_id'])
        self.assertEqual(session['status'], 'complete')
        self.assertEqual(session['completed_count'], 1)
        self.assertEqual(session['plants'][0]['healthy_count'], 1)
        self.assertEqual(session['plants'][0]['unhealthy_count'], 0)
        self.assertFalse(self.manager.snapshot()['workflow']['can_finish'])
        self.assertIsNone(self.manager.snapshot()['workflow']['active_scan_token'])
        self.assertEqual(self.post('/api/plants/finish', payload)[0], 409)

    def test_finish_rejects_wrong_session_or_scan_token_without_mutation(self):
        payload = self.start_scan()
        before = self.manager.snapshot()
        for changed in ({**payload, 'session_id': 'wrong-session'},
                        {**payload, 'scan_token': 'wrong-token'},
                        {'session_id': payload['session_id']},
                        {'scan_token': payload['scan_token']}):
            with self.subTest(fields=tuple(changed)):
                status, _, body = self.post('/api/plants/finish', changed)
                self.assertEqual(status, 409)
                self.assertNotIn(b'Traceback', body)
                self.assertNotIn(str(self.base).encode(), body)
                self.assertEqual(self.manager.snapshot(), before)

    def test_finish_without_analysis_is_rejected_as_conflict(self):
        payload = self.start_scan(observations=False)
        status, _, body = self.post('/api/plants/finish', payload)
        self.assertEqual(status, 409)
        self.assertEqual(self.manager.snapshot()['session']['status'], 'scanning')
        self.assertEqual(self.manager.snapshot()['session']['completed_count'], 0)

    def test_finish_requires_live_runtime_and_ready_analyzer(self):
        payload = self.start_scan()
        for connected, ready in ((False, True), (True, False), (False, False)):
            with self.subTest(connected=connected, ready=ready):
                self.runtime.status.return_value = {'stream': {'connected': connected},
                                                   'analyzer': {'ready': ready}}
                self.assertEqual(self.post('/api/plants/finish', payload)[0], 409)
                self.assertEqual(self.manager.snapshot()['session']['status'], 'scanning')

    def test_manager_disconnect_invalidates_finish_even_with_lagging_runtime(self):
        payload = self.start_scan()
        self.manager.set_connection(False)
        self.assertEqual(self.post('/api/plants/finish', payload)[0], 409)
        self.assertEqual(self.manager.snapshot()['session']['status'], 'interrupted')
        self.assertEqual(self.manager.snapshot()['session']['completed_count'], 0)

    def test_finish_requires_custom_header_and_local_origin(self):
        payload = self.start_scan()
        status, _, _ = self.request('/api/plants/finish', 'POST', json.dumps(payload).encode(),
                                    {'Content-Type': 'application/json'})
        self.assertEqual(status, 403)
        self.assertEqual(self.post('/api/plants/finish', payload, Origin='https://other.example')[0], 403)
        self.assertEqual(self.manager.snapshot()['session']['status'], 'scanning')

    def test_reset_invalidates_previous_scan_token(self):
        payload = self.start_scan()
        self.assertEqual(self.post('/api/plants/reset', {'session_id': payload['session_id'], 'slot': 1})[0], 200)
        self.assertEqual(self.post('/api/plants/finish', payload)[0], 409)
        self.assertEqual(self.manager.snapshot()['session']['completed_count'], 0)


if __name__ == '__main__':
    unittest.main()
