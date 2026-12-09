"""Behavioral checks of scan boundaries, positive evidence and durable results."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dashboard_state import ScanManager, WAITING_COLOR, health_color
import dashboard_state


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


def detection(box=(10, 10, 60, 70), status='healthy', score=.7):
    return {'box': list(box), 'status': status, 'score': score}


class DashboardStateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.clock = Clock()
        self.manager = ScanManager(self.temporary.name, clock=self.clock)
        self.manager.set_connection(True)
        self.manager.create_session(2)
        self.number = 0
        self.frame = np.zeros((160, 200, 3), dtype=np.uint8)
        self.frame[:, :] = (35, 130, 40)

    def qr(self, *texts, step=.2):
        self.clock.now += step
        self.number += 1
        self.manager.observe_qr(list(texts), self.number, self.clock.now)

    def begin(self, identifier='Plant ID: 0006'):
        self.qr(identifier)
        self.qr(identifier)
        self.assertEqual(self.manager.context()[1], identifier)

    def analyse(self, *detections, step=.25, frame=None):
        self.clock.now += step
        self.number += 1
        generation, identifier = self.manager.context()
        return self.manager.submit_analysis(generation, identifier, self.frame if frame is None else frame,
                                            list(detections), self.clock.now, self.number)

    def end(self, identifier='Plant ID: 0006'):
        self.qr(step=.3)
        self.qr(step=.6)
        self.qr(step=.7)
        self.qr(identifier)
        self.qr(identifier)

    def plant(self, slot=1):
        return self.manager.snapshot()['session']['plants'][slot - 1]

    def finish_one(self, identifier='Plant ID: 0006'):
        self.begin(identifier)
        self.analyse(detection())
        self.analyse(detection())
        self.end(identifier)
        self.assertEqual(self.plant()['status'], 'complete')

    def test_identical_qr_requires_departure_analysis_and_second_confirmation(self):
        self.begin()
        for _ in range(10):
            self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'scanning')
        self.analyse(detection())
        self.analyse(detection())
        # Short departure and sustained code still cannot finish.
        self.qr()
        self.qr()
        self.qr('Plant ID: 0006')
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'scanning')
        self.qr(step=.3)
        self.qr(step=.6)
        self.qr(step=.7)
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'scanning')
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'complete')

    def test_repeated_same_frame_or_stale_qr_does_not_confirm(self):
        self.qr('alpha')
        self.manager.observe_qr(['alpha'], self.number, self.clock.now)
        self.assertIsNone(self.manager.context()[1])
        self.clock.now += 5
        self.manager.observe_qr(['alpha'], self.number + 1, self.clock.now - 5)
        self.assertIsNone(self.manager.context()[1])
        self.qr('alpha')
        self.assertIsNone(self.manager.context()[1])
        self.qr('alpha')
        self.assertEqual(self.manager.context()[1], 'alpha')

    def test_analysis_finishing_after_qr_departure_still_arms_end(self):
        self.begin()
        self.qr(step=.3)
        self.qr(step=.6)
        self.qr(step=.7)
        self.analyse(detection())
        self.analyse(detection())
        self.qr('Plant ID: 0006')
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'complete')

    def test_departure_without_analysis_cannot_finish(self):
        self.begin()
        self.qr(step=.3)
        self.qr(step=.6)
        self.qr(step=.7)
        self.qr('Plant ID: 0006')
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'scanning')

    def test_different_id_cannot_end_or_replace_active_plant(self):
        self.begin('alpha')
        self.analyse(detection())
        self.analyse(detection())
        self.qr('beta', step=.3)
        self.qr('beta', step=.7)
        self.qr('beta', step=.8)
        self.qr('beta')
        self.assertEqual(self.manager.context()[1], 'alpha')
        self.qr('alpha')
        self.qr('alpha')
        self.assertEqual(self.plant()['id'], 'alpha')
        self.assertEqual(self.plant()['status'], 'complete')

    def test_multiple_visible_codes_do_not_choose_a_plant_arbitrarily(self):
        self.qr('alpha', 'beta')
        self.qr('alpha', 'beta')
        self.assertIsNone(self.manager.context()[1])

    def test_stationary_leaf_counted_once_and_best_crop_saved_on_completion(self):
        self.begin()
        for _ in range(6):
            self.analyse(detection(), detection(box=(11, 11, 61, 71), score=.6))
        self.analyse(detection(box=(8, 8, 65, 75)))
        self.assertEqual(self.plant()['healthy_count'], 1)
        self.assertEqual(self.plant()['crops'], [])
        self.end()
        plant = self.plant()
        self.assertEqual(plant['healthy_count'], 1)
        self.assertEqual(plant['unhealthy_count'], 0)
        self.assertEqual(plant['unhealthy_percent'], 0.)
        self.assertEqual(plant['color'], health_color(0))
        self.assertEqual(len(plant['crops']), 1)
        relative = plant['crops'][0]['url'].removeprefix('/crops/')
        path = Path(self.temporary.name) / relative
        self.assertTrue(path.is_file())
        decoded = cv2.imread(str(path))
        self.assertEqual(decoded.shape[:2], (67, 57))
        self.assertFalse(list(Path(self.temporary.name).rglob('*.tmp')))

    def test_nearby_overlapping_distinct_leaves_remain_two_tracks(self):
        self.begin()
        leaves = [detection(box=(10, 10, 90, 90)), detection(box=(45, 10, 125, 90), status='unhealthy')]
        self.analyse(*leaves)
        self.analyse(*leaves)
        self.end()
        self.assertEqual(self.plant()['healthy_count'], 1)
        self.assertEqual(self.plant()['unhealthy_count'], 1)
        self.assertEqual(self.plant()['unhealthy_percent'], 50.)

    def test_ambiguous_temporal_association_does_not_merge_two_tracks(self):
        self.begin()
        self.analyse(detection(box=(10, 10, 90, 90)), detection(box=(60, 10, 140, 90)))
        self.analyse(detection(box=(35, 10, 115, 90)))
        self.end()
        self.assertEqual(self.plant()['status'], 'retry')
        self.assertEqual(self.plant()['healthy_count'], 0)

    def test_missing_positive_matches_never_mean_healthy(self):
        self.begin()
        for _ in range(3):
            self.analyse(detection(status='leaf'), detection(status='unknown'))
        self.end()
        self.assertEqual(self.plant()['status'], 'retry')
        self.assertEqual(self.plant()['color'], WAITING_COLOR)
        self.assertIsNone(self.plant()['unhealthy_percent'])
        self.assertEqual(self.manager.snapshot()['session']['completed_count'], 0)
        self.qr('a different plant')
        self.qr('a different plant')
        self.assertIsNone(self.manager.context()[1])
        self.qr(step=1.3)
        self.begin()

    def test_held_bottom_qr_after_no_evidence_cannot_restart_until_departure(self):
        self.begin()
        self.analyse()
        self.end()
        self.assertEqual(self.plant()['status'], 'retry')
        for _ in range(8):
            self.qr('Plant ID: 0006')
        self.assertIsNone(self.manager.context()[1])
        self.assertEqual(self.plant()['status'], 'retry')
        self.qr(step=.3)
        self.qr(step=.6)
        self.qr(step=.7)
        self.begin()

    def test_conflicting_positive_labels_and_transient_boxes_are_excluded(self):
        self.begin()
        self.analyse(detection(status='healthy', score=.4))
        self.analyse(detection(status='unhealthy', score=.4))
        self.analyse(detection(status='healthy', score=.4), detection(box=(130, 10, 170, 60)))
        self.end()
        self.assertEqual(self.plant()['status'], 'retry')
        self.assertEqual(self.plant()['crops'], [])

    def test_same_frame_conflicting_duplicate_classifications_are_excluded(self):
        self.begin()
        for _ in range(3):
            self.analyse(detection(), detection(status='unhealthy', score=.9))
        self.end()
        self.assertEqual(self.plant()['status'], 'retry')

    def test_interruption_keeps_finished_plants_discards_current_and_stale_inference(self):
        self.finish_one('alpha')
        first_result = self.plant()
        self.begin('beta')
        self.analyse(detection(status='unhealthy'))
        self.analyse(detection(status='unhealthy'))
        generation, identifier = self.manager.context()
        self.manager.set_connection(False)
        self.assertEqual(self.plant(), first_result)
        self.assertEqual(self.plant(2)['status'], 'retry')
        self.assertEqual(self.plant(2)['unhealthy_count'], 0)
        self.manager.set_connection(True)
        self.begin('beta')
        self.number += 1
        self.assertFalse(self.manager.submit_analysis(generation, identifier, self.frame, [detection()],
                                                      self.clock.now, self.number))
        self.analyse(detection())
        self.analyse(detection())
        self.end('beta')
        self.assertEqual(self.plant(2)['healthy_count'], 1)
        self.assertEqual(self.plant(2)['unhealthy_count'], 0)
        self.assertEqual(self.manager.snapshot()['session']['status'], 'complete')

    def test_completed_id_is_not_overwritten_until_explicit_reset(self):
        self.finish_one('alpha')
        original = self.plant()
        self.qr('alpha')
        self.qr('alpha')
        self.assertIsNone(self.manager.context()[1])
        self.assertEqual(self.plant(), original)
        self.manager.reset_plant(1)
        self.begin('alpha')
        self.analyse(detection(status='unhealthy'))
        self.analyse(detection(status='unhealthy'))
        self.end('alpha')
        self.assertEqual(self.plant()['unhealthy_percent'], 100)

    def test_reload_retains_completed_results_but_restarts_interrupted_scan(self):
        self.finish_one('alpha')
        completed = self.plant()
        self.begin('beta')
        self.analyse(detection())
        self.analyse(detection())
        reloaded = ScanManager(self.temporary.name, clock=self.clock)
        state = reloaded.snapshot()['session']
        self.assertEqual(state['plants'][0], completed)
        self.assertEqual(state['plants'][1]['status'], 'retry')
        self.assertEqual(state['plants'][1]['healthy_count'], 0)
        self.assertEqual(state['status'], 'interrupted')
        self.assertIsNone(reloaded.context()[1])
        persisted = json.loads((Path(self.temporary.name) / state['id'] / 'session.json').read_text())
        self.assertEqual(persisted['plants'][1]['status'], 'retry')

    def test_all_sessions_persist_and_snapshots_are_isolated_json_values(self):
        self.finish_one('Plant ID: نبات 0006')
        old_id = self.manager.snapshot()['session']['id']
        self.manager.create_session(1)
        state = self.manager.snapshot()
        self.assertEqual(len(state['sessions']), 2)
        state['session']['plants'][0]['id'] = 'mutation'
        self.assertIsNone(self.plant()['id'])
        reloaded = ScanManager(self.temporary.name, clock=self.clock)
        self.assertEqual(len(reloaded.snapshot()['sessions']), 2)
        self.assertEqual(reloaded.get_plant(old_id, 1)['id'], 'Plant ID: نبات 0006')
        json.dumps(reloaded.snapshot(), allow_nan=False)

    def test_old_or_repeated_analysis_and_wrong_generation_are_rejected(self):
        self.begin()
        generation, identifier = self.manager.context()
        self.assertTrue(self.analyse(detection()))
        self.assertFalse(self.manager.submit_analysis(generation, identifier, self.frame, [detection()],
                                                      self.clock.now, self.number))
        self.assertFalse(self.manager.submit_analysis(generation + 1, identifier, self.frame, [detection()],
                                                      self.clock.now, self.number + 1))
        self.assertFalse(self.manager.submit_analysis(generation, identifier, self.frame, [detection()],
                                                      self.clock.now - 10, self.number + 1))
        self.assertFalse(self.manager.submit_analysis(generation, 'wrong id', self.frame, [detection()],
                                                      self.clock.now, self.number + 1))

    def test_color_threshold_and_internal_count_validation(self):
        self.assertEqual(health_color(60), health_color(100))
        self.assertNotEqual(health_color(59), health_color(60))
        self.assertEqual(health_color(0), '#23a46d')
        self.assertEqual(health_color(30), '#edbf40')
        for bad in (0, -1, 7, True, '2', 1.5):
            with self.assertRaises(ValueError):
                self.manager.create_session(bad)
        accepted = self.manager.create_session(6)
        self.assertEqual(len(accepted['plants']), 6)
        self.assertNotIn('max', json.dumps(accepted))
        self.assertTrue(all(plant['color'] == WAITING_COLOR for plant in accepted['plants']))

    def test_failed_finish_keeps_scan_tracks_and_result_unpublished_then_retries(self):
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        before = self.manager.snapshot()
        context = self.manager.context()
        tracks = self.manager._tracks
        catalog = (Path(self.temporary.name) / 'current.json').read_bytes()
        with patch('dashboard_state._atomic_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.end()
        self.assertEqual(self.manager.snapshot(), before)
        self.assertEqual(self.manager.context(), context)
        self.assertIs(self.manager._tracks, tracks)
        self.assertEqual((Path(self.temporary.name) / 'current.json').read_bytes(), catalog)
        self.qr('Plant ID: 0006')
        self.assertEqual(self.plant()['status'], 'complete')
        self.assertEqual(self.plant()['healthy_count'], 1)

    def test_failed_reset_keeps_completed_result_and_catalog(self):
        self.finish_one()
        before = self.manager.snapshot()
        context = self.manager.context()
        catalog = (Path(self.temporary.name) / 'current.json').read_bytes()
        with patch('dashboard_state._atomic_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.manager.reset_plant(1)
        self.assertEqual(self.manager.snapshot(), before)
        self.assertEqual(self.manager.context(), context)
        self.assertEqual((Path(self.temporary.name) / 'current.json').read_bytes(), catalog)

    def test_failed_create_keeps_previous_active_session_and_track_references(self):
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        before = self.manager.snapshot()
        context = self.manager.context()
        tracks = self.manager._tracks
        catalog = (Path(self.temporary.name) / 'current.json').read_bytes()
        with patch('dashboard_state._atomic_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.manager.create_session(3)
        self.assertEqual(self.manager.snapshot(), before)
        self.assertEqual(self.manager.context(), context)
        self.assertIs(self.manager._tracks, tracks)
        self.assertEqual((Path(self.temporary.name) / 'current.json').read_bytes(), catalog)

    def test_failed_start_keeps_awaiting_session(self):
        self.qr('alpha')
        before = self.manager.snapshot()
        with patch('dashboard_state._atomic_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.qr('alpha')
        self.assertEqual(self.manager.snapshot(), before)
        self.assertIsNone(self.manager.context()[1])
        self.qr('alpha')
        self.assertEqual(self.manager.context()[1], 'alpha')

    def test_mirror_failure_does_not_fail_committed_result_and_catalog_wins_on_reload(self):
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        atomic = dashboard_state._atomic_json

        def fail_mirror(path, value):
            if path.name == 'session.json':
                raise OSError('mirror unavailable')
            return atomic(path, value)

        with patch('dashboard_state._atomic_json', side_effect=fail_mirror):
            with self.assertLogs('dashboard_state', level='ERROR'):
                self.end()
        self.assertEqual(self.plant()['status'], 'complete')
        reloaded = ScanManager(self.temporary.name, clock=self.clock)
        self.assertEqual(reloaded.snapshot()['session']['plants'][0], self.plant())

    def test_corrupt_catalog_fails_without_falling_back_or_overwriting(self):
        path = Path(self.temporary.name) / 'current.json'
        path.write_text('{invalid data', encoding='utf-8')
        with self.assertRaisesRegex(OSError, 'left unchanged'):
            ScanManager(self.temporary.name, clock=self.clock)
        self.assertEqual(path.read_text(encoding='utf-8'), '{invalid data')

    def test_legacy_pointer_and_session_files_remain_readable(self):
        self.finish_one()
        original = self.manager.snapshot()['session']
        (Path(self.temporary.name) / 'current.json').write_text(json.dumps({'id': original['id']}))
        reloaded = ScanManager(self.temporary.name, clock=self.clock)
        self.assertEqual(reloaded.snapshot()['session'], original)

    def manual(self):
        self.manager = ScanManager(Path(self.temporary.name) / 'manual', clock=self.clock, completion_mode='manual')
        self.manager.set_connection(True)
        self.manager.create_session(2)

    def manual_finish(self):
        state = self.manager.snapshot()
        return self.manager.finish_plant(state['session']['id'], state['workflow']['active_scan_token'])

    def test_manual_scan_never_finishes_or_switches_from_subsequent_qr(self):
        self.manual()
        self.begin('alpha')
        self.analyse(detection())
        self.analyse(detection())
        self.end('alpha')
        self.qr('beta')
        self.qr('beta')
        self.assertEqual(self.manager.context()[1], 'alpha')
        self.assertEqual(self.plant()['status'], 'scanning')
        self.assertTrue(self.manager.snapshot()['workflow']['can_finish'])
        self.assertIn('click Finish plant', self.manager.snapshot()['session']['message'])

    def test_manual_finish_persists_crops_and_allows_next_plant(self):
        self.manual()
        self.begin('alpha')
        self.analyse(detection(), detection(box=(100, 10, 155, 70), status='unhealthy'))
        self.analyse(detection(), detection(box=(100, 10, 155, 70), status='unhealthy'))
        before = self.manager.snapshot()
        old_generation, old_plant_id = self.manager.context()
        result = self.manual_finish()
        self.assertEqual(result['completed_count'], 1)
        self.assertEqual(result['plants'][0]['unhealthy_percent'], 50.)
        self.assertEqual(len(result['plants'][0]['crops']), 2)
        self.assertFalse(self.manager.snapshot()['workflow']['can_finish'])
        self.assertIsNone(self.manager.snapshot()['workflow']['active_scan_token'])
        for crop in result['plants'][0]['crops']:
            self.assertTrue((self.manager.storage_root / crop['url'].removeprefix('/crops/')).is_file())
        self.begin('beta')
        self.assertNotEqual(self.manager.snapshot()['workflow']['active_scan_token'], before['workflow']['active_scan_token'])
        self.number += 1
        self.assertFalse(self.manager.submit_analysis(old_generation, old_plant_id, self.frame, [detection()],
                                                      self.clock.now, self.number))
        reloaded = ScanManager(self.manager.storage_root, clock=self.clock, completion_mode='manual')
        self.assertEqual(reloaded.snapshot()['session']['plants'][0], result['plants'][0])

    def test_manual_finish_requires_stable_classified_tracks_without_mutating_scan(self):
        self.manual()
        self.begin()
        for detections in ([], [detection(status='leaf')], [detection()]):
            self.analyse(*detections)
            before = self.manager.snapshot()
            self.assertFalse(before['workflow']['can_finish'])
            with self.assertRaisesRegex(ValueError, 'clear leaf matches'):
                self.manual_finish()
            self.assertEqual(self.manager.snapshot(), before)
            self.assertEqual(self.plant()['status'], 'scanning')
        self.analyse(detection())
        self.assertTrue(self.manager.snapshot()['workflow']['can_finish'])

    def test_manual_finish_rejects_wrong_session_stale_token_and_duplicate_click(self):
        self.manual()
        self.begin('alpha')
        self.analyse(detection())
        self.analyse(detection())
        before = self.manager.snapshot()
        session_id = before['session']['id']
        token = before['workflow']['active_scan_token']
        for supplied_session, supplied_token in (('wrong', token), (session_id, 'wrong'), (session_id, None)):
            with self.assertRaises(ValueError):
                self.manager.finish_plant(supplied_session, supplied_token)
            self.assertEqual(self.manager.snapshot(), before)
        self.manager.finish_plant(session_id, token)
        completed = self.plant()
        with self.assertRaises(ValueError):
            self.manager.finish_plant(session_id, token)
        self.begin('beta')
        self.analyse(detection())
        self.analyse(detection())
        with self.assertRaises(ValueError):
            self.manager.finish_plant(session_id, token)
        self.assertEqual(self.manager.context()[1], 'beta')
        self.assertEqual(self.plant(), completed)

    def test_manual_finish_is_blocked_after_disconnect(self):
        self.manual()
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        before = self.manager.snapshot()
        self.manager.set_connection(False)
        self.assertFalse(self.manager.snapshot()['workflow']['can_finish'])
        with self.assertRaises(ValueError):
            self.manager.finish_plant(before['session']['id'], before['workflow']['active_scan_token'])
        self.assertEqual(self.plant()['status'], 'retry')

    def test_failed_manual_finish_keeps_same_token_and_tracks_for_retry(self):
        self.manual()
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        before = self.manager.snapshot()
        tracks = self.manager._tracks
        with patch('dashboard_state._atomic_json', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.manual_finish()
        self.assertEqual(self.manager.snapshot(), before)
        self.assertIs(self.manager._tracks, tracks)
        self.manual_finish()
        self.assertEqual(self.plant()['status'], 'complete')

    def test_completion_mode_validation_and_legacy_qr_workflow(self):
        with self.assertRaises(ValueError):
            ScanManager(Path(self.temporary.name) / 'invalid', completion_mode='unknown')
        self.begin()
        self.analyse(detection())
        self.analyse(detection())
        state = self.manager.snapshot()
        self.assertEqual(state['workflow']['completion_mode'], 'qr')
        self.assertFalse(state['workflow']['can_finish'])
        with self.assertRaises(ValueError):
            self.manager.finish_plant(state['session']['id'], state['workflow']['active_scan_token'])
        self.end()
        self.assertEqual(self.plant()['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
