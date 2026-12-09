"""Behavioral checks for conservative same-frame, two-pass leaf association."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from grounding_detector import GroundingDetector
from leaf_health import fuse_leaf_health


def box(coords, label='a leaf', score=.7):
    return {'box': list(coords), 'label': label, 'score': score}


class LeafHealthTests(unittest.TestCase):
    def test_same_leaf_match_and_no_evidence_remain_distinct(self):
        leaves = [box((10, 10, 110, 110)), box((200, 10, 300, 110))]
        abnormal = [box((13, 12, 113, 112), 'brown spotted leaf', .6)]
        result = fuse_leaf_health(leaves, abnormal)
        self.assertEqual([d['status'] for d in result['detections']], ['unhealthy', 'leaf'])
        self.assertEqual(result['detections'][0]['label'], 'Unhealthy (experimental)')
        self.assertEqual(result['detections'][1]['label'], 'Leaf')
        self.assertIsNone(result['detections'][1]['evidence']['abnormal'])
        self.assertEqual(result['counts']['unhealthy'], 1)

    def test_whole_plant_box_does_not_mark_three_leaves_unhealthy(self):
        leaves = [box((10, 10, 60, 60)), box((100, 10, 150, 60)), box((190, 10, 240, 60))]
        whole_plant = box((0, 0, 250, 120), 'unhealthy plant', .99)
        result = fuse_leaf_health(leaves + [whole_plant], [whole_plant])
        self.assertEqual(len(result['detections']), 3)
        self.assertTrue(all(d['status'] == 'leaf' for d in result['detections']))
        self.assertEqual(result['counts']['excluded_leaf_clusters'], 1)
        self.assertEqual(result['unconfirmed_abnormal'][0]['reason'], 'abnormal_cluster')

    def test_large_box_with_only_two_leaves_fails_comparable_size_check(self):
        leaves = [box((10, 10, 60, 60)), box((100, 10, 150, 60))]
        result = fuse_leaf_health(leaves, [box((0, 0, 250, 120), 'abnormal leaf')])
        self.assertEqual(result['counts']['unhealthy'], 0)
        self.assertEqual(result['counts']['unconfirmed_abnormal'], 1)

    def test_unmatched_abnormal_region_is_preserved_without_becoming_a_leaf(self):
        unrelated = box((300, 300, 350, 350), 'yellow spot', .8)
        result = fuse_leaf_health([box((0, 0, 100, 100))], [unrelated])
        self.assertEqual(result['counts']['unhealthy'], 0)
        self.assertEqual(result['unconfirmed_abnormal'][0]['detection'], unrelated)
        self.assertEqual(result['unconfirmed_abnormal'][0]['reason'], 'no_comparable_leaf_match')

    def test_abnormal_evidence_is_retained_when_leaf_pass_misses_everything(self):
        result = fuse_leaf_health([], [box((0, 0, 100, 100), 'abnormal leaf')])
        self.assertEqual(result['detections'], [])
        self.assertEqual(result['counts']['unconfirmed_abnormal'], 1)

    def test_duplicates_do_not_inflate_leaf_or_unhealthy_counts(self):
        leaves = [box((0, 0, 100, 100), score=.5), box((1, 1, 101, 101), score=.8)]
        abnormal = [box((2, 2, 102, 102), 'brown leaf', .6), box((3, 3, 103, 103), 'spotted leaf', .7)]
        result = fuse_leaf_health(leaves, abnormal)
        self.assertEqual(result['counts']['leaves'], 1)
        self.assertEqual(result['counts']['unhealthy'], 1)
        self.assertEqual(result['counts']['suppressed_leaf_duplicates'], 1)
        self.assertEqual(result['counts']['suppressed_abnormal_duplicates'], 1)
        evidence = result['detections'][0]['evidence']
        self.assertEqual(evidence['leaf']['raw_indices'], [0, 1])
        self.assertEqual(evidence['abnormal']['raw_indices'], [0, 1])

    def test_small_spot_inside_a_leaf_does_not_classify_the_entire_leaf(self):
        result = fuse_leaf_health([box((0, 0, 100, 100))], [box((10, 10, 25, 25), 'brown spot')])
        self.assertEqual(result['counts']['unhealthy'], 0)
        self.assertEqual(result['counts']['unconfirmed_abnormal'], 1)

    def test_close_up_leaf_remains_eligible_without_image_area_cutoff(self):
        result = fuse_leaf_health([box((0, 0, 1920, 1080))], [box((5, 5, 1915, 1075), 'yellow leaf')])
        self.assertEqual(result['counts']['unhealthy'], 1)

    def test_low_score_generic_leaf_with_empty_text_label_is_still_a_candidate(self):
        result = fuse_leaf_health([box((0, 0, 100, 100), '', .22)],
                                  [box((1, 1, 101, 101), 'yellow leaf', .66)])
        self.assertEqual(result['counts']['unhealthy'], 1)
        self.assertEqual(result['detections'][0]['evidence']['leaf']['detection']['label'], '')

    def test_separate_abnormal_boxes_cannot_both_claim_one_leaf(self):
        result = fuse_leaf_health([box((0, 0, 100, 100))],
                                  [box((-15, 0, 85, 100), 'yellow leaf'),
                                   box((15, 0, 115, 100), 'brown leaf')])
        self.assertEqual(result['counts']['unhealthy'], 1)
        self.assertEqual(result['counts']['unconfirmed_abnormal'], 1)
        self.assertEqual(result['unconfirmed_abnormal'][0]['reason'], 'leaf_already_matched')

    def test_ambiguous_overlap_does_not_assign_one_abnormal_box_to_two_leaves(self):
        leaves = [box((0, 0, 100, 100)), box((20, 0, 120, 100))]
        result = fuse_leaf_health(leaves, [box((10, 0, 110, 100), 'abnormal leaf')])
        self.assertEqual(result['counts']['unhealthy'], 0)
        self.assertEqual(result['unconfirmed_abnormal'][0]['reason'], 'ambiguous_leaf_match')

    def test_adapter_runs_independent_prompts_on_the_same_frozen_frame(self):
        detector = GroundingDetector.__new__(GroundingDetector)
        stages = [dict(detections=[box((0, 0, 100, 100))], inference_ms=10,
                       pipeline_ms=12, device='test', input_size=[100, 100]),
                  dict(detections=[box((1, 1, 101, 101), 'yellow leaf')], inference_ms=20,
                       pipeline_ms=22, device='test', input_size=[100, 100])]
        detector.predict = Mock(side_effect=stages)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        result = detector.predict_leaf_health(frame, 'a yellow leaf.', leaf_threshold=.15)
        first, second = detector.predict.call_args_list
        self.assertIs(first.args[0], second.args[0])
        self.assertIsNot(first.args[0], frame)
        self.assertEqual(first.kwargs['prompt'], 'a leaf.')
        self.assertEqual(first.kwargs['box_threshold'], .15)
        self.assertEqual(second.kwargs['prompt'], 'a yellow leaf.')
        self.assertEqual(second.kwargs['box_threshold'], .35)
        self.assertEqual(result['inference_ms'], 30)
        self.assertEqual(result['mode'], 'leaf_health')
        self.assertEqual(result['stages']['leaf'], stages[0])
        self.assertEqual(result['stages']['abnormal'], stages[1])
        self.assertEqual(result['counts']['unhealthy'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
