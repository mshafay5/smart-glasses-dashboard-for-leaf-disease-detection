"""Two-class adapters for the local synthetic plant dashboard.

Three independent prompts run on one frozen frame: leaf, healthy appearance,
unhealthy appearance. A geometric leaf association alone is insufficient: the
class pass must also contain an explicit class descriptor. Neither missing
damage nor a bare 'leaf' text match is healthy evidence. Conflicts are excluded.
"""
from __future__ import annotations

import re
import time

from grounding_detector import GroundingDetector
from leaf_health import fuse_leaf_health
from yolo_leaf_detector import YOLOLeafDetector


def positive_matches(leaves, healthy, unhealthy, healthy_terms, unhealthy_terms):
    def explicit(detections, terms):
        return [d for d in detections if any(
            re.search(r'\b' + re.escape(term.casefold()) + r'\b', d.get('label', '').casefold())
            for term in terms)]

    h = fuse_leaf_health(leaves, explicit(healthy, healthy_terms))
    u = fuse_leaf_health(leaves, explicit(unhealthy, unhealthy_terms))
    hm = {tuple(d['box']): d for d in h['detections'] if d['status'] == 'unhealthy'}
    um = {tuple(d['box']): d for d in u['detections'] if d['status'] == 'unhealthy'}
    result = []
    for box in hm.keys() | um.keys():
        if box in hm and box in um:
            continue
        status = 'healthy' if box in hm else 'unhealthy'
        match = (hm if status == 'healthy' else um)[box]
        result.append({'box': list(box), 'status': status, 'score': match['score'],
                       'label': status, 'evidence': match['evidence']})
    return sorted(result, key=lambda d: (d['box'][0], d['box'][1]))


class DashboardDetector:
    def __init__(self, config, detector=None):
        self.config = config
        model = config['model']
        self.engine = model.get('engine', 'grounding_dino')
        if self.engine == 'yolo':
            self.detector = detector if detector is not None else YOLOLeafDetector(
                weights=model['weights'], device=model.get('device', 'cuda'),
                imgsz=model.get('imgsz', 640), confidence=model.get('confidence', .25),
                iou=model.get('iou', .7), max_det=model.get('max_det', 100),
                precision=model.get('precision', 'fp32'))
        elif self.engine == 'grounding_dino':
            self.detector = detector if detector is not None else GroundingDetector(
                device=model['device'], precision=model['precision'],
                shortest_edge=model['shortest_edge'], longest_edge=model['longest_edge'])
        else:
            raise ValueError('Unknown dashboard detector engine.')

    def predict(self, frame):
        if self.engine == 'yolo':
            return self.detector.predict(frame.copy())
        started = time.perf_counter()
        cfg = self.config['classification']
        frozen = frame.copy()
        stages = {}
        for name in ('leaf', 'healthy', 'unhealthy'):
            stages[name] = self.detector.predict(
                frozen, prompt=cfg[name + '_prompt'], box_threshold=cfg[name + '_threshold'],
                text_threshold=cfg['text_threshold'])
        detections = positive_matches(
            stages['leaf']['detections'], stages['healthy']['detections'],
            stages['unhealthy']['detections'], cfg['healthy_terms'], cfg['unhealthy_terms'])
        return {'detections': detections, 'pipeline_ms': (time.perf_counter() - started) * 1000,
                'inference_ms': sum(s['inference_ms'] for s in stages.values()),
                'counts': {status: sum(d['status'] == status for d in detections)
                           for status in ('healthy', 'unhealthy')}}
