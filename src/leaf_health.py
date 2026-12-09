"""Conservative geometric association for two independent Grounding DINO passes.

An abnormal match is experimental evidence, never a verified disease diagnosis.
Unmatched leaves remain neutral. There is no cutoff based on image size, so a
close-up leaf can fill the image. Coordinates must refer to the same frame.
"""
from __future__ import annotations

import math

DUPLICATE_IOU = .85
MATCH_IOU = .50
MIN_COVERAGE = .60
MAX_AREA_RATIO = 2.0
AMBIGUITY_MARGIN = .10


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _overlap(first, second):
    intersection = (max(0., min(first[2], second[2]) - max(first[0], second[0]))
                    * max(0., min(first[3], second[3]) - max(first[1], second[1])))
    a, b = _area(first), _area(second)
    return {'iou': intersection / (a + b - intersection),
            'leaf_coverage': intersection / a, 'abnormal_coverage': intersection / b,
            'area_ratio': b / a}


def _deduplicate(detections):
    valid, rejected = [], []
    for index, detection in enumerate(detections):
        box, score = detection.get('box'), detection.get('score')
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                or box[2] <= box[0] or box[3] <= box[1]
                or not isinstance(score, (int, float)) or not math.isfinite(score)):
            rejected.append({'raw_indices': [index], 'detection': detection, 'reason': 'invalid_box_or_score'})
            continue
        valid.append({'raw_indices': [index], 'detection': detection})
    groups = []
    for candidate in sorted(valid, key=lambda item: -item['detection']['score']):
        duplicate = next((group for group in groups
                          if _overlap(group['detection']['box'], candidate['detection']['box'])['iou'] >= DUPLICATE_IOU), None)
        if duplicate is None:
            groups.append(candidate)
        else:
            duplicate['raw_indices'].extend(candidate['raw_indices'])
    for group in groups:
        group['raw_indices'].sort()
    return sorted(groups, key=lambda item: item['raw_indices'][0]), rejected


def _cluster_members(box, leaves):
    """Find >=3 mostly contained, much smaller, spatially distinct leaf boxes."""
    members = []
    for index, leaf in enumerate(leaves):
        smaller = leaf['detection']['box']
        overlap = _overlap(smaller, box)
        if overlap['leaf_coverage'] < .90 or _area(smaller) > .35 * _area(box):
            continue
        if any(_overlap(smaller, leaves[other]['detection']['box'])['iou'] > .30 for other in members):
            continue
        members.append(index)
    return members if len(members) >= 3 else []


def fuse_leaf_health(leaf_detections, abnormal_detections):
    """Associate one abnormal box with at most one comparable leaf box.

    Matching requires IoU >= .50, >= .60 coverage of each box, and area ratio
    between .5 and 2.0. Near-tied matches to multiple leaves are left unconfirmed.
    Near-identical boxes (IoU >= .85) keep the strongest score with all source
    indices recorded. Boxes containing three distinct, much smaller leaves are
    excluded as clusters. Every unmatched abnormal group retains its evidence.
    """
    leaves, invalid_leaves = _deduplicate(leaf_detections)
    abnormal, invalid_abnormal = _deduplicate(abnormal_detections)
    excluded_leaves = []
    usable = []
    for leaf in leaves:
        members = _cluster_members(leaf['detection']['box'], leaves)
        if members:
            excluded_leaves.append(dict(leaf, reason='leaf_cluster',
                                         contained_leaf_raw_indices=[leaves[i]['raw_indices'] for i in members]))
        else:
            usable.append(leaf)
    unconfirmed = list(invalid_abnormal)
    candidates = []
    for group in abnormal:
        members = _cluster_members(group['detection']['box'], usable)
        if members:
            unconfirmed.append(dict(group, reason='abnormal_cluster',
                                    contained_leaf_raw_indices=[usable[i]['raw_indices'] for i in members]))
            continue
        matches = []
        for index, leaf in enumerate(usable):
            geometry = _overlap(leaf['detection']['box'], group['detection']['box'])
            if (geometry['iou'] >= MATCH_IOU and geometry['leaf_coverage'] >= MIN_COVERAGE
                    and geometry['abnormal_coverage'] >= MIN_COVERAGE
                    and 1 / MAX_AREA_RATIO <= geometry['area_ratio'] <= MAX_AREA_RATIO):
                matches.append((index, geometry))
        matches.sort(key=lambda item: -item[1]['iou'])
        if not matches:
            unconfirmed.append(dict(group, reason='no_comparable_leaf_match'))
        elif len(matches) > 1 and matches[0][1]['iou'] - matches[1][1]['iou'] < AMBIGUITY_MARGIN:
            unconfirmed.append(dict(group, reason='ambiguous_leaf_match',
                                    candidate_leaf_raw_indices=[usable[i]['raw_indices'] for i, _ in matches]))
        else:
            index, geometry = matches[0]
            candidates.append((index, geometry, group))
    associated = {}
    for index, geometry, group in sorted(candidates, key=lambda item: (-item[1]['iou'], -item[2]['detection']['score'])):
        if index in associated:
            unconfirmed.append(dict(group, reason='leaf_already_matched'))
        else:
            associated[index] = (geometry, group)
    detections = []
    for index, leaf in enumerate(usable):
        match = associated.get(index)
        geometry, abnormal_group = match if match else (None, None)
        detections.append({'box': list(leaf['detection']['box']),
                           'label': 'Unhealthy (experimental)' if match else 'Leaf',
                           'status': 'unhealthy' if match else 'leaf',
                           'score': abnormal_group['detection']['score'] if match else leaf['detection']['score'],
                           'evidence': {'leaf': leaf, 'abnormal': abnormal_group,
                                        'association': geometry,
                                        'reason': 'matched_abnormal' if match else 'no_matching_abnormal'}})
    counts = {'leaves': len(detections), 'unhealthy': len(associated),
              'unconfirmed_abnormal': len(unconfirmed),
              'suppressed_leaf_duplicates': sum(len(g['raw_indices']) - 1 for g in leaves),
              'suppressed_abnormal_duplicates': sum(len(g['raw_indices']) - 1 for g in abnormal),
              'excluded_leaf_clusters': len(excluded_leaves)}
    audit = {'parameters': {'duplicate_iou': DUPLICATE_IOU, 'match_iou': MATCH_IOU,
                            'min_box_coverage': MIN_COVERAGE, 'max_area_ratio': MAX_AREA_RATIO,
                            'ambiguity_iou_margin': AMBIGUITY_MARGIN,
                            'cluster_min_leaves': 3, 'cluster_max_leaf_area_fraction': .35,
                            'cluster_min_leaf_coverage': .90, 'cluster_max_pairwise_iou': .30},
             'leaf_groups': leaves, 'abnormal_groups': abnormal,
             'excluded_leaf_clusters': excluded_leaves, 'invalid_leaves': invalid_leaves,
             'unconfirmed_abnormal': unconfirmed, 'counts': counts}
    return {'detections': detections, 'unconfirmed_abnormal': unconfirmed,
            'counts': counts, 'audit': audit}
