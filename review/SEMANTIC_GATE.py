"""Deterministic consistency checks for guarded visual review."""

import math
import re


ORDINALS = (
    'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth '
    'thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'
).split()
LEADING_ORDINAL = re.compile(
    r'^(?:the\s+)?(' + '|'.join(ORDINALS) + r'|\d+(?:st|nd|rd|th))\b', re.I
)
SIDE_PREFIX = re.compile(r'^(?:the\s+)?(leftmost|rightmost)\b', re.I)
ORDER_DIRECTION = re.compile(
    r'\bfrom\s+(?:the\s+)?(left|right)(?:\s+(?:to|towards?)\s+(?:the\s+)?(left|right))?\b',
    re.I,
)


def ordinal_spec(query):
    """Read horizontal rank from the task text, independently of the model's guess."""
    query = query.strip().lower()
    extremum = SIDE_PREFIX.match(query)
    if extremum:
        return 1, extremum[1] == 'rightmost'
    leading = LEADING_ORDINAL.match(query)
    directions = ORDER_DIRECTION.findall(query)
    if not leading or len(directions) != 1:
        return None
    start, end = directions[0]
    if start == end:
        return None
    word = leading[1]
    rank = ORDINALS.index(word) + 1 if word in ORDINALS else int(word[:-2])
    return (rank, start == 'right') if 1 <= rank <= 40 else None


def reject(reason, kind='none'):
    return {'accepted': False, 'reason': reason, 'kind': kind}


def accept(kind, **audit):
    return {'accepted': True, 'reason': 'evidence_consistent', 'kind': kind, **audit}


def valid_box(value, limit=1000):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in value)
        and 0 <= value[0] < value[2] <= limit
        and 0 <= value[1] < value[3] <= limit
    )


def normalized(value):
    return tuple(v * 1000 for v in value)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    i = overlap(a, b)
    return i / (area(a) + area(b) - i)


def contained(inner, outer):
    excess = (
        outer[0] - inner[0], outer[1] - inner[1],
        inner[2] - outer[2], inner[3] - outer[3],
    )
    # Independently drawn candidates can differ a few points on a perpendicular edge.
    return max(excess) <= 6 and overlap(inner, outer) >= .92 * area(inner)


def extent_gate(evidence, original, selected, region):
    state = evidence.get('current')
    if state not in ('incomplete', 'overbroad') or evidence.get('same_entity') is not True:
        return reject('same_entity_or_extent_error_unconfirmed', 'extent')
    inner, outer = (original, selected) if state == 'incomplete' else (selected, original)
    if not contained(inner, outer) or area(outer) <= area(inner):
        return reject('not_a_contained_same_entity_edit', 'extent')
    if overlap(region, outer) < .80 * area(region):
        return reject('extent_evidence_outside_changed_box', 'extent')
    if overlap(region, inner) > .50 * area(region):
        return reject('extent_evidence_not_in_added_or_removed_part', 'extent')
    moves = (inner[0]-outer[0], inner[1]-outer[1], outer[2]-inner[2], outer[3]-inner[3])
    unsupported_edge = any(
        movement > 2 and abs(region[edge] - outer[edge]) > max(4, .20 * movement)
        for edge, movement in enumerate(moves)
    )
    if unsupported_edge:
        return reject('extent_evidence_does_not_support_moved_edges', 'extent')
    return accept('extent')


def axis_midpoint(box):
    return (box[0] + box[2]) / 2


def ordinal_gate(spec, evidence, boxes, current_id, selected_id):
    rank, descending = spec
    members = evidence.get('members')
    if not isinstance(members, list) or not 1 <= len(members) <= 40:
        return reject('ordered_member_list_missing', 'instance')
    qualifying = []
    uncertain = []
    listed_candidates = {}
    for row in members:
        if not isinstance(row, dict) or not valid_box(row.get('bbox_2d')):
            return reject('invalid_member_box', 'instance')
        if row.get('qualifies') not in ('yes', 'no', 'uncertain'):
            return reject('invalid_member_state', 'instance')
        candidate = row.get('candidate_id')
        if candidate is not None:
            if not isinstance(candidate, str) or candidate not in boxes or candidate in listed_candidates:
                return reject('unknown_or_repeated_member_candidate', 'instance')
            if iou(boxes[candidate], row['bbox_2d']) < .50:
                return reject('member_coordinates_disagree_with_candidate', 'instance')
            listed_candidates[candidate] = row['qualifies']
        if row['qualifies'] == 'yes':
            qualifying.append(row)
        elif row['qualifies'] == 'uncertain':
            uncertain.append(row)
    if selected_id not in listed_candidates or listed_candidates[selected_id] != 'yes':
        return reject('selected_candidate_not_a_confirmed_member', 'instance')
    if current_id not in listed_candidates or listed_candidates[current_id] == 'uncertain':
        return reject('current_membership_not_resolved', 'instance')
    if len(qualifying) < rank:
        return reject('not_enough_confirmed_members', 'instance')
    ordered = sorted(qualifying, key=lambda row: axis_midpoint(row['bbox_2d']), reverse=descending)
    selected_row = ordered[rank-1]
    if selected_row['candidate_id'] != selected_id:
        return reject('selected_id_does_not_match_computed_rank', 'instance')
    focus = selected_row['bbox_2d']
    for index, row in enumerate(ordered[:rank]):
        for later in ordered[index+1:]:
            earlier_box, later_box = row['bbox_2d'], later['bbox_2d']
            if (abs(axis_midpoint(earlier_box) - axis_midpoint(later_box)) <= 2
                    or iou(earlier_box, later_box) >= .70):
                return reject('ambiguous_rank_or_duplicate_observation', 'instance')
    can_precede = any(
        row['bbox_2d'][2] >= focus[0] if descending else row['bbox_2d'][0] <= focus[2]
        for row in uncertain
    )
    if can_precede:
        return reject('uncertain_member_can_change_rank', 'instance')
    return accept('instance', rank=rank, axis='x', descending=descending,
                  ordered_candidate_ids=[row.get('candidate_id') for row in ordered])


def gate_decision(task, candidates, body):
    """Adopt only an existing box whose structured claim survives geometry and rank checks."""
    if body.get('decision') == 'keep':
        return {'accepted': True, 'reason': 'model_kept_current', 'kind': 'none'}
    if body.get('decision') != 'switch':
        return reject('only_existing_candidates_allowed')
    evidence = body.get('evidence')
    if not isinstance(evidence, dict):
        return reject('structured_evidence_missing')
    kind = evidence.get('kind')
    if kind not in ('extent', 'instance'):
        return reject('unknown_evidence_kind')
    required_arm = task.get('retry_arm')
    if required_arm in ('extent', 'switch') and kind != ('extent' if required_arm == 'extent' else 'instance'):
        return reject('evidence_kind_does_not_match_arm', kind)
    if body.get('uncertainty') or evidence.get('selected') != 'satisfies':
        return reject('unresolved_decisive_condition', kind)
    selected_id = body.get('candidate_id')
    if not isinstance(selected_id, str):
        return reject('missing_selected_candidate_id', kind)
    indexed = {row['id']: row['bbox'] for row in candidates}
    current = task.get('current_bbox')
    if not valid_box(current, 1) or not valid_box(indexed.get(selected_id), 1):
        return reject('candidate_geometry_invalid', kind)
    boxes = {key: normalized(box) for key, box in indexed.items() if valid_box(box, 1)}
    original = normalized(current)
    selected = boxes[selected_id]
    if original == selected:
        return reject('already_current', kind)
    current_ids = [key for key, box in boxes.items() if box == original]
    if len(current_ids) != 1:
        return reject('current_candidate_binding_missing', kind)
    region = evidence.get('region_2d')
    if not valid_box(region):
        return reject('invalid_evidence_region', kind)
    if kind == 'extent':
        return extent_gate(evidence, original, selected, region)
    if evidence.get('same_entity') is not False or evidence.get('current') != 'fails':
        return reject('current_failure_or_new_instance_unconfirmed', kind)
    if overlap(region, selected) < .80 * area(region):
        return reject('selected_candidate_does_not_cover_evidence', kind)
    if overlap(region, original) > .50 * area(region):
        return reject('evidence_does_not_distinguish_instances', kind)
    spec = ordinal_spec(task.get('query', ''))
    if spec:
        return ordinal_gate(spec, evidence, boxes, current_ids[0], selected_id)
    if ('ordinal_disagreement' in task.get('check_tags', ())
            or task.get('selection_features', {}).get('semantic_task') == 'ordinal'):
        return reject('query_rank_or_direction_not_supported', kind)
    return accept('instance')
