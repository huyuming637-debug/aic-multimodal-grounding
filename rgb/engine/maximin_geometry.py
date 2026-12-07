"""Deterministic, image-independent maximin-IoU rectangle search.

The returned rectangle is synthesized from the supplied rectangles; there is no
query-ID, label, model call, or ground-truth input.  Multi-start coordinate
optimization is numerical, not a proof of the global four-dimensional optimum.
Acceptance is nevertheless a directly checked geometric witness: the actual
returned rectangle must have IoU > threshold + acceptance_epsilon with EVERY
supplied rectangle.  Failure to find a witness never authorizes an early exit.

Only Python's standard library is required. Coordinates use the supplied bounds
(normalized [0, 1] by default). Rectangles may extend outside those bounds, but
the synthesized output cannot. Input order does not affect the result.
"""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence


METHOD = "deterministic_multistart_coordinate_maximin_v1"


def valid_box(box: Sequence[float]) -> bool:
    """True only for a finite, positive-area xyxy rectangle."""
    try:
        return (len(box) == 4 and all(math.isfinite(float(v)) for v in box)
                and float(box[0]) < float(box[2])
                and float(box[1]) < float(box[3]))
    except (TypeError, ValueError, OverflowError):
        return False


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact floating-point intersection-over-union, with invalid input -> 0."""
    if not valid_box(a) or not valid_box(b):
        return 0.0
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0.0 and math.isfinite(union) else 0.0


def _iou_fast(a: tuple, b: tuple, b_area: float) -> float:
    intersection = (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                    * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))
    area = (a[2] - a[0]) * (a[3] - a[1])
    union = area + b_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _objective(box: tuple, references: tuple, areas: tuple) -> float:
    return min(_iou_fast(box, other, area)
               for other, area in zip(references, areas))


def _clip_box(box: Sequence[float]) -> tuple | None:
    clipped = tuple(min(1.0, max(0.0, float(v))) for v in box)
    return clipped if valid_box(clipped) else None


def _linear_constraint(interval: tuple, coefficient: float,
                       constant: float) -> tuple | None:
    """Intersect [low, high] with coefficient * x + constant >= 0."""
    low, high = interval
    if coefficient > 0.0:
        low = max(low, -constant / coefficient)
    elif coefficient < 0.0:
        high = min(high, -constant / coefficient)
    elif constant < 0.0:
        return None
    return (low, high) if low <= high else None


def _coordinate_interval(box: tuple, axis: int, target: float,
                         references: tuple, areas: tuple,
                         envelope: tuple) -> tuple | None:
    """All values of one edge that attain the specified min-IoU target.

    With the other three edges fixed, each IoU >= target condition reduces to
    two linear inequalities. Their intersection is an interval. Thus this
    one-coordinate feasibility calculation is exact up to floating arithmetic;
    the outer multi-coordinate search remains a numerical local optimization.
    """
    horizontal = axis in (0, 2)
    start, stop = (0, 2) if horizontal else (1, 3)
    cross_start, cross_stop = (1, 3) if horizontal else (0, 2)
    move_start = axis == start
    cross_length = box[cross_stop] - box[cross_start]
    span = envelope[stop] - envelope[start]
    minimum_gap = max(span * 1e-13, math.ulp(span))
    if move_start:
        low, high = envelope[start], box[stop] - minimum_gap
    else:
        low, high = box[start] + minimum_gap, envelope[stop]
    if low > high:
        return None
    if target <= 0.0:
        return low, high
    fraction = target / (1.0 + target)
    interval = low, high
    for ref, ref_area in zip(references, areas):
        cross_overlap = max(
            0.0, min(box[cross_stop], ref[cross_stop])
            - max(box[cross_start], ref[cross_start]))
        if cross_overlap <= 0.0:
            return None
        if move_start:
            end = min(box[stop], ref[stop])
            common = fraction * (cross_length * box[stop] + ref_area)
            constraints = (
                (fraction * cross_length,
                 cross_overlap * (end - ref[start]) - common),
                (fraction * cross_length - cross_overlap,
                 cross_overlap * end - common),
            )
        else:
            begin = max(box[start], ref[start])
            common = fraction * (ref_area - cross_length * box[start])
            constraints = (
                (-fraction * cross_length,
                 cross_overlap * (ref[stop] - begin) - common),
                (cross_overlap - fraction * cross_length,
                 -cross_overlap * begin - common),
            )
        for coefficient, constant in constraints:
            interval = _linear_constraint(interval, coefficient, constant)
            if interval is None:
                return None
    return interval


def _polish(seed: tuple, references: tuple, areas: tuple, envelope: tuple,
            max_cycles: int, binary_steps: int) -> tuple:
    current = seed
    score = _objective(current, references, areas)
    # Alternate the direction so that no particular edge is always privileged.
    for cycle in range(max_cycles):
        old_score = score
        axes = (0, 1, 2, 3) if cycle % 2 == 0 else (3, 2, 1, 0)
        for axis in axes:
            low, high = max(0.0, score - 1e-12), 1.0
            witness = None
            for _ in range(binary_steps):
                trial = (low + high) / 2.0
                interval = _coordinate_interval(
                    current, axis, trial, references, areas, envelope)
                if interval is None:
                    high = trial
                else:
                    low, witness = trial, interval
            if witness is None:
                continue
            candidate = list(current)
            candidate[axis] = (witness[0] + witness[1]) / 2.0
            candidate = tuple(candidate)
            candidate_score = _objective(candidate, references, areas)
            if candidate_score > score + 1e-12:
                current, score = candidate, candidate_score
        if score - old_score < 1e-9:
            break
    return current


def _seeds(references: tuple) -> set:
    count = len(references)
    seeds = set(references)
    seeds.add(tuple(sum(box[edge] for box in references) / count
                    for edge in range(4)))
    seeds.add(tuple(statistics.median(box[edge] for box in references)
                    for edge in range(4)))
    union = (min(b[0] for b in references), min(b[1] for b in references),
             max(b[2] for b in references), max(b[3] for b in references))
    intersection = (max(b[0] for b in references), max(b[1] for b in references),
                    min(b[2] for b in references), min(b[3] for b in references))
    seeds.add(union)
    if valid_box(intersection):
        seeds.add(intersection)
    # A center with geometric mean width/height finds the important nested-box
    # compromise that an arithmetic average or an existing medoid can miss.
    center_x = sum((b[0] + b[2]) / 2.0 for b in references) / count
    center_y = sum((b[1] + b[3]) / 2.0 for b in references) / count
    width = math.exp(sum(math.log(b[2] - b[0]) for b in references) / count)
    height = math.exp(sum(math.log(b[3] - b[1]) for b in references) / count)
    seeds.add((center_x - width / 2, center_y - height / 2,
               center_x + width / 2, center_y + height / 2))
    # All pairs contribute synthesized midpoints, including under asymmetric
    # or repeated support. No weighting by the order of the input is used.
    for index, left in enumerate(references):
        for right in references[index + 1:]:
            seeds.add(tuple((a + b) / 2.0 for a, b in zip(left, right)))
    # Mix opposite boundaries from different candidates. Cap the Cartesian
    # product for unusually large sets, rather than allowing explosive runtime.
    if count <= 4:
        for left in references:
            for right in references:
                seeds.add((left[0], left[1], right[2], right[3]))
    return {clipped for seed in seeds
            if (clipped := _clip_box(seed)) is not None}


def find_maximin_box(
    boxes: Iterable[Sequence[float]],
    threshold: float = 0.5,
    bounds: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    *,
    acceptance_epsilon: float = 1e-9,
    max_starts: int = 4,
    max_cycles: int = 7,
    binary_steps: int = 27,
) -> dict:
    """Return a synthesized maximin search result and a checked acceptance flag.

    ``accepted`` is the ONLY early-exit authorization; callers must not infer
    acceptance from successful optimization, pairwise overlap, or a rounded
    printed IoU. ``min_iou`` is recomputed against *every* original input box.
    Rejected/invalid input sets return accepted=False; no boxes are silently
    removed to make a witness pass. Duplicate boxes are retained in input_ious
    but deduplicated for the permutation-invariant optimization objective.
    """
    result = {"accepted": False, "bbox": None, "min_iou": 0.0,
              "input_ious": [], "threshold": threshold,
              "acceptance_epsilon": acceptance_epsilon,
              "objective": "maximize_min_iou_all_inputs",
              "method": METHOD, "global_optimum_proven": False}
    try:
        originals = tuple(tuple(float(v) for v in box) for box in boxes)
        domain = tuple(float(v) for v in bounds)
        if not originals or not valid_box(domain):
            result["reason"] = "empty_inputs_or_invalid_bounds"
            return result
        if any(not valid_box(box) for box in originals):
            result["reason"] = "invalid_input_box"
            return result
        if (not math.isfinite(threshold) or not 0.0 <= threshold < 1.0
                or not math.isfinite(acceptance_epsilon)
                or acceptance_epsilon < 0.0):
            result["reason"] = "invalid_threshold_or_epsilon"
            return result
        span_x, span_y = domain[2] - domain[0], domain[3] - domain[1]
        transformed = tuple(
            ((b[0] - domain[0]) / span_x, (b[1] - domain[1]) / span_y,
             (b[2] - domain[0]) / span_x, (b[3] - domain[1]) / span_y)
            for b in originals)
        if any(not valid_box(box) for box in transformed):
            result["reason"] = "nonfinite_normalized_geometry"
            return result
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        result["reason"] = "unreadable_input_geometry"
        return result

    references = tuple(sorted(set(transformed)))
    areas = tuple((b[2] - b[0]) * (b[3] - b[1]) for b in references)
    envelope = _clip_box((min(b[0] for b in references),
                          min(b[1] for b in references),
                          max(b[2] for b in references),
                          max(b[3] for b in references)))
    if envelope is None or any(area <= 0.0 or not math.isfinite(area) for area in areas):
        result["reason"] = "no_visible_positive_area_geometry"
        return result

    seeds = _seeds(references)
    if not seeds:
        result["reason"] = "no_valid_candidate_seed"
        return result
    ranked = sorted(seeds, key=lambda b: (-_objective(b, references, areas), b))
    best = ranked[0]
    best_score = _objective(best, references, areas)
    evaluated_starts = 0
    if best_score < 1.0 - 1e-12:
        for seed in ranked[:max(1, int(max_starts))]:
            candidate = _polish(seed, references, areas, envelope,
                                max(1, int(max_cycles)), max(8, int(binary_steps)))
            candidate_score = _objective(candidate, references, areas)
            evaluated_starts += 1
            if (candidate_score > best_score + 1e-12
                    or (abs(candidate_score - best_score) <= 1e-12 and candidate < best)):
                best, best_score = candidate, candidate_score

    output = (domain[0] + best[0] * span_x, domain[1] + best[1] * span_y,
              domain[0] + best[2] * span_x, domain[1] + best[3] * span_y)
    # Recheck AFTER conversion back into caller coordinates. Round-trip precision
    # must not make a formerly valid floating-point witness invalid or accepted.
    actual_ious = [iou(output, original) for original in originals]
    actual_min = min(actual_ious)
    within_bounds = (domain[0] <= output[0] < output[2] <= domain[2]
                     and domain[1] <= output[1] < output[3] <= domain[3])
    accepted = (valid_box(output) and within_bounds
                and actual_min > threshold + acceptance_epsilon)
    result.update(bbox=list(output), min_iou=actual_min, input_ious=actual_ious,
                  accepted=bool(accepted), input_count=len(originals),
                  distinct_input_count=len(references), evaluated_starts=evaluated_starts,
                  reason="strict_witness_pass" if accepted else "no_strict_witness_found")
    return result

