
"""Deterministic selector for freshly generated 10/11/41/80 and cached IR.

No inference, training, historical submission reads, or key-specific overrides.
The full inference pipeline lives in the bundled V8 source.
"""

from __future__ import annotations

import math
import re
from typing import Any


IR_RE = re.compile(
    r"\b(?:thermal|infrared|heat|heated|warmer|warmest|cooler|colder|"
    r"hottest|coldest|radiating heat|emits heat)\b", re.I,
)
REGION_HEAD_RE = re.compile(
    r"^(?:the|a|an)?\s*(?:(?:warmest|hottest|coldest|coolest|warmer|"
    r"highest|lowest|thermal|infrared|heat|strongest)\s+){0,5}"
    r"(?:region|area|spot|hotspot|thermal signature|heat signature)\b", re.I,
)
PART_NOUN_RE = re.compile(
    r"\b(?:hand|foot|feet|leg|arm|paw|ear|eye|beak|wing|tail|hump|"
    r"feather|feathers|fur|head|trunk|license plate|number plate|mirror|"
    r"wheel|door handle)\b", re.I,
)
TEXT_HEAD_RE = re.compile(
    r"^(?:the|a|an)?\s*(?:\w+\s+){0,4}"
    r"(?:text|word|letter|character|symbol|logo|number)\b", re.I,
)
ORDINAL_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b", re.I,
)


def valid_box(value: Any) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 4
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in value)
            and 0 <= value[0] < value[2] <= 1
            and 0 <= value[1] < value[3] <= 1)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / max(area(a) + area(b) - inter, 1e-12)


def covered_fraction(inner, outer):
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / max(area(inner), 1e-12)


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def target_is_part(query: str) -> bool:
    target_phrase = re.split(
        r"\b(?:of|with|which|that|on|in|under|behind|near|whose)\b",
        query.lower(), maxsplit=1,
    )[0]
    return bool(PART_NOUN_RE.search(target_phrase))


def count_direction(query: str) -> str | None:
    q = query.lower()
    if re.search(r"\b(?:from\s+)?left\s+to\s+right\b|\bfrom\s+the\s+left\b", q):
        return "left"
    if re.search(r"\b(?:from\s+)?right\s+to\s+left\b|\bfrom\s+the\s+right\b", q):
        return "right"
    if re.search(r"\b(?:from\s+)?bottom\s+to\s+top\b", q):
        return "bottom"
    if re.search(r"\b(?:from\s+)?top\s+to\s+bottom\b", q):
        return "top"
    return None


def nearer_count_start(a, b, direction):
    ax, ay = center(a)
    bx, by = center(b)
    return {"left": ax < bx, "right": ax > bx,
            "bottom": ay > by, "top": ay < by}[direction]


def same_instance_scope(a, b):
    small, large = (a, b) if area(a) <= area(b) else (b, a)
    return iou(a, b) >= .5 or covered_fraction(small, large) >= .8


def agreeing_10_11_support(boxes, candidate):
    return (iou(boxes["10"], boxes["11"]) >= .7
            and iou(boxes["10"], candidate) >= .7)


def ir_entity_match(ir_box, rgb_box):
    return max(iou(ir_box, rgb_box), .8 * covered_fraction(ir_box, rgb_box))


def choose(query: str, boxes: dict[str, list[float]], ir_record: Any,
           *, semantic_part_scope: bool) -> tuple[list[float], str]:
    """Return one existing box and a route; 41/80 are primary RGB outputs."""
    if set(boxes) != {"10", "11", "41", "80"} or any(
        not valid_box(box) for box in boxes.values()
    ):
        raise ValueError("Expected four valid normalized RGB boxes")
    b10, b11, b41, b80 = (boxes[name] for name in ("10", "11", "41", "80"))
    ir_box = (ir_record.get("bbox") if isinstance(ir_record, dict)
              and ir_record.get("status") == "success" else None)
    part = target_is_part(query)
    text = bool(TEXT_HEAD_RE.search(query))

    if IR_RE.search(query):
        if not valid_box(ir_box):
            return b80, "ir_missing_keep_80"
        if REGION_HEAD_RE.search(query):
            return list(ir_box), "ir_direct_region"
        # An IR hotspot can identify an entity, but the final answer must
        # retain its complete RGB object/part geometry.
        scores = {name: ir_entity_match(ir_box, box) for name, box in boxes.items()}
        winner = max(scores, key=scores.get)
        if scores[winner] >= .6 and scores[winner] >= scores["80"] + .15:
            return boxes[winner], f"ir_identity_rgb_{winner}"
        return b80, "ir_no_decisive_rgb_match_keep_80"

    direction = count_direction(query)
    if direction and ORDINAL_RE.search(query):
        if (iou(b10, b11) >= .7 and iou(b41, b80) >= .7
                and iou(b10, b80) < .5):
            if nearer_count_start(b10, b80, direction):
                return b10, "ordinal_count_start_10_11"
            return b80, "ordinal_count_start_41_80"
        if not same_instance_scope(b41, b80):
            return b80, "ordinal_unresolved_keep_80"

    if same_instance_scope(b41, b80):
        small, large = (b41, b80) if area(b41) <= area(b80) else (b80, b41)
        if part and not text and area(small) <= .4 * area(large):
            if agreeing_10_11_support(boxes, small):
                return small, "part_small_supported_10_11"
            if semantic_part_scope:
                return small, "part_small_semantic_only"
        return large, "same_target_complete_extent"

    small, large = (b41, b80) if area(b41) <= area(b80) else (b80, b41)
    if (part and not text and area(small) <= .4 * area(large)
            and covered_fraction(small, large) >= .6):
        if agreeing_10_11_support(boxes, small):
            return small, "part_vs_parent_supported_10_11"
        if semantic_part_scope:
            return small, "part_vs_parent_semantic_only"
    return b80, "unresolved_keep_80"
