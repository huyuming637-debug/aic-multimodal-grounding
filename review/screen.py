import re
from SEMANTIC_GATE import area, iou, normalized, ordinal_spec, overlap, valid_box

GROUP_QUERY = re.compile(
    r"^(?:(?:a|the)\s+)?(?:two|three|four|all|both|row\s+of|pair\s+of|group\s+of|"
    r"whole|entire)\b|\b(?:shoes|sneakers|footwear|gloves)\b", re.I
)
CONCRETE_RELATION = re.compile(
    r"\b(?:closest\s+to|farthest\s+from|furthest\s+from|nearest\s+to|"
    r"held\s+(?:by|in)|(?:worn|carried)\s+by|"
    r"(?:standing|sitting)\s+on|(?:mounted|attached|fixed)\s+(?:on|to)|"
    r"(?:obscured|occluded)\s+by)\b",
    re.I,
)
CAMERA_DISTANCE = re.compile(
    r"\b(?:closest\s+to|farthest\s+from|furthest\s+from|nearest\s+to)"
    r"\s+(?:the\s+)?(?:camera|lens)\b", re.I
)


def is_size_alternative(current, candidate):
    smaller = min(area(current), area(candidate))
    larger = max(area(current), area(candidate))
    return (
        iou(current, candidate) >= .40
        and overlap(current, candidate) >= .80 * smaller
        and larger >= 1.12 * smaller
    )


def select(task):
    if not (
        task["input_ready"]
        and task["current_stage"] == "v32_conflict"
        and task["required_modalities"] == ["visible"]
        and valid_box(task["current_bbox"], 1)
    ):
        return None

    query = task["query"]
    current = normalized(task["current_bbox"])
    candidates = [
        (row["id"], normalized(row["bbox"]))
        for row in task["candidates"]
        if valid_box(row.get("bbox"), 1)
    ]
    far = [key for key, box in candidates if iou(current, box) < .50]
    near = [key for key, box in candidates if is_size_alternative(current, box)]
    order = ordinal_spec(query)
    semantic = task["selection_features"]["semantic_task"]
    tags = task["check_tags"]

    if order:
        rank, descending = order
        return (
            "switch", "ordinal", "explicit_horizontal_order_with_different_candidate", far,
            {"rank": rank, "axis": "x", "descending": descending},
        ) if far else None
    if semantic == "ordinal" or "ordinal_disagreement" in tags:
        return None
    if near and (GROUP_QUERY.search(query) or semantic == "plural" or "extent_part" in tags):
        return "extent", "extent", "extent_or_member_scope_with_size_alternative", near, None
    if far and CONCRETE_RELATION.search(query) and not CAMERA_DISTANCE.search(query):
        return "switch", "relation", "concrete_visual_relation_with_different_candidate", far, None
    return None


