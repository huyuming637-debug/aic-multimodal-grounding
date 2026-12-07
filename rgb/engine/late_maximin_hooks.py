"""Optional RGB-only maximin shortcuts for the submitted outer pipeline.

This module changes neither auxiliary identity inference nor same-scene conflict
repair. A shortcut is accepted only after independently verifying the returned
free box against EVERY box in that comparison, using strict IoU > 0.5.
"""

import math
import types


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        result = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in result):
        return None
    return result if result[0] < result[2] and result[1] < result[3] else None


def _iou(a, b):
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def _checked_result(result, boxes):
    """Do not trust a cached or optimizer-reported compatibility score."""
    if not isinstance(result, dict) or result.get("accepted") is not True:
        return None
    witness = _box(result.get("bbox"))
    checked = [_box(value) for value in boxes]
    if witness is None or len(checked) < 2 or any(x is None for x in checked):
        return None
    scores = [_iou(witness, value) for value in checked]
    score = min(scores)
    if not score > 0.5:
        return None
    return {**result, "accepted": True, "bbox": witness, "min_iou": score,
            "ious": scores, "source_boxes": checked, "boxes": checked}


def _clone(function, replacements):
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    cloned = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


class _ComparisonFinished(BaseException):
    """Local control flow, deliberately not caught by legacy except Exception."""

    def __init__(self, result):
        super().__init__("comparison resolved geometrically")
        self.result = result


def install_late(original, geometry_fn, log_fn, aux_guard=None):
    """Install safe hooks in one imported original module, with no API calls.

    geometry_fn(boxes) returns a dict with accepted/bbox/min_iou. log_fn accepts
    (stage, row, result). aux_guard(query) should return true
    for queries requiring IR/Depth; all these shortcuts then stay disabled.
    The caller must also permit verified extent maximin boxes in the original
    create_outputs candidate-membership check (see installed metadata).
    """
    if getattr(original, "_maximin_late_installed", None) is not None:
        return original._maximin_late_installed

    def permitted(query):
        return not (aux_guard and aux_guard(str(query)))

    def attempt(stage, row, boxes):
        if not permitted(row.get("query", "")):
            return None
        checked_boxes = [_box(value) for value in boxes]
        if len(checked_boxes) < 2 or any(value is None for value in checked_boxes):
            return None
        try:
            proposed = geometry_fn(checked_boxes)
        except Exception:
            # An optional geometric optimization must not break the existing
            # model comparison when no usable optimizer result is available.
            return None
        result = _checked_result(proposed, checked_boxes)
        if result is not None:
            log_fn(stage, row, result)
        return result

    old_extent = original._verify_extent_one
    old_apply_extent = original.apply_extent_choice

    def extent_one(base, client, item, image_root, row):
        result = attempt("extent_verifier", row, [row["small"], row["large"]])
        if result is not None:
            return {"status": "success", "choice": None,
                    "signature": row["signature"], "attempts": [],
                    "route": "extent_maximin_compatible", "_maximin": result}
        return old_extent(base, client, item, image_root, row)

    def apply_extent(key, boxes, original_choice, original_route, plan, records):
        row, rec = plan.get(key), records.get(key, {})
        if (row and rec.get("status") == "success"
                and rec.get("signature") == row["signature"]
                and permitted(row.get("query", ""))):
            result = _checked_result(rec.get("_maximin"),
                                     [row["small"], row["large"]])
            if result is not None:
                return list(result["bbox"]), "extent_maximin_compatible"
        return old_apply_extent(key, boxes, original_choice, original_route,
                                plan, records)

    original._verify_extent_one = extent_one
    original.apply_extent_choice = apply_extent

    old_evidence = original._verify_evidence_one
    old_evidence_output = original.create_evidence_output

    def evidence_one(base, client, item, image_root, row):
        result = attempt("evidence_all_candidates", row,
                         [candidate["bbox"] for candidate in row["candidates"]])
        if result is not None:
            # kept_blind is an existing terminal checkpoint status. The explicit
            # _maximin field is consumed by the output adapter, not fake choice 1.
            return {"status": "kept_blind", "signature": row["signature"],
                    "first": None, "first_attempts": [], "_maximin": result,
                    "route": "evidence_maximin_compatible"}
        return old_evidence(base, client, item, image_root, row)

    def evidence_output(base, queries, baseline, plan, records, output_dir,
                        manual_audit=None):
        adjusted = {key: dict(value) for key, value in baseline.items()}
        geometry_changes = []
        geometry_keys = []
        for key, row in plan.items():
            rec = records.get(key, {})
            if (rec.get("signature") != row["signature"]
                    or rec.get("status") != "kept_blind"
                    or not permitted(row.get("query", ""))):
                continue
            result = _checked_result(rec.get("_maximin"),
                                     [c["bbox"] for c in row["candidates"]])
            if result is None:
                continue
            geometry_keys.append(key)
            adjusted[key]["bbox"] = list(result["bbox"])
            if list(result["bbox"]) != list(baseline[key]["bbox"]):
                geometry_changes.append({
                    "key": key, "query": row["query"],
                    "baseline": list(baseline[key]["bbox"]),
                    "new_bbox": list(result["bbox"]),
                    "baseline_route": row.get("baseline_route"),
                    "chosen_sources": ["geometric_maximin_all_candidates"],
                    "route": "evidence_maximin_compatible", "_maximin": result})
        # The unchanged original writer handles every non-geometric decision.
        final, summary = old_evidence_output(
            base, queries, adjusted, plan, records, output_dir, manual_audit)
        if not geometry_keys:
            return final, summary
        summary["geometry_skipped_comparisons"] = len(geometry_keys)
        summary["geometry_changed_vs_baseline"] = len(geometry_changes)
        summary["changed"] += len(geometry_changes)
        statuses = summary["status_counts"]
        statuses["kept_blind"] = statuses.get("kept_blind", 0) - len(geometry_keys)
        statuses["geometry_compatible"] = len(geometry_keys)
        if manual_audit:
            labels = base.read_json(manual_audit).get("answers", {})
            labelled = {key: _box(value.get("bbox")) for key, value in labels.items()
                        if key in queries and _box(value.get("bbox")) is not None}
            for threshold, suffix in ((.5, "0_5"), (.7, "0_7")):
                summary["manual_iou_" + suffix] = {
                    "baseline": sum(_iou(baseline[k]["bbox"], box) >= threshold
                                    for k, box in labelled.items()),
                    "evidence": sum(_iou(final[k]["bbox"], box) >= threshold
                                    for k, box in labelled.items())}
            summary["manual_rescued_0_7"] = sum(
                _iou(baseline[k]["bbox"], box) < .7 <= _iou(final[k]["bbox"], box)
                for k, box in labelled.items())
            summary["manual_damaged_0_7"] = sum(
                _iou(final[k]["bbox"], box) < .7 <= _iou(baseline[k]["bbox"], box)
                for k, box in labelled.items())
        folder = output_dir / "FINAL_EVIDENCE_CANDIDATE"
        audit_path = folder / "00_EVIDENCE_CHANGED_KEYS.json"
        changed = base.read_json(audit_path) if audit_path.is_file() else []
        base.atomic_write_json(audit_path, changed + geometry_changes)
        base.atomic_write_json(folder / "00_EVIDENCE_SUMMARY.json", summary)
        base.atomic_write_json(folder / "00_EVIDENCE_GEOMETRY_SKIPS.json", geometry_keys)
        # Original writer already wrote final JSON/ZIP from adjusted baseline.
        print(f"[evidence maximin] skipped={len(geometry_keys)} "
              f"changed={len(geometry_changes)} total_changed={summary['changed']}",
              flush=True)
        return final, summary

    original._verify_evidence_one = evidence_one
    original.create_evidence_output = evidence_output

    old_specialist = original._run_specialist_one
    old_select_specialist = original.select_specialist_override

    def specialist_one(base, client, item, image_root, row, budgets,
                       cached_first=None, legacy_v3=False):
        # Per-call cloned globals avoid monkeypatch races among worker threads.
        captured = {"first": cached_first, "first_attempts": []}
        prior_call = old_specialist.__globals__["_specialist_call"]
        prior_pair = old_specialist.__globals__["_specialist_pair_boxes"]
        prior_images = old_specialist.__globals__["_evidence_image_pair"]

        def capture_call(*args, **kwargs):
            answer = prior_call(*args, **kwargs)
            if not captured.get("first_seen"):
                captured.update(first=answer[0], first_attempts=answer[1],
                                first_seen=True)
            return answer

        def completed(result, stage):
            first = captured.get("first")
            direct = original._specialist_parse_box(
                first.get("bbox_2d")) if isinstance(first, dict) else None
            route = (f"pairwise_{row['task']}_maximin_compatible"
                     if not legacy_v3 and row["task"] in ("ordinal", "extent")
                     else "candidate_maximin_compatible")
            rec = {"status": "success", "stage": "complete", "route": route,
                   "signature": row["signature"], "task": row["task"],
                   "bbox": list(result["bbox"]), "_maximin": result,
                   "first": first, "first_attempts": captured["first_attempts"],
                   "second": None, "second_attempts": [],
                   "geometry_stage": stage}
            if direct is not None:
                rec["independent_iou"] = _iou(direct, result["bbox"])
            raise _ComparisonFinished(rec)

        def compare_pair(active_row, direct):
            pair = prior_pair(active_row, direct)
            result = attempt("specialist_pairwise", active_row,
                             [value for _, value in pair])
            if result is not None:
                completed(result, "specialist_pairwise")
            return pair

        def compare_candidates(active_base, image, active_row, order):
            boxes = [candidate["bbox"] for candidate in active_row["candidates"]]
            first = captured.get("first")
            direct = original._specialist_parse_box(
                first.get("bbox_2d")) if isinstance(first, dict) else None
            # Retain the independent proposal as a constraint too, rather than
            # ignoring it to make an easier-to-merge subset of candidates.
            if direct is not None:
                boxes.append(direct)
            result = attempt("specialist_all_candidates_and_independent",
                             active_row, boxes)
            if result is not None:
                completed(result, "specialist_all_candidates_and_independent")
            return prior_images(active_base, image, active_row, order)

        local = _clone(old_specialist, {
            "_specialist_call": capture_call,
            "_specialist_pair_boxes": compare_pair,
            "_evidence_image_pair": compare_candidates})
        try:
            rec = local(base, client, item, image_root, row, budgets,
                        cached_first, legacy_v3)
        except _ComparisonFinished as finished:
            return finished.result
        # Original >=0.90 agreement is already a no-comparison terminal path.
        # It can still emit the new compatible box instead of hard-picking one.
        if (not legacy_v3 and row["task"] in ("ordinal", "extent")
                and rec.get("status") == "success"
                and rec.get("route") == "pairwise_agree_keep_baseline"):
            direct = original._specialist_parse_box((rec.get("first") or {}).get("bbox_2d"))
            if direct is not None:
                result = attempt("specialist_pairwise_agreement", row,
                                 [row["baseline"], direct])
                if result is not None:
                    rec.update(bbox=list(result["bbox"]), _maximin=result,
                               route=f"pairwise_{row['task']}_maximin_compatible",
                               independent_iou=_iou(direct, result["bbox"]))
        return rec

    def select_specialist(row, rec, baseline, policy):
        if rec.get("_maximin") is not None:
            # Reconstruct constraints from the CURRENT row and independent
            # observation. A cached record's self-reported source_boxes cannot
            # establish that it covers this comparison: a stale or incomplete
            # list could omit the only disagreeing candidate.
            if (rec.get("status") != "success"
                    or rec.get("signature") != row.get("signature")
                    or not permitted(row.get("query", ""))):
                return False, "invalid_or_ineligible_maximin_record"
            first = rec.get("first")
            direct = original._specialist_parse_box(
                first.get("bbox_2d")) if isinstance(first, dict) else None
            stage = rec.get("geometry_stage")
            if (stage == "specialist_pairwise" or (
                    stage is None and row.get("task") in ("ordinal", "extent")
                    and str(rec.get("route", "")).startswith(
                        f"pairwise_{row['task']}_maximin_compatible"))):
                expected_boxes = [row.get("baseline"), direct]
            elif stage == "specialist_all_candidates_and_independent":
                expected_boxes = [candidate.get("bbox")
                                  for candidate in row.get("candidates", [])]
                if direct is not None:
                    expected_boxes.append(direct)
            else:
                return False, "unknown_maximin_comparison_stage"
            result = _checked_result(rec["_maximin"], expected_boxes)
            if result is None or _box(rec.get("bbox")) != result["bbox"]:
                # Do not let an invalid shortcut fall through to the original
                # permissive identity policy and accidentally become accepted.
                return False, "maximin_not_compatible_with_current_comparison"
            if list(baseline) == result["bbox"]:
                return False, "unchanged"
            return True, "all_compared_boxes_maximin_compatible"
        return old_select_specialist(row, rec, baseline, policy)

    original._run_specialist_one = specialist_one
    original.select_specialist_override = select_specialist

    old_post_extent = original._post_extent_one

    def post_extent_one(base, client, row, item, image_root, budgets):
        result = attempt("post_extent", row,
                         [row["pair"]["small"], row["pair"]["large"]])
        if result is not None:
            return {"status": "success", "choice": None,
                    "bbox": list(result["bbox"]),
                    "route": "extent_maximin_compatible", "attempts": [],
                    "reason": "one box is compatible with both compared extents",
                    "_maximin": result}
        return old_post_extent(base, client, row, item, image_root, budgets)

    original._post_extent_one = post_extent_one
    installed = {"hooks": ["extent_verifier", "apply_extent_choice", "evidence",
                            "evidence_output", "specialist_pairwise",
                            "specialist_full_candidate_comparison", "post_extent"],
                 "not_modified": ["IR_identity", "Depth_numeric_comparison",
                                  "cross_query_conflict_text", "cross_query_conflict_visual"],
                 "extent_create_outputs_membership_patch_required": True}
    original._maximin_late_installed = installed
    return installed
