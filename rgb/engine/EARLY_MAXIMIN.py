"""Same-query RGB comparison shortcuts; submitted inference prompts stay intact.

The witness criterion is geometric compatibility, NOT ground-truth correctness.
All mandatory auxiliary inference and cross-query semantic repair are retained.
"""
import ast
import copy
import hashlib
import json
import re
import threading
from collections import Counter
from pathlib import Path

from maximin_geometry import find_maximin_box
from late_maximin_hooks import install_late, _box, _iou, _checked_result

VERSION = "multi_stage_maximin_rgb_v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class Controller:
    def __init__(self, original, extra_aux_guard=None):
        self.original = original
        self.extra_aux_guard = extra_aux_guard
        self.reference_base = None
        self.memo = {}
        self.locks = {}
        self.events = {}
        self.released = {}
        self.mutex = threading.RLock()

    def protected(self, query):
        query = str(query)
        if self.extra_aux_guard and self.extra_aux_guard(query):
            return True
        # Conservative protection only: this never changes the original route.
        if re.search(r"\b(?:thermal|infrared|temperature|heat|heated|warm|warmer|warmest|"
                     r"hot|hotter|hottest|cold|colder|coldest|cooler|coolest|depth)\b", query, re.I):
            return True
        base = self.reference_base
        if base is not None:
            if base.needs_strong_ir(query) or base._semantic_depth_required(query)[0]:
                return True
            op = base.classify_depth_query(query)
            if op.get("type") in ("T1_STRICT", "T2_IMPLICIT"):
                return True
        return False

    def geometry(self, boxes):
        parsed = [_box(box) for box in boxes]
        if len(parsed) < 2 or any(box is None for box in parsed):
            return {"accepted": False, "reason": "invalid_comparison"}
        canonical = tuple(sorted(set(tuple(box) for box in parsed)))
        # Serialize cache misses. Geometry is milliseconds; model workers do not
        # duplicate the same optimization, and cached values cannot be mutated.
        with self.mutex:
            if canonical not in self.memo:
                self.memo[canonical] = find_maximin_box([list(b) for b in canonical])
            proposal = copy.deepcopy(self.memo[canonical])
        result = _checked_result(proposal, parsed)
        return result or {"accepted": False, "reason": "no_verified_strict_witness"}

    def register(self, stage, row, result):
        key = row.get("key")
        if not key or self.protected(row.get("query", "")):
            return
        result = _checked_result(result, result.get("source_boxes", result.get("boxes", [])))
        if result is None:
            return
        record = {"version": VERSION, "key": key, "query": row.get("query", ""),
                  "stage": stage, **copy.deepcopy(result)}
        event_id = _digest([stage, key, result["source_boxes"]])
        with self.mutex:
            self.events[event_id] = record
            self.locks[key] = record

    def eligible_lock(self, key, item):
        record = self.locks.get(key)
        if record and record.get("query") == item.get("query") and not self.protected(item.get("query", "")):
            return record
        return None

    def apply(self, submission, queries):
        for key, value in submission.items():
            if key in queries:
                record = self.eligible_lock(key, queries[key])
                if record is not None:
                    value["bbox"] = list(record["bbox"])
        return submission

    def audit(self, base, output_dir):
        with self.mutex:
            events = copy.deepcopy(list(self.events.values()))
            locks = copy.deepcopy(self.locks)
            released = copy.deepcopy(self.released)
        summary = {"version": VERSION, "threshold": 0.5, "strict_greater_than": True,
                   "objective": "maximize minimum IoU against all boxes in this comparison",
                   "optimizer": "deterministic numerical multistart, not certified global optimum",
                   "accepted_groups_by_stage": dict(Counter(r["stage"] for r in events)),
                   "active_geometry_keys": len(locks), "released_for_conflict": released,
                   "warning": "Compatibility with candidates is not correctness against GT. Counts are groups, not measured API calls.",
                   "locks": locks, "events": events}
        base.atomic_write_json(Path(output_dir) / "00_MAXIMIN_AUDIT.json", summary)
        return summary


def _seed_candidates(base, controller, queries, state):
    """Only successful observations of THIS query; no siblings or depth enum."""
    stored = state.setdefault("maximin_geometry", {"version": VERSION, "records": {}})
    if stored.get("version") != VERSION:
        raise ValueError("Maximin checkpoint version differs; use a separate output directory")
    records = stored.setdefault("records", {})
    splits = base._maximin_original_ab_targets(queries, state)
    for key, item in queries.items():
        query = item.get("query", "")
        if controller.protected(query):
            continue
        native = [base.success_bbox(state.get(name, {}).get(key))
                  for name in ("a_full", "d_full", "scene_a_full")]
        if any(box is None for box in native):
            continue
        # Existing RGB9 observations are real evidence: do not discard a
        # disagreeing cached proposal just to obtain an easier witness.
        extra = [base.success_bbox(rec) for rec in
                 state.get("rgb9_extra", {}).get(key, {}).get("predictions", {}).values()]
        extra = [box for box in extra if box is not None]
        row = {"key": key, "query": query, "visible": item.get("visible")}
        inputs_hash = _digest([row, native, extra])
        previous = records.get(key, {})
        if previous.get("inputs_hash") == inputs_hash:
            expected = native + extra
            if previous.get("stage") == "ab_actual_pair" and key in splits:
                expected = [splits[key]["consensus_bbox"], splits[key]["dissent_bbox"]] + extra
            result = _checked_result(previous.get("result"), expected)
            if result is not None:
                controller.register(previous["stage"], row, result)
                continue
        result = controller.geometry(native + extra)
        stage = "native_three_and_cached_rgb9" if extra else "native_three"
        compared = native + extra
        # This is the exact pair the original AB verifier would see, not a
        # convenient arbitrary subset. With cached extras constrain those too.
        if not result.get("accepted") and key in splits:
            split = splits[key]
            compared = [split["consensus_bbox"], split["dissent_bbox"]] + extra
            result = controller.geometry(compared)
            stage = "ab_actual_pair"
        if result.get("accepted"):
            controller.register(stage, row, result)
            records[key] = {"inputs_hash": inputs_hash, "stage": stage,
                            "compared_boxes": compared, "result": result}
        else:
            records.pop(key, None)
            # Native predictions may have changed in a manually reused state.
            if controller.locks.get(key, {}).get("stage") in (
                    "native_three", "native_three_and_cached_rgb9", "ab_actual_pair"):
                controller.locks.pop(key, None)


def _install_base(base, controller):
    if getattr(base, "_maximin_installed", False):
        return base
    base._maximin_installed = True
    controller.reference_base = base
    base._maximin_original_ab_targets = base.ab_pair_targets
    old_ab_targets = base.ab_pair_targets
    old_rgb9_targets = base.v8_rgb9_target_keys
    old_run_ab = base.run_ab_pair_phase
    old_triple = base.build_triple_submissions
    old_ab_output = base.build_v7_ab_submission
    old_v8_output = base.build_v8_unified_submission

    def prepare(queries, state):
        _seed_candidates(base, controller, queries, state)

    def ab_targets(queries, state):
        prepare(queries, state)
        return {key: row for key, row in old_ab_targets(queries, state).items()
                if controller.eligible_lock(key, queries[key]) is None}

    def rgb9_targets(queries, state):
        prepare(queries, state)
        return [key for key in old_rgb9_targets(queries, state)
                if controller.eligible_lock(key, queries[key]) is None]

    def run_ab(queries, state, state_path, image_root, client, workers, limit=None):
        prepare(queries, state)
        accepted = sum(controller.eligible_lock(key, item) is not None for key, item in queries.items())
        if accepted:
            base.atomic_write_json(state_path, state)
        print(f"[maximin] compatible_keys={accepted}/{len(queries)}; mandatory IR/Depth untouched", flush=True)
        return old_run_ab(queries, state, state_path, image_root, client, workers, limit)

    def triple(queries, state, image_root, depth_direction="auto", include_depth_t2=False):
        prepare(queries, state)
        variants, summary = old_triple(queries, state, image_root, depth_direction, include_depth_t2)
        # Keep raw A/D/Scene diagnostic outputs genuinely raw.
        for name, submission in variants.items():
            if not name.startswith(("01_", "02_", "03_")):
                controller.apply(submission, queries)
        summary["maximin_active_keys"] = sum(controller.eligible_lock(k, v) is not None for k, v in queries.items())
        return variants, summary

    def ab_output(queries, baseline, state):
        prepare(queries, state)
        out, stats, audit = old_ab_output(queries, baseline, state)
        controller.apply(out, queries)
        for key, item in queries.items():
            record = controller.eligible_lock(key, item)
            if record:
                audit[key] = {"action": "maximin_compatible", "final_bbox": list(record["bbox"]),
                              "geometry": copy.deepcopy(record)}
        return out, stats, audit

    def v8_output(queries, state):
        prepare(queries, state)
        out, summary, audit = old_v8_output(queries, state)
        controller.apply(out, queries)
        for key, item in queries.items():
            record = controller.eligible_lock(key, item)
            if record:
                audit.setdefault(key, {}).update(final_bbox=list(record["bbox"]), maximin=copy.deepcopy(record))
        summary["maximin_active_keys"] = sum(controller.eligible_lock(k, v) is not None for k, v in queries.items())
        return out, summary, audit

    base.ab_pair_targets = ab_targets
    base.v8_rgb9_target_keys = rgb9_targets
    base.run_ab_pair_phase = run_ab
    base.build_triple_submissions = triple
    base.build_v7_ab_submission = ab_output
    base.build_v8_unified_submission = v8_output
    return base


def _allow_extent_witness(original, controller, source_text):
    """Keep candidate-membership safety, adding ONLY verified current-row witness.

    The original module may be embedded in a compressed package; inspect cannot
    recover that function reliably. Parse the exact verified source supplied by
    its loader, then make one guarded change to this output-validation function.
    """
    tree = ast.parse(source_text)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create_outputs")
    source = ast.get_source_segment(source_text, node)
    needle = "available = list(boxes.values()) + ([ir_box] if valid_box(ir_box) else [])"
    if source.count(needle) != 1:
        raise RuntimeError("Original output validation changed; no unsafe automatic patch applied")

    def allowed(key, plan, records):
        row, rec = plan.get(key), records.get(key, {})
        if (not row or rec.get("signature") != row.get("signature")
                or rec.get("status") != "success" or controller.protected(row.get("query", ""))):
            return []
        result = _checked_result(rec.get("_maximin"), [row["small"], row["large"]])
        return [list(result["bbox"])] if result else []

    original.__dict__["_maximin_extent_allowed"] = allowed
    changed = source.replace(needle, needle + "\n        available.extend(_maximin_extent_allowed(key, extent_plan, extent_records))")
    namespace = dict(original.__dict__)
    exec(compile(changed, "<verified-maximin-output-validation>", "exec"), namespace)
    # Use live module globals, not a snapshot of later replaced hooks.
    import types
    function = namespace["create_outputs"]
    original.create_outputs = types.FunctionType(function.__code__, original.__dict__, function.__name__, function.__defaults__)


def install_original(original, aux_guard=None, source_text=None):
    """Install once before post_main(). Never contacts a model or changes prompts."""
    existing = getattr(original, "_maximin_controller", None)
    if existing:
        return existing
    controller = Controller(original, aux_guard)
    source_text = source_text if source_text is not None else Path(original.__file__).read_text(encoding="utf-8-sig")
    from RETRY_FAILED import install_original as install_failed_retry
    install_failed_retry(original, source_text=source_text)
    _allow_extent_witness(original, controller, source_text)
    old_import = original.import_base

    def import_base():
        return _install_base(old_import(), controller)

    original.import_base = import_base
    # Initialize only Python classifiers. No image reading or model call.
    import_base()
    install_late(original, controller.geometry, controller.register, controller.protected)

    def filtered(builder):
        def build(*args, **kwargs):
            plan = builder(*args, **kwargs)
            return {key: row for key, row in plan.items()
                    if controller.eligible_lock(key, row) is None}
        return build

    original.build_extent_plan = filtered(original.build_extent_plan)
    original.build_evidence_plan = filtered(original.build_evidence_plan)
    original.build_specialist_plan = filtered(original.build_specialist_plan)

    # A cached valid shortcut must have the same effect on subsequent plans as
    # one found in this process. Read it at its actual output-application point.
    def valid_geometry(row, rec, kind):
        if rec.get("signature") != row.get("signature"):
            return None
        if kind == "extent":
            expected = [row.get("small"), row.get("large")]
            status_ok = rec.get("status") == "success"
        elif kind == "evidence":
            expected = [candidate.get("bbox") for candidate in row.get("candidates", [])]
            status_ok = rec.get("status") == "kept_blind"
        else:
            status_ok = rec.get("status") == "success"
            first = rec.get("first") or {}
            direct = original._specialist_parse_box(first.get("bbox_2d"))
            stage = rec.get("geometry_stage")
            if stage == "specialist_all_candidates_and_independent":
                expected = [candidate.get("bbox") for candidate in row.get("candidates", [])]
                if direct is not None:
                    expected.append(direct)
            elif stage == "specialist_pairwise" or (
                    stage is None and str(rec.get("route", "")).startswith("pairwise_")):
                expected = [row.get("baseline"), direct]
            else:
                return None
        result = _checked_result(rec.get("_maximin"), expected) if status_ok else None
        if kind == "specialist" and result and _box(rec.get("bbox")) != result["bbox"]:
            return None
        return result

    def sync(plan, records, kind):
        for key, row in plan.items():
            rec = records.get(key, {})
            result = valid_geometry(row, rec, kind)
            if result:
                stage = {"extent": "extent_verifier", "evidence": "evidence_all_candidates"}.get(kind)
                stage = stage or rec.get("geometry_stage") or "specialist_pairwise_agreement"
                controller.register(stage,
                                    {**row, "key": key}, result)

    old_outputs = original.create_outputs

    def outputs(base, queries, state, four, output_dir, reconstruction, manual_audit, extent_plan, extent_records):
        out, routes = old_outputs(base, queries, state, four, output_dir, reconstruction, manual_audit, extent_plan, extent_records)
        sync(extent_plan, extent_records, "extent")
        controller.audit(base, output_dir)
        return out, routes

    original.create_outputs = outputs
    old_evidence_output = original.create_evidence_output

    def evidence_output(base, queries, baseline, plan, records, output_dir, manual_audit=None):
        out, summary = old_evidence_output(base, queries, baseline, plan, records, output_dir, manual_audit)
        sync(plan, records, "evidence")
        controller.audit(base, output_dir)
        return out, summary

    original.create_evidence_output = evidence_output
    old_frozen = original.build_frozen_v3_baseline

    def frozen(queries, baseline, plan, records):
        out, selected = old_frozen(queries, baseline, plan, records)
        sync(plan, records, "specialist")
        controller.apply(out, queries)
        # Accepted compatible legacy comparisons have already fixed the box;
        # do not run the V3.2 replacement comparison again for the same key.
        selected = dict(selected)
        for key in plan:
            if controller.eligible_lock(key, queries[key]):
                selected.setdefault(key, "maximin_compatible_locked")
        return out, selected

    original.build_frozen_v3_baseline = frozen
    old_v32 = original.create_v32_output

    def v32_output(base, queries, baseline, old_selected, plan, records, output_dir):
        sync(plan, records, "specialist")
        adjusted = copy.deepcopy(baseline)
        controller.apply(adjusted, queries)
        safe_records = dict(records)
        for key, row in plan.items():
            rec = safe_records.get(key, {})
            if rec.get("_maximin") and valid_geometry(row, rec, "specialist") is None:
                safe_records[key] = {**rec, "status": "failed", "error": "invalid_geometry_for_current_comparison"}
        result = old_v32(base, queries, adjusted, old_selected, plan, safe_records, output_dir)
        controller.audit(base, output_dir)
        return result

    original.create_v32_output = v32_output
    old_conflicts = original._post_apply_conflicts

    def conflicts(plan, records, current, audit):
        before = {key: list(value["bbox"]) for key, value in current.items() if key in controller.locks}
        result = old_conflicts(plan, records, current, audit)
        for key, box in before.items():
            if current[key]["bbox"] != box:
                with controller.mutex:
                    controller.locks.pop(key, None)
                    controller.released[key] = "cross_query_semantic_conflict_repair"
        return result

    original._post_apply_conflicts = conflicts
    old_post_records = original._post_records

    def post_records(path, queries_hash, baseline_hash):
        from RESUME_COMPAT import rebase_post_if_compatible
        rebase_post_if_compatible(path, queries_hash, baseline_hash, original.POST_VERSION)
        return old_post_records(path, queries_hash, baseline_hash)

    original._post_records = post_records
    old_preview = original._post_write_preview

    def preview(base, folder, current, audit, state, plans, baseline, complete):
        result = old_preview(base, folder, current, audit, state, plans, baseline, complete)
        controller.audit(base, Path(folder).parent)
        return result

    original._post_write_preview = preview
    original._maximin_controller = controller
    from NO_BOX_CONTINUE import install_missing
    install_missing(original, controller, source_text)
    from POST_CONFLICT_FIX import install_post_conflict
    install_post_conflict(original, source_text)
    print(f"[maximin] version={VERSION} strict_min_iou>0.5 stages=native3/AB/extent/evidence/specialist; IR/Depth and cross-query conflict preserved", flush=True)
    return controller
