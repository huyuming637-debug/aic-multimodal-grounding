"""On the next invocation retry failed inference, not successful judgements.

No prompt/model/selection changes. Stage runners remain finite one-pass runners;
a failure produced this run is saved for the NEXT invocation, not looped here.
"""
import ast
import copy
import functools
import inspect
from pathlib import Path
import types


def is_failed(record):
    if not isinstance(record, dict):
        return False
    status = str(record.get("status", "")).lower()
    if status in ("success", "scene_fallback_to_a", "terminal_inconclusive", "kept_blind", "confirmed_change"):
        return False
    if status == "rejected_after_check":
        # The original Evidence runner also used this status for an interrupted
        # SECOND request. Valid second-round disagreement is NOT a failure.
        return (record.get("first") is not None and "second" in record
                and record.get("second") is None and bool(record.get("second_attempts")))
    if status in ("depth_rejected_enumeration", "depth_rejected_part_refine"):
        return True
    if status == "depth_rejected_unsafe_binding":
        return "worker_error" in str(record.get("error", "")).lower()
    return ("failed" in status or "failure" in status
            or status.startswith(("image_error", "worker_error"))
            or status in ("terminal_image_error", "terminal_worker_error"))


def _patch(module, source_text, name, before, after):
    node = next(n for n in ast.parse(source_text).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    source = ast.get_source_segment(source_text, node)
    if source.count(before) < 1:
        raise RuntimeError(f"Retry patch source changed at {name}; refusing a guessed patch")
    patched = source.replace(before, after, 1)
    namespace = dict(module.__dict__)
    exec(compile(patched, "<failed-retry-" + name + ">", "exec"), namespace)
    fn = namespace[name]
    module.__dict__[name] = types.FunctionType(fn.__code__, module.__dict__, name,
                                              fn.__defaults__, fn.__closure__)


def _history_record(previous):
    # Preserve previous unsuccessful requests without feeding their exhausted
    # attempt counters back into the new attempt's scheduler.
    source = previous.get("_retry_original", previous)
    return {key: copy.deepcopy(value) for key, value in source.items()
            if key not in ("retry_history", "_retry_original")}


def _fresh_call(function, enumeration=False):
    signature = inspect.signature(function)

    @functools.wraps(function)
    def call(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        previous = bound.arguments.get("previous_record")
        # A depth enum object can be nested under its parent's rejection status.
        failed = is_failed(previous)
        if enumeration and isinstance(previous, dict) and isinstance(previous.get("enumeration"), dict):
            failed = failed or is_failed(previous["enumeration"])
        if not failed:
            return function(*args, **kwargs)
        if enumeration:
            fresh = copy.deepcopy(previous)
            source = fresh.get("enumeration", fresh)
            source["enum_attempts"] = []
            # Good partial candidates are retained; only the failed budget is
            # reopened. The original enum validates/counts those candidates.
            bound.arguments["previous_record"] = fresh
        else:
            bound.arguments["previous_record"] = None
        result = function(*bound.args, **bound.kwargs)
        if isinstance(result, dict):
            result["retry_history"] = (copy.deepcopy(previous.get("retry_history", []))
                                       + [_history_record(previous)])
        return result
    return call


def install_base(base):
    if getattr(base, "_failed_retry_installed", False):
        return base
    base._failed_retry_installed = True
    # These predicates only decide what to schedule at the beginning of the
    # phase. No phase is wrapped in an unbounded retry loop.
    for name in ("_prompt_record_terminal", "v8_rgb9_prompt_terminal", "ir_joint_complete",
                 "depth_special_complete", "ab_pair_record_complete", "triple_record_success"):
        old = getattr(base, name)

        def completion(record, *args, _old=old, **kwargs):
            return False if is_failed(record) else _old(record, *args, **kwargs)

        setattr(base, name, completion)
    for name in ("run_one_prompt_all_budgets", "call_prompt_on_image_all_budgets",
                 "run_ir_joint_one", "verify_ab_pair_v74"):
        setattr(base, name, _fresh_call(getattr(base, name)))
    base.enumerate_depth_candidates = _fresh_call(base.enumerate_depth_candidates, enumeration=True)

    old_phase, old_fallback = base.run_full_prompt_phase, base.fill_failed_scene_with_a
    scene_attempted = {"done": False}
    phase_signature = inspect.signature(old_phase)

    @functools.wraps(old_phase)
    def phase(*args, **kwargs):
        bound = phase_signature.bind_partial(*args, **kwargs)
        if bound.arguments.get("phase") == "scene_a_full":
            state = bound.arguments["state"]
            queries = bound.arguments["queries"]
            for key in queries:
                rec = state["scene_a_full"].get(key)
                if isinstance(rec, dict) and rec.get("status") == "scene_fallback_to_A":
                    # This is A's useful fallback, not a successful independent
                    # Scene response. Keep it in history and retry Scene once.
                    state["scene_a_full"][key] = {
                        **rec, "bbox": None, "status": "failed_scene_retry",
                        "_retry_original": copy.deepcopy(rec)}
            try:
                return old_phase(*bound.args, **bound.kwargs)
            finally:
                scene_attempted["done"] = True
        return old_phase(*args, **kwargs)

    def fallback(*args, **kwargs):
        # Original main calls fallback BEFORE and AFTER Scene. Do not let the
        # pre-pass hide last run's failure before it has had its new attempt.
        if not scene_attempted["done"]:
            return []
        return old_fallback(*args, **kwargs)

    base.run_full_prompt_phase = phase
    base.fill_failed_scene_with_a = fallback
    return base


def install_original(original, source_text=None):
    if getattr(original, "_failed_retry_installed", False):
        return original
    source_text = source_text if source_text is not None else Path(original.__file__).read_text(encoding="utf-8-sig")
    original.__dict__["_retry_is_failed"] = is_failed
    old_import = original.import_base
    original.import_base = lambda: install_base(old_import())
    # Extent already requires status==success and already retries failed rows.
    node = next(n for n in ast.parse(source_text).body
                if isinstance(n, ast.FunctionDef) and n.name == "run_evidence_verifier")
    evidence = ast.get_source_segment(source_text, node)
    for anchor in ('and records.get(key, {}).get("status") in completed_statuses)',
                   'or records.get(key, {}).get("status") not in completed_statuses)'):
        if evidence.count(anchor) != 1:
            raise RuntimeError("Evidence retry source changed; refusing a guessed patch")
    evidence = evidence.replace('and records.get(key, {}).get("status") in completed_statuses)',
        'and records.get(key, {}).get("status") in completed_statuses\n'
        '                    and not _retry_is_failed(records.get(key)))', 1)
    evidence = evidence.replace('or records.get(key, {}).get("status") not in completed_statuses)',
        'or records.get(key, {}).get("status") not in completed_statuses\n'
        '                   or _retry_is_failed(records.get(key)))', 1)
    evidence = evidence.replace('cached_done_or_failed=', 'cached_completed=')
    namespace = dict(original.__dict__)
    exec(compile(evidence, "<failed-retry-evidence>", "exec"), namespace)
    fn = namespace["run_evidence_verifier"]
    original.run_evidence_verifier = types.FunctionType(fn.__code__, original.__dict__, fn.__name__)
    for name in ("run_specialists", "run_legacy_v3_positive"):
        _patch(original, source_text, name,
               'if records.get(key, {}).get("signature") != row["signature"]]',
               'if (records.get(key, {}).get("signature") != row["signature"]\n'
               '                   or _retry_is_failed(records.get(key)))]')
    _patch(original, source_text, "_post_run_phase",
           'if state[phase].get(key, {}).get("signature") != row["signature"]]',
           'if (state[phase].get(key, {}).get("signature") != row["signature"]\n'
           '                   or _retry_is_failed(state[phase].get(key)))]')
    original._failed_retry_installed = True
    print("[retry] failed predictions retry next invocation; successful rows and RGB9 slots reused; no same-run retry loop", flush=True)
    return original
