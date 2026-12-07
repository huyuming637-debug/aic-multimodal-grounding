"""Repair post-only Depth handoff and distinguish abstention from API failure.

The production conflict prompt, candidates, signatures, token schedule and all
generation stages are unchanged. An explicitly unlocalizable correction is
terminal and keeps BOTH current boxes; it is never counted as a repaired box.
"""
import argparse
import ast
import copy
import functools
from pathlib import Path
import sys
import types

VERSION = "post_conflict_depth_handoff_and_explicit_abstention_v1"


class ResponseValidator:
    def __init__(self, parse_box):
        self.parse_box = parse_box
        self.last_error = None

    def __call__(self, obj):
        self.last_error = None
        required = ("anchor", "new_bbox_query1", "new_bbox_query2", "evidence")
        if not isinstance(obj, dict) or any(key not in obj for key in required):
            self.last_error = "invalid_schema:missing_fields"
        elif obj["anchor"] not in ("query1", "query2", "neither", "both", "uncertain"):
            self.last_error = "invalid_schema:anchor"
        elif not isinstance(obj["evidence"], str) or not obj["evidence"].strip():
            self.last_error = "invalid_schema:evidence"
        else:
            for field in ("new_bbox_query1", "new_bbox_query2"):
                value = obj[field]
                # Explicit null is an abstention. Missing fields, malformed
                # numbers, reversed or nonfinite geometry are NOT abstentions.
                if value is not None and self.parse_box(value) is None:
                    self.last_error = "invalid_bbox:" + field
                    break
        return self.last_error is None


def conflict_call(base, client, images, prompt, budgets, validator):
    """Same finite budgets/API parameters, with visible validation diagnostics."""
    attempts = []
    for budget in budgets:
        attempt = {"max_tokens": budget}
        attempts.append(attempt)
        try:
            response = base.create_multi_image_completion(
                client, images, prompt, budget, temperature=0.0)
            choice = response.choices[0]
            raw = str(choice.message.content or "")
            finish = getattr(choice, "finish_reason", None)
            attempt.update(finish_reason=finish, raw_preview=raw[:350])
            obj = base.load_last_json_candidate(raw)
            if isinstance(obj, dict) and validator(obj):
                attempt["validation"] = "accepted"
                attempt["parsed_response"] = copy.deepcopy(obj)
                return obj, attempts
            attempt["validation"] = (
                ("empty_output_length" if finish == "length" else "empty_output")
                if not raw.strip() else
                getattr(validator, "last_error", None) or "invalid_json_object")
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}:{exc}"
            attempt["validation"] = "api_or_processing_error"
    return None, attempts


def kept_record(obj, attempts, modality, notes):
    """Do not partially repair a pair whose requested correction is incomplete."""
    fields = []
    if obj["anchor"] in ("query2", "neither"):
        fields.append("new_bbox_query1")
    if obj["anchor"] in ("query1", "neither"):
        fields.append("new_bbox_query2")
    missing = [field for field in fields if obj[field] is None]
    if not missing:
        return None
    return {
        "status": "kept_unlocalizable",
        "reason": "explicit_null_required_correction",
        "route": "keep_original_unlocalizable",
        "anchor": obj["anchor"],
        "new_bbox_query1": None, "new_bbox_query2": None,
        "unlocalizable_fields": missing,
        "parsed_response": copy.deepcopy(obj),
        "evidence": obj["evidence"][:300],
        "modality_requested": modality, "modality_notes": list(notes),
        "attempts": attempts,
        "boxes_changed": False, "repair_confirmed": False,
        "handler_version": VERSION,
    }


def _source_function(source_text, name):
    tree = ast.parse(source_text)
    node = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(source_text, node)


def _replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError("Post conflict source changed; refusing an unchecked repair")
    return source.replace(before, after, 1)


def _main_depth_default(source_text):
    tree = ast.parse(_source_function(source_text, "parse_args"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                and any(isinstance(arg, ast.Constant) and arg.value == "--depth-direction"
                        for arg in node.args)):
            default = next(kw.value for kw in node.keywords if kw.arg == "default")
            value = ast.literal_eval(default)
            if value not in ("auto", "smaller-is-near", "larger-is-near"):
                break
            return value
    raise RuntimeError("Cannot verify original Depth default; no guessed polarity is used")


def install_post_conflict(original, source_text=None):
    if getattr(original, "_post_conflict_fix_version", None) == VERSION:
        return
    source_text = source_text if source_text is not None else Path(
        original.__file__).read_text(encoding="utf-8-sig")
    depth_default = _main_depth_default(source_text)
    old_cli = original._post_cli

    @functools.wraps(old_cli)
    def cli():
        opts, v32_args = old_cli()
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--post-depth-direction", default=None)
        explicit, _ = parser.parse_known_args(sys.argv[1:])
        if explicit.post_depth_direction is None:
            main_parser = argparse.ArgumentParser(add_help=False)
            main_parser.add_argument("--depth-direction", default=depth_default)
            main_opts, _ = main_parser.parse_known_args(v32_args)
            direction = main_opts.depth_direction
            opts.post_depth_direction = (direction if direction in (
                "smaller-is-near", "larger-is-near") else "unknown")
            source = "main_depth_configuration"
        else:
            source = "explicit_post_override"
        print(f"[post depth config] direction={opts.post_depth_direction} source={source}; "
              "inherited configuration, not an automatic sensor calibration", flush=True)
        return opts, v32_args

    original._post_cli = cli
    source = _source_function(source_text, "_post_conflict_visual_one")
    validator_node = next(node for node in ast.walk(ast.parse(source))
                          if isinstance(node, ast.FunctionDef) and node.name == "valid_response")
    validator_source = ast.get_source_segment(source, validator_node)
    source = _replace_once(source, validator_source,
                           "valid_response = _pcf_validator(_post_box)")
    source = _replace_once(source, "obj, attempts = _post_call(",
                           "obj, attempts = _pcf_call(")
    source = _replace_once(source, '    anchor = obj["anchor"]\n',
                           '    retained = _pcf_kept(obj, attempts, modality, notes)\n'
                           '    if retained is not None:\n'
                           '        return retained\n'
                           '    anchor = obj["anchor"]\n')
    original.__dict__.update(_pcf_validator=ResponseValidator,
                             _pcf_call=conflict_call, _pcf_kept=kept_record)
    namespace = dict(original.__dict__)
    exec(compile(source, "<post-conflict-validated-fix>", "exec"), namespace)
    fn = namespace["_post_conflict_visual_one"]
    repaired = types.FunctionType(fn.__code__, original.__dict__, fn.__name__,
                                  fn.__defaults__, fn.__closure__)

    @functools.wraps(repaired)
    def visual(*args, **kwargs):
        result = repaired(*args, **kwargs)
        if result.get("status") == "failed":
            last = (result.get("attempts") or [{}])[-1]
            result.setdefault("reason", last.get("error") or last.get("validation")
                              or "invalid_conflict_response")
            result.setdefault("route", result["reason"])
        return result

    original._post_conflict_visual_one = visual
    # Keep the previous failed record when it is retried; successful records
    # are never rescheduled or rewritten by this wrapper.
    old_phase = original._post_run_phase

    @functools.wraps(old_phase)
    def phase(base, client, path, state, phase, plan, worker, workers, limit=None):
        if phase != "conflict_visual":
            return old_phase(base, client, path, state, phase, plan, worker, workers, limit)
        previous = {key: copy.deepcopy(rec) for key, rec in state[phase].items()
                    if isinstance(rec, dict) and rec.get("status") == "failed"}

        def preserve_failed(*call_args, **call_kwargs):
            row = call_args[2] if len(call_args) > 2 else call_kwargs["row"]
            pair = row["key1"] + "|" + row["key2"]
            old = previous.get(pair)
            if old is None:
                old = previous.get(row["key2"] + "|" + row["key1"])
            rec = worker(*call_args, **call_kwargs)
            if old is not None:
                history = copy.deepcopy(old.get("retry_history", []))
                history.append({k: v for k, v in old.items() if k != "retry_history"})
                rec["retry_history"] = history
            return rec

        return old_phase(base, client, path, state, phase, plan,
                         preserve_failed, workers, limit)

    original._post_run_phase = phase
    original._post_conflict_fix_version = VERSION
    print(f"[post conflict fix] version={VERSION} explicit_null=keep_original "
          "successful_cache=preserved prediction_prompts=unchanged", flush=True)
