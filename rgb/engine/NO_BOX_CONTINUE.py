"""Continue a query with real remaining evidence; never fabricate missing votes.

Only missing/failed native predictions activate this compatibility layer.  Raw
A/D/Scene checkpoint records are retained.  A finite independent rescue, when
needed, is stored as one separate observation rather than three native votes.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import types


VERSION = "no_box_continue_real_evidence_v1"
NATIVE = ("a_full", "d_full", "scene_a_full")
RAW_NAMES = {"01_BASELINE_ONLY_A": "a_full", "02_BASELINE_ONLY_D": "d_full",
             "03_BASELINE_ONLY_SCENE_A": "scene_a_full"}


class _NoRemainingBoxes(BaseException):
    """Caught only at this module's public post_main boundary."""


def _copied(record):
    return (isinstance(record, dict)
            and (record.get("status") == "scene_fallback_to_A"
                 or record.get("_no_box_virtual") is True))


def _effective(state):
    view = dict(state)
    for phase in NATIVE:
        view[phase] = dict(state.get(phase, {}))
        for key, record in view[phase].items():
            if _copied(record):
                view[phase][key] = {**record, "bbox": None,
                                    "excluded_copied_evidence": True}
    return view


def _model_failed(record):
    if not isinstance(record, dict):
        return False
    attempts = record.get("attempts", [])
    attempts = attempts if isinstance(attempts, list) else []
    return (record.get("adaptive_schedule_exhausted") is True
            or record.get("status") == "failed_all_budgets"
            or any(isinstance(row, dict) and row.get("api_ok") is True
                   for row in attempts))


def _terminal_model_rescue(record):
    return (isinstance(record, dict) and record.get("status") == "failed"
            and any(isinstance(row, dict) and row.get("api_ok") is True
                    for row in (record.get("attempts") or [])))


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


class NoBoxManager:
    def __init__(self, original, controller):
        self.original = original
        self.controller = controller
        self.context_by_path = {}
        self.queries_path = None
        self.output_dir = None
        self.state_path = None
        self.full_queries = {}
        self.unresolved = set()
        self.partial_keys = set()
        self.records = {}
        self.active = False
        self.inner_running = 0
        self._base = None
        self._state = None

    def capture(self, args):
        self.queries_path = Path(args.queries).resolve()
        self.output_dir = Path(args.output_dir)
        self.state_path = Path(args.state)

    def payload(self):
        qhash = None
        if self.queries_path and self.queries_path.is_file():
            qhash = hashlib.sha256(self.queries_path.read_bytes()).hexdigest()
        return {"version": VERSION, "queries_path": str(self.queries_path),
                "queries_sha256": qhash, "input_count": len(self.full_queries),
                "original_query_count": len(self.full_queries),
                "full_count": len(self.full_queries),
                "processed_count": len(self.full_queries) - len(self.unresolved),
                "covered_count": len(self.full_queries) - len(self.unresolved),
                "complete": not self.unresolved,
                "unresolved_keys": sorted(self.unresolved),
                "fallback_keys": sorted(self.partial_keys - self.unresolved),
                "records": copy.deepcopy(self.records),
                "raw_native_predictions_unchanged": True,
                "fallback_is_not_native_consensus": True,
                "warning": "Remaining real candidates or one rescue are used; no missing native vote is fabricated."}

    def audit(self, base=None):
        base = base or self._base
        payload = self.payload()
        if base is not None and self.output_dir is not None:
            base.atomic_write_json(self.output_dir / "00_NO_BOX_AUDIT.json", payload)
        if self.queries_path is not None:
            self.context_by_path[str(self.queries_path)] = payload
        return payload

    def _archive_previous_final(self):
        if not self.unresolved or self.output_dir is None:
            return
        folder = self.output_dir / self.original.POST_OUTPUT_DIRNAME
        name = self.original.POST_SUBMISSION_NAME
        for old in (folder / name, (folder / name).with_suffix(".zip")):
            if not old.is_file():
                continue
            destination = folder / "_previous_completed_before_missing_bbox"
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / old.name
            index = 1
            while target.exists():
                target = destination / (old.stem + "_" + str(index) + old.suffix)
                index += 1
            old.replace(target)

    def _observations(self, base, key, state):
        return base.build_rgb9_observations(key, _effective(state))

    def _rescue(self, base, key, item, state, client, image_root):
        records = state.setdefault("no_box_rescue", {})
        fingerprint = _hash([VERSION, key, item])
        previous = records.get(key, {})
        if (previous.get("signature") == fingerprint
                and (previous.get("status") == "success" or _terminal_model_rescue(previous))):
            return previous
        record = {"signature": fingerprint, "status": "failed", "bbox": None,
                  "source": "no_box_rescue", "independent_vote_count": 0,
                  "attempts": []}
        if client is None:
            # Cache-only mode must not contact a model or make the failed
            # terminal permanent: a later ordinary run can attempt the rescue.
            return {**record, "status": "not_run_cache_only"}
        try:
            image = base.load_rgb(base.resolve_image_path(Path(image_root), item["visible"]))
            encoded = base.image_to_b64(image)
        except Exception as error:
            record["status"] = "image_error"
            record["error"] = "image_error:" + type(error).__name__ + ":" + str(error)
            records[key] = record
            return record
        prompt = base.build_d_fast_prompt(str(item["query"]))
        for budget, thinking in ((1024, False), (32768, True), (65536, True)):
            if budget == 65536:
                previous_attempt = record["attempts"][-1] if record["attempts"] else {}
                if previous_attempt.get("finish_reason") != "length":
                    break
            attempt = {"max_tokens": budget, "thinking": thinking, "api_ok": False}
            try:
                response = base.create_multi_image_completion(
                    client, [encoded], prompt, budget, temperature=0.0,
                    disable_thinking=not thinking)
                message = response.choices[0].message
                content = getattr(message, "content", None) or ""
                box, error = base.parse_bbox(content, *image.size, scene_parser=False)
                attempt.update(api_ok=True, finish_reason=getattr(response.choices[0], "finish_reason", None),
                               parse_ok=box is not None, parse_error=error,
                               raw_preview=content[:300])
                record["attempts"].append(attempt)
                if box is not None:
                    record.update(status="success", bbox=list(box), independent_vote_count=1)
                    break
            except Exception as error:
                record["status"] = "transient_api_failure"
                attempt["error"] = type(error).__name__ + ":" + str(error)
                record["attempts"].append(attempt)
                # An unavailable API is not a reason to try larger budgets.
                break
        records[key] = record
        return record

    def prepare(self, base, args, queries, state, client=None):
        self._base, self._state = base, state
        if self.queries_path is None:
            self.queries_path = Path(args.queries).resolve()
        if self.output_dir is None:
            self.output_dir = Path(args.output_dir).parent
        self.state_path = Path(args.state)
        # Keep full context even if the current dict has already been filtered.
        if not self.full_queries or len(queries) > len(self.full_queries):
            self.full_queries = dict(queries)
        real = _effective(state)
        self.partial_keys = {key for key in self.full_queries
                             if any(base.success_bbox(real.get(phase, {}).get(key)) is None
                                    for phase in NATIVE)}
        # A geometry lock from a previous preparation must not turn missing
        # native evidence into apparent agreement among reconstructed variants.
        if self.controller is not None:
            mutex = getattr(self.controller, "mutex", None)
            if mutex is not None:
                with mutex:
                    for key in self.partial_keys:
                        self.controller.locks.pop(key, None)
            else:
                for key in self.partial_keys:
                    getattr(self.controller, "locks", {}).pop(key, None)
        self.unresolved = set()
        self.records = {}
        for key in sorted(self.partial_keys):
            item = self.full_queries[key]
            observations = self._observations(base, key, state)
            if not observations:
                rescue = self._rescue(base, key, item, state, client, args.image_root)
                observations = self._observations(base, key, state)
                rescue_status = rescue.get("status")
            else:
                rescue_status = state.get("no_box_rescue", {}).get(key, {}).get("status", "not_needed")
            if not observations:
                self.unresolved.add(key)
            self.records[key] = {
                "missing_phases": [phase for phase in NATIVE
                                   if base.success_bbox(real.get(phase, {}).get(key)) is None],
                "available_sources": [row.get("source") for row in observations],
                "independent_observation_count": len(observations),
                "fallback_sources": [row.get("source") for row in observations],
                "fallback_is_native_consensus": False,
                "rescue_status": rescue_status,
                "status": "unresolved" if key in self.unresolved else "continue_with_real_candidates"}
        self.active = bool(self.partial_keys)
        if self.active:
            base.atomic_write_json(self.state_path, state)
            print(f"[missing bbox] fallback={len(self.partial_keys-self.unresolved)} "
                  f"unresolved={len(self.unresolved)}; raw A/D/Scene failures retained, no fabricated votes", flush=True)
        # Always refresh this small audit, including recovered/healthy runs;
        # otherwise an older partial audit could hide newly completed results.
        self._archive_previous_final()
        self.audit(base)
        return {key: row for key, row in queries.items() if key not in self.unresolved}

    def write_empty_preview(self):
        self.audit()
        if self._base is not None and self.output_dir is not None:
            folder = self.output_dir / self.original.POST_OUTPUT_DIRNAME
            self._base.atomic_write_json(folder / "00_PREVIEW_INCOMPLETE.json", {})
            self._base.atomic_write_json(folder / "00_POST_SUMMARY.json", {
                "complete": False, "query_count": 0,
                "pending": {},
                "unresolved_keys": sorted(self.unresolved), "no_box_audit": "00_NO_BOX_AUDIT.json"})
        print("[missing bbox] No real box remains in this subset; saved partial preview and unresolved audit, no complete submission.", flush=True)


def _clone_inner_main(base, manager, inner_source):
    tree = ast.parse(inner_source)
    node = next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == "main")
    matches = [row for row in ast.walk(node) if isinstance(row, ast.If)
               and isinstance(row.test, ast.Name) and row.test.id == "incomplete"]
    if len(matches) != 1:
        raise RuntimeError("Missing-box continuation gate changed; refusing an unverified patch")
    target = matches[0]

    class Gate(ast.NodeTransformer):
        def visit_If(self, value):
            if value is target:
                return ast.parse("queries = _no_box_prepare(args, queries, state, client)\n"
                                 "if not queries:\n    raise _NoRemainingBoxes()\n").body
            return self.generic_visit(value)

    node = Gate().visit(node)
    ast.fix_missing_locations(node)
    namespace = dict(base.__dict__)
    namespace.update(_no_box_prepare=lambda args, queries, state, client: manager.prepare(base, args, queries, state, client),
                     _NoRemainingBoxes=_NoRemainingBoxes)
    base.__dict__.update({key: namespace[key] for key in ("_no_box_prepare", "_NoRemainingBoxes")})
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<missing-box-continuation-main>", "exec"), namespace)
    function = namespace["main"]
    cloned = types.FunctionType(function.__code__, base.__dict__, "main", function.__defaults__)

    def main():
        manager.inner_running += 1
        try:
            return cloned()
        finally:
            manager.inner_running -= 1

    base.main = main


def _install_base(base, manager, inner_source):
    if getattr(base, "_no_box_installed", False):
        return base
    base._no_box_installed = True
    old_success, old_observations = base.success_bbox, base.build_rgb9_observations

    def success(record):
        return None if _copied(record) else old_success(record)

    def observations(key, state):
        rows = old_observations(key, _effective(state))
        record = state.get("no_box_rescue", {}).get(key)
        box = success(record)
        if isinstance(record, dict) and record.get("status") == "success" and box is not None:
            rows.append(base.make_observation(box, "Rescue", None, "no_box_rescue", False))
        return rows

    base.success_bbox = success
    base.build_rgb9_observations = observations
    base.fill_failed_scene_with_a = lambda *args, **kwargs: []
    old_read = base.read_json

    def read(path):
        value = old_read(path)
        if (manager.active and not manager.inner_running and manager.queries_path is not None
                and Path(path).resolve() == manager.queries_path and isinstance(value, dict)):
            return {key: row for key, row in value.items() if key not in manager.unresolved}
        return value

    base.read_json = read
    old_phase = base.run_full_prompt_phase

    def phase(phase, queries, state, state_path, image_root, client, workers, scene_groups, limit=None):
        eligible = {}
        skipped = []
        for key, item in queries.items():
            record = state.get(phase, {}).get(key)
            rescue = state.get("no_box_rescue", {}).get(key, {})
            has_other = bool(observations(key, state))
            terminal_rescue = _terminal_model_rescue(rescue)
            all_native_model_failed = all(
                success(state.get(name, {}).get(key)) is None
                and _model_failed(state.get(name, {}).get(key)) for name in NATIVE)
            skip = (success(record) is None and isinstance(record, dict)
                    and ((_model_failed(record) and has_other)
                         or all_native_model_failed or terminal_rescue))
            if skip:
                skipped.append(key)
            else:
                eligible[key] = item
        if skipped:
            print(f"[{phase}] exhausted_no_bbox_skipped={len(skipped)}; real candidates kept for continuation", flush=True)
        return old_phase(phase, eligible, state, state_path, image_root, client, workers, scene_groups, limit)

    base.run_full_prompt_phase = phase
    old_targets = base.ab_pair_targets

    def targets(queries, state):
        return {key: row for key, row in old_targets(queries, _effective(state)).items()
                if all(success(state.get(phase, {}).get(key)) is not None for phase in NATIVE)}

    base.ab_pair_targets = targets
    old_ab = base.build_v7_ab_submission

    def ab(queries, baseline, state):
        partial = {key for key in queries
                   if any(success(state.get(phase, {}).get(key)) is None for phase in NATIVE)}
        if not partial:
            return old_ab(queries, baseline, state)
        view = dict(state)
        view["ab_pair_verify"] = {key: row for key, row in state.get("ab_pair_verify", {}).items() if key not in partial}
        return old_ab(queries, baseline, view)

    base.build_v7_ab_submission = ab
    old_triple, old_v8 = base.build_triple_submissions, base.build_v8_unified_submission

    def v8(queries, state):
        partial = {key for key in queries
                   if any(success(state.get(phase, {}).get(key)) is None for phase in NATIVE)}
        if not partial:
            return old_v8(queries, state)
        view = _effective(state)
        view["ab_pair_verify"] = {key: row for key, row in state.get("ab_pair_verify", {}).items()
                                  if key not in partial}
        return old_v8(queries, view)

    base.build_v8_unified_submission = v8

    def triple(queries, state, image_root, depth_direction="auto", include_depth_t2=False):
        partial = {key for key in queries
                   if any(success(state.get(phase, {}).get(key)) is None for phase in NATIVE)}
        if not partial:
            return old_triple(queries, state, image_root, depth_direction, include_depth_t2)
        complete = {key: row for key, row in queries.items() if key not in partial}
        variants, summary = old_triple(complete, _effective(state), image_root, depth_direction, include_depth_t2)
        selected, _, _ = v8(queries, state)
        for name, output in variants.items():
            for key in partial:
                if name in RAW_NAMES:
                    box = success(state.get(RAW_NAMES[name], {}).get(key))
                    if box is not None:
                        output[key] = {**queries[key], "bbox": list(box)}
                else:
                    output[key] = {**queries[key], "bbox": list(selected[key]["bbox"])}
        summary["missing_native_fallback"] = {key: manager.records.get(key, {}) for key in sorted(partial)}
        return variants, summary

    base.build_triple_submissions = triple
    _clone_inner_main(base, manager, inner_source)
    return base


def install_missing(original, controller, source_text=None):
    """Install after all existing maximin/retry hooks; return session manager."""
    if getattr(original, "_no_box_manager", None) is not None:
        return original._no_box_manager
    manager = NoBoxManager(original, controller)
    original._no_box_manager = manager
    old_parse = original.parse_args

    def parse():
        args = old_parse()
        manager.capture(args)
        return args

    original.parse_args = parse
    old_import = original.import_base

    def import_base():
        return _install_base(old_import(), manager, original._V8_SOURCE)

    original.import_base = import_base
    old_check = original.check_complete

    def check(base, queries, state):
        if manager.queries_path is None or manager.state_path is None:
            return old_check(base, queries, state)
        class Args:
            pass
        args = Args()
        args.queries, args.state = manager.queries_path, manager.state_path
        args.output_dir, args.image_root = manager.output_dir, Path(".")
        covered = manager.prepare(base, args, queries, state, client=None)
        queries.clear()
        queries.update(covered)
        if not queries:
            raise _NoRemainingBoxes()
        if all(all(base.success_bbox(state.get(phase, {}).get(key)) is not None for phase in NATIVE)
               for key in queries):
            return old_check(base, queries, state)
        target_rows = base.ab_pair_targets(queries, state)
        pending = [key for key in target_rows
                   if not base.ab_pair_record_complete(state.get("ab_pair_verify", {}).get(key))]
        if pending:
            raise RuntimeError(f"A/B verification still has {len(pending)} incomplete keys. Re-run to resume. Examples: {pending[:5]}")
        return len(target_rows)

    original.check_complete = check
    for name in ("build_extent_plan", "build_evidence_plan", "build_specialist_plan"):
        old = getattr(original, name)

        def plan(*args, _old=old, **kwargs):
            result = _old(*args, **kwargs)
            return {key: row for key, row in result.items() if key not in manager.partial_keys}

        setattr(original, name, plan)
    old_preview = original._post_write_preview

    def preview(base, folder, current, audit, state, plans, baseline, complete):
        result = old_preview(base, folder, current, audit, state, plans, baseline,
                             bool(complete and not manager.unresolved))
        if manager.active:
            manager.audit(base)
        return result

    original._post_write_preview = preview
    old_post = original.post_main

    def post():
        try:
            return old_post()
        except _NoRemainingBoxes:
            manager.write_empty_preview()
            return None

    original.post_main = post
    return manager
