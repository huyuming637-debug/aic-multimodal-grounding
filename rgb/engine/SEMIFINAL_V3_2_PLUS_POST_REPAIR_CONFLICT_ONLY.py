"""Model inference, evidence review, specialist selections and same-image conflict repair."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import random
import re
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path
from PIL import ImageDraw, ImageFont

_V8_ORIGINAL_SHA256 = "09844d19f389e49b8363a7cebb7e5a0db02b2913562e81d3768f05090fec1088"
_V8_SOURCE = (Path(__file__).parent / 'rgb_generation.py').read_text(encoding='utf8')

_RULES_SOURCE = (Path(__file__).parent / 'fusion_rules.py').read_text(encoding='utf8')


def _load_embedded(name: str, source: str):
    module = types.ModuleType(name)
    module.__file__ = str(Path(__file__).resolve())
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


_rules = _load_embedded("standalone_ir_first_rules", _RULES_SOURCE)
choose = _rules.choose
iou = _rules.iou
valid_box = _rules.valid_box


"""Bundled by build_standalone_fusion.py; not needed beside the final .py."""


EXTENT_TOKEN_BUDGETS = (2048, 4096)
EXTENT_MIN_CONTAINMENT = 0.80
EXTENT_MIN_AREA_RATIO = 1.50
EXTENT_MAX_CENTER_DISTANCE = 0.20

EVIDENCE_LOGIC_VERSION = 2
EVIDENCE_TOKEN_BUDGETS = (4096, 8192, 16384)
EVIDENCE_ALLOWED_ERRORS = {
    "wrong_category", "wrong_instance", "wrong_attribute", "wrong_relation",
    "wrong_parent", "wrong_part", "ordinal_contradiction", "wrong_extent",
}
EVIDENCE_NAME = "submission_03_FULL_EVIDENCE_BLIND_FIRST.json"


def _extent_signature(query, small, large):
    payload = json.dumps([query, small, large], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_extent_plan(queries, four, state):
    """Route geometric extent conflicts, including old part-versus-whole branches."""
    plan = {}
    for key, item in queries.items():
        query = str(item["query"])
        boxes = {name: four[name][key]["bbox"] for name in ("10", "11", "41", "80")}
        ir_record = state.get("ir_joint", {}).get(key)
        _, route = choose(query, boxes, ir_record, semantic_part_scope=True)
        if route.startswith("ir_") or route.startswith("ordinal_"):
            continue
        b41, b80 = boxes["41"], boxes["80"]
        small, large = (b41, b80) if _rules.area(b41) <= _rules.area(b80) else (b80, b41)
        ratio = _rules.area(large) / max(_rules.area(small), 1e-12)
        containment = _rules.covered_fraction(small, large)
        sx, sy = _rules.center(small)
        lx, ly = _rules.center(large)
        center_distance = math.hypot(sx - lx, sy - ly)
        if (ratio < EXTENT_MIN_AREA_RATIO
                or containment < EXTENT_MIN_CONTAINMENT
                or center_distance > EXTENT_MAX_CENTER_DISTANCE):
            continue
        plan[key] = {
            "key": key,
            "query": query,
            "small": list(small),
            "large": list(large),
            "small_source": "41" if small is b41 else "80",
            "large_source": "80" if small is b41 else "41",
            "area_ratio": ratio,
            "containment": containment,
            "center_distance": center_distance,
            "signature": _extent_signature(query, small, large),
        }
    return plan


def _draw_extent_candidates(image, small, large):
    """Draw both boxes on the unmodified RGB image, then crop the same marks."""
    marked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(marked)
    font = ImageFont.load_default()
    width, height = marked.size
    line_width = max(3, round(max(width, height) / 400))
    for label, box, color in (("B", large, "#ff8c00"), ("A", small, "#00ffff")):
        x1 = max(0, min(width - 1, round(box[0] * width)))
        y1 = max(0, min(height - 1, round(box[1] * height)))
        x2 = max(x1 + 1, min(width, round(box[2] * width)))
        y2 = max(y1 + 1, min(height, round(box[3] * height)))
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=line_width)
        tx, ty = x1 + 2, max(0, y1 - 15)
        label_bounds = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle(label_bounds, fill="black")
        draw.text((tx, ty), label, fill=color, font=font)
    return marked


def extent_verifier_prompt(query):
    """This is intentionally specific to overreach versus missing target parts."""
    return (
        "Two boxes likely refer to the SAME target in the RGB image, but differ in extent. "
        "In both images, A is the smaller cyan box and B is the larger orange box. "
        "The second image is only a zoom of the first image; its labels mean the same thing.\n\n"
        f'TARGET QUERY: "{query}"\n\n'
        "First identify the one object or part actually requested by the TARGET QUERY. "
        "Compare the boxes by asking: Does B add material that is not part of that requested target, "
        "or does A leave out a necessary visible part of it?\n"
        "Choose A if A contains the requested target while B adds unrelated object parts or surroundings.\n"
        "Choose B if A omits a necessary visible part of the requested target. "
        "Also choose B when both boxes reasonably cover the same requested target and the difference is minor.\n"
        "Choose U only if these are actually different objects, neither box reasonably matches the query, "
        "or the image does not let you judge.\n"
        "Do not prefer large or small merely because of its size. "
        "Do not treat a mounting pole, wall, background, or nearby object as part of the target unless the query asks for it.\n"
        "Return ONLY one capital letter: A, B, or U."
    )


def _parse_extent_choice(raw):
    value = str(raw or "").strip().upper()
    if value in {"A", "B", "U"}:
        return value
    match = re.fullmatch(r'\s*["\']?(?:CHOICE\s*[:=]\s*)?([ABU])["\']?\s*[.!]?\s*', value)
    return match.group(1) if match else None


def _verify_extent_one(base, client, item, image_root, row):
    try:
        image_path = base.resolve_image_path(image_root, item["visible"])
        image = base.load_rgb(image_path)
        marked = _draw_extent_candidates(image, row["small"], row["large"])
        zoom = base._ab_zoom_from_marked(marked, (row["small"], row["large"]))
        images_b64 = [base.image_to_b64(marked), base.image_to_b64(zoom)]
    except Exception as exc:
        return {"status": "failed", "choice": None, "signature": row["signature"],
                "error": f"image:{type(exc).__name__}:{exc}"}
    attempts = []
    for budget in EXTENT_TOKEN_BUDGETS:
        try:
            response = base.create_multi_image_completion(
                client, images_b64, extent_verifier_prompt(row["query"]),
                budget, temperature=0.0, disable_thinking=True,
            )
            message = response.choices[0].message
            raw = message.content or ""
            choice = _parse_extent_choice(raw)
            attempt = {"max_tokens": budget, "raw_preview": str(raw)[:200],
                       "finish_reason": getattr(response.choices[0], "finish_reason", None),
                       "choice": choice}
            attempts.append(attempt)
            if choice is not None:
                return {"status": "success", "choice": choice,
                        "signature": row["signature"], "attempts": attempts}
        except Exception as exc:
            attempts.append({"max_tokens": budget,
                             "error": f"{type(exc).__name__}:{exc}"})
    return {"status": "failed", "choice": None,
            "signature": row["signature"], "attempts": attempts}


def run_extent_verifier(base, args, queries, plan, extent_state_path):
    if extent_state_path.is_file():
        cached = base.read_json(extent_state_path)
        if cached.get("queries_sha256") != sha256_file(args.queries):
            raise ValueError("Extent checkpoint belongs to a different queries.json")
        records = cached.get("records", {})
        if not isinstance(records, dict):
            raise ValueError("Extent checkpoint records must be a dict")
    else:
        records = {}
    state = {"queries_sha256": sha256_file(args.queries), "records": records}
    pending = [key for key, row in plan.items()
               if records.get(key, {}).get("signature") != row["signature"]
               or records.get(key, {}).get("status") != "success"]
    if args.extent_keys:
        requested = set(args.extent_keys)
        unknown = requested - set(plan)
        if unknown:
            raise ValueError(f"Extent keys are not eligible: {sorted(unknown)}")
        pending = [key for key in pending if key in requested]
    cached_count = sum(records.get(key, {}).get("signature") == row["signature"]
                       and records.get(key, {}).get("status") == "success"
                       for key, row in plan.items())
    print(f"[extent] candidates={len(plan)} cached={cached_count} pending_this_run={len(pending)}", flush=True)
    if not pending:
        return records
    if base.OpenAI is None:
        raise RuntimeError("openai Python SDK is required for Extent Verifier calls")
    client = base.OpenAI(api_key=base.API_KEY, base_url=base.API_BASE_URL,
                         timeout=base.API_TIMEOUT)
    extent_state_path.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.extent_workers, len(pending))) as pool:
        futures = {
            pool.submit(_verify_extent_one, base, client, queries[key], args.image_root, plan[key]): key
            for key in pending
        }
        done = 0
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "failed", "choice": None,
                          "signature": plan[key]["signature"],
                          "error": f"worker:{type(exc).__name__}:{exc}"}
            records[key] = result
            done += 1
            base.atomic_write_json(extent_state_path, state)
            if done <= 10 or done % 20 == 0 or result["status"] != "success":
                print(f"  extent {done}/{len(pending)} {key} "
                      f"status={result['status']} choice={result.get('choice')}", flush=True)
    return records


def apply_extent_choice(key, boxes, original_choice, original_route, plan, records):
    if key not in plan:
        return original_choice, original_route
    row = plan[key]
    record = records.get(key, {})
    if record.get("signature") != row["signature"] or record.get("status") != "success":
        return original_choice, original_route
    choice = record.get("choice")
    if choice == "A":
        return row["small"], "extent_verifier_smaller"
    if choice == "B":
        return row["large"], "extent_verifier_larger"
    return boxes["80"], "extent_uncertain_keep_80"


MAIN_NAME = "submission_01_MAIN_IR_FIRST_WITH_EXTENT_VERIFIER.json"
CONSERVATIVE_NAME = "submission_02_COMPARE_STRICT_PART_WITH_EXTENT_VERIFIER.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_base():
    """Load the exact bundled V8/V6/V7.2 engine from this file."""
    return _load_embedded("standalone_v8_engine", _V8_SOURCE)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--extent-workers", type=int, default=8)
    parser.add_argument("--evidence-workers", type=int, default=8)
    parser.add_argument("--evidence-state", type=Path,
                        help="Separate resumable checkpoint for candidate evidence calls")
    parser.add_argument("--evidence-only", action="store_true",
                        help="Resume from a complete generation checkpoint and run remaining verifiers")
    parser.add_argument("--evidence-plan-only", action="store_true",
                        help="Zero model calls; list disputed candidate keys")
    parser.add_argument("--evidence-keys", nargs="*", default=None,
                        help="Optional subset of eligible candidate keys")
    parser.add_argument("--evidence-limit", type=int, default=None,
                        help="Maximum new candidate-verifier calls in this run")
    parser.add_argument("--specialist-workers", type=int, default=8)
    parser.add_argument("--specialist-token-budgets", type=int, nargs="+",
                        default=list(SPECIALIST_BUDGETS),
                        metavar="TOKENS",
                        help="Specialist max_tokens escalation (default: 8192 16384 32768)")
    parser.add_argument("--specialist-timeout-seconds", type=int,
                        default=SPECIALIST_TIMEOUT_SECONDS,
                        help="Timeout per specialist API request (default: 900 seconds)")
    parser.add_argument("--specialist-state", type=Path,
                        help="Resumable checkpoint for the new task-specific stage")
    parser.set_defaults(v3_reference_state=None)
    parser.set_defaults(v3_reference_submission=None)
    parser.add_argument("--v3-work-state", type=Path,
                        help="Separate checkpoint for rebuilding V3 positive types")
    parser.add_argument("--specialist-only", action="store_true",
                        help="Reuse the completed generation/extent/evidence checkpoint; run specialist calls")
    parser.add_argument("--specialist-plan-only", action="store_true",
                        help="Zero model calls; emit the classified specialist target list")
    parser.add_argument("--specialist-keys", nargs="*", default=None)
    parser.add_argument("--specialist-limit", type=int, default=None,
                        help="Maximum new specialist targets in this invocation")
    parser.add_argument("--extent-state", type=Path,
                        help="Separate resumable checkpoint for extent-only model calls")
    parser.add_argument("--extent-only", action="store_true",
                        help="Skip V8 prediction; run only the new extent verifier from a complete checkpoint")
    parser.add_argument("--extent-keys", nargs="*", default=None,
                        help="Optional specific eligible keys for a small verifier trial")
    parser.add_argument("--extent-plan-only", action="store_true",
                        help="Zero model calls: list eligible same-target size conflicts")
    parser.add_argument("--depth-direction", choices=("auto", "smaller-is-near", "larger-is-near"),
                        default="smaller-is-near")
    parser.add_argument("--include-depth-t2", action="store_true")
    parser.add_argument("--selection-only", action="store_true",
                        help="Zero model calls: rebuild four internal baselines from the existing checkpoint")
    parser.set_defaults(manual_audit=None)
    args = parser.parse_args()
    for path in (args.queries,):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if not args.image_root.is_dir():
        parser.error(f"Image directory not found: {args.image_root}")
    if min(args.workers, args.extent_workers, args.evidence_workers,
           args.specialist_workers) < 1:
        parser.error("All worker counts must be positive")
    if sum((args.selection_only, args.extent_only, args.extent_plan_only,
            args.evidence_only, args.evidence_plan_only,
            args.specialist_only, args.specialist_plan_only)) > 1:
        parser.error("Choose at most one run mode")
    if args.evidence_limit is not None and args.evidence_limit < 0:
        parser.error("--evidence-limit must be nonnegative")
    if args.specialist_limit is not None and args.specialist_limit < 0:
        parser.error("--specialist-limit must be nonnegative")
    if (any(n < 1 for n in args.specialist_token_budgets)
            or args.specialist_token_budgets != sorted(set(args.specialist_token_budgets))):
        parser.error("--specialist-token-budgets must be positive and strictly increasing")
    if args.specialist_timeout_seconds < 1:
        parser.error("--specialist-timeout-seconds must be positive")
    if args.extent_state is None:
        args.extent_state = args.output_dir / "extent_verifier_checkpoint.json"
    if args.evidence_state is None:
        args.evidence_state = args.output_dir / "candidate_evidence_blind_first_checkpoint.json"
    if args.specialist_state is None:
        args.specialist_state = args.output_dir / "task_specialist_v3_2_new.json"
    if args.v3_work_state is None:
        args.v3_work_state = args.output_dir / "task_specialist_v3_2_legacy.json"
    if args.v3_reference_state is not None and (
            args.v3_reference_state.resolve() == args.v3_work_state.resolve()
            or args.v3_reference_state.resolve() == args.specialist_state.resolve()):
        parser.error("V3 reference checkpoint must be read-only and use a separate path")
    if args.v3_work_state.resolve() == args.specialist_state.resolve():
        parser.error("Old V3 and new V3.2 checkpoints need separate paths")
    if args.manual_audit and not args.manual_audit.is_file():
        parser.error(f"Manual audit file not found: {args.manual_audit}")
    if args.v3_reference_submission and not args.v3_reference_submission.is_file():
        parser.error(f"Old V3 submission not found: {args.v3_reference_submission}")
    return args


def run_original_generator(args, base):
    """Run the full V8 pipeline in process; no companion Python files."""
    original_outputs = args.output_dir / "_original_v8_generation"
    original_outputs.mkdir(parents=True, exist_ok=True)
    argv = [
        str(Path(__file__).resolve()),
        "--queries", str(args.queries),
        "--image-root", str(args.image_root),
        "--state", str(args.state),
        "--output-dir", str(original_outputs),
        "--workers", str(args.workers),
        "--depth-direction", args.depth_direction,
    ]
    if args.include_depth_t2:
        argv.append("--include-depth-t2")
    previous_argv = sys.argv
    try:
        sys.argv = argv
        print("Running the embedded full V8 pipeline; empty checkpoint starts fresh, existing checkpoint resumes.", flush=True)
        base.main()
    finally:
        sys.argv = previous_argv


def check_complete(base, queries, state):
    for phase in ("a_full", "d_full", "scene_a_full"):
        missing = [key for key in queries
                   if not base.triple_record_success(state.get(phase, {}).get(key))]
        if missing:
            raise RuntimeError(
                f"{phase} still has {len(missing)} incomplete keys. Re-run this same command to resume. "
                f"Examples: {missing[:5]}"
            )
    targets = base.ab_pair_targets(queries, state)
    pending = [key for key in targets
               if not base.ab_pair_record_complete(state.get("ab_pair_verify", {}).get(key))]
    if pending:
        raise RuntimeError(
            f"A/B verification still has {len(pending)} incomplete keys. Re-run to resume. "
            f"Examples: {pending[:5]}"
        )
    return len(targets)


def reconstruct_four(base, queries, state, image_root, depth_direction, include_depth_t2):
    # A later targeted-ordinal experiment may have appended RGB9 evidence to
    # the checkpoint. The original V8 target list is derived afresh from its
    # own routing policy; filter extra keys without modifying the checkpoint.
    original_rgb9_targets = set(base.v8_rgb9_target_keys(queries, state))
    scoped_state = dict(state)
    scoped_state["rgb9_extra"] = {
        key: value for key, value in state.get("rgb9_extra", {}).items()
        if key in original_rgb9_targets
    }
    v80, v80_summary, _ = base.build_v8_unified_submission(queries, scoped_state)
    variants, legacy_summary = base.build_triple_submissions(
        queries, scoped_state, image_root,
        depth_direction=depth_direction, include_depth_t2=include_depth_t2,
    )
    v10 = variants["10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"]
    v11 = variants["11_ABLATION_ALL_HARD_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"]
    v41, v41_summary, _ = base.build_v7_ab_submission(queries, v10, scoped_state)
    return {"10": v10, "11": v11, "41": v41, "80": v80}, {
        "original_v8_rgb9_target_count": len(original_rgb9_targets),
        "ignored_later_rgb9_key_count": len(state.get("rgb9_extra", {})) -
        len(scoped_state["rgb9_extra"]),
        "v8_summary": v80_summary,
        "v41_summary": v41_summary,
        "legacy_summary_routes": legacy_summary.get("route_counts", {}),
    }


def create_outputs(base, queries, state, four, output_dir, reconstruction, manual_audit, extent_plan, extent_records):
    expected = set(queries)
    if any(set(variant) != expected for variant in four.values()):
        raise ValueError("One of the reconstructed 10/11/41/80 outputs is incomplete")
    main, conservative = {}, {}
    routes_main, routes_conservative = Counter(), Counter()
    route_by_key = {}
    audit_rows = []
    for key, query_row in queries.items():
        query = str(query_row["query"])
        boxes = {name: four[name][key]["bbox"] for name in ("10", "11", "41", "80")}
        if any(four[name][key].get("query") != query for name in boxes):
            raise ValueError(f"Generated variant query mismatch: {key}")
        ir_record = state.get("ir_joint", {}).get(key)
        choice_main, route_main = choose(query, boxes, ir_record, semantic_part_scope=True)
        choice_conservative, route_conservative = choose(
            query, boxes, ir_record, semantic_part_scope=False,
        )
        choice_main, route_main = apply_extent_choice(
            key, boxes, choice_main, route_main, extent_plan, extent_records,
        )
        choice_conservative, route_conservative = apply_extent_choice(
            key, boxes, choice_conservative, route_conservative,
            extent_plan, extent_records,
        )
        if not valid_box(choice_main) or not valid_box(choice_conservative):
            raise ValueError(f"Invalid selected box: {key}")
        ir_box = ir_record.get("bbox") if isinstance(ir_record, dict) else None
        available = list(boxes.values()) + ([ir_box] if valid_box(ir_box) else [])
        if not any(list(choice_main) == list(box) for box in available):
            raise ValueError(f"Main invented a box outside the predictions: {key}")
        if not any(list(choice_conservative) == list(box) for box in available):
            raise ValueError(f"Conservative variant invented a box: {key}")
        main[key] = {**four["80"][key], "bbox": list(choice_main)}
        conservative[key] = {**four["80"][key], "bbox": list(choice_conservative)}
        routes_main[route_main] += 1
        route_by_key[key] = route_main
        routes_conservative[route_conservative] += 1
        if (choice_main != boxes["80"] or choice_conservative != boxes["80"]
                or choice_main != choice_conservative):
            audit_rows.append({
                "key": key, "query": query, "bbox_10": boxes["10"], "bbox_11": boxes["11"],
                "bbox_41": boxes["41"], "bbox_80": boxes["80"],
                "bbox_ir": ir_box if valid_box(ir_box) else None,
                "main": list(choice_main), "main_route": route_main,
                "conservative": list(choice_conservative),
                "conservative_route": route_conservative,
                "iou_main_vs_80": iou(choice_main, boxes["80"]),
            })

    summary = {
        "warning": "Two unvalidated selectors. No competition score or GT is inferred here.",
        "query_count": len(queries), "reconstruction": reconstruction,
        "extent_candidates": len(extent_plan),
        "extent_verifier_success": sum(
            extent_records.get(k, {}).get("status") == "success"
            and extent_records.get(k, {}).get("signature") == row["signature"]
            for k, row in extent_plan.items()
        ),
        "main_route_counts": dict(routes_main),
        "conservative_route_counts": dict(routes_conservative),
        "main_changes_vs_80": sum(main[k]["bbox"] != four["80"][k]["bbox"] for k in queries),
        "conservative_changes_vs_80": sum(
            conservative[k]["bbox"] != four["80"][k]["bbox"] for k in queries),
        "main_vs_conservative_difference_count": sum(
            main[k]["bbox"] != conservative[k]["bbox"] for k in queries),
    }

    final_dir = output_dir / "FINAL_TWO_CANDIDATES"
    internal_dir = output_dir / "_reconstructed_10_11_41_80"
    final_dir.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)
    for name, submission in four.items():
        base.atomic_write_json(internal_dir / f"reconstructed_{name}.json", submission)
    base.atomic_write_json(final_dir / MAIN_NAME, main)
    base.atomic_write_json(final_dir / CONSERVATIVE_NAME, conservative)
    for filename in (MAIN_NAME, CONSERVATIVE_NAME):
        zip_path = final_dir / filename.replace(".json", ".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(final_dir / filename, arcname="submission.json")
    base.atomic_write_json(final_dir / "00_SELECTION_SUMMARY.json", summary)
    base.atomic_write_json(final_dir / "00_CHANGED_KEYS_AUDIT.json", audit_rows)
    print(json.dumps({k: v for k, v in summary.items() if k != "reconstruction"},
                     ensure_ascii=False, indent=2), flush=True)
    print("Main:", (final_dir / MAIN_NAME).resolve(), flush=True)
    print("Conservative:", (final_dir / CONSERVATIVE_NAME).resolve(), flush=True)
    print("Audit:", (final_dir / "00_CHANGED_KEYS_AUDIT.json").resolve(), flush=True)
    print("Main ZIP:", (final_dir / MAIN_NAME.replace(".json", ".zip")).resolve(), flush=True)
    print("Conservative ZIP:", (final_dir / CONSERVATIVE_NAME.replace(".json", ".zip")).resolve(), flush=True)
    return main, route_by_key


def _evidence_signature(row):
    payload = json.dumps(
        [EVIDENCE_LOGIC_VERSION, row["query"], row["visible"],
         row["baseline"], [c["bbox"] for c in row["candidates"]]],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evidence_source_boxes(base, key, state, four, baseline):
    entries = [("8341_pipeline", list(baseline))]
    # The four versions below are reconstructed from the current checkpoint.
    # No previous submission file is read.
    entries += [(name, list(four[name][key]["bbox"]))
                for name in ("41", "10", "11", "80")]
    for obs in base.build_rgb9_observations(key, state):
        box = obs.get("bbox")
        if valid_box(box):
            entries.append(("rgb:" + str(obs.get("source", "unknown")), list(box)))
    return entries


def _evidence_clusters(entries):
    clusters = []
    for source, box in entries:
        if not valid_box(box):
            continue
        matches = [
            (min(iou(box, member) for member in cluster["boxes"]), cluster)
            for cluster in clusters
            if all(iou(box, member) >= .70 for member in cluster["boxes"])
        ]
        if matches:
            cluster = max(matches, key=lambda x: x[0])[1]
            cluster["boxes"].append(box)
            cluster["sources"].append(source)
        else:
            clusters.append({"bbox": box, "boxes": [box], "sources": [source]})
    if not clusters or "8341_pipeline" not in clusters[0]["sources"]:
        raise ValueError("Baseline was lost while clustering candidates")
    return clusters


def build_evidence_plan(base, queries, state, four, baseline, routes):
    plan = {}
    for key, item in queries.items():
        query = str(item["query"])
        route = routes[key]
        # RGB alone cannot verify a thermal/depth answer. Extent already has
        # its own dedicated verifier and must not be judged as a new identity.
        if (_rules.IR_RE.search(query) or route.startswith("extent_")
                or re.search(r"\bdepth\b|\b(?:nearest|closest|farthest|furthest)\b"
                             r".{0,35}\b(?:camera|viewer|viewpoint)\b", query, re.I)):
            continue
        current = list(baseline[key]["bbox"])
        clusters = _evidence_clusters(
            _evidence_source_boxes(base, key, state, four, current))
        alternatives = [c for c in clusters[1:] if iou(c["bbox"], current) < .50]
        if not alternatives:
            continue
        alternatives.sort(key=lambda c: (
            -sum(s.startswith("rgb:") for s in c["sources"]),
            -len(c["sources"]), c["bbox"],
        ))
        ordered = [clusters[0]] + alternatives
        row = {
            "key": key, "visible": str(item["visible"]), "query": query,
            "baseline": current, "baseline_route": route,
            "candidates": [
                {"bbox": c["bbox"], "sources": c["sources"],
                 "raw_vote_count": sum(s.startswith("rgb:") for s in c["sources"])}
                for c in ordered
            ],
        }
        row["signature"] = _evidence_signature(row)
        plan[key] = row
    return plan


def _evidence_image_pair(base, image, row, order):
    boxes = [c["bbox"] for c in row["candidates"]]
    label_to_idx = {label + 1: idx for label, idx in enumerate(order)}
    marked = base.draw_numbered_candidates(image, boxes, label_to_idx)
    tile, cols = 320, 3
    count = len(order)
    montage = base.Image.new("RGB", (cols * tile, math.ceil(count / cols) * tile), "white")
    w, h = image.size
    for label, idx in label_to_idx.items():
        box = boxes[idx]
        cx = (box[0] + box[2]) * w / 2
        cy = (box[1] + box[3]) * h / 2
        half_w = max(55, (box[2] - box[0]) * w * 1.25)
        half_h = max(55, (box[3] - box[1]) * h * 1.25)
        left = max(0, int(cx - half_w))
        top = max(0, int(cy - half_h))
        right = min(w, max(left + 1, int(cx + half_w)))
        bottom = min(h, max(top + 1, int(cy + half_h)))
        crop = image.crop((left, top, right, bottom)).convert("RGB")
        crop.thumbnail((tile - 16, tile - 38), base.Image.Resampling.LANCZOS)
        x = ((label - 1) % cols) * tile
        y = ((label - 1) // cols) * tile
        montage.paste(crop, (x + (tile - crop.width) // 2, y + 28))
        draw = ImageDraw.Draw(montage)
        draw.text((x + 10, y + 7), f"Candidate {label}", fill="black")
    return [base.image_to_b64(marked), base.image_to_b64(montage)]


def _evidence_prompt(row, reference_label=None):
    ordinal = bool(_rules.ORDINAL_RE.search(row["query"]))
    special = (
        "For an ordinal expression, count only matching objects you can actually see. "
        "Do not claim that an unseen object is absent. A missing or obscured object "
        "can change the rank; report a contradiction only when it is visible. "
        if ordinal else ""
    )
    common = (
        "The first RGB image shows numbered candidate boxes. The second image "
        "magnifies each corresponding region. Both show the SAME original scene. "
        "Numbers are anonymous; do not use vote counts or prior model outputs.\n"
        f'TARGET QUERY: "{row["query"]}"\n'
        "Determine what object is actually inside each candidate, then compare "
        "the requested object, its attributes, its parent if it is a part, "
        "and the specified spatial relation. A box on a bicycle cannot satisfy "
        "a request for a camera. A box on the right animal's wrong foot cannot "
        "satisfy a request for its right hind foot.\n"
        + special
    )
    if reference_label is None:
        return (
            common
            + "Select the candidate that best matches the TARGET QUERY. "
            "None of the candidates is designated as the previous answer. "
            "Look at the whole image and the magnified regions; avoid choosing "
            "a box merely because it is first, larger, or more visually salient. "
            "If several boxes describe the same object, prefer the one whose "
            "extent matches the noun requested in the query. "
            "Return ONLY one JSON object with exactly these fields: "
            '{"choice":1,"reference_error":"none","visible_evidence":"short observation"}. '
            "choice is a displayed candidate number; reference_error is none "
            "because no reference is identified in this round."
        )
    return (
        common
        + f"Current reference is candidate {reference_label}.\n"
        "A blind first review chose another candidate. Independently compare it "
        "with the current reference. Choose the alternative only if you can name "
        "a concrete visible error in the reference and show why the alternative "
        "satisfies the query. Otherwise keep the reference. "
        "Return ONLY one JSON object with exactly these fields: "
        '{"choice":1,"reference_error":"none","visible_evidence":"short observation"}. '
        "choice is a displayed candidate number. reference_error must be one of "
        "none, wrong_category, wrong_instance, wrong_attribute, wrong_relation, "
        "wrong_parent, wrong_part, ordinal_contradiction, wrong_extent."
    )


def _parse_evidence_reply(base, raw, count):
    parsed = base.load_last_json_candidate(str(raw or ""))
    if not isinstance(parsed, dict):
        return None
    choice = parsed.get("choice")
    if isinstance(choice, str) and choice.isdigit():
        choice = int(choice)
    error = str(parsed.get("reference_error", "")).strip().lower()
    evidence = str(parsed.get("visible_evidence", "")).strip()
    if isinstance(choice, int) and 1 <= choice <= count and (
        error in EVIDENCE_ALLOWED_ERRORS or error == "none"
    ) and evidence:
        return {"choice": choice, "reference_error": error,
                "visible_evidence": evidence[:350]}
    return None


def _call_evidence_round(base, client, images, prompt, count):
    attempts = []
    for budget in EVIDENCE_TOKEN_BUDGETS:
        try:
            response = base.create_multi_image_completion(
                client, images, prompt, budget, temperature=0.0,
            )
            raw = response.choices[0].message.content or ""
            parsed = _parse_evidence_reply(base, raw, count)
            attempts.append({
                "max_tokens": budget,
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "raw_preview": str(raw)[:350], "parsed": parsed,
            })
            if parsed is not None:
                return parsed, attempts
        except Exception as exc:
            attempts.append({"max_tokens": budget,
                             "error": f"{type(exc).__name__}:{exc}"})
    return None, attempts


def _verify_evidence_one(base, client, item, image_root, row):
    try:
        image_path = base.resolve_image_path(image_root, item["visible"])
        image = base.load_rgb(image_path)
    except Exception as exc:
        return {"status": "failed", "signature": row["signature"],
                "error": f"image:{type(exc).__name__}:{exc}"}
    count = len(row["candidates"])
    first_order = list(range(count))
    first_images = _evidence_image_pair(base, image, row, first_order)
    first, first_attempts = _call_evidence_round(
        base, client, first_images, _evidence_prompt(row), count)
    result = {"signature": row["signature"], "first": first,
              "first_attempts": first_attempts, "status": "kept_blind"}
    if first is None:
        result["status"] = "failed"
        return result
    first_idx = first_order[first["choice"] - 1]
    if first_idx == 0:
        return result
    result["status"] = "rejected_after_check"
    second_order = list(reversed(first_order))
    second_images = _evidence_image_pair(base, image, row, second_order)
    reference_label = second_order.index(0) + 1
    second, second_attempts = _call_evidence_round(
        base, client, second_images,
        _evidence_prompt(row, reference_label), count)
    result.update(second=second, second_attempts=second_attempts)
    if (second is not None
            and second_order[second["choice"] - 1] == first_idx
            and second["reference_error"] in EVIDENCE_ALLOWED_ERRORS):
        result.update(status="confirmed_change", chosen_index=first_idx)
    return result


def run_evidence_verifier(base, args, queries, plan):
    path = args.evidence_state
    qhash = sha256_file(args.queries)
    if path.is_file():
        state = base.read_json(path)
        if state.get("queries_sha256") != qhash or not isinstance(state.get("records"), dict):
            raise ValueError("Candidate evidence checkpoint does not match queries.json")
    else:
        state = {"queries_sha256": qhash, "logic_version": EVIDENCE_LOGIC_VERSION,
                 "records": {}}
    records = state["records"]
    # A failed Evidence verification falls back to the existing baseline box.
    # Do not spend another API call on it during resume.
    completed_statuses = {"kept_blind", "rejected_after_check", "confirmed_change", "failed"}
    complete = [key for key, row in plan.items()
                if (records.get(key, {}).get("signature") == row["signature"]
                    and records.get(key, {}).get("status") in completed_statuses)]
    pending = [key for key, row in plan.items()
               if (records.get(key, {}).get("signature") != row["signature"]
                   or records.get(key, {}).get("status") not in completed_statuses)]
    if args.evidence_keys:
        requested = set(args.evidence_keys)
        missing = requested - set(plan)
        if missing:
            raise ValueError(f"Keys are not eligible for RGB evidence: {sorted(missing)[:10]}")
        pending = [key for key in pending if key in requested]
    if args.evidence_limit is not None:
        pending = pending[:args.evidence_limit]
    print(f"[evidence] eligible={len(plan)} cached_done_or_failed={len(complete)} "
          f"pending_this_run={len(pending)}", flush=True)
    if not pending:
        return records
    if base.OpenAI is None:
        raise RuntimeError("openai Python SDK is required for candidate evidence calls")
    client = base.OpenAI(api_key=base.API_KEY, base_url=base.API_BASE_URL,
                         timeout=base.API_TIMEOUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.evidence_workers, len(pending))) as pool:
        futures = {pool.submit(_verify_evidence_one, base, client,
                               queries[key], args.image_root, plan[key]): key
                   for key in pending}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as exc:
                rec = {"status": "failed", "signature": plan[key]["signature"],
                       "error": f"worker:{type(exc).__name__}:{exc}"}
            records[key] = rec
            base.atomic_write_json(path, state)
            if done <= 10 or done % 25 == 0 or rec["status"] == "confirmed_change":
                print(f"  evidence {done}/{len(pending)} {key} {rec['status']}", flush=True)
    return records


def create_evidence_output(base, queries, baseline, plan, records, output_dir,
                           manual_audit=None):
    final = {key: dict(row) for key, row in baseline.items()}
    changed = []
    statuses = Counter()
    for key, row in plan.items():
        rec = records.get(key, {})
        if rec.get("signature") != row["signature"]:
            statuses["pending"] += 1
            continue
        statuses[rec.get("status", "unknown")] += 1
        if rec.get("status") != "confirmed_change":
            continue
        idx = rec.get("chosen_index")
        if not isinstance(idx, int) or not 0 < idx < len(row["candidates"]):
            raise ValueError(f"Invalid candidate index for {key}")
        box = list(row["candidates"][idx]["bbox"])
        if iou(box, row["baseline"]) >= .50:
            raise ValueError(f"Evidence changed within the same identity for {key}")
        final[key]["bbox"] = box
        changed.append({"key": key, "query": row["query"],
                        "baseline": row["baseline"], "new_bbox": box,
                        "chosen_sources": row["candidates"][idx]["sources"],
                        "baseline_route": row["baseline_route"],
                        "first": rec.get("first"), "second": rec.get("second")})
    if set(final) != set(queries) or any(not valid_box(row.get("bbox")) for row in final.values()):
        raise ValueError("Evidence output is incomplete or contains invalid boxes")
    target_dir = output_dir / "FINAL_EVIDENCE_CANDIDATE"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / EVIDENCE_NAME
    base.atomic_write_json(target, final)
    with zipfile.ZipFile(target.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(target, arcname="submission.json")
    base.atomic_write_json(target_dir / "00_EVIDENCE_CHANGED_KEYS.json", changed)
    summary = {"query_count": len(queries), "eligible": len(plan),
               "changed": len(changed), "status_counts": dict(statuses),
               "source": "full V6/V7.2/V8 generation plus IR-first extent selector",
               "note": "No human labels or prior submission file used in selection."}
    base.atomic_write_json(target_dir / "00_EVIDENCE_SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Evidence ZIP:", target.with_suffix(".zip").resolve(), flush=True)
    return final, summary


_V22_ORDINAL_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b",
    re.I,
)


def _v22_count_start_side(query):
    text = re.sub(r"[-_]+", " ", str(query).lower())
    if re.search(r"right\s+to\s+left|from\s+(?:the\s+)?right\b", text):
        return "right"
    if re.search(r"left\s+to\s+right|from\s+(?:the\s+)?left\b", text):
        return "left"
    return None


def create_v22_output(base, queries, original_main, v2, v2_summary, output_dir,
                      manual_audit=None):
    """Select from boxes generated in this run; never read prior submissions."""
    if v2_summary["status_counts"].get("pending", 0):
        print("V2.2 not emitted: evidence verification is still pending; resume this script.",
              flush=True)
        return
    if set(original_main) != set(v2) or set(v2) != set(queries):
        raise ValueError("V2.2 input key sets are inconsistent")
    chosen = {}
    changed = []
    rollback = []
    directional_v2 = []
    directional_main = []
    other_ordinal_main = []
    for key in queries:
        old = original_main[key]
        new = v2[key]
        if {k: v for k, v in old.items() if k != "bbox"} != {
            k: v for k, v in new.items() if k != "bbox"
        }:
            raise ValueError(f"V2 changed non-bbox fields at {key}")
        selected = new
        if old["bbox"] != new["bbox"]:
            changed.append(key)
            query = str(queries[key]["query"])
            ordinal = _V22_ORDINAL_RE.search(query)
            if ordinal:
                side = _v22_count_start_side(query)
                if side and ordinal.group(0).lower() != "first":
                    old_cx = (old["bbox"][0] + old["bbox"][2]) / 2
                    new_cx = (new["bbox"][0] + new["bbox"][2]) / 2
                    toward_start = new_cx > old_cx if side == "right" else new_cx < old_cx
                    if abs(new_cx - old_cx) >= .01 and toward_start:
                        directional_v2.append(key)
                    else:
                        selected = old
                        directional_main.append(key)
                else:
                    selected = old
                    other_ordinal_main.append(key)
                if selected is old:
                    rollback.append(key)
        chosen[key] = selected
    if any(not valid_box(row.get("bbox")) for row in chosen.values()):
        raise ValueError("V2.2 contains an invalid bbox")
    target_dir = output_dir / "FINAL_V2_2_DIRECTIONAL_PRIOR"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "submission_V2_2_DIRECTIONAL_ORDINAL_PRIOR.json"
    base.atomic_write_json(target, chosen)
    with zipfile.ZipFile(target.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(target, arcname="submission.json")
    audit = {
        "query_count": len(chosen),
        "policy": "ordinary=V2; changed ordinal=MAIN except rank>=2 explicit horizontal order, where candidate nearer count start wins",
        "v2_changed_vs_main": len(changed),
        "v2_changes_retained": len(changed) - len(rollback),
        "ordinal_rollbacks": len(rollback),
        "directional_v2_selected_keys": directional_v2,
        "directional_main_selected_keys": directional_main,
        "other_ordinal_main_selected_keys": other_ordinal_main,
        "ordinal_rollback_keys": rollback,
        "warning": "This heuristic was informed by manual examples; no competition score is inferred.",
    }
    base.atomic_write_json(target_dir / "00_V2_2_SELECTION_AUDIT.json", audit)
    print("V2.2 ZIP:", target.with_suffix(".zip").resolve(), flush=True)
    print("V2.2 audit:", (target_dir / "00_V2_2_SELECTION_AUDIT.json").resolve(),
          flush=True)


SPECIALIST_LOGIC_VERSION = 2
SPECIALIST_PAIR_PROMPT_VERSION = "ordinal_extent_pair_v2_fresh_first"
SPECIALIST_BUDGETS = (8192, 16384, 32768)
SPECIALIST_TIMEOUT_SECONDS = 900
SPECIALIST_ORDINAL = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"leftmost|rightmost|topmost|bottommost|uppermost|lowermost|"
    r"highest|lowest)\b|"
    r"\b(?:farthest|furthest)\s+(?:to\s+the\s+)?(?:left|right)\b|"
    r"\b(?:left|right|top|bottom)\s+to\s+(?:left|right|top|bottom)\b", re.I)
SPECIALIST_PLURAL_HEAD = re.compile(
    r"^\s*(?:the|a|an)?\s*(?:two|three|four|five|six|seven|eight|nine|"
    r"ten|both|pair\s+of)\b", re.I)
SPECIALIST_SINGLE_PAIR = re.compile(
    r"^\s*(?:the|a|an)?\s*pair\s+of\s+"
    r"(?:(?:black|white|red|blue|green|gray|grey|dark|light|long|short)\s+){0,3}"
    r"(?:jeans|pants|trousers|shorts|glasses|scissors)\b", re.I)
SPECIALIST_COMPOUND_NUMBER = re.compile(
    r"^\s*(?:the|a|an)?\s*(?:two|three|four|five|six|seven|eight|nine|ten)[\s-]+"
    r"(?:wheeled|legged|headed|door|storey|story|tiered|seater)\b", re.I)
SPECIALIST_POSSESSIVE_PART = re.compile(
    r"^\s*(?:the|a|an)?\s*[\w-]+'s\s+(?:(?:left|right|front|hind|"
    r"upper|lower|black|white|red|blue|green|gray|grey|small|large)\s+){0,4}"
    r"(?:fur|tail|feathers?|wings?|legs?|feet|foot|paws?|hands?|"
    r"arms?|eyes?|ears?|head|hump|horns?|shoes?|hats?|trunk)\b", re.I)
SPECIALIST_PART_HEAD = re.compile(
    r"^\s*(?:the|a|an)?\s*(?:(?:left|right|front|hind|rear|upper|lower|"
    r"uppermost|lowermost|first|second|third|black|white|red|blue|"
    r"green|grey|gray|dark|light|thick|thickest|vertical|lowest|highest|"
    r"small|large|wooden|slatted|curved|metal|window|tree)\s+){0,6}"
    r"(?:beak|tail|feathers?|wings?|legs?|feet|foot|paws?|hands?|arms?|"
    r"eyes?|ears?|head|hump|horns?|shoes?|hats?|fur|trunk|"
    r"mouth|nose|neck|sections?|portions?|frames?|rims?|wheels?|mirrors?|"
    r"license\s+plates?|number\s+plates?|door\s+handle)\b", re.I)
SPECIALIST_RELATION = re.compile(
    r"\b(?:in\s+front\s+of|behind|between|beside|next\s+to|"
    r"to\s+the\s+(?:left|right)\s+of|above|below|under|"
    r"closest\s+to|nearest\s+to|farthest\s+from|"
    r"held\s+by|mounted\s+on|attached\s+to|carried\s+by|"
    r"worn\s+by|supported\s+by)\b", re.I)
def _specialist_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def classify_specialist(query, boxes):
    """Broad, compositional routing. No image IDs or hand-labelled answers."""
    q = str(query)
    flags = {
        "ordinal": bool(SPECIALIST_ORDINAL.search(q)),
        "plural": bool(SPECIALIST_PLURAL_HEAD.search(q))
                  and not SPECIALIST_SINGLE_PAIR.search(q)
                  and not SPECIALIST_COMPOUND_NUMBER.search(q),
        "part": bool(SPECIALIST_PART_HEAD.search(q)
                     or SPECIALIST_POSSESSIVE_PART.search(q)),
        "relation": bool(SPECIALIST_RELATION.search(q)),
    }
    extent = any(
        iou(a, b) >= .18 and min(_specialist_area(a), _specialist_area(b)) > 0
        and max(_specialist_area(a), _specialist_area(b)) /
        min(_specialist_area(a), _specialist_area(b)) >= 1.6
        and (min(a[2], b[2]) - max(a[0], b[0])) > 0
        and (min(a[3], b[3]) - max(a[1], b[1])) > 0
        for i, a in enumerate(boxes) for b in boxes[i + 1:]
    )
    flags["extent"] = extent
    if flags["ordinal"]:
        task = "ordinal"
    elif flags["plural"]:
        task = "plural"
    elif flags["part"]:
        task = "part"
    elif flags["relation"]:
        task = "relation"
    elif extent:
        task = "extent"
    else:
        task = "identity"
    return task, flags


def build_specialist_plan(base, queries, state, four, v2):
    plan = {}
    for key, item in queries.items():
        query = str(item["query"])
        # Existing IR/Depth routing is preserved. These modalities are not
        # re-interpreted by an RGB-only specialist call.
        depth_type = base.classify_depth_query(query).get("type")
        if (_rules.IR_RE.search(query)
                or depth_type in ("T1_STRICT", "T2_IMPLICIT", "T3_WEAK")):
            continue
        baseline = list(v2[key]["bbox"])
        entries = _evidence_source_boxes(base, key, state, four, baseline)
        for source in ("a_full", "d_full", "scene_a_full"):
            native = state.get(source, {}).get(key, {})
            box = native.get("bbox") if isinstance(native, dict) else None
            if valid_box(box):
                entries.append((source, list(box)))
        candidates = [{"bbox": baseline, "sources": ["v2_baseline"]}]
        for source, box in entries:
            if not valid_box(box):
                continue
            existing = next((c for c in candidates if iou(c["bbox"], box) >= .90), None)
            if existing is not None:
                if source not in existing["sources"]:
                    existing["sources"].append(source)
            else:
                candidates.append({"bbox": list(box), "sources": [source]})
        task, flags = classify_specialist(query, [c["bbox"] for c in candidates])
        # A semantic category alone does not justify another model call.
        # Only verify keys with a material candidate disagreement, including
        # same-target extent conflicts whose IoU falls below this threshold.
        conflict = any(iou(c["bbox"], baseline) < .70 for c in candidates[1:])
        if not conflict:
            continue
        # Keep the baseline and the most independently sourced alternatives.
        candidates = candidates[:1] + sorted(
            candidates[1:], key=lambda c: (
                -len(set(c["sources"])),
                -int(any(s in ("a_full", "d_full", "scene_a_full") for s in c["sources"])),
                c["bbox"],
            ),
        )[:7]
        row = {
            "key": key, "visible": str(item["visible"]), "query": query,
            "baseline": baseline, "task": task, "flags": flags,
            "candidates": candidates,
        }
        # Only these task prompts changed. Old checkpoint rows for identity,
        # plural, part and relation retain their signatures and are reused.
        if task in ("ordinal", "extent"):
            row["pair_prompt_version"] = SPECIALIST_PAIR_PROMPT_VERSION
        payload = json.dumps(
            [SPECIALIST_LOGIC_VERSION, row], ensure_ascii=False,
            sort_keys=True, separators=(",", ":"))
        row["signature"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        plan[key] = row
    return plan


def build_specialist_routing_audit(base, queries, four, v2, plan):
    """Show every query's semantic route, including keys not sent to Qwen."""
    rows = {}
    category_counts = Counter()
    skip_counts = Counter()
    for key, item in queries.items():
        query = str(item["query"])
        boxes = [v2[key]["bbox"]] + [four[name][key]["bbox"]
                                       for name in ("10", "11", "41", "80")]
        semantic_task, semantic_flags = classify_specialist(query, boxes)
        category_counts[semantic_task] += 1
        if key in plan:
            route = "specialist"
            task = plan[key]["task"]
            flags = plan[key]["flags"]
        elif _rules.IR_RE.search(query):
            route, task, flags = "preserve_ir", semantic_task, semantic_flags
        else:
            depth_type = base.classify_depth_query(query).get("type")
            if depth_type in ("T1_STRICT", "T2_IMPLICIT", "T3_WEAK"):
                route = "preserve_depth_" + depth_type.lower()
            else:
                route = "no_material_candidate_conflict"
            task, flags = semantic_task, semantic_flags
        if route != "specialist":
            skip_counts[route] += 1
        rows[key] = {"query": query, "semantic_task": semantic_task,
                     "task": task, "flags": flags, "route": route,
                     "candidate_count": len(plan[key]["candidates"])
                     if key in plan else 0}
    return {"query_count": len(queries),
            "semantic_category_counts": dict(category_counts),
            "specialist_task_counts": dict(Counter(
                row["task"] for row in plan.values())),
            "excluded_route_counts": dict(skip_counts),
            "rows": rows,
            "caveat": "Category is a routing label, not evidence of a correct bbox."}


def _specialist_instruction(row):
    flags = row["flags"]
    task = row["task"]
    if task == "ordinal":
        body = (
            "Identify the exact class and qualifiers being ranked. Count only "
            "real matching objects in the full image from the specified side, "
            "including small, occluded and edge-cropped instances. If the "
            "ordinal modifies a parent or an anchor, rank that object first, "
            "then box the part or related target actually requested. Do not "
            "mistake a candidate label for a counted object.")
    elif task == "plural":
        body = (
            "The final target is a group. Identify each requested member in "
            "the original image and enclose the requested members together. "
            "Do not return a box around just one member. Do not include a pole, "
            "wall, or other supporting structure merely because the members "
            "are mounted on it. Check any spatial qualifier on the group.")
    elif task == "part":
        body = (
            "The final box is for the requested part or parts, not the "
            "entire parent. If multiple parts are requested, include all of them. "
            "First identify which parent object satisfies the attributes and "
            "relations; then localize the named part(s) of that same parent. "
            "A correct part on the wrong parent is still wrong.")
    elif task == "relation":
        body = (
            "Separate the object to be boxed from the object used as an anchor. "
            "Find the anchor, then check the requested spatial relationship. "
            "Do not output the anchor's box when the query asks for another "
            "object near, behind, in front of, or between anchors.")
    elif task == "extent":
        body = (
            "Identify exactly what the query asks to box: a whole object, a "
            "part, a detail, or a visible region. A smaller box may omit a "
            "visible portion of that requested target. A larger box may "
            "extend beyond it, even when the extra portion belongs to the "
            "same parent object. Neither tighter nor more complete is "
            "automatically correct.")
    else:
        body = (
            "Check the actual target category, color, action, orientation, "
            "material, and any anchor relationship for each candidate. "
            "A repeated model vote is not visual proof.")
    if flags["part"] and task != "part":
        body += " The final answer is a part; never substitute its parent box."
    if flags["relation"] and task not in ("relation", "ordinal"):
        body += " Resolve any anchor relation before boxing the final target."
    if flags["extent"] and task != "extent":
        body += " After selecting the identity, match the requested visible extent."
    return body


def _specialist_parse_box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in box):
        return None
    if max(box) > 1.0:
        if min(box) < 0 or max(box) > 1000:
            return None
        box = [x / 1000 for x in box]
    return box if valid_box(box) else None


def _specialist_call(base, client, images, prompt, budgets, valid_response):
    attempts = []
    for budget in budgets:
        try:
            response = base.create_multi_image_completion(
                client, images, prompt, budget, temperature=0.0)
            raw = response.choices[0].message.content or ""
            obj = base.load_last_json_candidate(str(raw))
            attempts.append({
                "max_tokens": budget,
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "raw_preview": str(raw)[:500],
            })
            if isinstance(obj, dict) and valid_response(obj):
                return obj, attempts
        except Exception as exc:
            attempts.append({"max_tokens": budget,
                             "error": f"{type(exc).__name__}:{exc}"})
    return None, attempts


def _specialist_ordinal_order(query):
    """Only a presentation order for two boxes; never ordinal GT evidence."""
    q = query.lower()
    rank_words = {
        "first": 1, "second": 2, "third": 3, "fourth": 4,
        "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
        "ninth": 9, "tenth": 10,
    }
    match = re.search(r"\b(?:" + "|".join(rank_words) + r")\b", q)
    rank = rank_words[match.group()] if match else None
    if re.search(r"\b(?:from\s+(?:the\s+)?right|right\s+to\s+left|rightmost)\b", q):
        return rank, 0, True
    if re.search(r"\b(?:from\s+(?:the\s+)?left|left\s+to\s+right|leftmost)\b", q):
        return rank, 0, False
    if re.search(r"\b(?:from\s+(?:the\s+)?bottom|bottom\s+to\s+top|bottommost|lowermost|lowest)\b", q):
        return rank, 1, True
    if re.search(r"\b(?:from\s+(?:the\s+)?top|top\s+to\s+bottom|topmost|uppermost|highest)\b", q):
        return rank, 1, False
    return rank, None, False


def _specialist_pair_boxes(row, direct):
    baseline = list(row["baseline"])
    pair = [("baseline", baseline), ("independent", list(direct))]
    if row["task"] == "extent":
        pair.sort(key=lambda item: _specialist_area(item[1]))
    else:
        _, axis, reverse = _specialist_ordinal_order(row["query"])
        if axis is not None:
            pair.sort(key=lambda item: (item[1][axis] + item[1][axis + 2]) / 2,
                      reverse=reverse)
    return pair


def _specialist_pair_prompt(row, pair):
    query = row["query"]
    if row["task"] == "extent":
        if iou(pair[0][1], pair[1][1]) < .10:
            instruction = (
                "These boxes are spatially separate, so this is likely a "
                "target-identity dispute, not a size dispute. Identify "
                "which boxed object actually satisfies the query. Do not "
                "choose by box size."
            )
        else:
            instruction = (
                "Determine exactly what the query asks to box: the whole "
                "object or a specific part, detail, or visible region. "
                "Box 1 is smaller and Box 2 is larger. Check whether Box 1 "
                "omits any visible part of THAT requested target. Check "
                "whether Box 2 extends beyond THAT requested target, even "
                "if the added area belongs to the same parent object. Do "
                "not assume a complete-object box is correct."
            )
    else:
        rank, axis, _ = _specialist_ordinal_order(query)
        if rank is not None and axis is not None:
            instruction = (
                f"The query asks for rank {rank}. These are only two possible "
                "boxes, NOT the complete list of objects. First identify "
                "the exact class and qualifiers being counted. Box 1 is "
                "nearer the stated counting start than Box 2. Inspect Box 1 "
                f"first: are there exactly {rank - 1} real qualifying "
                "objects before its ranked object? Recheck tiny, partly "
                "occluded and edge-cropped objects before rejecting it. "
                "If its count is too low, then inspect Box 2 in the same "
                "way. If Box 1 already has too many preceding objects, "
                "moving farther in the same ordered class cannot fix that. "
                "When visual counting remains genuinely unclear, Box 1 "
                "has only a slight preference, never certainty. If the "
                "rank applies to a parent or an anchor, count that parent "
                "or anchor before choosing the requested final part/object."
            )
        else:
            instruction = (
                "Identify what noun the ordinal or extremum modifies and "
                "which object or part the query finally asks to box. Compare "
                "the two boxes against the qualifying objects in the full "
                "image. Do not treat a candidate label as a counted object; "
                "for a part of a ranked parent, rank the parent first."
            )
    return (
        "Image 1 is the complete, unmarked RGB image. Image 2 marks only "
        "Box 1 and Box 2 on the SAME image. Box numbers are anonymous and "
        "do not indicate prior votes.\n"
        f'TARGET QUERY: "{query}"\n'
        + instruction + "\n"
        "Choose the better of the two boxes. Return ONLY one JSON object: "
        '{"choice":1,"reason":"short visual observation"}. '
        "choice must be 1 or 2."
    )


def _run_specialist_one(base, client, item, image_root, row, budgets,
                        cached_first=None, legacy_v3=False):
    result = {"signature": row["signature"], "task": row["task"],
              "status": "failed", "stage": "load_image"}
    try:
        image = base.load_rgb(base.resolve_image_path(image_root, item["visible"]))
        clean = base.image_to_b64(image)
        instruction = _specialist_instruction(row)
        if legacy_v3 and row["task"] == "extent":
            instruction = (
                "First decide whether the alternatives are the same object at "
                "different spatial extents. Compare visible target material omitted "
                "by the smaller box with unrelated material added by the larger "
                "box. Neither larger nor smaller is automatically correct."
            )
        first_prompt = (
            "Inspect the unmarked RGB image and independently locate the FINAL "
            "target of this query. " + instruction + "\n"
            f'TARGET QUERY: "{row["query"]}"\n'
            "Return ONLY JSON: "
            '{"bbox_2d":[x1,y1,x2,y2],"target":"short noun phrase",'
            '"visual_basis":"short concrete observation"}. '
            "Coordinates are in the 0-1000 image coordinate range.")
        if (row["task"] in ("ordinal", "extent") and
                isinstance(cached_first, dict) and
                _specialist_parse_box(cached_first.get("bbox_2d")) is not None):
            first, first_attempts = cached_first, []
            result["first_reused_from_checkpoint"] = True
        else:
            first, first_attempts = _specialist_call(
                base, client, [clean], first_prompt, budgets,
                lambda obj: _specialist_parse_box(obj.get("bbox_2d")) is not None)
        result.update(first=first, first_attempts=first_attempts)
        direct = _specialist_parse_box(first.get("bbox_2d")) if first else None
        if row["task"] in ("ordinal", "extent") and not legacy_v3:
            if direct is None:
                result.update(stage="independent_box_missing")
                return result
            if iou(direct, row["baseline"]) >= .90:
                result.update(status="success", stage="complete",
                              route="pairwise_agree_keep_baseline",
                              bbox=list(row["baseline"]), independent_iou=round(
                                  iou(direct, row["baseline"]), 4))
                return result
            pair = _specialist_pair_boxes(row, direct)
            marked = base.draw_numbered_candidates(
                image, [box for _, box in pair], {1: 0, 2: 1})
            pair_prompt = _specialist_pair_prompt(row, pair)
            def valid_pair_choice(obj):
                value = obj.get("choice")
                return value in (1, 2, "1", "2") and not isinstance(value, bool)
            second, second_attempts = _specialist_call(
                base, client, [clean, base.image_to_b64(marked)], pair_prompt,
                budgets, valid_pair_choice)
            result.update(second=second, second_attempts=second_attempts,
                          pair_labels=[source for source, _ in pair])
            if second is None:
                result.update(stage="pair_choice_missing")
                return result
            choice = int(second["choice"])
            chosen_source, chosen_box = pair[choice - 1]
            result.update(status="success", stage="complete",
                          route=f"pairwise_{row['task']}_{chosen_source}",
                          bbox=chosen_box, displayed_label=choice,
                          independent_iou=round(iou(direct, chosen_box), 4))
            return result
        order = list(range(len(row["candidates"])))
        random.Random(int(row["signature"][:16], 16)).shuffle(order)
        numbered, crops = _evidence_image_pair(base, image, row, order)
        second_prompt = (
            "The first image is the unmarked original RGB scene. The second "
            "marks numbered candidate boxes; the third magnifies their regions. "
            "All depict the SAME image. " + instruction + "\n"
            f'TARGET QUERY: "{row["query"]}"\n'
            "Decide which candidate box answers the query. If every candidate "
            "misses the final target or has the wrong extent, give a new box. "
            "Use the visible scene, not how many previous models voted for a box. "
            "Return ONLY JSON: "
            '{"choice":1,"bbox_2d":null,"visual_basis":"short concrete observation"}. '
            "choice is a candidate number starting at 1, or the string \"new\". "
            "For \"new\", bbox_2d must be [x1,y1,x2,y2] in the 0-1000 image "
            "coordinate range. Otherwise bbox_2d may be null.")
        def valid_choice(obj):
            selected = obj.get("choice")
            if isinstance(selected, str) and selected.isdigit():
                selected = int(selected)
            if isinstance(selected, int) and 1 <= selected <= len(order):
                return True
            return (isinstance(selected, str) and selected.lower() == "new"
                    and _specialist_parse_box(obj.get("bbox_2d")) is not None)

        second, second_attempts = _specialist_call(
            base, client, [clean, numbered, crops], second_prompt, budgets,
            valid_choice)
        result.update(second=second, second_attempts=second_attempts)
        choice = second.get("choice") if second else None
        if isinstance(choice, str) and choice.isdigit():
            choice = int(choice)
        if isinstance(choice, int) and 1 <= choice <= len(row["candidates"]):
            original_index = order[choice - 1]
            box = row["candidates"][original_index]["bbox"]
            result.update(status="success", stage="complete", route="candidate",
                          bbox=box, candidate_index=original_index,
                          displayed_label=choice)
        elif isinstance(choice, str) and choice.lower() == "new":
            box = _specialist_parse_box(second.get("bbox_2d"))
            if box:
                result.update(status="success", stage="complete",
                              route="new_box", bbox=box)
        if result["status"] != "success" and direct:
            result.update(status="success", stage="complete",
                          route="direct_fallback", bbox=direct)
        if result["status"] != "success":
            result.update(status="failed", stage="parse_or_choice")
        if direct and result["status"] == "success":
            result["independent_iou"] = round(iou(direct, result["bbox"]), 4)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}:{exc}")
    return result


def run_specialists(base, args, queries, plan):
    path = args.specialist_state
    qhash = sha256_file(args.queries)
    if path.is_file():
        state = base.read_json(path)
        if (state.get("queries_sha256") != qhash
                or state.get("logic_version") != SPECIALIST_LOGIC_VERSION
                or not isinstance(state.get("records"), dict)):
            raise ValueError("Specialist checkpoint has different queries or logic")
    else:
        state = {"queries_sha256": qhash,
                 "logic_version": SPECIALIST_LOGIC_VERSION, "records": {}}
    records = state["records"]
    pending = [key for key, row in plan.items()
               if records.get(key, {}).get("signature") != row["signature"]]
    if args.specialist_keys:
        requested = set(args.specialist_keys)
        unknown = requested - set(plan)
        if unknown:
            raise ValueError(f"Keys not in specialist plan: {sorted(unknown)[:10]}")
        pending = [key for key in pending if key in requested]
    if args.specialist_limit is not None:
        pending = pending[:args.specialist_limit]
    print(f"[specialist] eligible={len(plan)} pending_this_run={len(pending)}",
          flush=True)
    if not pending:
        return records
    if base.OpenAI is None:
        raise RuntimeError("openai Python SDK is required for specialist calls")
    client = base.OpenAI(api_key=base.API_KEY, base_url=base.API_BASE_URL,
                         timeout=args.specialist_timeout_seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(args.specialist_workers, len(pending))) as pool:
        futures = {
            pool.submit(_run_specialist_one, base, client, queries[key],
                        args.image_root, plan[key],
                        args.specialist_token_budgets,
                        None): key for key in pending
        }
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as exc:
                rec = {"signature": plan[key]["signature"], "status": "failed",
                       "error": f"worker:{type(exc).__name__}:{exc}"}
            records[key] = rec
            base.atomic_write_json(path, state)
            if done <= 10 or done % 25 == 0 or rec["status"] != "success":
                print(f"  specialist {done}/{len(pending)} {key} "
                      f"{rec['status']} {rec.get('route', '')}", flush=True)
    return records


def build_legacy_v3_plan(current_plan):
    """Restore the exact pre-V3.1 per-key signatures for V3 decisions."""
    legacy = {}
    for key, current in current_plan.items():
        row = dict(current)
        row.pop("signature", None)
        row.pop("pair_prompt_version", None)
        payload = json.dumps(
            [SPECIALIST_LOGIC_VERSION, row], ensure_ascii=False,
            sort_keys=True, separators=(",", ":"))
        row["signature"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        legacy[key] = row
    return legacy


def run_legacy_v3_positive(base, args, queries, legacy_plan):
    """Rebuild only V3's effective routes; never write the reference file."""
    qhash = sha256_file(args.queries)
    path = args.v3_work_state
    source_path = path if path.is_file() else args.v3_reference_state
    if source_path is not None and source_path.is_file():
        state = base.read_json(source_path)
        if (state.get("queries_sha256") != qhash
                or state.get("logic_version") != SPECIALIST_LOGIC_VERSION
                or not isinstance(state.get("records"), dict)):
            raise ValueError("V3 checkpoint belongs to different queries or logic")
        state = {"queries_sha256": qhash,
                 "logic_version": SPECIALIST_LOGIC_VERSION,
                 "records": dict(state["records"])}
    else:
        if args.v3_reference_state is not None:
            print(f"[V3 reference] optional cache missing: {args.v3_reference_state}; "
                  f"generating only missing V3 positive predictions and saving to {path}.",
                  flush=True)
        state = {"queries_sha256": qhash,
                 "logic_version": SPECIALIST_LOGIC_VERSION, "records": {}}
    records = state["records"]
    needed = {key: row for key, row in legacy_plan.items()
              if row["task"] in ("plural", "extent", "identity")}
    pending = [key for key, row in needed.items()
               if records.get(key, {}).get("signature") != row["signature"]]
    print(f"[V3 positive baseline] needed={len(needed)} pending={len(pending)}",
          flush=True)
    if pending and args.selection_only:
        raise RuntimeError("V3 baseline is incomplete; selection-only cannot call the model")
    if pending:
        if base.OpenAI is None:
            raise RuntimeError("openai Python SDK is required for V3 baseline")
        client = base.OpenAI(api_key=base.API_KEY, base_url=base.API_BASE_URL,
                             timeout=args.specialist_timeout_seconds)
        path.parent.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(args.specialist_workers, len(pending))) as pool:
            futures = {
                pool.submit(_run_specialist_one, base, client, queries[key],
                            args.image_root, needed[key],
                            args.specialist_token_budgets, None, True): key
                for key in pending
            }
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                key = futures[future]
                try:
                    rec = future.result()
                except Exception as exc:
                    rec = {"signature": needed[key]["signature"],
                           "status": "failed", "error": f"worker:{type(exc).__name__}:{exc}"}
                records[key] = rec
                base.atomic_write_json(path, state)
                if done <= 10 or done % 25 == 0 or rec.get("status") != "success":
                    print(f"  V3 {done}/{len(pending)} {key} {rec.get('status')}",
                          flush=True)
    missing = [key for key, row in needed.items()
               if records.get(key, {}).get("signature") != row["signature"]]
    if missing:
        raise RuntimeError(f"V3 baseline records missing: {missing[:10]}")
    return records


def build_frozen_v3_baseline(queries, v2, legacy_plan, legacy_records):
    frozen = {key: dict(value) for key, value in v2.items()}
    selected = {}
    for key, row in legacy_plan.items():
        if row["task"] not in ("plural", "extent", "identity"):
            continue
        rec = legacy_records[key]
        chosen, reason = select_specialist_override(
            row, rec, v2[key]["bbox"], "positive_types")
        if chosen:
            frozen[key]["bbox"] = list(rec["bbox"])
            selected[key] = reason
    if set(frozen) != set(queries):
        raise ValueError("V3 baseline query coverage mismatch")
    return frozen, selected


def verify_frozen_v3_submission(frozen, path):
    if path is None:
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".json")]
            if len(names) != 1:
                raise ValueError("V3 reference ZIP must contain exactly one JSON")
            reference = json.loads(archive.read(names[0]).decode("utf-8-sig"))
    else:
        with path.open("r", encoding="utf-8-sig") as stream:
            reference = json.load(stream)
    if set(reference) != set(frozen):
        raise ValueError("Rebuilt V3 baseline has different keys from 8301 reference")
    different = [key for key in frozen if not valid_box(reference[key].get("bbox"))
                 or any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(
                     frozen[key]["bbox"], reference[key]["bbox"]))]
    if different:
        raise ValueError(
            f"Rebuilt V3 baseline differs from 8301 reference on {len(different)} "
            f"keys, examples: {different[:10]}. Refusing to treat it as 8301.")
    print(f"[V3 baseline] exactly matches reference submission: {len(frozen)} keys",
          flush=True)


def create_v32_output(base, queries, frozen, old_selected, plan, records, output_dir):
    final = {key: dict(value) for key, value in frozen.items()}
    audit = []
    pending = 0
    for key, row in plan.items():
        rec = records.get(key, {})
        if rec.get("signature") != row["signature"]:
            pending += 1
            continue
        if (rec.get("status") != "success"
                or not rec.get("route", "").startswith("pairwise_")
                or not valid_box(rec.get("bbox"))):
            continue
        box = list(rec["bbox"])
        if iou(box, frozen[key]["bbox"]) >= .995:
            continue
        final[key]["bbox"] = box
        audit.append({"key": key, "query": row["query"], "task": row["task"],
                      "old_v3_bbox": frozen[key]["bbox"], "new_v32_bbox": box,
                      "route": rec["route"],
                      "iou": round(iou(box, frozen[key]["bbox"]), 4)})
    if set(final) != set(queries) or any(not valid_box(row.get("bbox"))
                                         for row in final.values()):
        raise ValueError("V3.2 output incomplete or invalid")
    target_dir = output_dir / "FINAL_V3_2_PRESERVE_V3"
    target_dir.mkdir(parents=True, exist_ok=True)
    base.atomic_write_json(target_dir / "00_REBUILT_V3_BASELINE.json", frozen)
    base.atomic_write_json(target_dir / "00_V3_2_CHANGED_KEYS.json", audit)
    summary = {"query_count": len(queries), "v3_preserved_keys": len(old_selected),
               "v3_2_eligible": len(plan), "v3_2_pending": pending,
               "changed_vs_v3": len(audit),
               "changed_by_task": dict(Counter(row["task"] for row in audit)),
               "warning": "New prompt choices are experimental; no score is inferred."}
    base.atomic_write_json(target_dir / "00_V3_2_SUMMARY.json", summary)
    name = ("submission_V3_2_HYBRID.json" if not pending else
            "00_V3_2_PREVIEW_INCOMPLETE.json")
    target = target_dir / name
    base.atomic_write_json(target, final)
    if not pending:
        with zipfile.ZipFile(target.with_suffix(".zip"), "w",
                             zipfile.ZIP_DEFLATED) as archive:
            archive.write(target, arcname="submission.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("V3.2 output:", target.resolve(), flush=True)


def _specialist_intersection_area(a, b):
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0])) *
            max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def select_specialist_override(row, rec, baseline, policy):
    """Select task-level repairs without using key IDs or manual labels.

    The typed-prompt experiment accepts only the new two-box decisions for
    ordinal and extent tasks; all other tasks use the previous positive-type
    policy. The old broad policy remains an explicit ablation.
    """
    if rec.get("status") != "success" or not valid_box(rec.get("bbox")):
        return False, "no_successful_box"
    old, new = baseline, list(rec["bbox"])
    if iou(old, new) >= .995:
        return False, "unchanged"
    if policy == "all":
        return True, "all_v3_ablation"

    task = row["task"]
    old_area = _specialist_area(old)
    new_area = _specialist_area(new)
    if old_area <= 0 or new_area <= 0:
        return False, "invalid_area"
    if (policy == "typed_prompts" and task in ("ordinal", "extent")
            and rec.get("route", "").startswith(f"pairwise_{task}_")):
        return True, f"typed_{task}_two_box_choice"
    independent_iou = rec.get("independent_iou")
    independent_iou = (float(independent_iou)
                       if isinstance(independent_iou, (int, float)) else 0.0)

    if task == "plural":
        # Two independent views must point to the same group, and the final
        # group box must not collapse a correct multi-object box to one item.
        if independent_iou >= .70 and new_area >= .90 * old_area:
            return True, "plural_group_confirmed"
        return False, "plural_unconfirmed_or_shrunk"

    if task == "extent":
        # This only imports a same-target extension. A distant, larger box is
        # an identity switch, not evidence of recovering a clipped object.
        old_covered = _specialist_intersection_area(old, new) / old_area
        if (new_area >= 1.30 * old_area and iou(old, new) >= .20
                and old_covered >= .80):
            return True, "contained_extent_completion"
        return False, "extent_not_same_target_completion"

    if task == "identity":
        if (policy == "positive_types_confirmed_identity"
                and independent_iou < .70):
            return False, "identity_not_confirmed_by_first_pass"
        return True, "ordinary_identity_correction"

    return False, "ordinal_part_or_relation_keep_08285"


def create_specialist_output(base, queries, v2, plan, records, output_dir,
                             manual_audit=None, merge_policy="positive_types"):
    final = {key: dict(value) for key, value in v2.items()}
    changed = []
    statuses = Counter()
    selection_counts = Counter()
    selection_audit = []
    per_task = {}
    for key, row in plan.items():
        rec = records.get(key, {})
        if rec.get("signature") != row["signature"]:
            statuses["pending"] += 1
            continue
        statuses[rec.get("status", "unknown")] += 1
        if rec.get("status") != "success" or not valid_box(rec.get("bbox")):
            continue
        box = list(rec["bbox"])
        if iou(box, v2[key]["bbox"]) >= .995:
            continue
        selected, selection_reason = select_specialist_override(
            row, rec, v2[key]["bbox"], merge_policy)
        selection_counts[selection_reason] += 1
        selection_audit.append({
            "key": key, "query": row["query"], "task": row["task"],
            "route": rec.get("route"), "selected": selected,
            "selection_reason": selection_reason,
            "baseline_bbox": v2[key]["bbox"], "specialist_bbox": box,
            "baseline_specialist_iou": round(iou(v2[key]["bbox"], box), 4),
            "independent_iou": rec.get("independent_iou"),
        })
        if not selected:
            continue
        final[key]["bbox"] = box
        changed.append({
            "key": key, "query": row["query"], "task": row["task"],
            "flags": row["flags"], "old": v2[key]["bbox"], "new": box,
            "route": rec.get("route"), "independent_iou": rec.get("independent_iou"),
            "visual_basis": (rec.get("second") or {}).get("visual_basis"),
        })
    if set(final) != set(queries) or any(
            not valid_box(row.get("bbox")) for row in final.values()):
        raise ValueError("Specialist output incomplete or invalid")
    target_dir = (output_dir / "FINAL_V3_1_TYPED_PROMPTS"
                  if merge_policy == "typed_prompts" else
                  output_dir / "FINAL_V3_SELECTED_FROM_08285")
    target_dir.mkdir(parents=True, exist_ok=True)
    pending = statuses["pending"]
    output_names = {
        "typed_prompts": "submission_V3_1_TYPED_ORDINAL_EXTENT",
        "positive_types": "submission_V3_SELECTED_POSITIVE_TYPES",
        "positive_types_confirmed_identity":
            "submission_V3_SELECTED_CONFIRMED_IDENTITY",
        "all": "submission_V3_ALL_SPECIALIST_ABLATION",
    }
    output_stem = output_names[merge_policy]
    target = target_dir / (
        f"{output_stem}.json" if not pending
        else f"00_{output_stem}_PREVIEW_INCOMPLETE.json")
    base.atomic_write_json(target, final)
    if not pending:
        with zipfile.ZipFile(target.with_suffix(".zip"), "w",
                             zipfile.ZIP_DEFLATED) as archive:
            archive.write(target, arcname="submission.json")
    base.atomic_write_json(
        target_dir / f"00_{output_stem}_SELECTION_AUDIT.json",
        selection_audit,
    )
    summary = {
        "query_count": len(queries), "eligible": len(plan),
        "merge_policy": merge_policy,
        "pending": statuses["pending"], "changed_vs_v2": len(changed),
        "status_counts": dict(statuses),
        "selection_counts": dict(selection_counts),
        "changed_by_task": dict(Counter(row["task"] for row in changed)),
        "changed_by_route": dict(Counter(row["route"] for row in changed)),
        "warning": ("This is a task-level ablation, not a validated score "
                    "improvement. The manual sample is selected and not "
                    "an independent evaluation set."),
    }
    base.atomic_write_json(
        target_dir / f"00_{output_stem}_SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if pending:
        print("Specialist run INCOMPLETE; preview is not a final submission:",
              target.resolve(), flush=True)
    else:
        print("Specialist ZIP:", target.with_suffix(".zip").resolve(), flush=True)


def main():
    args = parse_args()
    base = import_base()
    if not (args.selection_only or args.extent_only or args.extent_plan_only
            or args.evidence_only or args.evidence_plan_only
            or args.specialist_only or args.specialist_plan_only):
        run_original_generator(args, base)
    if not args.state.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.state}")
    queries = base.read_json(args.queries)
    if not isinstance(queries, dict) or not queries:
        raise ValueError("queries.json must be a non-empty mapping")
    state = base.read_json(args.state)
    if state.get("queries_sha256") != sha256_file(args.queries):
        raise ValueError("Checkpoint was built from a different queries.json")
    ab_count = check_complete(base, queries, state)
    four, reconstruction = reconstruct_four(
        base, queries, state, args.image_root, args.depth_direction, args.include_depth_t2,
    )
    reconstruction.update(source_file="embedded_original_V8_V6_V72",
                          source_sha256=_V8_ORIGINAL_SHA256,
                          checkpoint=str(args.state.resolve()),
                          checkpoint_sha256=sha256_file(args.state),
                          ab_target_count=ab_count)
    extent_plan = build_extent_plan(queries, four, state)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base.atomic_write_json(args.output_dir / "00_EXTENT_ELIGIBLE_PLAN.json", extent_plan)
    if args.extent_plan_only:
        print(f"Eligible extent conflicts: {len(extent_plan)}")
        print(f"Plan: {(args.output_dir / '00_EXTENT_ELIGIBLE_PLAN.json').resolve()}")
        return
    if args.extent_state.is_file():
        cached_extent_state = base.read_json(args.extent_state)
        if cached_extent_state.get("queries_sha256") != sha256_file(args.queries):
            raise ValueError("Extent checkpoint belongs to a different queries.json")
        extent_records = cached_extent_state.get("records", {})
    else:
        extent_records = {}
    if not (args.selection_only or args.evidence_plan_only
            or args.specialist_only or args.specialist_plan_only):
        extent_records = run_extent_verifier(
            base, args, queries, extent_plan, args.extent_state,
        )
    if args.specialist_only and any(
            extent_records.get(key, {}).get("signature") != row["signature"]
            for key, row in extent_plan.items()):
        raise RuntimeError(
            "Specialist-only requires a completed extent checkpoint. "
            "Run normal full mode or --extent-only first.")
    original_main, routes = create_outputs(
        base, queries, state, four, args.output_dir,
        reconstruction, args.manual_audit, extent_plan, extent_records)
    evidence_plan = build_evidence_plan(base, queries, state, four, original_main, routes)
    base.atomic_write_json(args.output_dir / "00_EVIDENCE_ELIGIBLE_PLAN.json", evidence_plan)
    if args.extent_plan_only or args.evidence_plan_only:
        print(f"Evidence eligible keys: {len(evidence_plan)}", flush=True)
        return
    if args.selection_only or args.specialist_only or args.specialist_plan_only:
        if args.evidence_state.is_file():
            evidence_state = base.read_json(args.evidence_state)
            if evidence_state.get("queries_sha256") != sha256_file(args.queries):
                raise ValueError("Candidate evidence checkpoint belongs to a different queries.json")
            evidence_records = evidence_state.get("records", {})
        else:
            evidence_records = {}
    else:
        evidence_records = run_evidence_verifier(base, args, queries, evidence_plan)
    v2_final, v2_summary = create_evidence_output(
        base, queries, original_main, evidence_plan,
        evidence_records, args.output_dir, args.manual_audit)
    if ((args.specialist_only or args.specialist_plan_only)
            and v2_summary["status_counts"].get("pending", 0)):
        raise RuntimeError(
            "Specialist-only/plan-only requires a completed V2 evidence checkpoint. "
            "Run the normal full mode or --evidence-only first.")
    create_v22_output(base, queries, original_main, v2_final,
                      v2_summary, args.output_dir, args.manual_audit)
    specialist_plan = build_specialist_plan(base, queries, state, four, v2_final)
    base.atomic_write_json(
        args.output_dir / "00_V3_SPECIALIST_PLAN.json", specialist_plan)
    base.atomic_write_json(
        args.output_dir / "00_V3_CLASSIFICATION_AUDIT.json",
        build_specialist_routing_audit(base, queries, four, v2_final, specialist_plan))
    if args.specialist_plan_only:
        print(f"Specialist targets: {len(specialist_plan)}", flush=True)
        return
    legacy_plan = build_legacy_v3_plan(specialist_plan)
    legacy_records = run_legacy_v3_positive(base, args, queries, legacy_plan)
    frozen_v3, old_selected = build_frozen_v3_baseline(
        queries, v2_final, legacy_plan, legacy_records)
    verify_frozen_v3_submission(frozen_v3, args.v3_reference_submission)
    # V3's selected positive types win first. V3.2 may only act on keys
    # that V3 left unchanged, and only where V3.2 has a genuinely new prompt.
    new_plan = {key: row for key, row in specialist_plan.items()
                if key not in old_selected and row["task"] in ("ordinal", "extent")}
    base.atomic_write_json(
        args.output_dir / "00_V3_2_NEW_PROMPT_PLAN.json", new_plan)
    if args.selection_only or (args.evidence_only and not args.specialist_only):
        if args.specialist_state.is_file():
            specialist_state = base.read_json(args.specialist_state)
            if (specialist_state.get("queries_sha256") != sha256_file(args.queries)
                    or specialist_state.get("logic_version") != SPECIALIST_LOGIC_VERSION):
                raise ValueError("Specialist checkpoint does not match this run")
            specialist_records = specialist_state.get("records", {})
        else:
            specialist_records = {}
    else:
        specialist_records = run_specialists(
            base, args, queries, new_plan)
    create_v32_output(
        base, queries, frozen_v3, old_selected, new_plan, specialist_records,
        args.output_dir)


# The original V3.2 main function above is called by post_main below. Its
# inference, prompts, selectors and output names stay unchanged.

# ---------------------------------------------------------------------------
# V3.2 post-selection experiment. Nothing above this line is changed.
# ---------------------------------------------------------------------------

from collections import defaultdict
from PIL import Image

POST_VERSION = "v32_post_ir_conflict_extent_1"
POST_DEFAULT_BUDGETS = (8192, 16384, 32768)
# Signature version stays unchanged because the conflict prompts and plans
# are unchanged. Old IR and extent cache records are never applied here.
POST_PIPELINE = "v32_conflict_only_no_added_ir_extent_1"
POST_OUTPUT_DIRNAME = "FINAL_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT"
POST_SUBMISSION_NAME = "submission_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT.json"
POST_CONFLICT_MIN_IOU = .80


def _post_hash(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _post_box(value):
    return _specialist_parse_box(value)


def _post_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _post_containment(a, b):
    overlap = _specialist_intersection_area(a, b)
    denom = min(_post_area(a), _post_area(b))
    return overlap / denom if denom > 0 else 0.0


def _post_same_scene(a, b):
    return Path(str(a["visible"])).stem == Path(str(b["visible"])).stem


def _post_load_rgb(base, item, image_root):
    return base.load_rgb(base.resolve_image_path(image_root, item["visible"]))


def _post_aux_path(base, item, image_root, field):
    value = item.get(field)
    if not value or Path(str(value)).stem != Path(str(item["visible"])).stem:
        return None
    path = base.resolve_image_path(image_root, value)
    return path if path.is_file() else None


def _post_call(base, client, images, prompt, budgets, validator):
    attempts = []
    for budget in budgets:
        try:
            response = base.create_multi_image_completion(
                client, images, prompt, budget, temperature=0.0)
            choice = response.choices[0]
            raw = str(choice.message.content or "")
            obj = base.load_last_json_candidate(raw)
            attempts.append({
                "max_tokens": budget,
                "finish_reason": getattr(choice, "finish_reason", None),
                "raw_preview": raw[:350],
            })
            if isinstance(obj, dict) and validator(obj):
                return obj, attempts
        except Exception as exc:
            attempts.append({"max_tokens": budget,
                             "error": f"{type(exc).__name__}:{exc}"})
    return None, attempts


def _post_records(path, queries_hash, baseline_hash):
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8-sig"))
        expected = (POST_VERSION, queries_hash, baseline_hash)
        found = (state.get("logic_version"), state.get("queries_sha256"),
                 state.get("v32_boxes_sha256"))
        if found != expected:
            raise ValueError(
                "Post checkpoint does not match this V3.2 run or prompt version; "
                "choose a NEW --post-state path rather than reusing it")
        for phase in ("ir_scope", "ir_visual", "conflict_text",
                      "conflict_visual", "extent"):
            if not isinstance(state.get(phase), dict):
                raise ValueError(f"Invalid post checkpoint section: {phase}")
        return state
    return {"logic_version": POST_VERSION, "queries_sha256": queries_hash,
            "v32_boxes_sha256": baseline_hash,
            "ir_scope": {}, "ir_visual": {}, "conflict_text": {},
            "conflict_visual": {}, "extent": {}}


def _post_run_phase(base, client, path, state, phase, plan, worker, workers,
                    limit=None):
    # Reuse the old text screening only when its entire scene input is
    # unchanged and it covered a superset of today's stricter pairs.
    # The visual plan below independently rejects all now-ineligible pairs.
    if phase == "conflict_text":
        migrated = 0
        for key, row in plan.items():
            cached = state[phase].get(key, {})
            old_signature = row.get("previous_broad_signature")
            if (old_signature and cached.get("signature") == old_signature
                    and cached.get("signature") != row["signature"]
                    and cached.get("status") in ("success", "failed")):
                allowed = {tuple(sorted(pair)) for pair in row["pairs"]}
                updated = dict(cached, signature=row["signature"])
                updated["pairs"] = [p for p in cached.get("pairs", [])
                                    if tuple(sorted((p.get("key1", ""),
                                                     p.get("key2", "")))) in allowed]
                state[phase][key] = updated
                migrated += 1
        if migrated:
            path.parent.mkdir(parents=True, exist_ok=True)
            base.atomic_write_json(path, state)
            print(f"[post conflict_text] reused_previous_screening={migrated}", flush=True)
    pending = [key for key, row in plan.items()
               if state[phase].get(key, {}).get("signature") != row["signature"]]
    if limit is not None:
        pending = pending[:limit]
    print(f"[post {phase}] eligible={len(plan)} pending_this_run={len(pending)}",
          flush=True)
    if not pending:
        return
    if client is None:
        raise RuntimeError("openai Python SDK required for pending post calls")
    path.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(workers, len(pending))) as pool:
        futures = {pool.submit(worker, base, client, plan[key]): key
                   for key in pending}
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            key = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                record = {"status": "failed",
                          "error": f"worker:{type(exc).__name__}:{exc}"}
            record["signature"] = plan[key]["signature"]
            state[phase][key] = record
            base.atomic_write_json(path, state)
            if n <= 10 or n % 25 == 0 or record.get("status") != "success":
                print(f"  {phase} {n}/{len(pending)} {key} "
                      f"{record.get('status')} {record.get('route', '')}",
                      flush=True)


def _post_candidate_pool(key, selected, checkpoint, v3_records, v32_records):
    candidates = []

    def add(source, box):
        parsed = _post_box(box)
        if parsed is None:
            return
        if not any(iou(parsed, old["bbox"]) >= .995 for old in candidates):
            candidates.append({"source": source, "bbox": parsed})

    add("V3.2_selected", selected)
    for source in ("a_full", "d_full", "scene_a_full", "ir_joint"):
        rec = checkpoint.get(source, {}).get(key, {})
        if isinstance(rec, dict):
            add(source, rec.get("bbox"))
    rgb9 = checkpoint.get("rgb9_extra", {}).get(key, {})
    for source, rec in rgb9.get("predictions", {}).items() if isinstance(rgb9, dict) else ():
        if isinstance(rec, dict):
            add(f"rgb9:{source}", rec.get("bbox"))
    ab = checkpoint.get("ab_pair_verify", {}).get(key, {})
    if isinstance(ab, dict):
        add("ab_pair", ab.get("selected_bbox") or ab.get("bbox"))
    for source, records in (("V3_specialist", v3_records),
                            ("V3.2_specialist", v32_records)):
        rec = records.get(key, {})
        if isinstance(rec, dict):
            add(source, rec.get("bbox"))
            first = rec.get("first") or {}
            if isinstance(first, dict):
                add(f"{source}:independent", first.get("bbox_2d"))
    return candidates


def _post_ir_scope_plan(base, queries):
    plan = {}
    for key, item in queries.items():
        query = str(item["query"])
        # The older auxiliary heuristic also matches dark/night/general
        # entities. This post-layer uses only explicit thermal semantics.
        if _rules.IR_RE.search(query):
            row = {"key": key, "query": query}
            row["signature"] = _post_hash([POST_VERSION, "ir_scope", row])
            plan[key] = row
    return plan


def _post_ir_scope_one(base, client, row, budgets):
    prompt = (
        "Read the FULL grounding query. Decide what the FINAL bounding box "
        "must enclose, not merely what thermal evidence helps find. "
        "Return one of: region = a localized warm/cold area or spot itself; "
        "part = a named physical part such as a hand or ear; "
        "entity = a whole person, animal, vehicle, or other object selected "
        "using temperature. Do not classify a whole animal as region merely "
        "because a small hot area appears on it.\n"
        f'QUERY: "{row["query"]}"\n'
        'Return ONLY JSON: {"scope":"region|part|entity",'
        '"target":"short noun phrase"}.')
    obj, attempts = _post_call(
        base, client, [], prompt, budgets,
        lambda x: x.get("scope") in ("region", "part", "entity"))
    return {"status": "success" if obj else "failed", "answer": obj,
            "attempts": attempts}


def _post_ir_visual_plan(queries, scope_plan, scope_records, current,
                         checkpoint, v3_records, v32_records):
    plan = {}
    for key, scope_row in scope_plan.items():
        scope_rec = scope_records.get(key, {})
        if (scope_rec.get("signature") != scope_row["signature"]
                or scope_rec.get("status") != "success"):
            continue
        scope = scope_rec["answer"]["scope"]
        ir_rec = checkpoint.get("ir_joint", {}).get(key, {})
        ir_box = _post_box(ir_rec.get("bbox")) if isinstance(ir_rec, dict) else None
        # Region/part agreement can still hide a parent-versus-part error.
        # Entity answers already agreeing with IR need no new localization.
        if scope == "entity" and ir_box is not None and iou(
                ir_box, current[key]["bbox"]) >= .70:
            continue
        row = {"key": key, "query": scope_row["query"], "scope": scope,
               "selected": list(current[key]["bbox"]),
               "candidates": _post_candidate_pool(
                   key, current[key]["bbox"], checkpoint,
                   v3_records, v32_records)[:9]}
        row["signature"] = _post_hash([POST_VERSION, "ir_visual", row])
        plan[key] = row
    return plan


def _post_ir_visual_one(base, client, row, item, image_root, budgets):
    aux = _post_aux_path(base, item, image_root, "infrared")
    if aux is None:
        return {"status": "failed", "reason": "missing_or_wrong_id_ir"}
    rgb = _post_load_rgb(base, item, image_root)
    ir = base.load_rgb(aux)
    # Similar image dimensions do not prove pixel-perfect registration.
    rw, rh = rgb.size
    iw, ih = ir.size
    if abs(rw / rh - iw / ih) > 0.05:
        return {"status": "failed", "reason": "rgb_ir_aspect_mismatch"}
    boxes = [c["bbox"] for c in row["candidates"]]
    marked = base.draw_numbered_candidates(
        rgb, boxes, {i + 1: i for i in range(len(boxes))})
    scope = row["scope"]
    instructions = {
        "region": "The FINAL target is the localized thermal REGION. Do not "
                  "expand it to the entire person or object unless the query "
                  "actually asks for that whole object.",
        "part": "The FINAL target is the entire VISIBLE named body/object PART. "
                "Thermal evidence identifies it, but do not box the whole "
                "parent object or only the hottest pixel within the part.",
        "entity": "Thermal evidence identifies WHICH whole entity is intended. "
                  "The FINAL box must cover that entity's visible RGB extent, "
                  "not merely its hottest patch.",
    }
    prompt = (
        "Image 1 is the original RGB image. Image 2 is its same-ID infrared "
        "view. Image 3 shows numbered RGB candidate boxes. Use IR to judge "
        "the thermal condition, but output a box in IMAGE 1's RGB coordinate "
        "system. The views may not be pixel-perfectly registered: never copy "
        "IR pixel coordinates directly.\n"
        f'QUERY: "{row["query"]}"\n'
        f"FINAL SCOPE: {scope}. {instructions[scope]}\n"
        "Pick candidate_index 1..N only if that exact candidate covers the "
        "requested target and extent. Otherwise set candidate_index=0 and "
        "give a newly localized RGB bbox_2d.\n"
        'Return ONLY JSON: {"candidate_index":0,"bbox_2d":'
        '[x1,y1,x2,y2],"evidence":"short concrete observation"}. '
        "Coordinates are 0-1000. If choosing a candidate, bbox_2d may be null.")
    obj, attempts = _post_call(
        base, client,
        [base.image_to_b64(rgb), base.image_to_b64(ir),
         base.image_to_b64(marked)],
        prompt, budgets,
        lambda x: (isinstance(x.get("candidate_index"), int)
                   and not isinstance(x.get("candidate_index"), bool)
                   and (1 <= x["candidate_index"] <= len(boxes)
                        or (x["candidate_index"] == 0 and
                            _post_box(x.get("bbox_2d")) is not None))))
    if obj is None:
        return {"status": "failed", "attempts": attempts}
    idx = obj["candidate_index"]
    box = boxes[idx - 1] if idx else _post_box(obj["bbox_2d"])
    return {"status": "success", "bbox": box,
            "route": "ir_existing_rgb_candidate" if idx else "ir_new_rgb_box",
            "scope": scope, "evidence": str(obj.get("evidence", ""))[:300],
            "attempts": attempts}


def _post_conflict_geometry(a, b):
    # Conflict means two answers nearly share the same box. Containment or
    # nearby centres alone are NOT conflict evidence; extent is a later stage.
    return iou(a, b) >= POST_CONFLICT_MIN_IOU


def _post_old_conflict_geometry_for_cache(a, b):
    """Old geometry ONLY identifies reusable text caches, never new calls."""
    if iou(a, b) >= .65 or _post_containment(a, b) >= .84:
        return True
    cx1, cy1 = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    cx2, cy2 = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    ratio = max(_post_area(a), _post_area(b)) / max(1e-9, min(_post_area(a), _post_area(b)))
    return math.hypot(cx1 - cx2, cy1 - cy2) <= .045 and ratio <= 4


def _post_conflict_text_plan(queries, current):
    groups = defaultdict(list)
    for key, item in queries.items():
        groups[Path(str(item["visible"])).stem].append(key)
    plan = {}
    for scene_id, keys in groups.items():
        if len(keys) < 2:
            continue
        pairs = []
        old_pairs = []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if _post_conflict_geometry(current[a]["bbox"],
                                           current[b]["bbox"]):
                    pairs.append([a, b])
                if _post_old_conflict_geometry_for_cache(current[a]["bbox"],
                                                        current[b]["bbox"]):
                    old_pairs.append([a, b])
        if not pairs:
            continue
        entries = [{"key": k, "query": str(queries[k]["query"]),
                    "bbox": list(current[k]["bbox"])} for k in keys]
        row = {"scene_id": scene_id, "entries": entries, "pairs": pairs}
        row["signature"] = _post_hash([POST_VERSION, "conflict_text", row])
        if old_pairs != pairs:
            old_row = {"scene_id": scene_id, "entries": entries, "pairs": old_pairs}
            row["previous_broad_signature"] = _post_hash([POST_VERSION, "conflict_text", old_row])
        plan[scene_id] = row
    return plan


def _post_conflict_text_one(base, client, row, budgets):
    scene = json.dumps(row["entries"], ensure_ascii=False)
    pair_text = json.dumps(row["pairs"], ensure_ascii=False)
    prompt = (
        "You are finding POSSIBLE semantic conflicts, not deciding boxes. "
        "No image is supplied. A program has already found the listed "
        "same-image answer pairs with overlapping or very close boxes. "
        "Read ALL queries and current answers together. Do not calculate "
        "IoU mentally. For each listed pair decide whether BOTH queries "
        "could reasonably refer to the same object (same_valid), whether "
        "they REQUIRE different objects if at least two eligible objects "
        "exist (must_distinct), or whether that cannot be decided without "
        "seeing the image (needs_image). Part-versus-whole, synonyms, "
        "occlusion, and a scene with only one eligible object are not "
        "automatic contradictions.\n"
        "For must_distinct/needs_image, also choose the modality needed to "
        "resolve the PAIR: RGB, RGB+IR, RGB+Depth, RGB+IR+Depth. Use IR only "
        "for temperature/thermal meaning; use Depth only for camera-distance "
        "or genuinely 3D ordering. Bright is not necessarily hot. Nearest "
        "to a tree is not camera depth. Ordinary ordinal and 2D spatial "
        "questions use RGB. This stage only flags pairs; it changes no box.\n"
        f"ALL QUERIES AND BOXES: {scene}\n"
        f"SUSPECT PAIRS: {pair_text}\n"
        'Return ONLY JSON: {"pairs":[{"key1":"...","key2":"...",'
        '"relation":"same_valid|must_distinct|needs_image",'
        '"modality":"RGB|RGB+IR|RGB+Depth|RGB+IR+Depth"}]}.'
    )
    allowed = {tuple(sorted(p)) for p in row["pairs"]}

    def valid_response(obj):
        pairs = obj.get("pairs")
        return (isinstance(pairs, list) and all(
            isinstance(p, dict)
            and isinstance(p.get("key1"), str)
            and isinstance(p.get("key2"), str)
            and tuple(sorted((p.get("key1"), p.get("key2")))) in allowed
            and p.get("relation") in ("same_valid", "must_distinct", "needs_image")
            and p.get("modality") in ("RGB", "RGB+IR", "RGB+Depth",
                                      "RGB+IR+Depth") for p in pairs))

    obj, attempts = _post_call(base, client, [], prompt, budgets,
                               valid_response)
    if obj is None:
        return {"status": "failed", "attempts": attempts}
    return {"status": "success", "pairs": obj["pairs"],
            "attempts": attempts}


def _post_conflict_visual_plan(text_plan, text_records, current):
    plan = {}
    for scene_id, scene in text_plan.items():
        rec = text_records.get(scene_id, {})
        if (rec.get("signature") != scene["signature"]
                or rec.get("status") != "success"):
            continue
        allowed = {tuple(sorted(pair)) for pair in scene["pairs"]}
        for finding in rec.get("pairs", []):
            if finding.get("relation") == "same_valid":
                continue
            a, b = sorted((finding["key1"], finding["key2"]))
            if (tuple((a, b)) not in allowed
                    or not _post_conflict_geometry(current[a]["bbox"], current[b]["bbox"])):
                continue
            key = f"{a}|{b}"
            row = {"key1": a, "key2": b, "scene_id": scene_id,
                   "relation": finding["relation"],
                   "modality": finding["modality"],
                   "box1": list(current[a]["bbox"]),
                   "box2": list(current[b]["bbox"]),
                   "entries": scene["entries"]}
            row["signature"] = _post_hash([POST_VERSION, "conflict_visual", row])
            plan[key] = row
    return plan


def _post_depth_view(base, item, image_root, rgb, direction):
    if direction == "unknown":
        return None, "depth_direction_unknown"
    path = _post_aux_path(base, item, image_root, "depth")
    if path is None:
        return None, "missing_or_wrong_id_depth"
    try:
        depth, meta = base.load_metric_depth(item, image_root)
        if depth is None:
            return None, "nonmetric_depth"
        import numpy as np
        arr = np.asarray(depth, dtype=np.float32)
        if arr.shape != (rgb.height, rgb.width):
            return None, "depth_shape_mismatch"
        mask = np.isfinite(arr) & (arr > 0)
        if int(mask.sum()) < 100:
            return None, "insufficient_valid_depth"
        lo, hi = np.percentile(arr[mask], [2, 98])
        if hi <= lo:
            return None, "flat_depth"
        pixels = np.zeros(arr.shape, dtype=np.uint8)
        pixels[mask] = (255 * np.clip((arr[mask] - lo) / (hi - lo),
                                     0, 1)).astype(np.uint8)
        return Image.fromarray(pixels, mode="L").convert("RGB"), None
    except Exception as exc:
        return None, f"depth_load:{type(exc).__name__}:{exc}"


def _post_conflict_visual_one(base, client, row, queries, image_root,
                              budgets, depth_direction):
    a, b = row["key1"], row["key2"]
    item = queries[a]
    if not _post_same_scene(item, queries[b]):
        return {"status": "failed", "reason": "not_same_image"}
    rgb = _post_load_rgb(base, item, image_root)
    marked = base.draw_numbered_candidates(
        rgb, [row["box1"], row["box2"]], {1: 0, 2: 1})
    images = [base.image_to_b64(rgb), base.image_to_b64(marked)]
    modality = row["modality"]
    notes = []
    if "IR" in modality:
        path = _post_aux_path(base, item, image_root, "infrared")
        if path is not None:
            ir = base.load_rgb(path)
            if abs(rgb.width / rgb.height - ir.width / ir.height) <= .05:
                images.append(base.image_to_b64(ir))
                notes.append(f"Image {len(images)} is same-ID IR; do not copy its pixels directly to RGB.")
            else:
                return {"status": "failed", "reason": "required_ir_aspect_mismatch"}
        else:
            return {"status": "failed", "reason": "required_ir_unavailable"}
    if "Depth" in modality:
        depth_image, depth_error = _post_depth_view(
            base, item, image_root, rgb, depth_direction)
        if depth_image is not None:
            images.append(base.image_to_b64(depth_image))
            notes.append(
                f"Image {len(images)} is same-ID contrast-stretched metric Depth; "
                f"original numbers are {depth_direction}. The display contrast "
                "does not define RGB color or object identity.")
        else:
            return {"status": "failed", "reason": f"required_depth:{depth_error}"}
    scene = json.dumps(row["entries"], ensure_ascii=False)
    prompt = (
        "Image 1 is the clean RGB image. Image 2 marks the TWO currently "
        "selected boxes. Their labels are not votes. "
        + " ".join(notes) + "\n"
        "This is a REAL suspected conflict: two different queries currently "
        "point to nearly the same object. First inspect the image and decide "
        "whether the scene actually contains distinct eligible targets. "
        "If it does, the shared target cannot satisfy both mutually exclusive "
        "queries. Decide whether the current shared target belongs to "
        "query 1, query 2, neither, or whether both may validly share it. "
        "For every wrong query, locate its correct target on Image 1, even "
        "if NO old candidate covers it. Do not move a box slightly and call "
        "it a different object. Do not invent a correct anchor when both are wrong.\n"
        f'QUERY 1 [{a}]: "{queries[a]["query"]}". Current RGB box: {row["box1"]}\n'
        f'QUERY 2 [{b}]: "{queries[b]["query"]}". Current RGB box: {row["box2"]}\n'
        f"ALL SAME-IMAGE QUERIES/ANSWERS: {scene}\n"
        'Return ONLY JSON: {"anchor":"query1|query2|neither|both|uncertain",'
        '"new_bbox_query1":[x1,y1,x2,y2],'
        '"new_bbox_query2":[x1,y1,x2,y2],'
        '"evidence":"short visible reason"}. '
        "Set a new_bbox field to null when that query is already correct or "
        "when uncertain. Coordinates are 0-1000 on Image 1.")

    def valid_response(obj):
        anchor = obj.get("anchor")
        if anchor not in ("query1", "query2", "neither", "both", "uncertain"):
            return False
        if anchor in ("query1", "neither"):
            if _post_box(obj.get("new_bbox_query2")) is None:
                return False
        if anchor in ("query2", "neither"):
            if _post_box(obj.get("new_bbox_query1")) is None:
                return False
        return True

    obj, attempts = _post_call(base, client, images, prompt, budgets,
                               valid_response)
    if obj is None:
        return {"status": "failed", "attempts": attempts}
    anchor = obj["anchor"]
    new1 = (_post_box(obj.get("new_bbox_query1"))
            if anchor in ("query2", "neither") else None)
    new2 = (_post_box(obj.get("new_bbox_query2"))
            if anchor in ("query1", "neither") else None)
    # Distinct objects may physically overlap. Only reject an effectively
    # identical returned box, rather than treating a high IoU as semantic proof.
    if new1 is not None and iou(new1, row["box1"]) >= .995:
        return {"status": "failed", "reason": "new1_identical_to_current",
                "attempts": attempts}
    if new2 is not None and iou(new2, row["box2"]) >= .995:
        return {"status": "failed", "reason": "new2_identical_to_current",
                "attempts": attempts}
    if new1 is not None and new2 is not None and iou(new1, new2) >= .995:
        return {"status": "failed", "reason": "both_new_boxes_still_shared",
                "attempts": attempts}
    return {"status": "success", "anchor": anchor,
            "new_bbox_query1": new1, "new_bbox_query2": new2,
            "evidence": str(obj.get("evidence", ""))[:300],
            "modality_requested": modality, "modality_notes": notes,
            "attempts": attempts}


def _post_extent_pair(selected, candidate):
    a1, a2 = _post_area(selected), _post_area(candidate)
    if min(a1, a2) <= 0:
        return None
    ratio = max(a1, a2) / min(a1, a2)
    if not 1.50 <= ratio <= 8.0:
        return None
    containment = _post_containment(selected, candidate)
    overlap_iou = iou(selected, candidate)
    if containment < .80 or not .12 <= overlap_iou < .70:
        return None
    cx1, cy1 = (selected[0] + selected[2]) / 2, (selected[1] + selected[3]) / 2
    cx2, cy2 = (candidate[0] + candidate[2]) / 2, (candidate[1] + candidate[3]) / 2
    center = math.hypot(cx1 - cx2, cy1 - cy2)
    if center > .16:
        return None
    small, large = (selected, candidate) if a1 < a2 else (candidate, selected)
    shared_edges = sum(abs(x - y) <= .025 for x, y in zip(small, large))
    # Near-containment or coincident edges suggest an extent dispute; this is
    # only a candidate trigger, never proof that the boxes share one identity.
    if containment < .82 and shared_edges < 2:
        return None
    return {"small": small, "large": large,
            "containment": round(containment, 4),
            "area_ratio": round(ratio, 4),
            "shared_edges": shared_edges, "center_distance": round(center, 4)}


def _post_extent_plan(queries, current, checkpoint, v3_records, v32_records):
    plan = {}
    for key, item in queries.items():
        selected = list(current[key]["bbox"])
        candidates = _post_candidate_pool(
            key, selected, checkpoint, v3_records, v32_records)
        alternatives = []
        for candidate in candidates[1:]:
            pair = _post_extent_pair(selected, candidate["bbox"])
            if pair is None:
                continue
            pair["source"] = candidate["source"]
            pair["candidate_bbox"] = candidate["bbox"]
            alternatives.append(pair)
        if not alternatives:
            continue
        # More shared target material and edge agreement are preferred for the
        # comparison; the model, not this rank, chooses the final extent.
        alternatives.sort(key=lambda x: (
            x["containment"], x["shared_edges"],
            -abs(math.log(x["area_ratio"]) - math.log(2))), reverse=True)
        row = {"key": key, "query": str(item["query"]),
               "selected": selected, "pair": alternatives[0],
               "alternatives": len(alternatives)}
        row["signature"] = _post_hash([POST_VERSION, "extent", row])
        plan[key] = row
    return plan


def _post_extent_one(base, client, row, item, image_root, budgets):
    rgb = _post_load_rgb(base, item, image_root)
    small, large = row["pair"]["small"], row["pair"]["large"]
    marked = _draw_extent_candidates(rgb, small, large)
    prompt = (
        "Image 1 is the clear original RGB image. Image 2 marks two boxes: "
        "A cyan is smaller, B orange is larger. The prior selection has "
        "already identified the target's LOCATION. Your task is ONLY to "
        "decide the visible extent of THAT SAME target; do not switch to "
        "a different object. These boxes may turn out to be different "
        "objects: if so return U.\n"
        f'QUERY: "{row["query"]}"\n'
        "First determine the FINAL requested target from the complete query "
        "in your own words. An ordinal may identify its parent but the "
        "requested box can still be a particular part. Do not classify "
        "scope by isolated words. Then check: Does A omit a visible "
        "portion that belongs to it? Does B add material belonging to "
        "another object or a larger parent when the query asks only for "
        "a component? A large complete object is not automatically correct, "
        "and a small focused patch is not automatically correct. For "
        "thermal region queries, box the region; for a named part, box the "
        "whole visible part; for a complete entity, box its visible entity. "
        "Choose A or B according to the query. U means they are different "
        "targets or the image is genuinely insufficient.\n"
        'Return ONLY JSON: {"requested_target":"short noun phrase",'
        '"small_missing":"visible requested part omitted, or none",'
        '"large_extra":"added material outside the requested target, or none",'
        '"choice":"A|B|U","reason":"short visible difference"}.')
    obj, attempts = _post_call(
        base, client, [base.image_to_b64(rgb), base.image_to_b64(marked)],
        prompt, budgets, lambda x: x.get("choice") in ("A", "B", "U"))
    if obj is None:
        return {"status": "failed", "attempts": attempts}
    choice = obj["choice"]
    box = small if choice == "A" else large if choice == "B" else None
    return {"status": "success", "choice": choice, "bbox": box,
            "route": "extent_small" if choice == "A" else
                     "extent_large" if choice == "B" else "extent_uncertain",
            "reason": str(obj.get("reason", ""))[:300],
            "scope_analysis": {k: str(obj.get(k, ""))[:300] for k in
                               ("requested_target", "small_missing", "large_extra")},
            "attempts": attempts}


def _post_apply_single(phase, plan, records, current, audit):
    for key, row in plan.items():
        rec = records.get(key, {})
        if (rec.get("signature") != row["signature"]
                or rec.get("status") != "success"):
            continue
        box = _post_box(rec.get("bbox"))
        if box is None:
            continue
        old = list(current[key]["bbox"])
        if iou(old, box) >= .995:
            continue
        current[key]["bbox"] = box
        audit.append({"phase": phase, "key": key,
                      "query": current[key]["query"],
                      "old_bbox": old, "new_bbox": box,
                      "old_new_iou": round(iou(old, box), 4),
                      "route": rec.get("route"),
                      "evidence": rec.get("evidence") or rec.get("reason")})


def _post_apply_conflicts(plan, records, current, audit):
    for pair_key, row in plan.items():
        rec = records.get(pair_key, {})
        if (rec.get("signature") != row["signature"]
                or rec.get("status") != "success"):
            continue
        a, b = row["key1"], row["key2"]
        if not _post_conflict_geometry(row["box1"], row["box2"]):
            continue
        # Another pair may already have repaired this answer. Do not apply a
        # stale correction that was generated for its earlier location.
        if (iou(current[a]["bbox"], row["box1"]) < .995
                or iou(current[b]["bbox"], row["box2"]) < .995):
            audit.append({"phase": "conflict", "pair": pair_key,
                          "route": "stale_after_prior_conflict_skipped"})
            continue
        changes = []
        for key, field in ((a, "new_bbox_query1"), (b, "new_bbox_query2")):
            box = _post_box(rec.get(field))
            if box is None or iou(current[key]["bbox"], box) >= .995:
                continue
            old = list(current[key]["bbox"])
            changes.append((key, old, box))
        for key, old, box in changes:
            current[key]["bbox"] = box
            audit.append({"phase": "conflict", "pair": pair_key,
                          "key": key, "query": current[key]["query"],
                          "old_bbox": old, "new_bbox": box,
                          "old_new_iou": round(iou(old, box), 4),
                          "anchor": rec.get("anchor"),
                          "modality": rec.get("modality_requested"),
                          "evidence": rec.get("evidence")})


def _post_remaining(state, phase, plan):
    return sum(state[phase].get(key, {}).get("signature") != row["signature"]
               for key, row in plan.items())


def _post_write_preview(base, folder, current, audit, state, plans,
                        baseline, complete):
    folder.mkdir(parents=True, exist_ok=True)
    result = (folder / POST_SUBMISSION_NAME
              if complete else folder / "00_PREVIEW_INCOMPLETE.json")
    base.atomic_write_json(result, current)
    base.atomic_write_json(folder / "00_POST_CHANGED_KEYS.json", audit)
    summary = {
        "post_logic_version": POST_VERSION,
        "post_pipeline": POST_PIPELINE,
        "enabled_post_stages": ["conflict_text", "conflict_visual"],
        "added_ir_disabled": True,
        "added_extent_disabled": True,
        "conflict_min_iou": POST_CONFLICT_MIN_IOU,
        "query_count": len(current),
        "v32_preserved_file": "FINAL_V3_2_PRESERVE_V3/submission_V3_2_HYBRID.json",
        "plans": {name: len(plan) for name, plan in plans.items()},
        "pending": {name: _post_remaining(state, name, plan)
                    for name, plan in plans.items()},
        "stage_status": {name: dict(Counter(
            state[name].get(key, {}).get("status", "pending")
            for key in plan)) for name, plan in plans.items()},
        "net_changed_vs_v32": sum(
            current[k]["bbox"] != baseline[k]["bbox"] for k in baseline),
        "complete": complete,
        "warning": "Experimental selection; no leaderboard accuracy is inferred.",
    }
    base.atomic_write_json(folder / "00_POST_SUMMARY.json", summary)
    if complete:
        with zipfile.ZipFile(result.with_suffix(".zip"), "w",
                             zipfile.ZIP_DEFLATED) as archive:
            archive.write(result, arcname="submission.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Post output:", result.resolve(), flush=True)
    return result


def _post_cli():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--post-only", action="store_true",
                        help="Use this script's existing completed V3.2 output; no V3.2 calls")
    parser.add_argument("--post-plan-only", action="store_true",
                        help="Zero calls: preview conflict counts; added IR/extent disabled")
    parser.add_argument("--post-state", type=Path,
                        help="Separate checkpoint for ONLY the post-selection layer")
    parser.add_argument("--post-v32-output", type=Path,
                        help="Existing V3.2 generated JSON/ZIP; only usable with --post-only/plan-only")
    parser.add_argument("--post-workers", type=int, default=8)
    parser.add_argument("--post-conflict-iou", type=float, choices=(.70, .80), default=.80,
                        help="Only inspect same-image answer pairs with IoU at least this value")
    parser.add_argument("--post-token-budgets", nargs="+", type=int,
                        default=list(POST_DEFAULT_BUDGETS))
    parser.add_argument("--post-timeout-seconds", type=int, default=900)
    parser.add_argument("--post-limit", type=int,
                        help="Maximum new calls in EACH post phase this run")
    parser.add_argument("--post-depth-direction",
                        choices=("unknown", "smaller-is-near", "larger-is-near"),
                        default="unknown",
                        help="Required for using numerical Depth in post conflicts")
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print("Additional post-stage options:\n" + parser.format_help())
    opts, v32_args = parser.parse_known_args(sys.argv[1:])
    if opts.post_v32_output and not (opts.post_only or opts.post_plan_only):
        parser.error("--post-v32-output requires --post-only or --post-plan-only")
    if opts.post_workers < 1 or opts.post_timeout_seconds < 1:
        parser.error("Post workers and timeout must be positive")
    if opts.post_limit is not None and opts.post_limit < 0:
        parser.error("--post-limit must be nonnegative")
    if (any(x < 1 for x in opts.post_token_budgets)
            or opts.post_token_budgets != sorted(set(opts.post_token_budgets))):
        parser.error("--post-token-budgets must be positive and increasing")
    return opts, v32_args




def post_main():
    global POST_CONFLICT_MIN_IOU
    post_opts, v32_argv = _post_cli()
    POST_CONFLICT_MIN_IOU = post_opts.post_conflict_iou
    previous_argv = sys.argv
    try:
        sys.argv = [previous_argv[0]] + v32_argv
        args = parse_args()
        if not (post_opts.post_only or post_opts.post_plan_only):
            # This is the original V3.2 main copied above. It still creates
            # its own submission before the post layer starts.
            main()
            if (args.extent_plan_only or args.evidence_plan_only
                    or args.specialist_plan_only):
                return
            summary_path = (args.output_dir / "FINAL_V3_2_PRESERVE_V3" /
                            "00_V3_2_SUMMARY.json")
            if not summary_path.is_file():
                raise RuntimeError("V3.2 has not produced its completion summary; resume the original stages")
            core_summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
            if core_summary.get("v3_2_pending", 1):
                raise RuntimeError("V3.2 still has pending predictions; the post layer has not started")
    finally:
        sys.argv = previous_argv

    base = import_base()
    queries = base.read_json(args.queries)
    if not isinstance(queries, dict) or not queries:
        raise ValueError("queries.json must be a non-empty mapping")
    if not args.state.is_file():
        raise FileNotFoundError(f"Original checkpoint missing: {args.state}")
    checkpoint = base.read_json(args.state)
    queries_hash = sha256_file(args.queries)
    if checkpoint.get("queries_sha256") != queries_hash:
        raise ValueError("Original checkpoint belongs to different queries.json")
    v32_path = post_opts.post_v32_output or (
        args.output_dir / "FINAL_V3_2_PRESERVE_V3" / "submission_V3_2_HYBRID.json")
    if not v32_path.is_file():
        raise FileNotFoundError(
            f"V3.2 output missing: {v32_path}. "
            "Normal mode runs the original V3.2 main first, then appends post repair. "
            "Keep the original V3.2 command's checkpoint/output paths; "
            "do not use --post-only unless its completed output already exists. "
            "No alternative V3.2 reconstruction or automatic file discovery was performed.")
    if v32_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(v32_path) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".json")]
            if len(names) != 1:
                raise ValueError("V3.2 ZIP must contain exactly one submission JSON")
            baseline = json.loads(archive.read(names[0]).decode("utf-8-sig"))
    else:
        baseline = base.read_json(v32_path)
    if set(baseline) != set(queries):
        raise ValueError("V3.2 output does not cover exactly these queries")
    for key, item in queries.items():
        row = baseline[key]
        if (row.get("query") != item.get("query")
                or row.get("visible") != item.get("visible")
                or not valid_box(row.get("bbox"))):
            raise ValueError(f"V3.2 output mismatches query or box at {key}")
    # Ensure existing original V3.2 checkpoints are read-only in this phase.
    v3_records = {}
    v32_records = {}
    v3_source = args.v3_work_state if args.v3_work_state.is_file() else args.v3_reference_state
    if v3_source is not None and v3_source.is_file():
        v3_state = base.read_json(v3_source)
        if v3_state.get("queries_sha256") != queries_hash:
            raise ValueError("V3 work checkpoint has wrong queries hash")
        v3_records = v3_state.get("records", {})
    if args.specialist_state.is_file():
        v32_state = base.read_json(args.specialist_state)
        if v32_state.get("queries_sha256") != queries_hash:
            raise ValueError("V3.2 checkpoint has wrong queries hash")
        v32_records = v32_state.get("records", {})

    baseline_hash = _post_hash({k: baseline[k]["bbox"] for k in baseline})
    post_path = post_opts.post_state or args.output_dir / "v32_post_checkpoint.json"
    protected = {args.state.resolve(), args.extent_state.resolve(),
                 args.evidence_state.resolve(), args.specialist_state.resolve(),
                 args.v3_work_state.resolve(), v32_path.resolve()}
    if args.v3_reference_state is not None:
        protected.add(args.v3_reference_state.resolve())
    if post_path.resolve() in protected:
        raise ValueError("--post-state must be separate from ALL original V3.2 files")
    post_state = _post_records(post_path, queries_hash, baseline_hash)
    final_folder = args.output_dir / POST_OUTPUT_DIRNAME
    current = {key: dict(value) for key, value in baseline.items()}
    audit = []
    # Keep disabled-stage plans empty even when old successful records exist.
    # The original V3.2's own IR/extent processing remains untouched.
    plans = {"ir_scope": {}, "ir_visual": {}, "extent": {}}

    if post_opts.post_plan_only:
        plans["conflict_text"] = _post_conflict_text_plan(queries, current)
        final_folder.mkdir(parents=True, exist_ok=True)
        overview = {name: len(plan) for name, plan in plans.items()}
        base.atomic_write_json(final_folder / "00_POST_INITIAL_PLAN_COUNTS.json",
                               overview)
        print(json.dumps(overview, ensure_ascii=False, indent=2), flush=True)
        print("Plan only: no model call, no final submission", flush=True)
        return

    client = (base.OpenAI(api_key=base.API_KEY, base_url=base.API_BASE_URL,
                          timeout=post_opts.post_timeout_seconds)
              if base.OpenAI is not None else None)
    budgets = tuple(post_opts.post_token_budgets)
    # --selection-only retains its original zero-call meaning for the entire
    # script, including the appended layer.
    common = (post_opts.post_workers,
              0 if args.selection_only else post_opts.post_limit)

    print("[post ir_scope/ir_visual] DISABLED: no added IR classification, "
          "visual calls or cached overrides", flush=True)

    conflict_text_plan = _post_conflict_text_plan(queries, current)
    print(f"[post conflict gate] min_iou={POST_CONFLICT_MIN_IOU:.2f} "
          f"scenes={len(conflict_text_plan)} "
          f"pairs={sum(len(row['pairs']) for row in conflict_text_plan.values())}",
          flush=True)
    plans["conflict_text"] = conflict_text_plan
    _post_run_phase(
        base, client, post_path, post_state, "conflict_text", conflict_text_plan,
        lambda b, c, row: _post_conflict_text_one(b, c, row, budgets), *common)
    if _post_remaining(post_state, "conflict_text", conflict_text_plan):
        _post_write_preview(base, final_folder, current, audit, post_state,
                            plans, baseline, False)
        return

    conflict_visual_plan = _post_conflict_visual_plan(
        conflict_text_plan, post_state["conflict_text"], current)
    plans["conflict_visual"] = conflict_visual_plan
    _post_run_phase(
        base, client, post_path, post_state, "conflict_visual",
        conflict_visual_plan,
        lambda b, c, row: _post_conflict_visual_one(
            b, c, row, queries, args.image_root, budgets,
            post_opts.post_depth_direction), *common)
    if _post_remaining(post_state, "conflict_visual", conflict_visual_plan):
        _post_write_preview(base, final_folder, current, audit, post_state,
                            plans, baseline, False)
        return
    _post_apply_conflicts(conflict_visual_plan,
                          post_state["conflict_visual"], current, audit)

    print("[post extent] DISABLED: no added extent calls or cached overrides",
          flush=True)

    if (set(current) != set(queries)
            or any(not valid_box(row.get("bbox")) for row in current.values())):
        raise RuntimeError("Post result does not contain one legal box per query")
    _post_write_preview(base, final_folder, current, audit, post_state,
                        plans, baseline, True)


if __name__ == "__main__":
    post_main()
