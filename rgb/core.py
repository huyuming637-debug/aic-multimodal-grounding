"""Run candidate generation, task specialists and same-image conflict review."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
POST = ROOT / "post"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(POST))

from FRESH_CANDIDATES import build_inference, valid_box

FIELDS = ("visible", "infrared", "depth", "query")
CORE_FINAL = Path("FINAL_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT") / "submission_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT.json"
V32 = Path("FINAL_V3_2_PRESERVE_V3/submission_V3_2_HYBRID.json")


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def read_json(path):
    return json.loads(read(path))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    os.replace(tmp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean_queries(document):
    if not isinstance(document, dict) or not document:
        raise ValueError("Expected a non-empty mapping of query IDs to rows")
    clean = {}
    for key, row in document.items():
        if not isinstance(row, dict):
            raise ValueError(f"Invalid query record {key}")
        item = {k: row.get(k, "") or "" for k in FIELDS}
        if not all(isinstance(v, str) for v in item.values()) or not all(
                item[k].strip() for k in ("visible", "query")):
            raise ValueError(f"Expected image path and query text for {key}")
        clean[key] = item
    return clean


def select_scene_inputs(selected, all_queries):
    for key, row in selected.items():
        if all_queries.get(key) != row:
            raise ValueError(f"Target absent from full context or metadata differ: {key}")
    images = {r["visible"] for r in selected.values()}
    return {k: r for k, r in all_queries.items() if r["visible"] in images}


def prepare_inputs(args, selected, context, same_image):
    paths = sorted({r[f] for r in same_image.values() for f in FIELDS[:3] if r[f]})
    image_hashes = {}
    for relative in paths:
        path = (args.image_root / relative.replace("\\", "/")).resolve()
        if not path.is_relative_to(args.image_root) or not path.is_file():
            raise ValueError(f"Image missing or outside image root: {relative}")
        image_hashes[relative] = file_hash(path)
    source_suffixes = (".py", ".json")
    sources = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(ROOT.rglob("*"))
               if p.is_file() and p.suffix in source_suffixes}
    sources["routing/target.py"] = file_hash(ROOT.parent / "routing/target.py")
    binding = {"branch": args.branch, "model": args.model, "endpoint": args.api_base,
               "model_id": getattr(args, "model_identity", None), "targets": digest(selected),
               "queries": digest(same_image), "context_text": digest([(k, r["visible"], r["query"])
                    for k, r in context.items()]), "images": digest(image_hashes),
               "source": digest(sources), "depth_direction": args.depth_direction}
    identity = args.out / "input_identity.json"
    if identity.exists():
        if read_json(identity) != binding:
            raise ValueError("Inputs, sources, endpoint or model changed. Use a new output directory.")
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Refusing to adopt an unbound output directory")
    write_json(identity, binding)
    write_json(args.out / "core_queries.json", same_image)
    return image_hashes


def load_engine(args, context, targets, core_dir):
    import BUNDLE_BOOTSTRAP as bootstrap
    bootstrap.prepare_bundle(ENGINE)
    entry = ENGINE / "SEMIFINAL_V3_2_PLUS_POST_REPAIR_CONFLICT_ONLY.py"
    runtime = bootstrap.load_source(entry, "_aic_rgb_runtime")
    original_import = runtime.import_base
    texts = {k: {"visible": r["visible"], "query": r["query"]} for k, r in context.items()}

    def configured_base():
        base = original_import()
        base.API_BASE_URL = args.api_base
        base.MODEL_NAME = args.model
        base.API_KEY = os.environ.get(args.api_key_env, "EMPTY")
        groups = base.build_scene_groups(texts)
        def groups_for_predictions(rows):
            return {r["visible"]: groups[r["visible"]] for r in rows.values()}
        base.build_scene_groups = groups_for_predictions
        return base

    runtime.import_base = configured_base
    from EARLY_MAXIMIN import install_original
    install_original(runtime)
    bootstrap.verify_installed_hooks(runtime)
    if args.branch == "full":
        from specialist_first import install
        install(runtime, list(targets), core_dir)
    return runtime


def limit_conflicts_to_targets(runtime, targets):
    """Retain same-image peers as visual evidence. Only targets own outputs."""
    original = runtime._post_conflict_text_plan
    original_apply = runtime._post_apply_conflicts
    def target_plan(queries, current):
        result = {}
        for scene, row in original(queries, current).items():
            pairs = [pair for pair in row["pairs"] if any(k in targets for k in pair)]
            if not pairs:
                continue
            if len(pairs) == len(row["pairs"]):
                result[scene] = row
                continue
            selected = {k: v for k, v in row.items() if k not in ("signature", "previous_broad_signature")}
            selected["pairs"] = pairs
            selected["signature"] = runtime._post_hash([runtime.POST_VERSION, "conflict_text", selected])
            result[scene] = selected
        return result
    runtime._post_conflict_text_plan = target_plan

    def apply_target_changes(plan, records, current, audit):
        peer_boxes = {k: list(row["bbox"]) for k, row in current.items() if k not in targets}
        result = original_apply(plan, records, current, audit)
        for key, box in peer_boxes.items():
            current[key]["bbox"] = box
        return result
    runtime._post_apply_conflicts = apply_target_changes


def generate(args, selected, context, same_image):
    core = args.out / "core"
    core.mkdir(exist_ok=True)
    runtime = load_engine(args, context, same_image, core)
    limit_conflicts_to_targets(runtime, selected)
    options = ["--queries", str(args.out / "core_queries.json"), "--image-root", str(args.image_root),
               "--output-dir", str(core), "--state", str(core / "fresh_checkpoint.json"),
               "--depth-direction", args.depth_direction]
    for option in ("workers", "evidence-workers", "extent-workers", "specialist-workers", "post-workers"):
        options.extend(("--" + option, str(args.workers)))
    previous = sys.argv
    try:
        sys.argv = [str(runtime.__file__), *options]
        runtime.post_main()
    finally:
        sys.argv = previous
    summary = read_json(core / CORE_FINAL.parent / "00_POST_SUMMARY.json")
    if not summary["complete"] or summary["query_count"] != len(same_image):
        raise RuntimeError("RGB generation stopped before conflict review finished")
    inference = build_inference(same_image, core)
    for name in ("queries", "baseline", "routes", "candidate_pools", "candidates"):
        inference[name] = {k: inference[name][k] for k in selected}
    return inference


def export_evidence(out, inference):
    core = out / "core"
    selected = inference["queries"]
    # Source names and raw coordinates remain separate even when locations agree.
    inventory = {k: [{"source": c["source"], "bbox": c["bbox"], "origin": c["origin"]}
                     for c in inference["candidate_pools"][k]] for k in selected}
    state = read_json(core / "fresh_checkpoint.json")
    for key in selected:
        for name in ("a_full", "d_full", "scene_a_full"):
            row = state.get(name, {}).get(key, {})
            if valid_box(row.get("bbox")) and not any(c["source"] == name for c in inventory[key]):
                inventory[key].append({"source": name, "bbox": row["bbox"], "origin": "fallback"})
        ab = state.get("ab_pair_verify", {}).get(key, {}) or {}
        if valid_box(ab.get("selected_bbox")):
            inventory[key].append({"source": "ab_pair", "bbox": ab["selected_bbox"], "origin": "selection"})
    stages = [("v8", "_reconstructed_10_11_41_80/reconstructed_80.json"),
              ("extent", "FINAL_TWO_CANDIDATES/submission_01_MAIN_IR_FIRST_WITH_EXTENT_VERIFIER.json"),
              ("evidence", "FINAL_EVIDENCE_CANDIDATE/submission_03_FULL_EVIDENCE_BLIND_FIRST.json"),
              ("v3", "FINAL_V3_2_PRESERVE_V3/00_REBUILT_V3_BASELINE.json"),
              ("v3.2", V32), ("same_image_review", CORE_FINAL)]
    for stage, path in stages:
        rows = read_json(core / path)
        for key in selected:
            if not valid_box(rows[key]["bbox"]):
                raise ValueError(f"Invalid {stage} bbox at {key}")
            inventory[key].append({"source": stage, "bbox": rows[key]["bbox"], "origin": "stage_output"})
    write_json(out / "inventory.json", inventory)
    taxonomy = read_json(core / "00_V3_CLASSIFICATION_AUDIT.json")["rows"]
    write_json(out / "semantics.json", {k: taxonomy[k]["semantic_task"] for k in selected})
    from history import emit_histories
    emit_histories(core, selected, out / "history")
