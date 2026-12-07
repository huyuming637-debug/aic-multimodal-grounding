"""Explicit, narrow migration of unchanged prediction caches to maximin.

Never ignore a query/model/image/prompt mismatch to make a resume succeed.
"""
import hashlib
import json
import os
from pathlib import Path

OLD_RULE_VERSION = "local_rule_routed_no_classification_api_v3"
MAXIMIN_RULE_VERSION = "local_rule_routed_maximin_all_compared_v1"


def _read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a checkpoint JSON object: {path}")
    return value


def _atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def preserve_file(path, output_dir, move=False):
    """Content-addressed recoverable copy; only explicit files within output."""
    path, output_dir = Path(path), Path(output_dir).resolve()
    if not path.is_file():
        return None
    resolved = path.resolve()
    if output_dir not in resolved.parents:
        raise ValueError("Backup target is outside the selected output directory")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    folder = output_dir / "history" / "before_maximin"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{path.name}.{digest[:16]}.bak"
    if output_dir not in target.resolve().parents:
        raise ValueError("Resolved backup location leaves the selected output")
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("Backup hash name collision; refusing to overwrite")
        if move:
            path.unlink()  # exact recoverable file, identical bytes verified above
    elif move:
        os.replace(path, target)
    else:
        target.write_bytes(raw)
    return str(target)


def require_existing_output(output_dir, mode):
    output_dir = Path(output_dir)
    required = (output_dir / ("fresh_checkpoint.json" if mode == "original"
                              else "00_INPUT_MANIFEST.json"))
    if not output_dir.is_dir() or not required.is_file():
        raise FileNotFoundError(
            f"Resume requested but old checkpoint not found: {required}. "
            "No fresh prediction was started. Set --output-dir to your actual old result directory.")
    _read(required)
    print(f"[resume] using existing {mode} output: {output_dir}", flush=True)
    return output_dir


def check_routed_manifest(path, expected, resume_compatible=False):
    path = Path(path)
    if not path.is_file():
        if resume_compatible:
            raise FileNotFoundError(f"Old input manifest missing: {path}; refusing a fresh run")
        _atomic(path, expected)
        return {"status": "new", "new_version": expected.get("version")}
    previous = _read(path)
    if previous == expected:
        return {"status": "unchanged", "new_version": expected.get("version")}
    differences = sorted(key for key in previous.keys() | expected.keys()
                         if previous.get(key) != expected.get(key))
    allowed = (resume_compatible and differences == ["version"]
               and previous.get("version") == OLD_RULE_VERSION
               and expected.get("version") == MAXIMIN_RULE_VERSION)
    if not allowed:
        raise RuntimeError(
            "Old output is not compatible with this run: differing fields="
            + ", ".join(differences)
            + ". Only the known local-rule -> maximin version change is migratable "
            "with --resume-compatible. No old checkpoint was modified.")
    backup = preserve_file(path, path.parent)
    archived = []
    for suffix in (".json", ".zip"):
        saved = preserve_file(path.parent / ("submission_ROUTED_SPECIALISTS" + suffix),
                              path.parent, move=True)
        if saved:
            archived.append(saved)
    report = {"status": "migrated", "old_version": previous["version"],
              "new_version": expected["version"], "changed_fields": differences,
              "old_manifest_backup": backup, "archived_previous_final": archived,
              "raw_prediction_checkpoints_deleted": False,
              "cache_policy": "reuse matching query/image/model/prompt and per-row signatures"}
    _atomic(path.parent / "00_RESUME_MIGRATION.json", report)
    _atomic(path.parent / "00_RUN_STATUS.json",
            {"complete": False, "message": "Maximin resumed; previous final preserved in history."})
    _atomic(path, expected)
    print("[resume] compatible old local-rule cache accepted; raw predictions retained; previous final archived", flush=True)
    return report


def rebase_post_if_compatible(path, queries_hash, baseline_hash, post_version):
    """Retain only headers globally; actual reuse still requires each row hash.

    The submitted conflict row signatures include every query and box in their
    scene, so a changed scene cannot inherit an unchanged scene's decision.
    """
    path = Path(path)
    if not path.is_file():
        return False
    state = _read(path)
    if state.get("logic_version") != post_version or state.get("queries_sha256") != queries_hash:
        raise ValueError("Post checkpoint belongs to different queries or prompt version; cannot migrate")
    phases = ("ir_scope", "ir_visual", "conflict_text", "conflict_visual", "extent")
    if any(not isinstance(state.get(phase), dict) for phase in phases):
        raise ValueError("Invalid post checkpoint phase; old file preserved")
    if state.get("v32_boxes_sha256") == baseline_hash:
        return False
    backup = preserve_file(path, path.parent)
    old_hash = state.get("v32_boxes_sha256")
    state["v32_boxes_sha256"] = baseline_hash
    # Do NOT rewrite row signatures to force reuse: the original stage runner
    # must compare each saved signature against its current complete scene.
    _atomic(path, state)
    _atomic(path.with_name(path.stem + "_MAXIMIN_RESUME.json"),
            {"old_baseline_sha256": old_hash, "new_baseline_sha256": baseline_hash,
             "backup": backup, "record_signatures_unchanged": True,
             "policy": "only identical current-scene inputs may reuse their old records"})
    print("[resume post] baseline updated; old records retained, changed scenes checked by original signatures", flush=True)
    return True
