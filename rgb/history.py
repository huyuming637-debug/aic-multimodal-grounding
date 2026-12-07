"""Export the current run's per-query observations for Read_History."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


SNAPSHOTS = {
    "v8": "_reconstructed_10_11_41_80/reconstructed_80.json",
    "v8_extent": "FINAL_TWO_CANDIDATES/submission_01_MAIN_IR_FIRST_WITH_EXTENT_VERIFIER.json",
    "evidence": "FINAL_EVIDENCE_CANDIDATE/submission_03_FULL_EVIDENCE_BLIND_FIRST.json",
    "v2_2": "FINAL_V2_2_DIRECTIONAL_PRIOR/submission_V2_2_DIRECTIONAL_ORDINAL_PRIOR.json",
    "specialist_legacy": "FINAL_V3_2_PRESERVE_V3/00_REBUILT_V3_BASELINE.json",
    "specialist_v3_2": "FINAL_V3_2_PRESERVE_V3/submission_V3_2_HYBRID.json",
    "same_image_conflict": "FINAL_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT/submission_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT.json",
}
SPECIALISTS = {
    "extent_ab": "extent_verifier_checkpoint.json",
    "evidence": "candidate_evidence_blind_first_checkpoint.json",
    "specialist_legacy": "task_specialist_v3_2_legacy.json",
    "specialist_v3_2": "task_specialist_v3_2_new.json",
}
NATIVE = ("a_full", "d_full", "scene_a_full")


def history_filename(key):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
        raise ValueError(f"Invalid history key: {key!r}")
    return key + (".record.json" if key.casefold() == "index" else ".json")


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _write(path, data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def _has_text(obj, fields):
    if isinstance(obj, list):
        return any(_has_text(value, fields) for value in obj)
    if isinstance(obj, dict):
        return any((key in fields and isinstance(value, str) and bool(value.strip()))
                   or _has_text(value, fields) for key, value in obj.items())
    return False


def emit_histories(core_dir, selected_keys, destination):
    core, dest = Path(core_dir), Path(destination)
    keys = tuple(selected_keys)
    histories = {key: {"key": key, "cutoff": "v32_conflict", "snapshots": [], "claims": [],
                       "coordinate_space": "Snapshots are normalized xyxy on RGB; raw model observations retain their original units."}
                 for key in keys}
    scenes = defaultdict(list)

    def claim(key, stage, record, file, sha, **scope):
        if key in histories and isinstance(record, dict) and record:
            histories[key]["claims"].append({"kind": "model_claim", "stage": stage, "claim": record,
                                             "source_file": file, "source_sha256": sha, **scope})

    for stage, name in SNAPSHOTS.items():
        rows, sha = _read(core / name)
        for key in keys:
            row = rows[key]
            histories[key]["snapshots"].append({"kind": "stage_prediction", "stage": stage,
                                                "bbox": row["bbox"], "source_file": name, "source_sha256": sha})
            if stage == "same_image_conflict":
                scene = Path(row["visible"].replace("\\", "/")).stem
                scenes[scene].append(key)

    name = "fresh_checkpoint.json"
    native, sha = _read(core / name)
    for stage in (*NATIVE, "ab_pair_verify", "ir_joint", "depth_special", "no_box_rescue"):
        for key, record in native.get(stage, {}).items():
            claim(key, stage, record, name, sha)
    for key, records in native.get("rgb9_extra", {}).items():
        if key in histories:
            for view, record in (records.get("predictions") or {}).items():
                claim(key, "rgb9:" + view, record, name, sha)
    del native

    for stage, name in SPECIALISTS.items():
        path = core / name
        if path.is_file():
            checkpoint, sha = _read(path)
            for key, record in checkpoint.get("records", {}).items():
                claim(key, stage, record, name, sha)

    name = "v32_post_checkpoint.json"
    if (core / name).is_file():
        post, sha = _read(core / name)
        for scene, record in post.get("conflict_text", {}).items():
            for key in scenes.get(scene, []):
                claim(key, "same_image_conflict_text", record, name, sha, scene=scene)
        for pair, record in post.get("conflict_visual", {}).items():
            for key in pair.split("|"):
                claim(key, "same_image_conflict", record, name, sha, pair=pair)

    dest.mkdir(exist_ok=True, parents=True)
    index = {}
    for key, history in histories.items():
        claims = history["claims"]
        raw_fields = {"raw_preview", "raw_content", "raw_response"}
        why_fields = {"visible_evidence", "visual_basis", "evidence", "reason"}
        history["availability"] = {"prediction_snapshots": len(history["snapshots"]),
            "model_claim_records": len(claims),
            "native_generation_records": sum(row["stage"] in NATIVE for row in claims),
            "raw_model_reply_records": sum(_has_text(row["claim"], raw_fields) for row in claims),
            "visual_reason_records": sum(_has_text(row["claim"], why_fields) for row in claims)}
        index[key] = _write(dest / history_filename(key), history)
    _write(dest / "index.json", index)
    return index
