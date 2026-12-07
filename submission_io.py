import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

FIELDS = ("visible", "infrared", "depth", "query")


def read_json(path):
    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_pairs)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_file(root, field):
    relative = PureWindowsPath(field)
    if relative.drive or relative.root or ".." in relative.parts:
        raise ValueError(f"Invalid relative image path: {field}")
    root = Path(root).resolve()
    target = root.joinpath(*relative.parts).resolve()
    target.relative_to(root)
    return target


def load_queries(path):
    raw = read_json(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a non-empty query object")
    clean = {}
    for key, row in raw.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
            raise ValueError(f"Invalid query ID: {key}")
        if not isinstance(row, dict) or set(row) - {*FIELDS, "bbox"} or not all(
            isinstance(row.get(name), str) and row[name].strip() for name in FIELDS
        ):
            raise ValueError(f"Unexpected query schema: {key}")
        clean[key] = {field: row[field] for field in FIELDS}
    return clean


def checked_box(box):
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(type(x) in (int, float) and math.isfinite(x) for x in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        raise ValueError(f"Invalid normalized visible-image bbox: {box!r}")
    return list(box)


def overlay(previous, updates, expected):
    if set(updates) != set(expected) or not set(expected) <= previous.keys():
        raise ValueError("Stage output keys differ from its route")
    result = previous.copy()
    for key, record in updates.items():
        result[key] = {**previous[key], "bbox": checked_box(record["bbox"])}
    return result


def export(root, queries, predictions):
    if predictions.keys() != queries.keys():
        raise ValueError("Missing or unexpected predictions")
    result = {key: {**row, "bbox": checked_box(predictions[key]["bbox"])}
              for key, row in queries.items()}
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
        archive = Path(temp.name)
    try:
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
            zipped.writestr("submission.json", payload)
        with ZipFile(archive) as zipped:
            if zipped.namelist() != ["submission.json"] or zipped.testzip() is not None:
                raise ValueError("Invalid submission archive")
        save_json(root / "submission.json", result)
        archive.replace(root / "submission.zip")
    finally:
        archive.unlink(missing_ok=True)

