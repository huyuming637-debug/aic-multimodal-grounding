"""Independent RGB annotation validation and video-level split."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from prompts import SYSTEM_PROMPT, make_user_prompt

SEED = "20261102"

def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError("The source annotation file is empty")
    return rows


def relative_image(value, sequence):
    """Keep the source sequence/color/frame hierarchy, without the old D: root."""
    text = str(value).replace("\\", "/")
    parts = PurePosixPath(text).parts
    if ".." in parts:
        raise ValueError("Unsafe source image path: " + text)
    if "SelectedFrames" in parts:
        tail = parts[parts.index("SelectedFrames") + 1:]
    elif len(parts) == 3:
        tail = parts
    else:
        # The last three components are still checked against the declared
        # source sequence. This also supports an already-migrated Linux root.
        tail = parts[-3:]
    if len(tail) != 3 or tail[0] != sequence or tail[1] != "color":
        raise ValueError("Expected sequence/color/frame RGB hierarchy: " + text)
    if any(not part or ":" in part for part in tail):
        raise ValueError("Unsafe relative image path: " + text)
    return PurePosixPath(*tail).as_posix()


def check_box(row):
    key = row["id"]
    width, height = row.get("width"), row.get("height")
    if any(type(value) is not int or value <= 0 for value in [width, height]):
        raise ValueError("Invalid source dimensions: " + key)
    pixels = row.get("bbox_xyxy_pixels")
    normalized = row.get("bbox_xyxy")
    for name, box in [("pixel", pixels), ("normalized", normalized)]:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
            raise ValueError(f"Invalid {name} bbox: {key}")
    x1, y1, x2, y2 = pixels
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Pixel bbox is outside its original image: " + key)
    nx1, ny1, nx2, ny2 = normalized
    if not (0 <= nx1 < nx2 <= 1 and 0 <= ny1 < ny2 <= 1):
        raise ValueError("Normalized bbox is outside [0,1]: " + key)
    exact = [x1 / width, y1 / height, x2 / width, y2 / height]
    # Existing source normalized coordinates are stored at six decimals.
    if max(abs(a - b) for a, b in zip(exact, normalized)) > 0.000000501:
        raise ValueError("Pixel/normalized coordinate mismatch: " + key)
    integer = [round(value * 1000) for value in exact]
    if integer[0] >= integer[2] or integer[1] >= integer[3]:
        raise ValueError("0-1000 integer rounding collapses this bbox; review it explicitly: " + key)
    return list(pixels), exact, integer


def validate_rows(raw):
    ids, expressions, images, accepted, duplicates = set(), {}, {}, [], []
    for row in raw:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("Missing or duplicate annotation ID: " + str(key))
        ids.add(key)
        sequence = row.get("source_sequence")
        if not isinstance(sequence, str) or not sequence or any(s in sequence for s in ["/", "\\", ":"]):
            raise ValueError("Missing/unsafe source_sequence: " + key)
        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Missing expression: " + key)
        if query != query.strip():
            raise ValueError("Expression has leading/trailing whitespace; clean the source explicitly: " + key)
        relative = relative_image(row.get("image", ""), sequence)
        frame = str(row.get("source_frame", ""))
        if not frame or PurePosixPath(relative).stem != frame:
            raise ValueError("Image filename/source_frame mismatch: " + key)
        pixels, exact, integer = check_box(row)
        dimensions = (row["width"], row["height"], sequence)
        if relative in images and images[relative] != dimensions:
            raise ValueError("One image has conflicting dimensions or video identity: " + relative)
        images[relative] = dimensions
        # Word case/space variants remain distinct natural-language samples.
        # Exact duplicate expression + exact box is the only automatic dedup.
        expression_key = (relative, query)
        if expression_key in expressions:
            previous = expressions[expression_key]
            if previous["pixels"] != pixels:
                raise ValueError("Same image/expression has different target boxes: " + previous["id"] + " / " + key)
            duplicates.append({"removed_id": key, "retained_id": previous["id"], "reason": "identical_image_expression_box"})
            continue
        expressions[expression_key] = {"pixels": pixels, "id": key}
        accepted.append({"id": key, "source_sequence": sequence, "source_frame": frame,
                         "relative_image": relative, "width": row["width"], "height": row["height"],
                         "query": query, "bbox_xyxy_pixels": pixels,
                         "bbox_xyxy_normalized_exact": exact, "bbox_2d": integer})
    return accepted, images, duplicates


def video_split(rows, seed=SEED):
    videos = sorted({row["source_sequence"] for row in rows},
                    key=lambda value: (hashlib.sha256((str(seed) + "|" + value).encode()).hexdigest(), value))
    if len(videos) < 10:
        raise ValueError("At least 10 source videos are required for this fixed 80/10/10 split")
    val_count = max(1, round(len(videos) * .1))
    test_count = max(1, round(len(videos) * .1))
    train_count = len(videos) - val_count - test_count
    groups = {"train": videos[:train_count],
              "val": videos[train_count:train_count + val_count],
              "test": videos[train_count + val_count:]}
    assert not (set(groups["train"]) & set(groups["val"]) or set(groups["train"]) & set(groups["test"])
                or set(groups["val"]) & set(groups["test"]))
    mapping = {video: split for split, seqs in groups.items() for video in seqs}
    for row in rows:
        row["split"] = mapping[row["source_sequence"]]
    return groups


def make_messages(row, image_root):
    image = (PurePosixPath(image_root) / row["relative_image"]).as_posix()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": make_user_prompt(row["query"])},
                {"role": "assistant", "content": json.dumps({"bbox_2d": row["bbox_2d"]}, separators=(",", ":"))}]
    return {"messages": messages, "images": [image]}


