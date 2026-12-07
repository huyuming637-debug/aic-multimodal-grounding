"""Independent local Grounding DINO inventories; no reference or baseline access.

Only category and clean visible image are passed to the detector. All persistent
writes are inside --output-dir. Model weights must already exist locally.
Importing this module does not import torch/transformers or load a model.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path

VERSION = "independent_grounding_dino_inventory_v1"
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.25
NMS_THRESHOLD = 0.80
TERMINAL = {"success", "empty", "failed"}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def normalize_category(value):
    if not isinstance(value, str):
        raise ValueError("category must be a short category string")
    category = re.sub(r"\s+", " ", value.strip().lower()).rstrip(".").strip()
    # The plan supplies a broad category, not an instruction or full target query.
    if not category or len(category) > 80 or not re.fullmatch(r"[a-z][a-z -]*", category):
        raise ValueError("category must contain plain English category words only")
    if len(category.split()) > 5:
        raise ValueError("category is too long for a broad-category detector prompt")
    return category


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.


def normalized_detections(boxes_pixels, scores, labels, width, height):
    """Keep postprocessed raw boxes, invalid/clipping evidence and valid boxes.

    Processor coordinates refer to the full original image through target_sizes.
    No unit inference or reference-dependent coordinate correction is performed.
    """
    if width <= 0 or height <= 0 or len(boxes_pixels) != len(scores):
        raise ValueError("invalid image size or detector output lengths")
    if labels is not None and len(labels) != len(boxes_pixels):
        raise ValueError("detector label/box length mismatch")
    raw, valid = [], []
    for index, (pixel_box, score) in enumerate(zip(boxes_pixels, scores)):
        if (len(pixel_box) != 4 or not all(math.isfinite(float(x)) for x in pixel_box)
                or not math.isfinite(float(score))):
            raise ValueError("non-finite detector output")
        raw_bbox = [float(v) / s for v, s in zip(pixel_box, (width, height, width, height))]
        clipped = [min(1., max(0., v)) for v in raw_bbox]
        row = {"raw_index": index, "bbox_pixels": [float(v) for v in pixel_box],
               "bbox_unclipped": raw_bbox, "bbox": clipped, "score": float(score),
               "label": str(labels[index]) if labels is not None else None,
               "clipped_to_image": clipped != raw_bbox, "valid": valid_box(clipped)}
        raw.append(row)
        if row["valid"]:
            valid.append({"raw_index": index, "bbox": clipped, "score": float(score)})
    return raw, valid


def deduplicate(rows, threshold=NMS_THRESHOLD):
    """Deterministic single-category score NMS; record every suppressed proposal.

    This is a fixed proposal dedup heuristic, NOT a same-instance proof. In crowded
    scenes distinct instances may have high IoU; raw detections remain available.
    """
    ordered = sorted(rows, key=lambda r: (-r["score"], tuple(r["bbox"]), r["raw_index"]))
    kept, suppressed = [], []
    for row in ordered:
        conflicting = [(iou(row["bbox"], old["bbox"]), old) for old in kept]
        conflicts = [(overlap, old) for overlap, old in conflicting if overlap > threshold]
        if conflicts:
            overlap, old = max(conflicts, key=lambda pair: pair[0])
            suppressed.append({**row, "suppressed_by_raw_index": old["raw_index"],
                               "overlap": overlap})
        else:
            kept.append(dict(row))
    return kept, suppressed


def assign_ids(rows, scene_id, category):
    """IDs follow a stable hash permutation, never left/right spatial order."""
    enriched = []
    for row in rows:
        identity = digest({"scene": str(scene_id), "category": category,
                           "bbox": row["bbox"]})
        enriched.append((identity, row))
    enriched.sort(key=lambda pair: (pair[0], tuple(pair[1]["bbox"])))
    return [{"id": f"o{i}", **row, "identity_sha256": identity}
            for i, (identity, row) in enumerate(enriched, 1)]


def image_path(root, visible):
    """Require a relative dataset path and keep resolution inside image-root."""
    if not isinstance(visible, str) or not visible.strip():
        raise ValueError("visible path missing")
    relative = Path(visible.replace("\\", "/"))
    if relative.is_absolute() or re.match(r"^[a-zA-Z]:", visible):
        raise ValueError("plan visible paths must be relative to image-root")
    root = Path(root).resolve()
    candidates = [root / relative]
    if relative.parts and relative.parts[0].lower() == "images" and root.name.lower() == "images":
        candidates.append(root.joinpath(*relative.parts[1:]))
    for candidate in candidates:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("visible path escapes image-root")
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"image not found under image-root: {visible}")


def model_manifest(model_path):
    root = Path(model_path).resolve()
    if not root.is_dir() or not (root / "config.json").is_file():
        raise ValueError("--model-path must be a local Transformers model directory containing config.json")
    supported = {".json", ".txt", ".model", ".safetensors", ".bin", ".vocab", ".merges"}
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in supported
             and ".cache" not in p.relative_to(root).parts]
    if not any(p.suffix.lower() in {".safetensors", ".bin"} for p in files):
        raise ValueError("local model directory has no .safetensors or .bin weights; download into a NEW experiment directory first")
    return [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
             "sha256": file_sha256(p)} for p in sorted(files)]


def detect_one(processor, model, torch, image, category):
    text = category + "."
    inputs = processor(images=image, text=text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs)
    parameters = inspect.signature(processor.post_process_grounded_object_detection).parameters
    # Transformers 5.x uses threshold; earlier 4.x releases use box_threshold.
    if "threshold" in parameters:
        threshold_name = "threshold"
    elif "box_threshold" in parameters:
        threshold_name = "box_threshold"
    else:
        raise RuntimeError("unsupported GroundingDINO postprocessing API: no threshold/box_threshold argument")
    result = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, **{threshold_name: BOX_THRESHOLD},
        text_threshold=TEXT_THRESHOLD, target_sizes=[image.size[::-1]])[0]
    pixel_boxes = result["boxes"].detach().cpu().tolist()
    scores = result["scores"].detach().cpu().tolist()
    labels = result.get("text_labels", result.get("labels"))
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().tolist()
    raw, valid = normalized_detections(pixel_boxes, scores, labels, *image.size)
    kept, suppressed = deduplicate(valid)
    # Preserve transformed tensor dimensions as evidence of actual detector input.
    return {"raw_boxes": raw, "kept": kept, "suppressed": suppressed,
            "processor_tensor_shape": list(inputs.pixel_values.shape),
            "postprocess_threshold_argument": threshold_name, "detector_text": text}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    items = plan.get("items")
    if not isinstance(items, dict):
        raise ValueError("plan['items'] must be a dictionary")
    out = args.output_dir.resolve()
    model_dir = args.model_path.resolve()
    image_root = args.image_root.resolve()
    if out == model_dir or out.is_relative_to(model_dir) or out == image_root or out.is_relative_to(image_root):
        raise ValueError("output-dir must be separate from model and dataset directories")
    out.mkdir(parents=True, exist_ok=True)
    # Each model load is local-only. These cache roots also stay in this experiment.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(out / "hf_cache")
    os.environ["TORCH_HOME"] = str(out / "torch_cache")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print("[detector] hashing local model configuration and weights", flush=True)
    manifest = model_manifest(model_dir)
    try:
        import PIL
        from PIL import Image
        import torch
        import transformers
        from transformers import AutoConfig, AutoProcessor, AutoModelForZeroShotObjectDetection
    except ImportError as exc:
        raise RuntimeError("Detector dependencies missing. Install torch, torchvision, transformers and Pillow in the NEW isolated environment; do not modify qwen38. " + str(exc)) from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable; use --device cpu or the isolated detector GPU environment")
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    if getattr(config, "model_type", "") != "grounding-dino":
        raise ValueError("This frozen adapter accepts only Grounding DINO model_type=grounding-dino")
    # Avoid compiling custom kernels; no change is written back to the model config.
    config.disable_custom_kernels = True
    common = {"version": VERSION, "model_manifest": manifest,
              "model_sha256": digest(manifest), "code_sha256": file_sha256(__file__),
              "box_threshold": BOX_THRESHOLD, "text_threshold": TEXT_THRESHOLD,
              "nms_iou": NMS_THRESHOLD, "device": args.device,
              "dtype": "float32", "disable_custom_kernels": True,
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "Pillow": PIL.__version__},
              "model_calls_are_local_detector": True, "reference_loaded": False,
              "baseline_passed_to_detector": False}
    groups, failures = {}, {}
    for key, item in sorted(items.items()):
        if not item.get("category"):
            continue
        try:
            category = normalize_category(item["category"])
            path = image_path(image_root, item["visible"])
            image_sha = file_sha256(path)
            with Image.open(path) as image:
                size = list(image.size)
            scene_id = Path(item["visible"].replace("\\", "/")).as_posix()
            # No key, full query, reference or baseline is part of the detector task.
            signature = digest({"common": common, "image_sha256": image_sha,
                                "category": category, "image_size": size})
            task = groups.setdefault(signature, {"signature": signature, "image_sha256": image_sha,
                "category": category, "image_path": path, "image_size": size,
                "scene_id": scene_id, "keys": []})
            task["keys"].append(key)
        except (KeyError, OSError, ValueError) as exc:
            failures[key] = {"status": "failed", "reason": str(exc), "boxes": []}
    state_path = out / "detector_checkpoint.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"records": {}}
    if not isinstance(state.get("records"), dict):
        raise ValueError("invalid detector checkpoint")
    results = {}
    pending = []
    for signature, task in groups.items():
        previous = state["records"].get(signature)
        if previous and previous.get("signature") == signature and previous.get("status") in TERMINAL:
            if previous["status"] != "failed" or not args.retry_failed:
                results[signature] = previous
                continue
        pending.append(task)

    def save_inventories():
        inventories = dict(failures)
        for signature, task in groups.items():
            row = results.get(signature, {"status": "pending", "signature": signature, "boxes": []})
            for key in task["keys"]:
                inventories[key] = {**row, "category": task["category"],
                                    "visible": items[key]["visible"], "shared_detection_signature": signature}
        atomic(out / "inventories.json", {"meta": {**common, "plan_sha256": file_sha256(args.plan),
                 "unique_detector_inputs": len(groups), "eligible_queries": len(inventories),
                 "pending_unique_inputs": sum(s not in results for s in groups),
                 "completeness_is_not_guaranteed": True}, "inventories": inventories})

    save_inventories()
    print(f"[detector] eligible={sum(len(t['keys']) for t in groups.values())} unique_image_category={len(groups)} cached={len(results)} pending={len(pending)} input_failures={len(failures)}", flush=True)
    if not pending:
        return
    try:
        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True,
                                                 trust_remote_code=False)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(model_dir), config=config, local_files_only=True, trust_remote_code=False)
        model = model.to(device=args.device, dtype=torch.float32).eval()
    except Exception as exc:
        raise RuntimeError("Cannot load local Grounding DINO. No downloads were attempted. Check local weights and isolated environment. " + str(exc)) from exc
    for index, task in enumerate(pending, 1):
        start = time.monotonic()
        try:
            with Image.open(task["image_path"]) as raw_image:
                image = raw_image.convert("RGB")
                detected = detect_one(processor, model, torch, image, task["category"])
            boxes = assign_ids(detected.pop("kept"), task["scene_id"], task["category"])
            row = {"status": "success" if boxes else "empty", "signature": task["signature"],
                   "image_sha256": task["image_sha256"], "image_size": task["image_size"],
                   "boxes": boxes, **detected, "seconds": time.monotonic() - start}
        except Exception as exc:
            row = {"status": "failed", "signature": task["signature"],
                   "image_sha256": task["image_sha256"], "image_size": task["image_size"],
                   "boxes": [], "reason": f"{type(exc).__name__}: {exc}",
                   "seconds": time.monotonic() - start}
        results[task["signature"]] = row
        state["records"][task["signature"]] = row
        atomic(state_path, state)
        save_inventories()
        with (out / "detector_ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"signature": task["signature"], "keys": task["keys"],
                                "status": row["status"], "seconds": row["seconds"],
                                "boxes": len(row["boxes"])}, ensure_ascii=False) + "\n")
        print(f"[detector] {index}/{len(pending)} {task['scene_id']} {task['category']} {row['status']} boxes={len(row['boxes'])} seconds={row['seconds']:.1f}", flush=True)
    print(out / "inventories.json", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[detector fatal] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
