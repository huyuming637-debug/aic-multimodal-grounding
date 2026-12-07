"""Post-conflict stages used only with the original model."""
from pathlib import Path

from core import write_json
from FRESH_CANDIDATES import choose_route, rule_classify, valid_box


def make_config(args, image_hashes):
    return dict(image_root=args.image_root, model=args.model, api_base=args.api_base,
                api_key_env=args.api_key_env, workers=args.workers, score_workers=args.workers,
                timeout=args.timeout, dino_model_path=args.dino_model_path,
                detector_python=args.detector_python,
                model_fingerprint=args.model_identity or args.model, image_manifest=image_hashes,
                retry_failed=True, score_attempts=3, se_attempts=3)


def preflight(config, selected):
    from FRESH_POST_8584 import preflight as verify_detector, needs_detector
    routes = {k: {"route": choose_route(rule_classify(r["query"]))} for k, r in selected.items()}
    verify_detector(config, needed=needs_detector(selected, routes))


def synthesize(baseline, pools):
    from maximin_geometry import find_maximin_box, iou
    predictions = {}
    for key, row in baseline.items():
        anchor = row["bbox"]
        nearby = []
        for candidate in pools[key]:
            b = candidate["bbox"]
            if candidate["status"] == "success" and valid_box(b) and iou(b, anchor) >= .5:
                if all(iou(b, other) <= .999999 for other in nearby):
                    nearby.append(b)
        chosen = anchor
        if len(nearby) >= 2:
            result = find_maximin_box(nearby, threshold=.5)
            b = result.get("bbox")
            if result.get("accepted") and valid_box(b) and all(iou(b, other) > .5 for other in nearby):
                chosen = list(b)
        predictions[key] = {**row, "bbox": chosen}
    return predictions


def process(args, inference, config):
    from FRESH_PATCH_8578 import run_stage as verify_support
    from FRESH_POST_8584 import run_stage as refine_boundaries
    from FRESH_LOGPROB import run_stage as score_candidates
    from PIL import Image

    sizes = {}
    for row in inference["queries"].values():
        image = row["visible"]
        if image not in sizes:
            with Image.open(args.image_root / image.replace("\\", "/")) as img:
                sizes[image] = {"width": img.width, "height": img.height}
    inference["image_sizes"] = sizes
    baseline = inference["baseline"]
    root = args.out / "post"
    stages = {}
    for name, method in (("b_verified", verify_support), ("contrast_detector", refine_boundaries),
                         ("logprob", score_candidates)):
        current, audit = method(baseline, inference, root / name, config)
        if (not audit.get("complete") or audit.get("completed_with_failed_observations")
                or audit.get("support_generation", {}).get("completed_with_failed_observations")):
            raise RuntimeError(f"Incomplete {name}: consult {root / name} and resume the same run.")
        stages[name] = current
        baseline = current
    stages["maximin_unpadded"] = synthesize(baseline, inference["candidate_pools"])
    write_json(root / "maximin_unpadded.json", stages["maximin_unpadded"])
    return stages
