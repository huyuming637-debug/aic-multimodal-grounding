"""Generate RGB baseline predictions for one model route on an FP8 vLLM endpoint."""
import argparse
import os
from pathlib import Path

from core import (clean_queries, export_evidence, generate, prepare_inputs,
                  read_json, select_scene_inputs, valid_box, write_json)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("legacy", "full"), required=True)
    for option in ("queries", "context", "image-root", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-identity", help="Weight or adapter revision; use a new revision when weights change")
    parser.add_argument("--api-key-env", default="QWEN_API_KEY")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--dino-model-path", type=Path, default=os.getenv("AIC_DINO_MODEL_PATH") or None)
    parser.add_argument("--detector-python", default=os.getenv("AIC_DINO_PYTHON"))
    parser.add_argument("--depth-direction", choices=("smaller-is-near", "larger-is-near", "auto"),
                        default="smaller-is-near")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timeout <= 0:
        parser.error("--workers and --timeout must be positive")
    args.image_root = args.image_root.resolve()
    args.out = args.out.resolve()
    selected = clean_queries(read_json(args.queries))
    context = clean_queries(read_json(args.context))
    same_image = select_scene_inputs(selected, context)
    image_hashes = prepare_inputs(args, selected, context, same_image)
    config = None
    if args.branch == "legacy":
        import legacy
        config = legacy.make_config(args, image_hashes)
        legacy.preflight(config, selected)
    inference = generate(args, selected, context, same_image)
    export_evidence(args.out, inference)
    final = inference["baseline"]
    if args.branch == "legacy":
        stages = legacy.process(args, inference, config)
        final = stages["maximin_unpadded"]
        inventory = read_json(args.out / "inventory.json")
        for name, rows in stages.items():
            for key, row in rows.items():
                inventory[key].append({"source": name, "bbox": row["bbox"], "origin": "stage_output"})
        write_json(args.out / "inventory.json", inventory)
    if set(final) != set(selected) or any(not valid_box(row.get("bbox")) for row in final.values()):
        raise ValueError("Final predictions do not cover the route")
    write_json(args.out / "predictions.json", {k: {**q, "bbox": final[k]["bbox"]} for k, q in selected.items()})


if __name__ == "__main__":
    main()
