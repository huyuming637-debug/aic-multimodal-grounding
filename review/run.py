"""Review group extent and visible relationships after full-branch scene conflict resolution."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submission_io import checked_box, file_hash, image_file, read_json, save_json
from rgb.history import history_filename
from AIC_RUNTIME import ArtifactStore, candidates_for, install_adapter
from decision import one
from screen import select

GROUP_HEAD = re.compile(r"^(?:(?:a|the)\s+)?(?:(?:whole|entire)\s+)?(?:row|group|line)\s+of\b", re.I)


def prepare(key, row, label, box, observations, peers):
    group = label == "plural" or (label != "ordinal" and GROUP_HEAD.search(row["query"]))
    if not group and label != "relation":
        return None
    unique = {}
    for obs in [{"source": "v32_conflict_current", "bbox": box}, *observations]:
        signature = tuple(checked_box(obs["bbox"]))
        sources = unique.setdefault(signature, [])
        source = obs["source"]
        if source not in sources:
            sources.append(source)
    tags = {"plural": "plural_group", "relation": "relation_disagreement",
            "part": "extent_part", "extent": "extent_part"}
    task = dict(row, key=key, current_stage="v32_conflict", input_ready=True,
                current_bbox=box, required_modalities=["visible"], source_model_role="full",
                same_image_queries=[v for v in peers if v["key"] != key][:20],
                selection_features={"semantic_task":label}, check_tags=[tags[label]] if label in tags else [],
                history=[{"stage":v["source"], "bbox":v["bbox"]} for v in observations],
                candidates=[{"id":f"s{i}", "bbox":list(coords), "sources":names}
                            for i,(coords,names) in enumerate(unique.items())])
    choice = select(task)
    if not choice or choice[1] == "ordinal":
        return None
    arm, mode, _, allowed, _ = choice
    observed = {v["id"]:tuple(v["bbox"]) for v in task["candidates"]}
    pool, _ = candidates_for(task)
    by_box = {tuple(v["bbox"]):v["id"] for v in pool}
    task.update(retry_arm=arm, retry_mode=mode,
                retry_candidate_ids=[by_box[observed[i]] for i in allowed])
    return task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("full-dir","context","image-root","out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--api-base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    args.reviewer = "full"
    args.attested_model_identity = {"served_model":args.model}
    args.api_key = os.environ.get("AIC_OPENVL_API_KEY","")
    args.max_iterations, args.max_tokens, args.timeout = 4, 2048, 180
    args.retries, args.probe, args.thinking = 0, False, False
    base = read_json(args.full_dir / "predictions.json")
    inventory = read_json(args.full_dir / "inventory.json")
    labels = read_json(args.full_dir / "semantics.json")
    histories = read_json(args.full_dir / "history/index.json")
    context = read_json(args.context)
    if base.keys() != inventory.keys() or base.keys() != labels.keys() or base.keys() != histories.keys():
        raise ValueError("Incomplete full-branch review inputs")
    peers = defaultdict(list)
    for k,v in sorted(context.items()):
        peers[v["visible"]].append({"key":k, "query":v["query"]})
    tasks = {}
    for k,row in base.items():
        task = prepare(k, context[k], labels[k], row["bbox"], inventory[k], peers[row["visible"]])
        if task:
            history = Path("history")/history_filename(k)
            if file_hash(args.full_dir/history) != histories[k]:
                raise ValueError("History content changed: " + k)
            task.update(history_file=history.as_posix(), history_sha256=histories[k])
            tasks[k] = task
    root = args.out.resolve()
    store = ArtifactStore(root)
    install_adapter(args.model)
    paths = {k:image_file(args.image_root, t["visible"]) for k,t in tasks.items()}
    args.task_bindings = {k:{"image_sha256":{"visible":file_hash(v)}} for k,v in paths.items()}

    def run(t):
        key = t["key"]
        out = root / "decisions" / (key + ".json")
        sign = hashlib.sha256(repr((t,args.task_bindings[key],args.model)).encode()).hexdigest()
        if out.exists():
            cached = read_json(out)
            if cached["signature"] != sign:
                raise ValueError("Changed review input: " + key)
            if cached["result"]["status"] == "success":
                return cached["result"]
        result = one(t, paths[key], args.full_dir, args, store)
        save_json(out, {"signature":sign, "result":result})
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        failures = {}
        for decision in executor.map(run, tasks.values()):
            base[decision["key"]]["bbox"] = checked_box(decision["bbox"])
            if decision["status"] != "success":
                failures[decision["key"]] = decision.get("error","review failed")
    save_json(root / "status.json", {"scheduled":len(tasks),"failed":failures})
    if tasks and len(failures) == len(tasks):
        raise RuntimeError("All group/relation reviews failed. Check status.json and rerun review.")
    save_json(root / "predictions.json", base)
    save_json(root / "reviewed.json", list(tasks))


if __name__ == "__main__":
    main()

