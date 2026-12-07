"""Run the competition pipeline on the queries and images supplied by the organizer."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen

from filelock import FileLock
from routing import build_routes
from submission_io import checked_box, export, file_hash, image_file, load_queries, overlay, read_json, save_json

HERE = Path(__file__).resolve().parent
STEPS = ("legacy", "full", "review", "ir", "merge", "named", "camera", "export")
DEPENDS = {"review": ("full",), "merge": ("legacy","review","ir"), "named": ("merge",),
           "camera": ("named",), "export": ("camera",)}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def inputs(args):
    queries = load_queries(args.queries)
    routes = build_routes(queries)
    ir = set(routes["ir"])
    groups = {"legacy": sorted(set(routes["old"]) - ir),
              "full": sorted(routes["full"]), "ir": sorted(ir)}
    flat = [key for keys in groups.values() for key in keys]
    if len(flat) != len(set(flat)) or set(flat) != queries.keys():
        raise ValueError("Initial routes must partition the complete query set")
    for key in ("named_depth", "camera_depth"):
        ids = list(routes[key])
        if len(set(ids)) != len(ids) or not set(ids) <= queries.keys():
            raise ValueError("Invalid review scope: " + key)
        groups[key] = sorted(ids)
    return queries, groups


def bind(args, queries, groups):
    sources = {p.relative_to(HERE).as_posix():file_hash(p)
               for folder in ("rgb","modal","routing","review") for p in (HERE/folder).rglob("*")
               if p.is_file() and p.suffix in (".py",".yaml",".json",".jinja")}
    for filename in ("main.py","serve.py","submission_io.py"):
        sources[filename] = file_hash(HERE/filename)
    files = sorted({row[field] for row in queries.values() for field in ("visible","infrared","depth")})
    photos = {filename:file_hash(image_file(args.image_root,filename)) for filename in files}
    identity = {"queries_sha256":fingerprint(list(queries.items())), "image_sha256":fingerprint(photos),
                "routes_sha256":fingerprint(groups), "code_sha256":fingerprint(sources),
                "old":[args.old_api_base,args.old_model], "full":[args.full_api_base,args.full_model],
                "detector":str(args.dino_model_path.resolve()) if args.dino_model_path else None}
    args.profiles = {}
    for role, needed, alias in (("old",groups["legacy"] or groups["ir"] or groups["camera_depth"] or groups["named_depth"],args.old_model),
                                ("full",groups["full"],args.full_model)):
        if needed:
            profile = read_json(args.identity_dir / (role+".json"))
            if (profile.get("role"),profile.get("name"),profile.get("backend"),profile.get("precision")) != (role,alias,"vllm","fp8"):
                raise ValueError(f"Model identity is inconsistent for {role}")
            args.profiles[role] = fingerprint(profile)
    identity["model_profiles"] = args.profiles
    if args.dino_model_path:
        detector = args.dino_model_path.resolve()
        items = [detector] if detector.is_file() else sorted(p for p in detector.rglob("*") if p.is_file())
        if not items:
            raise FileNotFoundError(detector)
        identity["detector_sha256"] = fingerprint([(p.relative_to(detector.parent).as_posix(),file_hash(p)) for p in items])
    manifest = args.out / "run_identity.json"
    if manifest.exists():
        if read_json(manifest) != identity:
            raise ValueError("Inputs, code or model configuration changed. Use a new --out directory.")
    else:
        if any(p.name not in (".lock","routes.json") for p in args.out.iterdir()):
            raise ValueError("Refusing to reuse an unidentified output directory")
        save_json(manifest, identity)
    save_json(args.out / "queries.json", queries)
    save_json(args.out / "routes.json", groups)


def run_rgb(branch, args, queries, keys):
    out = args.out / branch
    if not keys:
        for name in ("predictions","inventory","semantics"):
            save_json(out / (name + ".json"), {})
        save_json(out/"history/index.json", {})
        return
    full = branch == "full"
    alias = args.full_model if full else args.old_model
    api = args.full_api_base if full else args.old_api_base
    targets = args.out / "targets" / (branch + ".json")
    save_json(targets, {k:queries[k] for k in keys})
    cmd = [sys.executable, str(HERE/"rgb/run.py"), "--branch",branch,"--queries",str(targets),
           "--context",str(args.out/"queries.json"),"--image-root",str(args.image_root),"--out",str(out),
           "--api-base",api,"--model",alias,"--model-identity",args.profiles["full" if full else "old"],
           "--workers",str(args.workers)]
    if args.dino_model_path:
        cmd.extend(["--dino-model-path",str(args.dino_model_path)])
    subprocess.run(cmd, check=True)


def run_review(args):
    subprocess.run([sys.executable,str(HERE/"review/run.py"),"--full-dir",str(args.out/"full"),
                    "--context",str(args.out/"queries.json"),"--image-root",str(args.image_root),
                    "--out",str(args.out/"review"),"--api-base",args.full_api_base,
                    "--model",args.full_model,"--workers",str(args.workers)],check=True)


def run_modal(stage, args, questions, keys, upstream=None):
    from modal import ModalRunner
    folder = args.out / stage
    runner = ModalRunner(args.image_root, folder, args.old_api_base, args.old_model)
    def predict(key):
        row = {**questions[key], **{f:questions[key][f].replace(chr(92),"/")
                                    for f in ("visible","infrared","depth")}}
        incoming = None if upstream is None else checked_box(upstream[key]["bbox"])
        signature = fingerprint([key,row,incoming,stage])
        receipt = folder / "completed" / (key + ".json")
        if receipt.exists():
            try:
                saved = read_json(receipt)
            except (ValueError, UnicodeError):
                saved = None
            if isinstance(saved, dict) and saved.get("input") == signature:
                cached = saved.get("result")
                if (isinstance(cached, dict) and cached.get("status") == "success"
                        and saved.get("result_sha256") == fingerprint(cached)):
                    try:
                        checked_box(cached.get("bbox"))
                    except ValueError:
                        pass
                    else:
                        return key,cached
        if stage == "ir":
            result = runner.infrared(key,row)
        elif stage == "named":
            result = runner.named_distance(key,row,incoming)
        else:
            result = runner.camera_distance(key,row,incoming)
        checked_box(result["bbox"])
        save_json(receipt, {"input":signature, "result":result, "result_sha256":fingerprint(result)})
        return key,result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        updates = dict(pool.map(predict, keys))
    failures = {k:v.get("reason","review failed") for k,v in updates.items()
                if v.get("status") != "success"}
    save_json(folder/"status.json", {"scheduled":len(keys),"failed":failures})
    if keys and len(failures)==len(keys):
        raise RuntimeError(f"All {stage} reviews failed. Check status.json and retry this stage.")
    if upstream is None:
        predictions = {k:{**questions[k],"bbox":v["bbox"]} for k,v in updates.items()}
    else:
        predictions = overlay(upstream,updates,keys)
    save_json(folder/"predictions.json",predictions)


def stage_files(out, stage):
    if stage == "export":
        return [out/"submission.json",out/"submission.zip",out/"summary.json"]
    files = [out/stage/"predictions.json"]
    if stage == "full":
        files += [out/stage/"inventory.json",out/stage/"semantics.json",out/stage/"history/index.json"]
    if stage in ("review", "ir", "named", "camera"):
        files.append(out/stage/"status.json")
    return files


def receipts(out, stage, verified):
    inputs = {}
    for parent in DEPENDS.get(stage, ()):
        if parent not in verified:
            path = out/"receipts"/(parent+".json")
            if not path.is_file():
                raise ValueError(f"Complete stage {parent} before {stage}")
            record = read_json(path)
            if record["upstream"] != receipts(out,parent,verified):
                raise ValueError(f"Upstream inputs changed; rerun {parent}")
            expected = {p.name:file_hash(p) for p in stage_files(out,parent)}
            if record["outputs"] != expected:
                raise ValueError(f"Stage files changed; rerun {parent}")
            verified[parent] = fingerprint(record)
        inputs[parent] = verified[parent]
    return inputs


def rgb_diagnostics(folder, branch, keys):
    from rgb.history import history_filename

    result = {"assigned_targets": len(keys)}
    if not keys:
        return {**result, "status": "not_scheduled"}
    statuses = defaultdict(Counter)
    unavailable = []
    for key in keys:
        source = folder / "history" / history_filename(key)
        if not source.is_file():
            unavailable.append(key)
            continue
        claims = read_json(source).get("claims")
        if not isinstance(claims, list):
            unavailable.append(key)
            continue
        for entry in claims:
            stage = entry["stage"]
            if stage in ("same_image_conflict", "same_image_conflict_text"):
                continue  # These events belong to scenes or pairs, not individual targets.
            statuses[stage][entry["claim"].get("status") or "status_not_recorded"] += 1
    result["target_histories_read"] = len(keys) - len(unavailable)
    result["missing_target_histories"] = unavailable
    result["target_observation_statuses"] = dict(statuses) if len(unavailable) < len(keys) else None

    files = {
        "no_box_rescue": ("core/00_NO_BOX_AUDIT.json", ("fallback_keys", "unresolved_keys")),
        "ordinal_rollback": ("core/FINAL_V2_2_DIRECTIONAL_PRIOR/00_V2_2_SELECTION_AUDIT.json",
                             ("ordinal_rollbacks",)),
        "same_image_conflict": ("core/FINAL_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT/00_POST_SUMMARY.json",
                                ("query_count", "plans", "pending", "stage_status")),
    }
    if branch == "legacy":
        files.update({
            "support_views": ("post/b_verified/support_generation/00_SE_GENERATION_AUDIT.json",
                              ("status_counts", "completed_with_failed_observations")),
            "support_verification": ("post/b_verified/00_FRESH_PATCH_8578_AUDIT.json",
                                     ("failed_verification_keys",)),
            "contrast_detector": ("post/contrast_detector/00_POST_8584_FRESH_AUDIT.json",
                                  ("incomplete_keys", "incomplete_action")),
            "logprob": ("post/logprob/00_LOGPROB_AUDIT.json", ("failed_records", "incomplete_queries")),
        })
    result["stage_audits"] = {}
    for stage, (filename, fields) in files.items():
        source = folder / filename
        audit = read_json(source) if source.is_file() else None
        result["stage_audits"][stage] = {field: audit.get(field) for field in fields} if audit is not None else None
    return result


def execute(step, args, queries, groups):
    out = args.out
    proof = out/"receipts"/(step+".json")
    proof.unlink(missing_ok=True)
    dependencies = receipts(out, step, {})
    role = {"legacy":"old","full":"full","review":"full","ir":"old","named":"old","camera":"old"}.get(step)
    route = {"review":"full","named":"named_depth","camera":"camera_depth"}.get(step,step)
    if role and groups[route]:
        base,alias = (args.full_api_base,args.full_model) if role=="full" else (args.old_api_base,args.old_model)
        with urlopen(base.rstrip("/")+"/models", timeout=15) as response:
            available = {row["id"] for row in json.load(response)["data"]}
        if alias not in available:
            raise ValueError(f"{alias} is not served by {base}")
    if step in ("legacy","full"):
        run_rgb(step,args,queries,groups[step])
    elif step == "review":
        run_review(args)
    elif step == "ir":
        run_modal(step,args,queries,groups["ir"])
    elif step == "merge":
        merged = dict(queries)
        for stage,route in (("legacy","legacy"),("review","full"),("ir","ir")):
            merged = overlay(merged,read_json(out/stage/"predictions.json"),groups[route])
        save_json(out/step/"predictions.json",merged)
    elif step in ("named","camera"):
        previous = "merge" if step=="named" else "named"
        upstream = read_json(out/previous/"predictions.json")
        if upstream.keys() != queries.keys():
            raise ValueError("Incomplete previous stage: "+previous)
        run_modal(step,args,queries,groups[step+"_depth"],upstream)
    elif step=="export":
        summary = {"queries":len(queries),"overlapping_review_counts":{
            k:{"scheduled":v["scheduled"],"failed_using_previous":len(v["failed"])}
            for k in ("review","ir","named","camera") for v in [read_json(out/k/"status.json")]}}
        summary["rgb_diagnostics"] = {branch: rgb_diagnostics(out/branch, branch, groups[branch])
                                      for branch in ("legacy", "full")}
        export(out,queries,read_json(out/"camera/predictions.json"))
        save_json(out/"summary.json", summary)
    save_json(proof, {"upstream":dependencies,
                      "outputs":{p.name:file_hash(p) for p in stage_files(out,step)}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries", required=True, type=Path)
    p.add_argument("--image-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--stage", choices=("plan","all",*STEPS), default="all")
    p.add_argument("--old-api-base", default="http://127.0.0.1:8068/v1")
    p.add_argument("--full-api-base", default="http://127.0.0.1:8051/v1")
    p.add_argument("--old-model", default="qwen3.8-27b-fp8")
    p.add_argument("--full-model", default="qwen-full-postv32-fp8")
    p.add_argument("--dino-model-path", type=Path, default=os.environ.get("AIC_DINO_MODEL_PATH"))
    p.add_argument("--identity-dir", type=Path, default=Path("model_identity"))
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    for url in (args.old_api_base,args.full_api_base):
        address = urlsplit(url)
        if address.scheme not in ("http","https") or address.hostname not in ("127.0.0.1","localhost","::1"):
            p.error("Use a local self-hosted inference endpoint; forward remote GPU ports over SSH.")
    args.out, args.image_root = args.out.resolve(), args.image_root.resolve()
    queries,groups = inputs(args)
    print({k:len(v) for k,v in groups.items()}, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out/".lock"), timeout=0):
        if args.stage=="plan":
            plan = args.out/"routes.json"
            if plan.exists() and read_json(plan) != groups:
                raise ValueError("Existing route plan differs. Use a new directory.")
            save_json(plan,groups)
            return
        bind(args,queries,groups)
        for step in STEPS if args.stage=="all" else [args.stage]:
            print("Running",step,flush=True)
            execute(step,args,queries,groups)


if __name__ == "__main__":
    main()

