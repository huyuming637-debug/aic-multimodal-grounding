import json
import time

from . import client as runner, thermal_rank
from .image_tools import _view


SYSTEM = "You ground an English expression in an original RGB image paired with its thermal IR image. In this dataset higher IR grayscale is warmer. Output one JSON object only."


POLICY = """Resolve the target identity and the extent requested: whole object, named part, or local thermal region.
You have the original clean RGB (image 1), original clean IR (image 2), and their initial independent
dual-image RGB prediction C1. Determine when inspecting an additional view or comparing alternatives
would clarify this query. Use any available tools you judge helpful. No tool is mandatory. You choose
the final RGB box from registered IDs. Treat descriptive IR cues differently from an explicit competition.
When comparing WHOLE objects, search the full scene for real competitors and outline each object's full
visible extent on IR, including head, limbs and tail where visible. A small standard torso patch cannot
represent a whole-object peak. When the question expressly restricts a named part, compare that part.
When the query asks for a local region, consider local extents on that host rather than its whole box.
Inspect your tools' evidence; a ranking compares only the submitted masks and says nothing about unsampled
objects. For brightest/hottest, thermal_rank orders candidate masks by their highest original IR pixel,
highest first; for coldest, by their lowest original pixel, lowest first. Members in one tier are tied.
For a genuine hottest/coldest competition select the eligible object in the first tier; impression, size
or typical brightness cannot overrule its measured peak. If an ID outlines the wrong object or background,
or the leading object fails the nonthermal query conditions, recheck its identity or request corrected
contours and re-rank. If you finish with a lower-ranked or unranked box, explicitly identify the scope,
identity or contour evidence that explains that choice. Reference neither answer keys nor earlier
model versions. If your reasoning supports the seed, use C1.
Available actions (emit ONLY one at a time):
{"action":"propose","scope":"whole_objects|within_host|target_background|visual","request":"what comparable objects, named parts or new localizations to look for"}
{"action":"zoom","rgb_region":[x1,y1,x2,y2],"ir_region":[x1,y1,x2,y2]}
{"action":"thermal_rank","ids":["E1","E2"],"polarity":"brightest|coldest"}
{"action":"finish","id":"C1","scope":"whole_objects|within_host|target_background|visual","reason":"specific evidence"}
Use actual scope and polarity values rather than the pipe-delimited alternatives. Propose registers new
paired RGB boxes and IR contours. Zoom takes separate regions from the two original sensors. All image
coordinates are original-view integers 0..1000. Thermal ranking requires at least two registered and
IR-outlined comparable IDs. Only a propose action can create new candidates."""


INVENTORY = """You are a neutral locator. Inspect BOTH full images independently. Enumerate distinct matching
objects or relevant regions for this question and inventory request; when seeking a part, locate the exact
requested part in RGB. Include the seed's physical object if applicable, plus genuine alternatives. Cover
the full scene, including background. Do not claim a particular object is hottest/coldest, and do not decide
the final answer. Give one row per distinct candidate. Within each row rgb_bbox is the requested RGB extent.
For an inter-object hottest/coldest comparison, trace the whole visible body/object on IR, including
head, legs and tail when visible; exclude gaps, ground, fixtures and neighbouring objects. Do not replace
it with a small representative patch. For a named body part or local region, outline only that region.
If the requested RGB deliverable is an item belonging to a winning host, outline the host for the IR comparison.
Use compact foreground polygons, each 3 to 10 meaningful [x,y] vertices; use a second polygon for disconnected
pieces if needed. Trace in the ACTUAL IR view with foreground, avoid gaps and background. If the IR match
is indeterminate give polygons: []. Do not emulate fine contours by repeating points.
Return up to 10 rows and keep each label short. Empty rows are allowed. Return JSON:
{"rows":[{"label":"identity and location","rgb_bbox":[x1,y1,x2,y2],"polygons":[[[x,y],[x,y],[x,y]]]}],
"coverage":"full|partial","note":"concise search limits"}. Use original coordinates 0..1000 per sensor."""


SCOPES = ("whole_objects", "within_host", "target_background", "visual")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def words(x):
    return isinstance(x, str) and bool(x.strip())


def poly_ok(poly):
    if not isinstance(poly, list) or not 3 <= len(poly) <= 10:
        return False
    if not all(
        isinstance(pt, list) and len(pt) == 2 and all(type(v) is int and 0 <= v <= 1000 for v in pt)
        for pt in poly
    ):
        return False
    return abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + [poly[0]]))) > 0


def inventory_ok(obj):
    rows = obj.get("rows")
    return (
        isinstance(rows, list)
        and len(rows) <= 10
        and obj.get("coverage") in ("full", "partial")
        and words(obj.get("note"))
        and all(
            isinstance(row, dict)
            and words(row.get("label"))
            and runner.valid_box(row.get("rgb_bbox"))
            and isinstance(row.get("polygons"), list)
            and len(row["polygons"]) <= 2
            and all(poly_ok(p) for p in row["polygons"])
            for row in rows
        )
    )


class Client(runner.Model):
    def ask(self, stage, system, prompt, images, validate):
        data = [runner.encoded_image(im) for im in images]
        limit = 3000 if stage.startswith("propose") else 700
        reason = ""
        recovered = None
        for attempt in range(self.args.retries + 1):
            self.seq += 1
            sent = (
                prompt
                if not attempt
                else prompt
                + "\nLast response unusable: "
                + reason[:180]
                + ". Return concise JSON using the allowed fields and IDs."
            )
            payload = {
                "model": self.args.model,
                "temperature": 0,
                "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": [{"type": "text", "text": sent}, *[v for v, _ in data]]},
                ],
            }
            rec = dict(
                key=self.key,
                stage=stage,
                attempt=attempt + 1,
                system=system,
                prompt=sent,
                model=self.args.model,
                images=[v for _, v in data],
                max_tokens=limit,
            )
            start = time.monotonic()
            try:
                res = self.session.post(
                    self.args.api_base.rstrip("/") + "/chat/completions",
                    json=payload,
                    timeout=(10, self.args.timeout),
                )
                rec["http_status"] = res.status_code
                if not res.ok:
                    rec["error_body"] = res.text[:4000]
                res.raise_for_status()
                body = res.json()
                choice = body["choices"][0]
                rec.update(
                    raw_response=body, usage=body.get("usage"), finish_reason=choice.get("finish_reason")
                )
                obj = json.loads(choice["message"]["content"])
                if (
                    choice.get("finish_reason") == "length"
                    or not isinstance(obj, dict)
                    or not validate(obj)
                ):
                    if (
                        recovered is None
                        and stage.startswith("propose_")
                        and choice.get("finish_reason") == "stop"
                        and body.get("model") == self.args.model
                    ):
                        from .ir_contours import normalize_inventory

                        fixed = normalize_inventory(obj)
                        if fixed:
                            try:
                                for row in fixed[0]["rows"]:
                                    for ring in row["polygons"]:
                                        thermal_rank._vertices(ring, *images[1].size)
                            except (ValueError, IndexError, TypeError):
                                pass
                            else:
                                recovered = fixed[0]
                                rec["contour_normalization"] = fixed[1]
                    raise ValueError("truncated or invalid result fields, action or candidate ID")
                return obj
            except Exception as exc:
                reason = str(exc)
                rec["error"] = reason[:500]
                if attempt >= self.args.retries:
                    if recovered is not None:
                        return recovered
                    raise
            finally:
                rec["seconds"] = round(time.monotonic() - start, 3)
                runner.save(self.path / f"{self.run_id}_{self.seq:03d}_{stage}.json", rec)


def follow(model, task, rgb, ir, agent, private):
    registry = agent["candidates_1000"]
    masks = {}
    labels = {"C1": "dual-image seed"}
    memory = []
    snapshots = []
    latest_rank = None
    inventory_count = 0
    ranked_sets = set()
    used_zoom = set()
    summary = agent["evidence_summary"]
    events = agent["tool_calls"]

    def record(name, args, meta):
        memory.append(dict(tool=name, result=meta))
        events.append(dict(name=name, args=args, meta=meta, ok=True))

    for turn in range(1, 6):
        can_propose = turn < 5 and inventory_count < 2
        can_zoom = turn < 5 and len(used_zoom) < 2
        can_rank = turn < 5 and len(masks) >= 2
        available = (
            ["finish"]
            + (["propose"] if can_propose else [])
            + (["zoom"] if can_zoom else [])
            + (["thermal_rank"] if can_rank else [])
        )

        def valid(obj):
            action = obj.get("action")
            if action not in available:
                return False
            if action == "finish":
                return (
                    obj.get("id") in registry and obj.get("scope") in SCOPES and words(obj.get("reason"))
                )
            if action == "propose":
                return obj.get("scope") in SCOPES and words(obj.get("request"))
            if action == "zoom":
                return (
                    all(runner.valid_box(obj.get(k)) for k in ("ir_region", "rgb_region"))
                    and (tuple(obj["rgb_region"]), tuple(obj["ir_region"])) not in used_zoom
                )
            ids = obj.get("ids")
            pol = obj.get("polarity")
            return (
                isinstance(ids, list)
                and all(isinstance(n, str) and n in masks for n in ids)
                and len(set(ids)) == len(ids) >= 2
                and pol in ("brightest", "coldest")
                and (tuple(sorted(ids)), pol) not in ranked_sets
            )

        show = [
            dict(id=k, rgb_bbox=v, label=labels[k], can_rank=k in masks) for k, v in registry.items()
        ]
        prompt = (
            POLICY
            + "\nTarget query: "
            + task["query"]
            + "\nCurrent candidates: "
            + compact(show)
            + "\nPrevious tool results: "
            + compact(memory)
            + "\nAvailable actions this turn: "
            + compact(available)
            + "."
            + (" Images 3 and 4 are zoomed RGB and IR views." if snapshots else "")
        )
        act = model.ask("agent_" + str(turn), SYSTEM, prompt, [rgb, ir, *snapshots], valid)
        action = act["action"]
        if action == "finish":
            aid = act["id"]
            agent["route"] = act["scope"]
            if latest_rank is not None and aid not in latest_rank[0]:
                agent["ranking_conflict_reason"] = act["reason"]
            agent.update(
                status="success",
                action="keep_seed" if aid == "C1" else "select_candidate",
                candidate_id=aid,
                bbox=runner.norm(registry[aid]),
                reason=act["reason"],
            )
            return
        if action == "propose":
            inventory_count += 1
            agent["route"] = act["scope"]
            q = (
                INVENTORY
                + "\nExpression: "
                + task["query"]
                + "\nSearch: "
                + act["request"]
                + "\nScope: "
                + act["scope"]
            )
            if inventory_count > 1:
                q += (
                    "\nPreviously seen labels: "
                    + compact(list(labels.values()))
                    + ". Seek genuine missing alternatives, or improve a missing contour."
                )
            inv = model.ask("propose_" + str(inventory_count), SYSTEM, q, [rgb, ir], inventory_ok)
            added = []
            for row in inv["rows"]:
                bb = row["rgb_bbox"]
                cid = next((k for k, v in registry.items() if bb == v), None)
                if cid is None:
                    cid = f"E{len(registry)}"
                    registry[cid] = bb
                labels[cid] = row["label"]
                if row["polygons"] and masks.get(cid) != row["polygons"]:
                    masks[cid] = row["polygons"]
                    ranked_sets.clear()
                    latest_rank = None
                added.append({"id": cid, **row})
            summary["enumerated_candidate_ids"] = list(
                dict.fromkeys([*summary["enumerated_candidate_ids"], *[x["id"] for x in added]])
            )
            if act["scope"] == "whole_objects":
                summary["n_object_candidates"] = len(summary["enumerated_candidate_ids"])
                summary["single_visible_object"] = (
                    summary["n_object_candidates"] == 1 and inv["coverage"] == "full"
                )
            meta = {"candidates": added, "note": inv["note"], "coverage": inv["coverage"]}
            events.append(
                dict(name="propose", args={k: act[k] for k in ("request", "scope")}, meta=meta, ok=True)
            )
            memory.append(
                {
                    "tool": "propose",
                    "result": {
                        "ids": [x["id"] for x in added],
                        "coverage": inv["coverage"],
                        "note": inv["note"],
                    },
                }
            )
        elif action == "zoom":
            used_zoom.add((tuple(act["rgb_region"]), tuple(act["ir_region"])))
            a, ap = _view(rgb, act["rgb_region"])
            b, bp = _view(ir, act["ir_region"])
            snapshots = [a, b]
            args = {k: act[k] for k in ("rgb_region", "ir_region")}
            record("zoom", args, dict(rgb_region_original_0_to_1000=ap, ir_region_original_0_to_1000=bp))
        else:
            ids = act["ids"]
            pol = act["polarity"]
            ranked_sets.add((tuple(sorted(ids)), pol))
            regions = [{"id": n, "polygons": masks[n]} for n in ids]
            public, details = rank(ir, regions, pol)
            private.append({"ids": ids, "polarity": pol, "values": details})
            latest_rank = public["ranking"]
            record("thermal_rank", {"ids": ids, "polarity": pol}, public)
            summary.update(compared_candidate_ids=ids, n_samples=len(ids))
            if agent["route"] == "whole_objects":
                summary.update(
                    n_distinct_objects_compared=len(ids),
                    all_object_candidates_sampled=set(ids) == set(summary["enumerated_candidate_ids"]),
                )
    raise ValueError("No final selection.")


def rank(ir, regions, pol):
    out = thermal_rank.rank_ir(ir, regions, pol)
    if isinstance(out, tuple):
        public, details = out
    else:
        public, details = out, None
    if set(public) != {"ranking"} or not isinstance(public["ranking"], list) or not public["ranking"]:
        raise ValueError("Invalid public ranking schema")
    returned = [n for group in public["ranking"] for n in group]
    if sorted(returned) != sorted(r["id"] for r in regions):
        raise ValueError("Ranking missing candidates")
    return public, details
