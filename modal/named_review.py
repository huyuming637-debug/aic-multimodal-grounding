from hashlib import sha256
import json
import math

from PIL import Image, ImageDraw

from .anchor_measure import compare_to_anchor


KINDS = ("identity", "extent", "distance")


TOOLS = ("inspect_pair", "paired_zoom", "measure_anchor")


SCREEN = """Check the supplied box against the original expression yourself. Images 1/2 are clean RGB
and registered depth. Image 3 marks the current answer in the RGB view. Inspect identity, visible extent,
and distance to the specific reference and its requested part. Do not confuse a named reference with
the camera. Look across the scene, including partly occluded objects. A plausible box can be kept.
If you have no concrete contradictory visual clue, answer {"action":"KEEP","reason":"visible reason"}.
Otherwise state ONE falsifiable error hypothesis and what finding would support it over the current answer.
Indicate the exact reference phrase, and the alternative's visible identity. Supply its box now if
discernible. If it needs a closer look, leave its box null and give a region to inspect. Select the
tools needed: inspect_pair presents candidate boxes in context; paired_zoom provides magnified matching
RGB and depth windows; measure_anchor compares each box's depth and projected separation from a named
reference region using its native depth map. These two rankings are proxies for physical distance.
The anchor must be the named reference or its stipulated part. The requested target may be only
partly visible: box its visible portion without inventing hidden geometry. Use original-image 0..1000.
Respond {"action":"SUSPECT","kind":"identity|extent|distance","hypothesis":"specific possible error",
"expected":"discriminating observable finding","anchor_phrase":"from the query",
"rival":"observable identity or location","rival_box":[l,t,r,b] or null,
"tools":["inspect_pair" and/or "paired_zoom" and/or "measure_anchor"],
"region":[l,t,r,b] if zoom requested,"anchor_box":[l,t,r,b] and
"direction":"nearest|farthest" if measurement requested}."""


REGISTER = """These two images are a magnified RGB/depth pair. Find the requested alternative
in this window. Return its box in the coordinate frame of THESE TWO attached images, 0..1000.
If occluded, box what is visible. If the crop boundary cuts through the object's visible extent or
identity remains unresolved, return null. Do not add a speculative target.
Return {"bbox":[l,t,r,b] or null,"reason":"visible detail"}."""


VERIFY = """Independently solve the expression using the attached evidence. Neither candidate has
priority. Start from the original RGB and depth to identify the queried class, comparison direction,
and reference or requested part. For each registered box check the specific entity, its visible extent
and its relation. State the main defect, or none if it meets the query. Both can be plausible.
Partial occlusion is compatible with a correct box of the visible target. A subject cannot be its own
competitor. Bounding box proximity and the difference of median camera depths do not measure exact
3-D distance; sparse pixels, background, occlusion and projected overlap can mislead. If measurements
are missing or conflict, pick a unique winner only with independently visible discriminating evidence.
If the reference cannot be identified, both fit, neither fits, or evidence is inadequate, select null.
Evidence must point to concrete image content (or actual tool output). No new boxes. Return
{"choice":"A" or "B" or null,"reference_verified":true or false,
"A":"identity|extent|distance|none|unclear","B":"identity|extent|distance|none|unclear",
"source":"visible|measured|both|unclear","visual_cue":"a directly seen discriminating fact or null",
"observation":"what is seen in each candidate, what the actual
reference is, and the observable fact separating them","reason":"why that answers this query"}."""


CHECK = """You are checking whether a prediction made before an inspection was borne out. Compare
the prior hypothesis and expected observation to the independent inspection record. Answer CONFIRMED
only if the concrete distinguishing fact predicted was actually observed, demonstrates the original
box is wrong and supports the replacement for this expression. A matching preference alone is
insufficient. When distance measurements conflict or are missing, confirmation requires a specific
independent visible spatial cue that resolves the comparison, not the same unsupported claim.
Answer {"verdict":"CONFIRMED|CONTRADICTED|UNCLEAR","reason":"cite the observation or missing evidence"}."""


def words(x):
    return isinstance(x, str) and bool(x.strip())


def box(x):
    return (
        isinstance(x, list)
        and len(x) == 4
        and all(type(v) is int and 0 <= v <= 1000 for v in x)
        and x[0] < x[2]
        and x[1] < x[3]
    )


def proposal_ok(v):
    if v.get("action") == "KEEP":
        return words(v.get("reason"))
    tools = v.get("tools")
    return (
        v.get("action") == "SUSPECT"
        and v.get("kind") in KINDS
        and all(words(v.get(k)) for k in ("hypothesis", "expected", "anchor_phrase", "rival"))
        and isinstance(tools, list)
        and tools
        and all(t in TOOLS for t in tools)
        and (box(v.get("rival_box")) or (v.get("rival_box") is None and "paired_zoom" in tools))
        and ("paired_zoom" not in tools or box(v.get("region")))
        and (
            "measure_anchor" not in tools
            or (box(v.get("anchor_box")) and v.get("direction") in ("nearest", "farthest"))
        )
    )


def pixels(b, size):
    w, h = size
    return (b[0] * w // 1000, b[1] * h // 1000, math.ceil(b[2] * w / 1000), math.ceil(b[3] * h / 1000))


def marked(image, b):
    canvas = image.convert("RGB").copy()
    l, t, r, bottom = pixels(b, canvas.size)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (l, t, r - 1, bottom - 1), outline=(250, 34, 100), width=max(2, round(max(canvas.size) / 800))
    )
    return canvas


def zoom(image, rect, depth=False):
    part = image.crop(rect)
    scale = min(4, max(1, 960 / max(part.size)))
    size = tuple(max(1, round(n * scale)) for n in part.size)
    return part.resize(size, Image.Resampling.NEAREST if depth else Image.Resampling.LANCZOS)


def map_local(b, rect, size):
    l, t, r, d = rect
    w, h = size
    return [
        round((1000 * l + b[0] * (r - l)) / w),
        round((1000 * t + b[1] * (d - t)) / h),
        round((1000 * l + b[2] * (r - l)) / w),
        round((1000 * t + b[3] * (d - t)) / h),
    ]


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def verifier_ok(v):
    return (
        "choice" in v
        and v["choice"] in (None, "A", "B")
        and type(v.get("reference_verified")) is bool
        and all(v.get(k) in (*KINDS, "none", "unclear") for k in ("A", "B"))
        and v.get("source") in ("visible", "measured", "both", "unclear")
        and words(v.get("observation"))
        and words(v.get("reason"))
    )


def run_review(client, query, rgb, depth, raw, base_bbox):
    if (
        rgb.size != depth.size
        or len(base_bbox) != 4
        or not all(isinstance(v, (float, int)) and math.isfinite(v) and 0 <= v <= 1 for v in base_bbox)
        or not (base_bbox[0] < base_bbox[2] and base_bbox[1] < base_bbox[3])
    ):
        raise ValueError("Invalid baseline box or misaligned inputs")
    # Outward rounding avoids collapsing a tiny valid box; KEEP returns the exact incoming floats.
    incumbent = [
        math.floor(base_bbox[0] * 1000),
        math.floor(base_bbox[1] * 1000),
        math.ceil(base_bbox[2] * 1000),
        math.ceil(base_bbox[3] * 1000),
    ]
    after = client.ask(
        "propose_mainline_review",
        SCREEN + "\n" + dump({"query": query, "current_bbox": incumbent}),
        [rgb, depth, marked(rgb, incumbent)],
        proposal_ok,
    )
    evidence = {}
    result = dict(action="KEEP", bbox=list(base_bbox), proposal=after, evidence=evidence)

    def keep(reason):
        return dict(result, reason=reason)

    if after["action"] == "KEEP":
        return keep(after["reason"])
    rival = after.get("rival_box")
    tools = after["tools"]
    rect = None
    if "paired_zoom" in tools:
        rect = pixels(after["region"], rgb.size)
        zoom_pair = [zoom(rgb, rect), zoom(depth, rect, True)]
        evidence["paired_zoom"] = {"region": after["region"], "source_rect_px": list(rect)}
        if rival is None:
            # Only these cropped views are supplied to this independent registration call.
            original_system = client.system
            try:
                client.system = original_system.replace(
                    "Return all spatial coordinates in original-view integers 0..1000.",
                    "The only two images supplied are a crop pair. Return coordinates local to those crops in 0..1000.",
                )
                reg = client.ask(
                    "register_review_rival",
                    REGISTER + "\n" + dump({"query": query, "find": after["rival"]}),
                    zoom_pair,
                    lambda v: "bbox" in v
                    and (v["bbox"] is None or box(v["bbox"]))
                    and words(v.get("reason")),
                )
            finally:
                client.system = original_system
            evidence["registration"] = reg
            if reg["bbox"] is None:
                return keep("The zoom did not establish a registered alternative.")
            rival = map_local(reg["bbox"], rect, rgb.size)
    if not box(rival) or rival == incumbent:
        return keep("No distinct alternative box was registered.")
    inc_id, alt_id = ("A", "B") if sha256(query.encode()).digest()[0] % 2 == 0 else ("B", "A")
    boxes = {inc_id: incumbent, alt_id: rival}
    evidence.update(incumbent_id=inc_id, alternative_id=alt_id, registered_boxes=boxes)
    info = {
        "query": query,
        "candidate_boxes": boxes,
        "image_order": ["full RGB", "full depth", "A marked in RGB", "B marked in RGB"],
    }
    images = [rgb, depth, marked(rgb, boxes["A"]), marked(rgb, boxes["B"])]
    if rect is not None:
        images.extend(zoom_pair)
        info["image_order"].extend(["clean RGB zoom", "corresponding depth zoom"])
        info["zoom_region_original"] = after["region"]
    measurement_support = None
    if "measure_anchor" in tools:
        # Annotate the anchor so a mistaken reference localization can be independently rejected.
        anchor = {"id": "R", "depth_box": after["anchor_box"]}
        candidates = [{"id": key, "depth_box": boxes[key]} for key in ("A", "B")]
        public, audit = compare_to_anchor(raw, anchor, candidates, image_size=rgb.size)
        evidence["measure_anchor"] = {
            "ranking": public,
            "audit": audit,
            "anchor_box": after["anchor_box"],
        }
        info["measurement"] = {
            "R": after["anchor_box"],
            "direction": after["direction"],
            "ranking_smallest_first": public,
        }
        images.append(marked(rgb, after["anchor_box"]))
        info["image_order"].append("region R used by measurement tool, check it against the expression")
        end = 0 if after["direction"] == "nearest" else -1
        measurement_support = (
            public["anchor_has_depth"]
            and not public["missing_depth_ids"]
            and all(
                rank and rank[end] == [alt_id]
                for rank in (public["depth_gap_ranking"], public["image_gap_ranking"])
            )
        )
    evidence["inspect_pair"] = True
    # Do not reveal which anonymous box belongs to the baseline, or the proposal's hypothesis.
    info["candidate_boxes"] = {k: boxes[k] for k in ("A", "B")}
    check = client.ask("verify_mainline_pair", VERIFY + "\n" + dump(info), images, verifier_ok)
    evidence["independent_verdict"] = check
    if (
        not check["reference_verified"]
        or check["choice"] != alt_id
        or check[inc_id] != after["kind"]
        or check[alt_id] != "none"
        or check["source"] == "unclear"
    ):
        return keep(check["reason"])
    if check["source"] == "measured" and not measurement_support:
        return keep("The measured rankings did not establish the predicted alternative.")
    if after["kind"] == "distance" and not measurement_support:
        cue = check.get("visual_cue")
        if (
            check["source"] not in ("visible", "both")
            or not words(cue)
            or cue.strip().lower() in ("null", "none", "unclear", "n/a")
        ):
            return keep("No independent visible cue resolved the distance comparison.")
    record = dict(
        query=query,
        hypothesis=after["hypothesis"],
        expected=after["expected"],
        original_id=inc_id,
        replacement_id=alt_id,
        independent_check=check,
        boxes=info["candidate_boxes"],
        measured_ranking=info.get("measurement"),
    )
    match = client.ask(
        "corroborate_mainline_hypothesis",
        CHECK + "\n" + dump(record),
        [rgb, depth],
        lambda v: v.get("verdict") in ("CONFIRMED", "CONTRADICTED", "UNCLEAR")
        and words(v.get("reason")),
    )
    evidence["corroboration"] = match
    if match["verdict"] != "CONFIRMED":
        return keep(match["reason"])
    return dict(result, action="SWITCH", bbox=[v / 1000 for v in rival], reason=match["reason"])
