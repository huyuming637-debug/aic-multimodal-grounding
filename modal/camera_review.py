import math
import re

import numpy as np
from PIL import ImageDraw

from .camera_roster import (
    compact,
    point,
    contains,
    context_window,
    crop_sheet,
    enlarge,
    marked,
    membership_description,
    pixel_rect,
    put_id,
)
from . import depth_tools
from .surface_depth import measure_surface_depth, sample_surface


RGB_SYSTEM = (
    "You inspect one physical object at a time. Report only visible visual evidence, in one JSON object."
)


MEMBER = """What is the marked physical object? First identify it from its own pixels, then compare it with the membership description.
The first picture is a clean enlarged crop, the second is that SAME crop with the candidate outlined. The third shows its wider RGB surroundings.
No other candidates are provided for comparison. Every separate instance that meets the specified class and restrictions qualifies.
Distances, apparent size and which instance would win are irrelevant to this question. An unmentioned characteristic cannot disqualify an instance.
Use NO only for a specific visible contradiction in category or an explicitly required attribute or interaction. Use UNCERTAIN if that evidence is obscured.
A nearby person's hand must be touching this object when contact is required. A partly visible object can qualify.
For YES mark 2 or 3 separated interior points on visible material of this one object in the FIRST picture. Keep points away from background gaps and occluders.
Coordinates are integers 0..1000 in that crop, not the full scene. Return {"object":"what is actually visible","verdict":"YES|NO|UNCERTAIN","evidence":"concrete visible evidence","points":[[x,y],...]}."""


PROBE = """Image 1 is a clean enlarged RGB crop, image 2 is its registered depth preview, and image 3 shows numbered sampling locations on the RGB crop.
Select two or three well separated marks whose centres lie confidently on visible solid material of this exact object.
A mark only means sensor data exist nearby. It does not mean the mark is on the object. Reject marks on occluders, gaps and background.
Use the clean picture to check what is underneath a number. If fewer than two marks belong to this object, return an empty list.
Return {"marks":["P1","P2"],"evidence":"what visible surfaces support your choices"}."""


VERIFY = """A depth instrument has ranked already registered objects along the camera axis. Your role is to check the visual interpretation before applying its result.
You see a clean full RGB image, numbered full RGB, numbered close-ups, and numbered close-ups showing the actual sample locations on each measured object.
Read the full expression. Check whether any rank-relevant instance is missing, ineligible, counted twice, or represented by a wrong surface.
Inspect the indicated candidate's own category, requested attributes and visible physical extent. Name the object at that ID and point to a diagnostic part of it in ORIGINAL full image coordinates (integers 0..1000).
Camera distance is supplied by the measurements; use the images to check object/surface ownership. If visual evidence contradicts the proposed identification, reject.
Return {"verdict":"CONFIRM|REJECT","id":"candidate being inspected","point":[x,y],"eligible_ids":["..."],"complete_distinct":true,"all_samples_on_objects":true,"reason":"concrete image evidence"}."""


def class_description(query, rank):
    phrase = membership_description(query, rank)
    # Descriptions can paraphrase the same depth request twice.
    phrase = re.sub(
        r"\b(?:showing|with|at|having)\s+(?:the\s+)?(?:minimum|maximum|shortest|longest|smallest|greatest|least)\s+(?:optical\s+)?(?:depth|distance)(?:\s+(?:from|to)\s+(?:the\s+)?(?:camera|viewpoint|observer|lens|viewer))?",
        " ",
        phrase,
        flags=re.I,
    )
    phrase = re.sub(
        r"\b(?:based on|in|according to|as shown (?:on|in))\s+(?:the\s+)?depth (?:map|image|information|data)\b",
        " ",
        phrase,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", phrase).strip(" ,.")


def local_schema(a):
    pts = a.get("points")
    return (
        a.get("verdict") in ("YES", "NO", "UNCERTAIN")
        and isinstance(a.get("object"), str)
        and isinstance(a.get("evidence"), str)
        and isinstance(pts, list)
        and len(pts) <= 3
        and all(point(p) for p in pts)
    )


def landmarks(raw, bbox, crop, points):
    """Propose spatially dispersed sensor sites without looking at their relative distance."""
    h, w = raw.shape
    x0, y0, x1, y1 = pixel_rect(bbox, (w, h))
    region = raw[y0:y1, x0:x1]
    ys, xs = np.nonzero(depth_tools._valid(region) & (region < depth_tools.MAX_MM))
    if not len(xs):
        return {}
    # Thin uniform sub-sampling keeps memory bounded when a large box contains millions of pixels.
    stride = max(1, math.ceil(len(xs) / 14000))
    xs, ys = xs[::stride] + x0, ys[::stride] + y0
    left, top, right, bottom = crop
    dx, dy = right - left, bottom - top
    targets = [(left + x * dx / 1000, top + y * dy / 1000) for x, y in points]
    targets.extend(
        (x0 + u * (x1 - x0), y0 + v * (y1 - y0))
        for u, v in (
            (0.5, 0.5),
            (0.28, 0.28),
            (0.72, 0.72),
            (0.28, 0.72),
            (0.72, 0.28),
            (0.5, 0.18),
            (0.5, 0.82),
            (0.18, 0.5),
            (0.82, 0.5),
        )
    )
    reserved = np.ones(len(xs), dtype=bool)
    radius = max(3, min(x1 - x0, y1 - y0) * 0.12)
    labels = {}
    for x, y in targets:
        idx = np.flatnonzero(reserved)
        if not len(idx) or len(labels) >= 9:
            break
        dist = (xs[idx] - x) ** 2 + (ys[idx] - y) ** 2
        j = idx[np.argmin(dist)]
        px, py = int(xs[j]), int(ys[j])
        labels[f"P{len(labels)+1}"] = [
            min(1000, int((px - left + 0.5) * 1000 / dx)),
            min(1000, int((py - top + 0.5) * 1000 / dy)),
        ]
        reserved &= (xs - px) ** 2 + (ys - py) ** 2 >= radius**2
    return labels


def plot_marks(crop_img, marks):
    image = crop_img.copy()
    pen = ImageDraw.Draw(image)
    for name, (x, y) in marks.items():
        px, py = x * image.width // 1000, y * image.height // 1000
        pen.ellipse((px - 3, py - 3, px + 3, py + 3), outline="black", width=3)
        pen.ellipse((px - 2, py - 2, px + 2, py + 2), outline="#00ffdd", width=1)
        put_id(pen, (max(0, min(image.width - 32, px + 3)), max(17, py - 2)), name, 15)
    return image


def crop_points(box_points, crop, size):
    left, top, right, bottom = crop
    return [
        [
            round((left + x * (right - left) / 1000) * 1000 / size[0]),
            round((top + y * (bottom - top) / 1000) * 1000 / size[1]),
        ]
        for x, y in box_points
    ]


def ask_candidate(client, cid, b, rgb, desc):
    crop = context_window(b, rgb.size, 0.26)
    wider = context_window(b, rgb.size, 1.0)
    outline = marked(rgb, {cid: b})
    views = [enlarge(rgb, crop), enlarge(outline, crop), enlarge(outline, wider)]
    content = MEMBER + "\nMembership description: " + desc
    a = client.ask("local_" + cid, content, views, local_schema)
    # A denial justified by the other object's range violates the isolated membership task.
    invalid_no = a["verdict"] == "NO" and bool(
        re.search(
            r"\b(?:further away|farther away|closer (?:than|to)|farthest|furthest|nearest|closest|minimum distance|maximum distance)\b",
            a["evidence"],
            re.I,
        )
    )
    if a["verdict"] == "UNCERTAIN" or invalid_no:
        check = client.ask(
            "context_" + cid,
            content
            + "\nA clean full RGB is also provided as image 4 for context. Do not use relative distance.",
            views + [rgb],
            local_schema,
        )
        if check["verdict"] == "NO" and re.search(
            r"\b(?:farther away|further away|closer than|nearest|closest|farthest|furthest)\b",
            check["evidence"],
            re.I,
        ):
            check = {**check, "verdict": "UNCERTAIN"}
        return crop, check, a
    return crop, a, None


def verify_schema(reg):
    def ok(a):
        return (
            a.get("verdict") in ("CONFIRM", "REJECT")
            and a.get("id") in reg
            and (point(a.get("point")) or a.get("point") is None)
            and isinstance(a.get("eligible_ids"), list)
            and all(isinstance(x, str) and x in reg for x in a["eligible_ids"])
            and len(a["eligible_ids"]) == len(set(a["eligible_ids"]))
            and type(a.get("complete_distinct")) is bool
            and type(a.get("all_samples_on_objects")) is bool
            and isinstance(a.get("reason"), str)
        )

    return ok


def run_review(client, task, rgb, display, raw):
    reg = task["v2_registry"]
    incumbent = task["v2_incumbent_id"]
    desc = class_description(task["query"], task["rank"])
    log = {"membership_text": desc, "registry": reg, "incumbent_id": incumbent, "members": {}}

    def keep(reason):
        return {"action": "KEEP", "reason": reason, "bbox": task["mainline_bbox"], "evidence": log}

    if raw is None or rgb.size != display.size:
        raise ValueError("Camera review requires registered RGB and native depth.")
    client.system = RGB_SYSTEM
    pool = []
    for cid, b in reg.items():
        crop, a, first = ask_candidate(client, cid, b, rgb, desc)
        row = {"crop_pixels": list(crop), "verdict": a, "first_if_rechecked": first}
        log["members"][cid] = row
        if a["verdict"] == "YES":
            pool.append({"id": cid, "bbox": b, "crop_pixels": list(crop), "points": a["points"]})
    if any(row["verdict"]["verdict"] == "UNCERTAIN" for row in log["members"].values()):
        return keep("unresolved_membership")
    if len(pool) < max(2, task["rank"]):
        return keep("too_few_competitors")
    for item in pool:
        cid = item["id"]
        crop = item["crop_pixels"]
        b = item["bbox"]
        row = log["members"][cid]
        sample = sample_surface(raw, b, crop, item["points"])
        row["initial_surface"] = sample
        if sample["state"] == "measured":
            continue
        labels = landmarks(raw, b, crop, item["points"])
        row["probe_sites"] = labels
        if len(labels) < 2:
            continue
        view = enlarge(rgb, crop)

        def valid_marks(a):
            marks = a.get("marks")
            return (
                isinstance(marks, list)
                and len(marks) in (0, 2, 3)
                and all(isinstance(i, str) and i in labels for i in marks)
                and len(marks) == len(set(marks))
                and isinstance(a.get("evidence"), str)
            )

        reply = client.ask(
            "probes_" + cid,
            PROBE + "\nObject identified: " + row["verdict"]["object"],
            [view, enlarge(display, crop, True), plot_marks(view, labels)],
            valid_marks,
        )
        row["probe_reply"] = reply
        if reply["marks"]:
            item["points"] = [labels[i] for i in reply["marks"]]
    metric = measure_surface_depth(
        raw, pool, task["direction"], task["rank"], inventory_complete=True, image_size=rgb.size
    )
    log["measurement"] = metric
    win = metric["winner"]
    if metric["state"] != "supported" or not win:
        return keep("no_unique_supported_rank")
    if win == incumbent:
        return keep("measured_incumbent")
    points_by_id = {}
    for item in pool:
        used = metric["candidates"][item["id"]]["used_indices"]
        points_by_id[item["id"]] = crop_points(
            [item["points"][i] for i in used], item["crop_pixels"], rgb.size
        )
    dotted = rgb.copy()
    pen = ImageDraw.Draw(dotted)
    for pts in points_by_id.values():
        for x, y in pts:
            px, py = x * rgb.width // 1000, y * rgb.height // 1000
            pen.ellipse((px - 3, py - 3, px + 3, py + 3), outline="#ff00c7", width=2)
    log["used_points_global"] = points_by_id
    spec = {
        "query": task["query"],
        "direction": task["direction"],
        "rank": task["rank"],
        "proposed_id": win,
        "boxes": reg,
    }
    a = client.ask(
        "propose_verify",
        VERIFY + "\n" + compact(spec),
        [rgb, marked(rgb, reg), crop_sheet(rgb, reg), crop_sheet(dotted, reg)],
        verify_schema(reg),
    )
    log["final"] = a
    if (
        a["verdict"] != "CONFIRM"
        or a["id"] != win
        or not a["complete_distinct"]
        or not a["all_samples_on_objects"]
        or set(a["eligible_ids"]) != set(points_by_id)
        or [i for i, b in reg.items() if contains(b, a["point"])] != [win]
    ):
        return keep("verification_disagrees")
    return {
        "action": "SWITCH",
        "bbox": [n / 1000 for n in reg[win]],
        "reason": a["reason"],
        "evidence": log,
    }
