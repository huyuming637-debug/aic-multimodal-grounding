from hashlib import sha256
import json
import math
import re

from PIL import Image, ImageDraw, ImageFont
from .camera_reference import EYE, IMPLICIT_VIEWPOINT
from .camera_semantics import ORD_WORD


ALLOWED_SCOPES = {"whole_camera", "whole_with_relation", "whole_with_part_cue", "camera_ordinal"}


SYSTEM = """You review a visual grounding result. RGB and the co-registered depth preview show the same scene.
Depth display is not a metric reading. Magenta on a native depth preview is missing depth. Keep actual
candidate IDs attached to their images. Use the coordinate system stated for this particular call.
Return one JSON object only."""


SCREEN = """The expression asks for one whole physical object ordered by distance to the camera.
Inspect the clean RGB and depth and the outlined incoming answer. Test whether an alternative could
meet the original expression. In a depth ordinal, identify the class being counted, its membership
conditions, and attributes describing the Nth individual. Retain the literal scope of the expression.
If it actually asks for a body part, local region, group, distance to another object, or an object
identified via a different nearest host, return PASS_TO_OTHER_ROUTE. If already clearly correct and
no concrete rival, KEEP. If detail is insufficient, ZOOM into that detail. Otherwise REGISTER ALL
plausible individual competitors, including those that need checking, one box per distinct whole
object. The outlined incoming object is automatically included; give only OTHER boxes. Do not extend
a list with people or objects outside the specified class to reach an ordinal count. A low base in
the image or apparent size alone cannot settle depth. Use global full-image integer coordinates 0..1000.
Schemas: {"action":"KEEP|PASS_TO_OTHER_ROUTE","reason":"..."} or
{"action":"ZOOM","region":[x1,y1,x2,y2],"reason":"..."} or
{"action":"REGISTER","rank_class":"noun or phrase from the query","pool_conditions":"conditions applying before ordering",
"winner_conditions":"attributes of the answer checked after ordering, or none","others":[[x1,y1,x2,y2],...],
"complete":true,"reason":"specific doubt"}."""


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def membership_description(query, rank):
    """Build the membership-only call directly from the question, blind to the proposed answer."""
    text = query.strip(" .")
    if rank > 1:
        # Appositive target descriptions follow the ordinal. Explicit set restrictions still belong to the pool.
        first, sep, last = text.partition(",")
        if sep and not re.match(r"\s*(?:among|out of|within|of the)\b", last, re.I):
            text = first
        text = re.sub(
            r"\b(?:counting\s+)?from\s+(?:the )?(?:near(?:est)?|far(?:thest)?)\s+to\s+(?:the )?(?:near(?:est)?|far(?:thest)?)(?:\s+and\s+close\s+to\s+(?:the )?(?:camera|lens))?\b",
            " ",
            text,
            flags=re.I,
        )
    text = re.sub(ORD_WORD + r"-?(?=\s|closest\b|nearest\b|furthest\b|farthest\b)", " ", text, count=1, flags=re.I)
    metric = IMPLICIT_VIEWPOINT.search(text.lower())
    if metric:
        prefix = re.sub(r"\b(?:(?:with|at|showing|having)\s+)?(?:the\s+)?$", "", text[:metric.start()], flags=re.I)
        text = prefix + " " + text[metric.end():]
    text = re.sub(
        r"\b(?:based on|according to|in terms of) (?:the )?depth (?:information|data|map)\b",
        " ",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"\b(?:closest|nearest|furthest|farthest|farther|further|closer)\b(?:\s+away)?(?:\s+(?:from|to)\s+(?:(?:the|our) )?" + EYE + r"\b)?",
        " ",
        text,
        flags=re.I,
    )
    has_prefix = re.search(r"\b(?:closest|nearest|furthest|farthest)\b\s+\w", query, re.I)
    if has_prefix and not re.search(r"\b(?:facing|back|turned|side)\b", query, re.I):
        text = re.sub(r"\b(?:to|from) (?:(?:the|our) )?" + EYE + r"\b", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" ,.")
    return text


def point(p):
    return isinstance(p, list) and len(p) == 2 and all(type(v) is int and 0 <= v <= 1000 for v in p)


def box(b):
    return (
        isinstance(b, list)
        and len(b) == 4
        and point(b[:2])
        and point(b[2:])
        and b[0] < b[2]
        and b[1] < b[3]
    )


def contains(b, p):
    return point(p) and b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def pixel_rect(b, size):
    w, h = size
    return (
        math.floor(b[0] * w / 1000),
        math.floor(b[1] * h / 1000),
        math.ceil(b[2] * w / 1000),
        math.ceil(b[3] * h / 1000),
    )


def context_window(b, size, pad):
    w, h = size
    l, t, r, d = pixel_rect(b, size)
    dx = max(12, round((r - l) * pad))
    dy = max(12, round((d - t) * pad))
    return (max(0, l - dx), max(0, t - dy), min(w, r + dx), min(h, d + dy))


def put_id(draw, coord, cid, size):
    x, y = coord
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        f = ImageFont.load_default(size=size)
    label = draw.textbbox((0, 0), cid, font=f, anchor="lt")
    y = max(0, y - label[3] - 5)
    draw.rectangle((x, y, x + label[2] + 5, y + label[3] + 4), fill="black")
    draw.text((x + 2, y + 2), cid, fill="#ffff40", font=f, anchor="lt")


def marked(img, registry, traces=None):
    result = img.convert("RGB").copy()
    d = ImageDraw.Draw(result)
    for cid, b in registry.items():
        l, t, r, bot = pixel_rect(b, img.size)
        d.rectangle((l, t, max(l, r - 1), max(t, bot - 1)), outline="#00dffc", width=3)
        if traces and traces.get(cid):
            pts = [
                (min(img.width - 1, x * img.width // 1000), min(img.height - 1, y * img.height // 1000))
                for x, y in traces[cid]
            ]
            d.line(pts + [pts[0]], fill="#ff9c00", width=3)
        put_id(d, (min(l, max(0, img.width - 55)), t), cid, max(16, img.width // 64))
    return result


def crop_sheet(img, registry, traces=None):
    w, h = 304, 238
    cols = min(3, len(registry))
    sheet = Image.new("RGB", (cols * w, math.ceil(len(registry) / cols) * h), "#18222a")
    pen = ImageDraw.Draw(sheet)
    for i, (cid, b) in enumerate(registry.items()):
        whole = marked(img, {cid: b}, traces)
        tile = whole.crop(context_window(b, img.size, 0.32))
        scale = min((w - 6) / tile.width, (h - 32) / tile.height)
        tile = tile.resize(
            (max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
            Image.Resampling.LANCZOS,
        )
        x, y = i % cols * w, i // cols * h
        sheet.paste(tile, (x + (w - tile.width) // 2, y + 28 + (h - 30 - tile.height) // 2))
        put_id(pen, (x + 4, y + 27), cid, 20)
    return sheet


def enlarge(img, extent, nearest=False):
    im = img.crop(extent)
    ratio = min(960 / im.width, 720 / im.height)
    return im.resize(
        (max(1, round(im.width * ratio)), max(1, round(im.height * ratio))),
        Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS,
    )


def screen_ok(ans):
    action = ans.get("action")
    if not isinstance(ans.get("reason"), str) or not ans["reason"].strip():
        return False
    if action in ("KEEP", "PASS_TO_OTHER_ROUTE"):
        return True
    if action == "ZOOM":
        return box(ans.get("region"))
    return (
        action == "REGISTER"
        and type(ans.get("complete")) is bool
        and isinstance(ans.get("others"), list)
        and all(box(b) for b in ans["others"])
        and all(
            isinstance(ans.get(k), str) and ans[k].strip()
            for k in ("rank_class", "pool_conditions", "winner_conditions")
        )
    )


def registry_for(key, incumbent, others):
    boxes = {tuple(b) for b in [incumbent, *others]}
    ordered = sorted(boxes, key=lambda b: sha256((key + compact(b)).encode()).digest())
    return {f"C{i}": list(b) for i, b in enumerate(ordered, 1)}


def gather(client, task, rgb, display, raw):
    base = task["mainline_bbox"]
    evidence = {}

    def keep(reason):
        return dict(action="KEEP", bbox=base, reason=reason, evidence=evidence)

    if task["scope"] not in ALLOWED_SCOPES:
        return keep("out_of_scope")
    if raw is None:
        return keep("no_native_camera_depth")
    if rgb.size != display.size:
        raise ValueError("RGB/depth image alignment mismatch")
    client.system = SYSTEM
    inc = [
        math.floor(base[0] * 1000),
        math.floor(base[1] * 1000),
        math.ceil(base[2] * 1000),
        math.ceil(base[3] * 1000),
    ]
    if not box(inc):
        raise ValueError("Invalid incoming box")
    taskinfo = {k: task[k] for k in ("query", "direction", "rank")}
    full = [rgb, display, marked(rgb, {"I": inc})]
    zooms = []
    for turn in range(3):
        spec = SCREEN + "\n" + compact(taskinfo | {"incoming": inc, "zoom_history": zooms})
        images = full.copy()
        if zooms:
            reg = pixel_rect(zooms[-1], rgb.size)
            images += [
                enlarge(rgb, reg),
                enlarge(display, reg, True),
                enlarge(rgb, context_window(inc, rgb.size, 0.28)),
            ]
            spec += "\nLast images: requested RGB/depth crop and a separate detailed crop of the entire incoming object. Positions in your reply are global."
        if turn == 2:
            spec += "\nZoom budget used. Register competitors or retain the incoming answer."
        plan = client.ask("propose_screen_" + str(turn + 1), spec, images, screen_ok)
        evidence.setdefault("screen", []).append(plan)
        if plan["action"] != "ZOOM":
            break
        if plan["region"] in zooms or turn == 2:
            return keep("unresolved_zoom")
        zooms.append(plan["region"])
    if plan["action"] != "REGISTER":
        return keep(plan["action"].lower() + ": " + plan["reason"])
    if not plan["complete"]:
        return keep("incomplete_candidate_registry")
    reg = registry_for(task["key"], inc, plan["others"])
    incumbent = next(k for k, b in reg.items() if b == inc)
    evidence.update(registry=reg, incumbent_id=incumbent)
    return dict(action="REGISTER", bbox=base, evidence=evidence)
