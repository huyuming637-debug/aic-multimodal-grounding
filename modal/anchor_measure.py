from collections import defaultdict
from math import hypot
from numbers import Integral

from . import depth_tools


def _region(record, width, height):
    if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"].strip():
        raise ValueError("Every region must have a nonempty string ID")
    polygons = record.get("depth_polygons") or record.get("polygons")
    if not polygons and record.get("depth_polygon"):
        polygons = [record["depth_polygon"]]
    source = "contour" if polygons else "box"
    if not polygons:
        polygons = depth_tools._polygons({"depth_box": record.get("depth_box")})
    rings = []
    for polygon in polygons:
        # Keep integer coordinates in 1/1000 pixel units, including tiny regions.
        ring = [(x * width, y * height) for x, y in map(depth_tools._point, polygon)]
        if len(set(ring)) < 3 or sum(x * b - a * y for (x, y), (a, b) in _edges(ring)) == 0:
            raise ValueError("Invalid projected contour for " + record["id"])
        rings.append(ring)
    return {"id": record["id"], "depth_polygons": polygons}, rings, source


def _edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersect(a, b, c, d):
    if any(max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]) for i in (0, 1)):
        return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def _inside(point, ring):
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in _edges(ring):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _point_segment(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    px, py = point[0] - a[0], point[1] - a[1]
    span = dx * dx + dy * dy
    t = max(0.0, min(1.0, (px * dx + py * dy) / span)) if span else 0.0
    return hypot(px - t * dx, py - t * dy)


def _image_gap(reference, shapes):
    best = float("inf")
    for anchor in reference:
        for candidate in shapes:
            if _inside(candidate[0], anchor) or _inside(anchor[0], candidate):
                return 0.0
            for a, b in _edges(anchor):
                for c, d in _edges(candidate):
                    if _intersect(a, b, c, d):
                        return 0.0
                    best = min(
                        best,
                        _point_segment(a, c, d),
                        _point_segment(b, c, d),
                        _point_segment(c, a, b),
                        _point_segment(d, a, b),
                    )
    return best / 1000


def _rank(values):
    groups = defaultdict(list)
    for identifier, value in values.items():
        # Remove machine rounding differences in mathematically equal distances.
        groups[round(value, 9)].append(identifier)
    return [groups[k] for k in sorted(groups)]


def compare_to_anchor(raw, anchor, candidates, *, image_size=None):
    """Return independent ID rankings (smallest first) and private raw measurements.

    With preview-only depth, pass raw=None and image_size=(width,height). With
    native depth, zeros and out-of-range millimeters are excluded. A comparison
    requires valid readings on both sides. Use target masks when available.
    """
    if raw is not None:
        raw = depth_tools._native(raw)
        size = (raw.shape[1], raw.shape[0])
        if image_size is not None and tuple(image_size) != size:
            raise ValueError("Image size disagrees with supplied native depth dimensions")
        image_size = size
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in image_size)
    ):
        raise ValueError("Supply actual image dimensions (width,height)")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("Supply at least one candidate")
    width, height = map(int, image_size)
    shapes, sources, evidence = {}, {}, {}
    for record in [anchor, *candidates]:
        region, rings, source = _region(record, width, height)
        key = region["id"]
        if key in shapes:
            raise ValueError("Anchor and candidate IDs must be unique")
        shapes[key], sources[key] = rings, source
        if raw is None:
            evidence[key] = {"status": "no_metric_plane"}
            continue
        usable = []
        for poly in region["depth_polygons"]:
            try:
                depth_tools._poly_points(poly, width, height)
            except ValueError as exc:
                if str(exc) != "Contour collapses on native depth pixels":
                    raise
            else:
                usable.append(poly)
        if usable:
            _, details = depth_tools.rank_depth(raw, [{"id": key, "depth_polygons": usable}])
            evidence[key] = details["candidates"][key]
            evidence[key]["subpixel_contours_skipped"] = len(rings) - len(usable)
        else:
            evidence[key] = {"status": "below_native_pixel_resolution"}

    ref = anchor["id"]
    ref_z = evidence[ref].get("median_mm")
    gaps_mm, gaps_px = {}, {}
    for c in candidates:
        cid = c["id"]
        z = evidence[cid].get("median_mm")
        if ref_z is not None and z is not None:
            gaps_mm[cid] = abs(z - ref_z)
        gaps_px[cid] = _image_gap(shapes[ref], shapes[cid])
    depth_order, image_order = _rank(gaps_mm), _rank(gaps_px)
    missing = [c["id"] for c in candidates if c["id"] not in gaps_mm]
    agreement = None
    if len(candidates) > 1 and not missing and len(depth_order[0]) == len(image_order[0]) == 1:
        agreement = depth_order[0][0] == image_order[0][0]
    public = dict(
        anchor_id=ref,
        depth_gap_ranking=depth_order,
        image_gap_ranking=image_order,
        anchor_has_depth=ref_z is not None,
        missing_depth_ids=missing,
        top_agreement=agreement,
        geometry_source=sources,
        overlapping_projection_ids=[cid for cid, d in gaps_px.items() if d == 0],
    )
    audit = dict(
        image_size=[width, height],
        valid_mm=[depth_tools.MIN_MM, depth_tools.MAX_MM],
        regions=evidence,
        absolute_median_depth_gap_mm=gaps_mm,
        projected_minimum_gap_px=gaps_px,
    )
    return public, audit
