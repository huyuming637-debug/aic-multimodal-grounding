from collections import defaultdict
from itertools import combinations
from math import ceil, floor
from numbers import Integral

import numpy as np

from . import depth_tools


POLICY = {
    "min_valid_fraction": 0.60,
    "min_valid_pixels": 5,
    "max_saturated_fraction": 0.15,
    "local_spread_mm": 60,
    "local_spread_fraction": 0.06,
    "between_point_spread_mm": 180,
    "between_point_spread_fraction": 0.15,
    "decision_gap_mm": 10,
    "decision_gap_fraction": 0.01,
}


def _crop_pixels(rect, width, height):
    if (
        not isinstance(rect, (list, tuple))
        or len(rect) != 4
        or any(isinstance(n, bool) or not isinstance(n, Integral) for n in rect)
    ):
        raise ValueError("invalid_crop_pixels")
    l, t, r, b = map(int, rect)
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        raise ValueError("crop_outside_native_depth")
    return l, t, r, b


def local_point_to_pixel(point, crop_pixels, image_size):
    x, y = depth_tools._point(point)
    l, t, r, b = _crop_pixels(crop_pixels, *image_size)
    return min(r - 1, l + x * (r - l) // 1000), min(b - 1, t + y * (b - t) // 1000)


def _intersects(bounds1, bounds2):
    l, t, r, b = bounds1
    x, y, w, h = bounds2
    return max(l, x) < min(r, w) and max(t, y) < min(b, h)


def _patch(raw, xy, bbox, radius):
    x, y = xy
    l, t, r, b = bbox
    window = [x - radius, y - radius, x + radius + 1, y + radius + 1]
    out = {"pixel": list(xy), "window_pixels": window}
    if not l <= window[0] < window[2] <= r or not t <= window[1] < window[3] <= b:
        return dict(out, issue="point_near_or_outside_candidate_edge")
    depth = raw[window[1] : window[3], window[0] : window[2]]
    center = int(raw[y, x])
    good = depth_tools._valid(depth) & (depth < depth_tools.MAX_MM)
    values = depth[good]
    saturated = int((depth == depth_tools.MAX_MM).sum())
    out.update(
        center_mm=center,
        n_pixels=int(depth.size),
        n_valid=int(values.size),
        n_saturated=saturated,
        valid_fraction=float(values.size / depth.size),
    )
    if not depth_tools.MIN_MM <= center < depth_tools.MAX_MM:
        return dict(out, issue="center_saturated_or_missing")
    if saturated / depth.size > POLICY["max_saturated_fraction"]:
        return dict(out, issue="partially_saturated_neighborhood")
    if values.size < POLICY["min_valid_pixels"] or out["valid_fraction"] < POLICY["min_valid_fraction"]:
        return dict(out, issue="sparse_native_neighborhood")
    # Nearest order statistics stay in the original millimetre encoding.
    ordered = np.sort(values)
    q10 = int(ordered[round(0.10 * (values.size - 1))])
    q90 = int(ordered[round(0.90 * (values.size - 1))])
    mid = float(np.median(ordered))
    out.update(q10_mm=q10, median_mm=mid, q90_mm=q90)
    limit = max(POLICY["local_spread_mm"], POLICY["local_spread_fraction"] * mid)
    if q90 - q10 > limit or abs(center - mid) > limit:
        return dict(out, issue="mixed_surface_or_depth_edge")
    return out


def sample_surface(raw, bbox, crop_pixels, points):
    """Measure one registered object. An unavailable result never supplies a rank."""
    image = depth_tools._native(raw)
    h, w = image.shape
    try:
        left, top, right, bottom = depth_tools._rect(bbox)
        crop = _crop_pixels(crop_pixels, w, h)
    except (ValueError, TypeError) as e:
        return {"state": "unavailable", "issue": "invalid_bbox_or_crop", "detail": str(e), "points": []}
    rect = (
        floor(left * w / 1000),
        floor(top * h / 1000),
        ceil(right * w / 1000),
        ceil(bottom * h / 1000),
    )
    # 3x3 to 9x9 in the original sensor plane, irrespective of enlargement in the model.
    radius = max(1, min(4, min(rect[2] - rect[0], rect[3] - rect[1]) // 24))
    info = {
        "state": "unavailable",
        "bbox_pixels": list(rect),
        "crop_pixels": list(crop),
        "radius_pixels": radius,
        "points": [],
    }
    if not isinstance(points, (list, tuple)) or len(points) not in (2, 3):
        return dict(info, issue="two_or_three_local_surface_points_required")
    for p in points:
        try:
            xy = local_point_to_pixel(p, crop, (w, h))
            entry = _patch(image, xy, rect, radius)
            entry["local_point"] = list(map(int, p))
        except (ValueError, TypeError):
            entry = {"issue": "malformed_local_point"}
        info["points"].append(entry)
    valid = [i for i, f in enumerate(info["points"]) if "issue" not in f]
    if len(valid) < 2:
        return dict(info, issue="fewer_than_two_valid_surface_points")
    # A single convincing but far-away reading cannot be discarded just to make two points agree.
    mids = [info["points"][i]["median_mm"] for i in valid]
    spread = max(mids) - min(mids)
    limit = max(POLICY["between_point_spread_mm"], POLICY["between_point_spread_fraction"] * min(mids))
    if spread > limit:
        return dict(
            info, issue="surface_points_disagree", observed_spread_mm=spread, allowed_spread_mm=limit
        )
    independent = []
    for count in range(len(valid), 1, -1):
        for group in combinations(valid, count):
            if all(
                not _intersects(info["points"][a]["window_pixels"], info["points"][b]["window_pixels"])
                for a, b in combinations(group, 2)
            ):
                independent = list(group)
                break
        if independent:
            break
    if len(independent) < 2:
        return dict(info, issue="same_sensor_patch_repeated")
    kept = [info["points"][i] for i in independent]
    return dict(
        info,
        state="measured",
        used_indices=independent,
        median_mm=float(np.median([f["median_mm"] for f in kept])),
        lower_mm=min(f["q10_mm"] for f in kept),
        upper_mm=max(f["q90_mm"] for f in kept),
        observed_spread_mm=spread,
    )


def measure_surface_depth(raw, candidates, direction, rank=1, *, inventory_complete, image_size=None):
    """Return a ranked ID only when the requested rank is separated from all competitors.

    Numerical evidence cannot determine candidate identity or whether a point on an RGB crop
    belongs to the depicted physical object. The caller verifies that correspondence separately.
    """
    result = dict(
        state="unavailable",
        winner=None,
        ranking=[],
        candidates={},
        issues=[],
        direction=direction,
        rank=rank,
        inventory_complete=inventory_complete,
        policy=dict(POLICY),
    )
    if raw is None:
        result["state"] = "no_native_depth"
        result["issues"].append("native_uint16_required")
        return result
    try:
        image = depth_tools._native(raw)
    except ValueError:
        result["state"] = "no_native_depth"
        result["issues"].append("native_uint16_required")
        return result
    h, w = image.shape
    if image_size is not None and tuple(image_size) != (w, h):
        result["issues"].append("rgb_depth_size_mismatch")
        return result
    if type(rank) is not int or rank < 1 or direction not in ("nearest", "farthest"):
        result["issues"].append("invalid_direction_or_rank")
        return result
    if inventory_complete is not True:
        result["issues"].append("incomplete_inventory")
    if not isinstance(candidates, (list, tuple)) or len(candidates) < max(2, rank):
        result["issues"].append("insufficient_candidates")
        return result
    measured = {}
    twins = set()
    for c in candidates:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"].strip():
            result["issues"].append("invalid_candidate_id")
            return result
        cid = c["id"]
        if cid in result["candidates"]:
            result["issues"].append("duplicate_id:" + cid)
            return result
        instance = c.get("instance_id", cid)
        if not isinstance(instance, str) or not instance or instance in twins:
            result["issues"].append("duplicate_or_missing_instance:" + cid)
        else:
            twins.add(instance)
        got = sample_surface(image, c.get("bbox"), c.get("crop_pixels"), c.get("points"))
        result["candidates"][cid] = got
        if got["state"] == "measured":
            measured[cid] = got
        else:
            result["issues"].append(cid + ":" + got["issue"])
    # Overlapping RGB boxes are fine; borrowing the same native depth support is not.
    for a, b in combinations(measured, 2):
        u, v = measured[a], measured[b]
        if any(
            _intersects(u["points"][i]["window_pixels"], v["points"][j]["window_pixels"])
            for i in u["used_indices"]
            for j in v["used_indices"]
        ):
            result["issues"].append("shared_surface_pixels:" + a + "," + b)
    buckets = defaultdict(list)
    for cid, item in measured.items():
        buckets[item["median_mm"]].append(cid)
    result["ranking"] = [sorted(buckets[d]) for d in sorted(buckets, reverse=direction == "farthest")]
    if result["issues"]:
        return result
    ordered = [cid for group in result["ranking"] for cid in group]
    winner = ordered[rank - 1]
    target = measured[winner]
    for cid in ordered:
        if cid == winner:
            continue
        other = measured[cid]
        a, b = sorted((target, other), key=lambda x: x["median_mm"])
        required = max(POLICY["decision_gap_mm"], POLICY["decision_gap_fraction"] * a["median_mm"])
        gap = b["lower_mm"] - a["upper_mm"]
        if gap <= required:
            result["issues"].append("depth_bands_tie_or_overlap:" + winner + "," + cid)
    if result["issues"]:
        result["state"] = "ambiguous"
    else:
        result.update(state="supported", winner=winner)
    return result
