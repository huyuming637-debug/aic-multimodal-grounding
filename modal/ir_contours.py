from . import client as runner, ir_agent as ra


def ints(seq):
    return isinstance(seq, list) and seq and all(type(v) is int and 0 <= v <= 1000 for v in seq)


def pairs(seq):
    return isinstance(seq, list) and seq and all(ints(p) and len(p) == 2 for p in seq)


def is_flat(p):
    return ints(p) and 6 <= len(p) <= 80 and len(p) % 2 == 0


def unflatten(p):
    return [[p[i], p[i + 1]] for i in range(0, len(p), 2)]


def raw_coords(v):
    if isinstance(v, list):
        for p in v:
            yield from raw_coords(p)
    else:
        yield v


def valid_recovered_poly(poly):
    return (
        pairs(poly)
        and 3 <= len(poly) <= 40
        and abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + [poly[0]]))) > 0
    )


def valid_recovered_inventory(obj):
    if (
        not isinstance(obj, dict)
        or obj.get("coverage") not in ("full", "partial")
        or not ra.words(obj.get("note"))
    ):
        return False
    rows = obj.get("rows")
    return (
        isinstance(rows, list)
        and len(rows) <= 10
        and all(
            isinstance(r, dict)
            and ra.words(r.get("label"))
            and runner.valid_box(r.get("rgb_bbox"))
            and isinstance(r.get("polygons"), list)
            and len(r["polygons"]) <= 2
            and all(valid_recovered_poly(poly) for poly in r["polygons"])
            for r in rows
        )
    )


def normalize_polys(raw):
    if not isinstance(raw, list):
        raise ValueError("polygons is not an array")
    if not raw or all(ra.poly_ok(p) for p in raw):
        return raw, None
    if all(valid_recovered_poly(p) for p in raw):
        return raw, "vertex_limit_only"
    if pairs(raw):
        return [raw], "single_polygon_points_without_outer_array"
    if is_flat(raw):
        return [unflatten(raw)], "single_flat_coordinates"
    if 1 <= len(raw) <= 2 and all(is_flat(p) or valid_recovered_poly(p) for p in raw):
        return [unflatten(p) if is_flat(p) else p for p in raw], "vertices_flattened_within_polygon"
    # Only an outer list containing one valid polygon-list can lose a redundant outer layer.
    if (
        len(raw) == 1
        and isinstance(raw[0], list)
        and 1 <= len(raw[0]) <= 2
        and all(valid_recovered_poly(p) for p in raw[0])
    ):
        return raw[0], "redundant_outer_array"
    raise ValueError("ambiguous or unsupported representation")


def normalize_inventory(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("rows"), list) or ra.inventory_ok(raw):
        return None
    rows = []
    changes = []
    try:
        for i, r in enumerate(raw["rows"]):
            if not isinstance(r, dict) or "polygons" not in r:
                return None
            shape, how = normalize_polys(r["polygons"])
            if list(raw_coords(shape)) != list(raw_coords(r["polygons"])):
                return None
            rows.append({**r, "polygons": shape})
            if how:
                changes.append(
                    {
                        "row": i,
                        "transformation": how,
                        "original": r["polygons"],
                        "normalized": shape,
                        "over_original_vertex_limit": any(len(ring) > 10 for ring in shape),
                    }
                )
    except ValueError:
        return None
    fixed = {**raw, "rows": rows}
    if not changes or not valid_recovered_inventory(fixed):
        return None
    return fixed, changes
