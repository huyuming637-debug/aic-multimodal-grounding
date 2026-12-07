"""Question-driven model allocation and same-image context."""
from .spatial import spatial_kind
from .target import rule_classify


def classify(query):
    """Return both the model route and each independent review trigger."""
    from modal import camera_scope, named_scope

    flags = rule_classify(query)
    spatial = spatial_kind(query)
    use_original = flags["needs_ir"] or flags["needs_depth"] or spatial is not None
    return {
        "model": "old" if use_original else "full",
        "spatial_kind": spatial,
        "ir": flags["needs_ir"],
        "needs_depth": flags["needs_depth"],
        "named_depth": named_scope(query),
        "camera_depth": flags["needs_depth"] and camera_scope(query),
        "target_count": flags["target_count"],
        "anatomical_part_target": flags["anatomical_part_target"],
    }


def build_routes(queries):
    """Classify raw queries. Consumers may intersect the output with their prediction subset."""
    routes = {name: [] for name in ("old", "full", "ir", "named_depth", "camera_depth")}
    for key, row in queries.items():
        choice = classify(row["query"])
        routes[choice["model"]].append(key)
        for branch in ("ir", "named_depth", "camera_depth"):
            if choice[branch]:
                routes[branch].append(key)
    return routes


def scene_context(queries, key):
    """Use the complete corpus and preserve the original query insertion order."""
    visible = queries[key]["visible"]
    if not isinstance(visible, str) or not visible.strip():
        raise ValueError(f"Missing RGB image path for {key!r}")
    siblings = []
    for other_key, row in queries.items():
        if other_key != key and row["visible"] == visible:
            siblings.append(row["query"])
            if len(siblings) == 20:
                break
    return siblings
