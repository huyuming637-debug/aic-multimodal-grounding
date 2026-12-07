import re



VERSION = "new_evidence_selectors_v1"

ORDINALS = {w: n for n, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}

NOUNS = {
    "person": "person", "man": "person", "woman": "person",
    "boy": "person", "girl": "person", "child": "person",
    "car": "car", "sedan": "car", "bus": "bus", "truck": "truck",
    "bicycle": "bicycle", "bike": "bicycle", "motorcycle": "motorcycle",
    "train": "train", "boat": "boat", "chair": "chair", "bench": "bench",
    "table": "table", "bottle": "bottle", "umbrella": "umbrella",
    "backpack": "backpack", "suitcase": "suitcase",
    "bird": "bird", "goose": "bird", "duck": "bird", "swan": "bird",
    "peacock": "bird", "parrot": "bird", "pigeon": "bird",
    "flamingo": "bird", "pelican": "bird",
    "dog": "dog", "cat": "cat", "horse": "horse", "sheep": "sheep",
    "cow": "cow", "elephant": "elephant", "bear": "bear",
    "zebra": "zebra", "giraffe": "giraffe",
}

ADJECTIVES = set((
    "white black grey gray red green blue yellow orange pink purple brown tan "
    "beige silver golden gold multicolored colourful colorful light dark "
    "small large big tiny tall short broad narrow thin thick round rectangular "
    "square circular wooden metal plastic striped spotted adult young little "
    "parked standing sitting seated open closed empty and"
).split())

ORDINAL_TOKEN = re.compile(r"\b(?:" + "|".join(ORDINALS) + r"|leftmost|rightmost)\b", re.I)

ORD_WORDS = "|".join(ORDINALS)

FROM_SIDE = r"from\s+(?:the\s+)?(?P<side>left|right)(?:\s+to\s+(?:the\s+)?(?P<end>left|right))?"

FULL_ORDER = re.compile(r"^(?:the\s+)?(?P<ordinal>" + ORD_WORDS + r")\s+(?P<target>.+?)\s+" + FROM_SIDE + r"$", re.I)

PREFIX_ORDER = re.compile(r"^" + FROM_SIDE + r"\s*,\s*(?:the\s+)?(?P<ordinal>" + ORD_WORDS + r")\s+(?P<target>.+?)$", re.I)

EXTREME_ORDER = re.compile(r"^(?:the\s+)?(?P<extreme>leftmost|rightmost)\s+(?P<target>.+?)$", re.I)

ROUTE_EXCLUDED = {"ir", "depth", "ir_depth", "part_p2", "counted_group"}

def parse_order(query, route="ordinary"):
    """Return (order, reason); this strict parser never ignores trailing text."""
    if not ORDINAL_TOKEN.search(query):
        return None, "not_explicit_ordinal"
    if route in ROUTE_EXCLUDED:
        return None, "special_route_excluded:" + route
    text = re.sub(r"\s+", " ", query.strip()).strip(" .")
    text = re.sub(r"^in the (?:picture|image),\s*", "", text, flags=re.I)
    match = FULL_ORDER.fullmatch(text) or PREFIX_ORDER.fullmatch(text)
    if match:
        fields = match.groupdict()
        if fields.get("end") and fields["side"].lower() == fields["end"].lower():
            return None, "contradictory_direction"
        rank = ORDINALS[fields["ordinal"].lower()]
        side = fields["side"].lower()
    else:
        match = EXTREME_ORDER.fullmatch(text)
        if not match:
            return None, "not_simple_horizontal_ordinal_grammar"
        fields = match.groupdict()
        rank = 1
        side = "left" if fields["extreme"].lower() == "leftmost" else "right"
    target = fields["target"].lower().strip()
    tokens = re.sub(r"[-–]", " ", target).split()
    if not tokens or tokens[-1] not in NOUNS:
        return None, "unsupported_or_non_object_head"
    modifiers = tokens[:-1]
    if any(token not in ADJECTIVES for token in modifiers):
        return None, "complex_modifier_or_relation"
    if any(token in NOUNS for token in modifiers):
        return None, "multiple_object_nouns"
    return {
        "axis": "x", "direction": "left_to_right" if side == "left" else "right_to_left",
        "rank": rank, "target_phrase": target, "target_noun": tokens[-1],
        "category": NOUNS[tokens[-1]], "modifiers": modifiers,
        "ordering_convention": "horizontal_bbox_center; ties_within_1pct_width_abstain",
    }, "accepted"