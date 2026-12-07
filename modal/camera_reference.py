import re


SCOPE = {"whole_camera", "whole_with_relation", "whole_with_part_cue", "camera_ordinal"}


DEPTH = r"(?:closest|nearest|farthest|furthest|nearer|closer|farther|further)"


EYE = r"(?:camera(?:\s+(?:lens|viewpoint))?|lens|viewpoint|viewer|observer|photographer)"


PREP = r"(?:to|from)\s+(?:(?:the|our)\s+)?" + EYE + r"\b"


DIRECT = re.compile(
    r"\b"
    + DEPTH
    + r"\s+(?:(?:away|one)\s+)?"
    + PREP
    + r"|\b(?:nearest|closest)\s+(?:the\s+)?"
    + EYE
    + r"\b"
)


PREFIX = re.compile(r"\b" + DEPTH + r"\s+((?:[a-z][\w-]*\s+){1,9})" + PREP)


NON_HEAD = re.compile(
    r"\b(?:with|towards?|facing|turn(?:ed|ing)?|look(?:s|ing)?|back|front|"
    r"from|to|near|beside|behind|under|on|of|at|in|relative|next)\b"
)


AXIS = re.compile(
    r"\b(?:from (?:near to far|far to near)|counting from the (?:nearest to the farthest|farthest to the nearest))\b"
)


IMPLICIT_VIEWPOINT = re.compile(
    r"\b(?:minimum|maximum|shortest|longest|smallest|greatest|least) distance " + PREP
)


def camera_reference(query, scope):
    t = " ".join(query.lower().split())
    if scope not in SCOPE:
        return "outside_v2_scope", ""
    match = DIRECT.search(t) or IMPLICIT_VIEWPOINT.search(t)
    if match:
        return "explicit_camera", match[0]
    for match in PREFIX.finditer(t):
        if not NON_HEAD.search(match[1]):
            return "explicit_camera", match[0]
    if scope == "camera_ordinal":
        match = AXIS.search(t)
        if match:
            return "explicit_camera_axis", match[0]
    return "other", ""
