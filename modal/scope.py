import re

from .camera_reference import camera_reference
from .camera_semantics import ORD_WORD, classify, ordinal_number


def camera_scope(query):
    semantics = classify(query)
    role, _ = camera_reference(query, semantics["scope"])
    return role in {"explicit_camera", "explicit_camera_axis"}


_DISTANCE = r"(?:nearest|closest|furthest|farthest|nearer|closer|farther|further)"
_REFERENCE = re.compile(r"\b" + _DISTANCE + r"\s+(?:away\s+)?(?:to|from)\s+")
_PREPOSED = re.compile(r"\b" + _DISTANCE + r"\s+((?:[\w'-]+\s+){1,5})(?:to|from)\s+")
_MODIFIER = re.compile(r"\b(?:to|from|toward|away|next|on|in|at|by|near|of|relative|standing|sitting)\b")
_NOT_PHYSICAL = re.compile(
    r"^(?:camera\b|lens\b|viewpoint\b|viewer\b|observer\b|photographer\b|me\b|us\b|"
    r"image\b|picture\b|frame\b|screen\b|scene\b|foreground\b|background\b|"
    r"leftmost\b|rightmost\b|nearest\b|farthest\b|furthest\b|closest\b|"
    r"distance\b|(?:top|bottom|upper|lower|left|right|middle|center|centre|edge|corner)"
    r"(?:[ -](?:hand|side|edge|corner|right|left|center|centre))*"
    r"(?=\s*(?:[,.;]|$|(?:of|in|on) (?:the )?(?:image|picture|frame|screen)\b)))"
)
_AXIS = re.compile(
    r"^(?:top|bottom|upper|lower|left|right|middle|center|centre|edge|corner)"
    r"(?=\s*(?:$|[,.;-])|\s+(?:of|among|between|on|at|in|next|near|along|wearing|side|edge|"
    r"half|corner|bottom|upper|lower|top|left|right)\b)"
)
_SCENE_FRAME = re.compile(r"\bof (?:the |this )?(?:[\w-]+ ){0,2}(?:image|picture|frame|screen|scene)\b")
_WITHIN_GROUP = re.compile(
    r"\b(?:among|between|of) (?:the )?(?:two|three|four|five|\d+) (?:groups|sets|pairs)\b"
)
_RANK = re.compile(ORD_WORD + r"[ -]+$")
_INDIRECT = re.compile(
    r"\b(?:to the (?:left|right) of|(?:feet|foot|wheels?|ears?|tail|handle|head|light|hands?|face) of)\b"
)


def named_scope(query):
    text = " ".join(query.casefold().split())
    # The comparative can modify either the subject or its relation to the anchor.
    text = re.sub(r"\bcloset\s+to\b", "closest to", text)
    text = re.sub(r"\b(nearest|closest)([^,.;]{1,45}?)\bclosed to\b", r"\1\2to", text)
    for match in list(_REFERENCE.finditer(text)) + list(_PREPOSED.finditer(text)):
        if match.re is _PREPOSED and _MODIFIER.search(match[1]):
            continue
        prefix = text[: match.start()]
        rank = _RANK.search(prefix)
        if (rank and ordinal_number(rank[1]) > 1) or _INDIRECT.search(prefix):
            continue
        tail = re.sub(r"^(?:a|an|the|our|that|this|its)\s+", "", text[match.end() :])
        if _AXIS.match(tail) and (
            " of " not in tail
            or _SCENE_FRAME.search(tail)
            or _WITHIN_GROUP.search(tail)
            or match.re is _PREPOSED
        ):
            continue
        if re.match(r"[a-z]", tail) and not _NOT_PHYSICAL.match(tail):
            return True
    compound = re.search(r"\b([a-z]+(?:-[a-z]+)*)-(?:nearest|closest|farthest|furthest)\s+\w", text)
    return bool(
        compound
        and not re.fullmatch(ORD_WORD, compound[1])
        and not re.search(r"\b(?:screen|corner|left|right|top|bottom)\b", compound[1])
    )
