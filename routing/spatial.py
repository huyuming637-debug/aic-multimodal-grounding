"""Text triggers for the spatial specialist."""
import re

SPECIALIST_ORDINAL = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"leftmost|rightmost|topmost|bottommost|uppermost|lowermost|"
    r"highest|lowest)\b|"
    r"\b(?:farthest|furthest)\s+(?:to\s+the\s+)?(?:left|right)\b|"
    r"\b(?:left|right|top|bottom)\s+to\s+(?:left|right|top|bottom)\b", re.I)
SPECIALIST_RELATION = re.compile(
    r"\b(?:in\s+front\s+of|behind|between|beside|next\s+to|"
    r"to\s+the\s+(?:left|right)\s+of|above|below|under|"
    r"closest\s+to|nearest\s+to|farthest\s+from|"
    r"held\s+by|mounted\s+on|attached\s+to|carried\s+by|"
    r"worn\s+by|supported\s+by)\b", re.I)

IMAGE_REGION = re.compile(
    r"\s*(?:(?:the|this|our|entire|whole|visible|upper|lower|left|right|original)\s+)*"
    r"(?:image|photo(?:graph)?|frame|picture|scene|view|screen|foreground|background|composition)\b",
    re.I,
)
SIDE_OF = re.compile(r"\b(?:left|right)\s+of\b", re.I)
ADDITIONAL_RELATION = re.compile(
    r"\b(?:adjacent\s+to|(?:closer|nearer)\s+to|(?:further|farther)\s+from|(?:higher|lower)\s+than)\b",
    re.I,
)
HYPHEN_RANK = re.compile(r"\b(?:left|right|top|bottom|upper|lower)-most\b", re.I)


def spatial_kind(query):
    if SPECIALIST_ORDINAL.search(query) or HYPHEN_RANK.search(query):
        return "ordering"
    if SPECIALIST_RELATION.search(query) or ADDITIONAL_RELATION.search(query):
        return "relation"
    for match in SIDE_OF.finditer(query):
        if not IMAGE_REGION.match(query, match.end()):
            return "relation"
    return None
