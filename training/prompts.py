"""Prompts and numbered candidate rendering used during training."""
from __future__ import annotations
import re
import difflib
from typing import List, Tuple, Sequence, Dict
from PIL import Image, ImageDraw, ImageFont

ORDINAL_RE = re.compile(
    r"\b(?:first|second|third|fourth|forth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th)\b",
    re.IGNORECASE,
)

def normalize_ordinal_query(query: str) -> str:
    """把序号替换为统一占位符，保留对象类别、方向和场景限定。"""
    text = ORDINAL_RE.sub(" <ordinal> ", str(query).lower())
    text = re.sub(r"[^a-z0-9<>]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

AB_PAIR_ZOOM_MARGIN_RATIO = 0.20

AB_PAIR_CONTEXT_LIMIT = 6

AB_PAIR_CONTEXT_MIN_SIMILARITY = 0.35

MAX_CONTEXT_QUERIES = 20

def build_d_fast_prompt(query: str) -> str:
    raw_prompt = (
        f"<image>\n"
        f"Locate the object that matches: \"{query}\". "
        f"The bbox should tightly enclose the target object. "
        f"Coordinates normalized to 0-1000, format [x1, y1, x2, y2]. "
        f"Output ONLY a valid JSON object with a \"bbox_2d\" field. "
        f"Do not include explanations, markdown, or extra text."
    )
    return re.sub(r"(?im)^\s*<image>\s*", "", raw_prompt, count=1).strip()

def build_a_fast_prompt(query: str) -> str:
    raw_prompt = (
        f"<image>\n"
        f"Locate the object that matches: \"{query}\". "
        f"Output ONLY a valid JSON object with a \"bbox_2d\" field. "
        f"Do not include explanations, markdown, or extra text."
    )
    return re.sub(r"(?im)^\s*<image>\s*", "", raw_prompt, count=1).strip()

def build_a_scene_prompt(
    target_key: str,
    target_query: str,
    scene_queries: List[Tuple[str, str]],
) -> Tuple[str, int]:
    """保持当前 A/D 脚本的 Scene 路径，不改其语义。"""
    siblings = [(k, q) for k, q in scene_queries if k != target_key]
    siblings = siblings[:MAX_CONTEXT_QUERIES]
    if not siblings:
        return build_a_fast_prompt(target_query), 0

    context_block = "\n".join(
        f"Context {idx}: {query}"
        for idx, (_, query) in enumerate(siblings, start=1)
    )
    prompt = (
        "You are locating ONE target in an RGB image.\n"
        "Several other referring expressions from the SAME image are provided as context. "
        "Use them only to keep object identity, counting/order, parent-part relations, and spatial references consistent. "
        "They are NOT additional questions and you must NOT output boxes for them. "
        "Do not invent constraints from unrelated context.\n\n"
        f"TARGET: {target_query}\n\n"
        "SAME-SCENE CONTEXT:\n"
        f"{context_block}\n\n"
        "Locate ONLY the TARGET. "
        "Return ONLY one valid JSON object in exactly this form:\n"
        '{"bbox_2d":[x1,y1,x2,y2]}\n'
        "Do not include explanations, reasoning, markdown, labels, or extra text."
    )
    return prompt, len(siblings)

def draw_numbered_candidates(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    label_to_idx: Dict[int, int],
) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    font = ImageFont.load_default()
    line_w = max(2, round(max(w, h) / 400))

    for label, idx in label_to_idx.items():
        b = boxes[idx]
        x1 = max(0, min(w - 1, int(round(b[0] * w))))
        y1 = max(0, min(h - 1, int(round(b[1] * h))))
        x2 = max(x1 + 1, min(w, int(round(b[2] * w))))
        y2 = max(y1 + 1, min(h, int(round(b[3] * h))))
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline="white", width=line_w)
        txt = str(label)
        tx, ty = x1 + 2, max(0, y1 - 12)
        tb = draw.textbbox((tx, ty), txt, font=font)
        draw.rectangle(tb, fill="black")
        draw.text((tx, ty), txt, fill="white", font=font)
    return img

def _ab_zoom_from_marked(
    marked: Image.Image,
    boxes: Sequence[Sequence[float]],
    margin_ratio: float = AB_PAIR_ZOOM_MARGIN_RATIO,
) -> Image.Image:
    """Crop a context-preserving zoom around both already-marked A/B boxes."""
    w, h = marked.size
    x1 = min(float(b[0]) for b in boxes) * w
    y1 = min(float(b[1]) for b in boxes) * h
    x2 = max(float(b[2]) for b in boxes) * w
    y2 = max(float(b[3]) for b in boxes) * h
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    mx = max(0.05 * w, margin_ratio * bw)
    my = max(0.05 * h, margin_ratio * bh)
    left = max(0, int(x1 - mx))
    top = max(0, int(y1 - my))
    right = min(w, int(x2 + mx + 1))
    bottom = min(h, int(y2 + my + 1))
    if right - left < 16 or bottom - top < 16:
        return marked.copy()
    return marked.crop((left, top, right, bottom))

def _ab_relevant_sibling_context(
    query: str,
    siblings: Sequence[Tuple[str, str]],
    limit: int = AB_PAIR_CONTEXT_LIMIT,
) -> List[str]:
    """Keep only the most query-relevant same-image sibling expressions.

    V7 used the first ten siblings in file order, which can inject unrelated scene
    descriptions.  V7.1 ranks siblings by lexical/ordinal-family similarity and
    drops very weak matches so context helps disambiguation without becoming noise.
    """
    q = str(query)
    q_low = q.lower()
    q_norm = normalize_ordinal_query(q)
    q_has_ord = bool(ORDINAL_RE.search(q))
    scored: List[Tuple[float, str]] = []
    for _, sibling_query in siblings:
        sq = str(sibling_query)
        if sq == q:
            continue
        lexical = difflib.SequenceMatcher(None, q_low, sq.lower()).ratio()
        score = lexical
        if q_has_ord and ORDINAL_RE.search(sq):
            ord_sim = difflib.SequenceMatcher(
                None, q_norm, normalize_ordinal_query(sq)
            ).ratio()
            score = max(score, ord_sim + (0.20 if ord_sim >= 0.85 else 0.0))
        if score >= AB_PAIR_CONTEXT_MIN_SIMILARITY:
            scored.append((score, sq))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [sq for _, sq in scored[: max(0, int(limit))]]

def ab_pair_verifier_prompt(
    query: str,
    siblings: Sequence[Tuple[str, str]],
    variant: str = "primary",
) -> str:
    """Positive-only A/B prompt.

    V7.4 never asks which candidate is worse/rejected.  Both primary and
    cross-check rounds ask the same positive semantic question with slightly
    different wording, while label permutations remove number preference.
    """
    relevant_context = _ab_relevant_sibling_context(
        query, siblings, limit=AB_PAIR_CONTEXT_LIMIT
    )
    ctx = "\n".join(f"- {q}" for q in relevant_context)
    common = (
        "You are adjudicating exactly TWO numbered candidate boxes for one visual grounding query.\n"
        "The two images show the SAME marked RGB scene at different scales. "
        "Use the full view for global identity/order/relations and the zoom for local detail.\n"
        f'TARGET QUERY: "{query}"\n'
        + (
            "Other referring expressions from the same source image are context only; "
            "use them only when they genuinely clarify object identity, counting/order, "
            f"part-parent scope, or relations:\n{ctx}\n"
            if ctx else ""
        )
        + "Judge the target itself: object identity, attributes, ordinal or left/right/top/bottom wording, "
          "part-vs-parent scope, and spatial relations. "
          "Do NOT prefer a candidate because of its number, box size, or because earlier prompts voted for it. "
    )
    if variant == "primary":
        return common + (
            "Choose the ONE numbered candidate that is the better final grounding answer to the TARGET QUERY. "
            'Return ONLY JSON exactly like {"choice":1}.'
        )
    if variant == "crosscheck":
        return common + (
            "Independently re-check the visual evidence and choose the ONE numbered candidate that most accurately "
            "matches the TARGET QUERY. Select the correct target, not the more visually salient or larger box. "
            'Return ONLY JSON exactly like {"choice":2}.'
        )
    raise ValueError(f"unknown AB positive variant: {variant}")

SYSTEM_PROMPT = (
    "You are a visual grounding assistant. Locate the target object, object part, "
    "or region described by the expression in the original image. If the "
    "expression explicitly requests a group, return one bounding box enclosing "
    "that group. Return only a JSON object with the key bbox_2d and four integer "
    "xyxy coordinates scaled independently to 0-1000: "
    '{"bbox_2d":[x1,y1,x2,y2]}. Do not output an explanation.'
)
USER_TEMPLATE = "<image>\nLocate the target. Expression: {query}"


def make_user_prompt(query):
    return USER_TEMPLATE.format(query=query)


