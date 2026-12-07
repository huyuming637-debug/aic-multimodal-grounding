
#!/usr/bin/env python3
# V8: unified candidate generation + scene-graph selection; V7.4 generators/caches remain reusable.
# -*- coding: utf-8 -*-
"""
复赛V8统一生成与选择：A / D / Scene-A + 扩展RGB9生成候选；IR/Depth/A-B作为证据；同图关系图联合选择最终实例。运行时不读取submission10/11/20/41作为候选版本。

流程：
1) 三种提示词分别预测全部query；失败时max_tokens按256→512→1024→2048→4096→8192升档。
2) 三个native框存在IoU≥0.5的一致关系时，选择一致组中的medoid/桥梁框。
3) 三框两两IoU<0.5时，补跑832和1080两种尺度，每尺度运行A、D、Scene-A，组成九框。
4) 九框使用簇内两两IoU≥0.5的完全连接聚类；主规则优先提示词覆盖，并生成票数优先对照。
5) 新增高精度IR语义路由与T1/T3 Depth安全仲裁；旧Depth/IR逻辑仅保留作对照。
6) V6采用自适应高token：FULL最高65536，纯parse失败可131072急救；Depth枚举最高32768；旧checkpoint只补缺失高token档。

不读取任何旧初赛/V6预测。独立checkpoint支持断点续跑。
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import difflib
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from openai import OpenAI
except ImportError:  # 允许 --help / --dry-run 在未安装 openai SDK 的机器上运行
    OpenAI = None  # type: ignore
from PIL import Image, ImageDraw, ImageFont


# =============================================================================
# 0. CONFIG
# =============================================================================

PIPELINE_ID = "ad-consensus-refine-v2"
REFINE_LOGIC_VERSION = 6

DEFAULT_QUERIES = "./queries.json"
DEFAULT_IMAGE_ROOT = "./autodl-tmp"
DEFAULT_STATE = "./fresh_full_v6_checkpoint.json"
DEFAULT_BASELINE_OUTPUT = "./submission_V6_baseline.json"
DEFAULT_PART_OUTPUT = "./submission_V7_part_only.json"
DEFAULT_PART_ORDINAL_OUTPUT = "./submission_V7_part_plus_ordinal.json"
DEFAULT_OUTPUT = "./submission_V7_all_relevance.json"
DEFAULT_SUMMARY = "./fresh_full_V6_V7_scene_ablation_summary.json"
DEFAULT_V7_STATE = "./fresh_full_v7_scene_checkpoint.json"
V7_PIPELINE_ID = "ad-consensus-refine-v7-scene-only"
V7_SCENE_LOGIC_VERSION = 7

# 榜单验证支持的不是某几个固定 ID，而是这一类 query：
# 目标是一个明确的身体局部，Scene context 可先锁定所属主体，再定位局部。
# 词表保持保守，只覆盖两次正收益消融实际支持的部位类型；不把所有“部件”泛化进来。
DOUBLE_FAIL_SCENE_BODY_PART_RE = re.compile(
    r"\b(?:eye|eyes|ear|ears|beak|beaks|arm|arms|hand|hands|leg|legs|foot|feet|"
    r"paw|paws|wing|wings|tail|tails)\b",
    re.IGNORECASE,
)


def is_double_fail_scene_candidate(query: str) -> bool:
    """根据题目语义筛选 double-fail Scene 候选，不依赖样本 ID。"""
    return bool(DOUBLE_FAIL_SCENE_BODY_PART_RE.search(str(query)))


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


def is_paired_ordinal_scene_candidate(
    target_key: str,
    queries: Dict[str, dict],
    min_similarity: float = 0.92,
) -> bool:
    """
    自动识别“同图、同系列、仅序号不同”的 sibling 题。

    高相似度门槛用于避免把同一图片中两个无关的序号问题误认为一组。
    """
    item = queries[target_key]
    target_query = str(item.get("query", ""))
    if not ORDINAL_RE.search(target_query):
        return False
    target_norm = normalize_ordinal_query(target_query)
    target_ordinals = {m.group(0).lower() for m in ORDINAL_RE.finditer(target_query)}

    for sibling_key, sibling in queries.items():
        if sibling_key == target_key or sibling.get("visible") != item.get("visible"):
            continue
        sibling_query = str(sibling.get("query", ""))
        if not ORDINAL_RE.search(sibling_query):
            continue
        sibling_ordinals = {m.group(0).lower() for m in ORDINAL_RE.finditer(sibling_query)}
        if target_ordinals == sibling_ordinals:
            continue
        sibling_norm = normalize_ordinal_query(sibling_query)
        similarity = difflib.SequenceMatcher(None, target_norm, sibling_norm).ratio()
        if similarity >= min_similarity:
            return True
    return False


PART_AND_SIDE_RE = re.compile(
    r"\b(?:left|right|front|hind|rear|upper|lower|eye|eyes|ear|ears|beak|beaks|"
    r"arm|arms|hand|hands|leg|legs|foot|feet|paw|paws|wing|wings|tail|tails)\b",
    re.IGNORECASE,
)
RELATION_RE = re.compile(
    r"\b(?:closest to|nearest to|farthest from|furthest from|between|behind|"
    r"in front of|next to|beside|directly in front of|directly behind)\b",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[a-z0-9]+")
ANCHOR_STOPWORDS = {
    "the", "a", "an", "of", "to", "from", "in", "on", "at", "with", "and",
    "is", "are", "that", "which", "who", "this", "image", "object", "person",
    "animal", "one", "side", "located", "positioned", "standing", "sitting",
    "left", "right", "front", "back", "closest", "nearest", "farthest", "furthest",
}


def _same_image_siblings(target_key: str, queries: Dict[str, dict]):
    item = queries[target_key]
    visible = item.get("visible")
    for sibling_key, sibling in queries.items():
        if sibling_key != target_key and sibling.get("visible") == visible:
            yield sibling_key, sibling


def _content_tokens(text: str) -> set:
    return {
        token for token in TOKEN_RE.findall(str(text).lower())
        if token not in ANCHOR_STOPWORDS and not ORDINAL_RE.fullmatch(token)
    }


def is_same_parent_part_candidate(target_key: str, queries: Dict[str, dict]) -> bool:
    """部件词不同，但去掉部件和左右修饰后仍描述同一主体。"""
    query = str(queries[target_key].get("query", ""))
    if not DOUBLE_FAIL_SCENE_BODY_PART_RE.search(query):
        return False
    normalized = re.sub(r"\s+", " ", PART_AND_SIDE_RE.sub(" ", query.lower())).strip()
    tokens = _content_tokens(normalized)
    for _, sibling in _same_image_siblings(target_key, queries):
        sibling_query = str(sibling.get("query", ""))
        sibling_normalized = re.sub(
            r"\s+", " ", PART_AND_SIDE_RE.sub(" ", sibling_query.lower())
        ).strip()
        shared = tokens & _content_tokens(sibling_normalized)
        similarity = difflib.SequenceMatcher(None, normalized, sibling_normalized).ratio()
        if (
            (len(shared) >= 2 and similarity >= 0.62)
            or (len(shared) >= 1 and similarity >= 0.82)
        ):
            return True
    return False


def is_explicit_anchor_candidate(target_key: str, queries: Dict[str, dict]) -> bool:
    """关系词后的参照物被同图另一条 query 直接覆盖。"""
    query = str(queries[target_key].get("query", ""))
    match = RELATION_RE.search(query)
    if not match:
        return False
    anchor_text = query[match.end():]
    anchor_tokens = _content_tokens(anchor_text)
    if len(anchor_tokens) < 2:
        return False
    required = 2 if len(anchor_tokens) >= 2 else 1
    for _, sibling in _same_image_siblings(target_key, queries):
        sibling_tokens = _content_tokens(str(sibling.get("query", "")))
        if len(anchor_tokens & sibling_tokens) >= required:
            return True
    return False


def scene_relevance_reason(target_key: str, queries: Dict[str, dict]) -> Optional[str]:
    """返回可计算的 Scene 信息来源；None 表示同图 context 没有明显新增信息。"""
    if is_same_parent_part_candidate(target_key, queries):
        return "same_parent_part"
    if is_paired_ordinal_scene_candidate(target_key, queries, min_similarity=0.85):
        return "paired_ordinal_family"
    if is_explicit_anchor_candidate(target_key, queries):
        return "explicit_anchor_covered"
    return None


def is_scene_preferred_query(target_key: str, queries: Dict[str, dict]) -> bool:
    return scene_relevance_reason(target_key, queries) is not None

API_BASE_URL = "http://127.0.0.1:6008/v1"
API_KEY = "EMPTY"
MODEL_NAME = "qwen3.8-27b-fp8"
API_TIMEOUT = 2400

FAST_MAX_TOKENS = 256
FAST_ATTEMPTS = 3
FAST_RETRY_SLEEP = 0.0  # 模型本身的失败重试，不需要人为长等待；API异常会有短退避

TEMPERATURE = 0.0
TOP_P = 0.9
SEED = 7
JPEG_QUALITY = 95

DEFAULT_WORKERS = 16
REFINE_WORKERS = 4
CHECKPOINT_EVERY = 20

# A/D 两个合法 FAST 框达到这个 IoU，就认为是同一目标，直接使用 D。
AD_AGREE_IOU = 0.50

# 冲突候选搜索：沿用已经实测有效的 A/D cross-prompt + multi-scale 思路。
# Stage 1: native + 832；Stage 2: 704 + 1080；每个尺度都跑 A、D 两种 prompt。
SEARCH_STAGE1_SIZES = [None, 832]
SEARCH_STAGE2_SIZES = [704, 1080]
SEARCH_TEMPERATURE = 0.0
REFINE_CLUSTER_IOU = 0.50
REFINE_MAX_SIGNIFICANT_CANDIDATES = 4
REFINE_MIN_SEARCH_SUCCESS = 3
VERIFY_MAX_TOKENS = 128
DEFAULT_VERIFIER_OUTPUT = "./submission_V6_verifier.json"

# V7.2 main experiment: A/B adjudication remains the primary decision layer.
# Safe IR / strict Depth are added only as narrow candidate selectors on keys that
# were NOT already overridden by high-confidence A/B.  Auxiliary modalities never
# inject a free-form final bbox: they can only select an existing RGB candidate.
AB_PAIR_LOGIC_VERSION = 5  # V7.4: positive-only balanced A/B; migrate/reuse old BEST rounds, discard REJECT
AB_PAIR_VERIFY_MAX_TOKENS = 256
AB_PAIR_ZOOM_MARGIN_RATIO = 0.20
AB_PAIR_MIN_VALID_VOTES = 2
AB_PAIR_FINAL_MIN_WIN_VOTES = 3
AB_PAIR_DISSENT_REQUIRE_ALL_FOUR_VALID = True
AB_PAIR_CONTEXT_LIMIT = 6
AB_PAIR_CONTEXT_MIN_SIMILARITY = 0.35
V7_AB_SUBMISSION_NAME = "41_V7_4_AB_POSITIVE4_BASE10"
V7_AB_IR_SUBMISSION_NAME = "42_V7_4_AB_POSITIVE4_PLUS_SAFE_IR_SELECTOR"
V7_AB_DEPTH_SUBMISSION_NAME = "43_V7_4_AB_POSITIVE4_PLUS_STRICT_DEPTH_SELECTOR"
V7_AB_IR_DEPTH_SUBMISSION_NAME = "44_V7_4_AB_POSITIVE4_PLUS_SAFE_IR_STRICT_DEPTH"
V7_AUX_RGB_MATCH_IOU = 0.50
V7_AUX_PROTECT_AB_OVERRIDES = True

# Stage-1 只允许“提前确认 fallback”，不允许提前推翻 fallback。
EARLY_FALLBACK_MIN_VOTES = 4
EARLY_FALLBACK_MIN_MARGIN = 2
EARLY_FALLBACK_MIN_SEARCH_SCALES = 2

# 强 RGB 共识：普通语义也允许直接改，但必须真正跨 prompt + 跨尺度。
STRONG_RGB_MIN_TOTAL_VOTES = 5
STRONG_RGB_MIN_SEARCH_VOTES = 4
STRONG_RGB_MIN_MARGIN = 2
STRONG_RGB_MIN_SEARCH_SCALE_SUPPORT = 3
STRONG_RGB_MIN_MEAN_IOU = 0.70

# Depth gates（沿用之前 multipeak aux 逻辑）
DEPTH_VALID_MIN_MM = 300
DEPTH_VALID_MAX_MM = 20000
DEPTH_GLOBAL_MIN_VALID_RATIO = 0.20
DEPTH_MIN_VALID_RATIO = 0.30

DEPTH_ORDER_MIN_ABS_GAP_MM = 600.0
DEPTH_ORDER_MIN_REL_GAP = 0.15

DEPTH_MAX_MAD_REL = 0.25

# IR gates（旧数值仲裁仅保留给历史消融；新主方案对“显式热语义”走 RGB+IR 联合推理）
IR_GOOD_RANGE_THRESHOLD = 18.0
IR_MIN_BEST_SUPPORT = 0.10
IR_MIN_SUPPORT_GAP = 0.12
RGB_MAX_GAP_FOR_IR_OVERTURN = 0.12

# -----------------------------------------------------------------------------
# New multimodal policy (semifinal): semantic IR routing + programmatic Depth.
# -----------------------------------------------------------------------------
# IR: high-precision semantic trigger. Generic bright/dark/glowing do NOT trigger.
STRONG_IR_RE = re.compile(
    r"\b(?:"
    r"thermal|infrared|heat|heated|"
    r"warmer|warmest|cooler|colder|hottest|coldest|"
    r"heat\s+signature|thermal\s+signature|thermal\s+radiation|"
    r"radiating\s+heat|radiates\s+heat|emits\s+heat|heat\s+source|"
    r"glowing\s+in\s+thermal"
    r")\b",
    re.IGNORECASE,
)

# Depth strict numeric gates. These are intentionally much stricter than the
# legacy auxiliary tie-breaker above.
DEPTH_STRICT_MIN_VALID_RATIO = 0.60
DEPTH_STRICT_MIN_ABS_GAP_MM = 400.0
DEPTH_STRICT_MIN_REL_GAP = 0.10
DEPTH_STRICT_MAX_MAD_REL = 0.20
DEPTH_STRICT_MAX_SHRINK_DRIFT_REL = 0.10
DEPTH_PRIMARY_KEEP_RATIO = 0.80   # shrink 10% on each side
DEPTH_SECONDARY_KEEP_RATIO = 0.60 # shrink 20% on each side, stability check
DEPTH_ENUM_MAX_BOXES = 24
DEPTH_ENUM_MIN_BOX_AREA = 1e-5

DEPTH_PART_RE = re.compile(
    r"\b(?:eye|eyes|ear|ears|beak|beaks|arm|arms|hand|hands|leg|legs|foot|feet|"
    r"paw|paws|wing|wings|tail|tails|head|face|torso|shoe|shoes|wheel|wheels)\b",
    re.IGNORECASE,
)

# Conservative semantic-role routing for Depth.  Depth is allowed to directly
# select the final target only when the depth phrase modifies that target.
# It may also select a simple parent (hat/person, shoe/person, hood/car, etc.)
# and then RGB localizes the requested child inside that parent.  If the
# depth-selected object is merely a relation anchor (building left of the
# woman closest to camera) or is embedded in a longer relation chain, the
# current Depth module must NOT override RGB.
DEPTH_CHILD_TARGET_RE = re.compile(
    r"\b(?:"
    r"eye|eyes|ear|ears|beak|beaks|arm|arms|hand|hands|leg|legs|foot|feet|"
    r"paw|paws|wing|wings|tail|tails|head|face|torso|sole|shoe|shoes|"
    r"hat|cap|helmet|backpack|bag|hood|bonnet|trunk|tailgate|windshield|"
    r"windscreen|wiper|fog\s+light|headlight|taillight|wheel|wheels|tire|tyre|"
    r"door|window|handle|mirror|bumper|grille|logo|emblem|license\s+plate|"
    r"number\s+plate|seat|pedal|wing\s+mirror"
    r")\b",
    re.IGNORECASE,
)

DEPTH_RELATION_ANCHOR_RE = re.compile(
    r"\b(?:to\s+the\s+left\s+of|to\s+the\s+right\s+of|left\s+of|right\s+of|"
    r"behind|directly\s+behind|in\s+front\s+of|directly\s+in\s+front\s+of|"
    r"next\s+to|beside|between|near|nearest\s+to|closest\s+to|across\s+from|"
    r"above|below|under|underneath|over|adjacent\s+to)\b",
    re.IGNORECASE,
)

DEPTH_NESTED_POSSESSION_RE = re.compile(
    r"\b(?:in|on|at)\s+(?:the\s+)?(?:hand|head|body|side|top|bottom|front|back)\s+of\b",
    re.IGNORECASE,
)

DEPTH_ORDINAL_MAP = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "forth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

# A 双失败 Scene / missing rescue
RESCUE_TOKEN_BUDGETS = (512, 1024, 2048, 4096)
MAX_CONTEXT_QUERIES = 20
RESCUE_RETRY_TIMES = 3
RESCUE_RETRY_BASE_SLEEP = 2.0


# =============================================================================
# 1. PROMPTS
# =============================================================================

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


def build_a_plain_fallback_prompt(query: str) -> str:
    return (
        f'Locate the object that matches: "{query}". '
        'Return ONLY one valid JSON object in exactly this form:\n'
        '{"bbox_2d":[x1,y1,x2,y2]}\n'
        'Do not include explanations, reasoning, markdown, labels, or extra text.'
    )


# =============================================================================
# 2. JSON / STATE / BBOX
# =============================================================================

def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_bbox(box: Any) -> bool:
    if not isinstance(box, list) or len(box) != 4:
        return False
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        return False
    x1, y1, x2, y2 = map(float, box)
    return (
        all(math.isfinite(v) for v in (x1, y1, x2, y2))
        and 0.0 <= x1 < x2 <= 1.0
        and 0.0 <= y1 < y2 <= 1.0
    )


def success_bbox(record: Any) -> Optional[List[float]]:
    if isinstance(record, dict) and valid_bbox(record.get("bbox")):
        return [float(x) for x in record["bbox"]]
    return None


def bbox_iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def new_state(queries_sha256: str, query_count: int) -> Dict[str, Any]:
    return {
        "pipeline_id": PIPELINE_ID,
        "queries_sha256": queries_sha256,
        "query_count": query_count,
        "refine_logic_version": REFINE_LOGIC_VERSION,
        "d_fast": {},
        "a_fast": {},
        "conflict_refine": {},
        "single_scene_verify": {},
        "a_rescue": {},
        "a_exhausted_budgets": {},
    }


def load_state(path: Path, queries_sha256: str, query_count: int) -> Dict[str, Any]:
    if not path.exists():
        return new_state(queries_sha256, query_count)
    state = read_json(path)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint不是JSON对象：{path}")
    if state.get("pipeline_id") != PIPELINE_ID:
        raise ValueError("Checkpoint来自不同脚本版本，请换新的 --state 文件名。")
    if state.get("queries_sha256") != queries_sha256 or state.get("query_count") != query_count:
        raise ValueError("Checkpoint与当前 queries.json 不匹配，请换新的 --state 文件名。")
    for field in (
        "d_fast", "a_fast", "conflict_refine", "single_scene_verify", "a_rescue", "a_exhausted_budgets"
    ):
        if not isinstance(state.get(field), dict):
            state[field] = {}

    # V6 只改变 conflict refinement。A/D FAST、single-side Scene、A rescue 语义不变，可直接复用。
    old_refine_version = state.get("refine_logic_version")
    if old_refine_version != REFINE_LOGIC_VERSION:
        print(
            f"[checkpoint] refine_logic_version {old_refine_version} -> {REFINE_LOGIC_VERSION}; "
            "清空 conflict_refine，复用 A/D FAST、single_scene_verify 与 A rescue"
        )
        state["conflict_refine"] = {}
        state["refine_logic_version"] = REFINE_LOGIC_VERSION
    return state


def clean_state_keys(state: Dict[str, Any], queries: Dict[str, dict]) -> None:
    keys = set(queries)
    for field in (
        "d_fast", "a_fast", "conflict_refine", "single_scene_verify", "a_rescue", "a_exhausted_budgets"
    ):
        state[field] = {k: v for k, v in state[field].items() if k in keys}


# =============================================================================
# 3. PARSER
# =============================================================================

def load_last_json_candidate(text: str) -> Any:
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    for chunk in reversed(fenced):
        try:
            return json.loads(chunk.strip())
        except Exception:
            pass
    stripped = text.rstrip()
    decoder = json.JSONDecoder()
    for i in range(len(stripped) - 1, -1, -1):
        if stripped[i] in ("{", "["):
            try:
                value, end = decoder.raw_decode(stripped[i:])
                if i + end == len(stripped):
                    return value
            except Exception:
                pass
    return None


def collect_boxes(value: Any, output: List[List[float]], scene_order: bool) -> None:
    if len(output) >= 100:
        return
    if isinstance(value, list):
        if len(value) == 4 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
        ):
            output.append([float(x) for x in value])
            return
        for x in value:
            collect_boxes(x, output, scene_order)
        return
    if isinstance(value, dict):
        if scene_order:
            priority = [
                "bbox_2d", "bbox", "bboxes", "boxes", "predictions",
                "results", "objects", "coordinates",
            ]
        else:
            priority = [
                "bboxes", "boxes", "bbox", "bbox_2d", "predictions",
                "results", "objects", "coordinates",
            ]
        used = set()
        for key in priority:
            if key in value:
                used.add(key)
                collect_boxes(value[key], output, scene_order)
        for key, x in value.items():
            if key not in used:
                collect_boxes(x, output, scene_order)


def to_abs_xyxy(box: List[float], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = map(float, box)
    x1 = x1 / 1000.0 * width
    y1 = y1 / 1000.0 * height
    x2 = x2 / 1000.0 * width
    y2 = y2 / 1000.0 * height
    xa, xb = sorted((x1, x2))
    ya, yb = sorted((y1, y2))
    return [
        min(max(xa, 0.0), float(width)),
        min(max(ya, 0.0), float(height)),
        min(max(xb, 0.0), float(width)),
        min(max(yb, 0.0), float(height)),
    ]


def abs_to_normalized(box: List[float], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = box
    norm = [
        round(x1 / width, 6),
        round(y1 / height, 6),
        round(x2 / width, 6),
        round(y2 / height, 6),
    ]
    if not valid_bbox(norm):
        raise ValueError(f"解析得到非法bbox：{norm}")
    return norm


def parse_bbox(
    text: str,
    width: int,
    height: int,
    scene_parser: bool,
) -> Tuple[Optional[List[float]], str]:
    if not text or not text.strip():
        return None, "empty_response"

    parsed = load_last_json_candidate(text)
    if parsed is not None:
        raw_boxes: List[List[float]] = []
        collect_boxes(parsed, raw_boxes, scene_parser)
        if raw_boxes:
            absolute = to_abs_xyxy(raw_boxes[0], width, height)
            return abs_to_normalized(absolute, width, height), ""

    number = r"-?[\d.]+" if scene_parser else r"[\d.]+"
    arrays = re.findall(
        rf"\[\s*({number})\s*,\s*({number})\s*,\s*({number})\s*,\s*({number})\s*\]",
        text,
    )
    if arrays:
        chosen = arrays[-1] if scene_parser else arrays[0]
        absolute = to_abs_xyxy([float(v) for v in chosen], width, height)
        return abs_to_normalized(absolute, width, height), ""

    if re.search(r"no\s+object|not\s+found|cannot\s+find", text, re.I):
        return None, "no_object_found"
    return None, "no_bbox_found"


# =============================================================================
# 4. IMAGE / MODEL CALLS
# =============================================================================

def resolve_image_path(image_root: Path, value: str) -> Path:
    p = Path(value)
    if p.is_absolute() and p.exists():
        return p

    rel = Path(value.lstrip("/\\"))
    direct = image_root / rel
    if direct.exists():
        return direct

    # 防止 --image-root 已经指到 .../Images，而 queries 里又以 Images/... 开头。
    if image_root.name.lower() == "images" and rel.parts and rel.parts[0].lower() == "images":
        alt = image_root.parent / rel
        if alt.exists():
            return alt

    # 返回最自然的 direct 路径，让 FileNotFoundError 保留清晰信息。
    return direct


def load_rgb(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(str(path))
    with Image.open(path) as im:
        return im.convert("RGB")


def image_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def create_completion(
    client: OpenAI,
    image_b64: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
):
    return client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=TOP_P,
        seed=SEED,
        logprobs=True,
        top_logprobs=1,
    )


def create_multi_image_completion(
    client: OpenAI,
    images_b64: Sequence[str],
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    disable_thinking: bool = False,
):
    content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        for b64 in images_b64
    ]
    content.append({"type": "text", "text": prompt})
    kwargs: Dict[str, Any] = {}
    if disable_thinking:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=TOP_P,
        seed=SEED,
        logprobs=True,
        top_logprobs=1,
        **kwargs,
    )


def run_fast_up_to_three(
    client: OpenAI,
    item: dict,
    image_root: Path,
    prompt_builder,
) -> Dict[str, Any]:
    """同一路 FAST 最多真实请求 3 次；解析失败也继续尝试；首个合法 bbox 即停止。"""
    attempts: List[Dict[str, Any]] = []
    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return {
            "bbox": None,
            "status": f"image_error:{type(e).__name__}:{e}",
            "attempt_count": 0,
            "attempts": [],
        }

    width, height = image.size
    image_b64 = image_to_b64(image)
    prompt = prompt_builder(item["query"])

    for attempt_idx in range(1, FAST_ATTEMPTS + 1):
        try:
            response = create_completion(
                client, image_b64, prompt, FAST_MAX_TOKENS, temperature=TEMPERATURE
            )
            content = response.choices[0].message.content or ""
            bbox, err = parse_bbox(content, width, height, scene_parser=False)
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            attempts.append({
                "attempt": attempt_idx,
                "api_ok": True,
                "parse_ok": bbox is not None,
                "parse_error": err if bbox is None else None,
                "finish_reason": finish_reason,
                "raw_preview": content[:300],
                "bbox": bbox,
            })
            if bbox is not None:
                return {
                    "bbox": bbox,
                    "status": "success",
                    "attempt_count": attempt_idx,
                    "attempts": attempts,
                }
        except Exception as e:
            attempts.append({
                "attempt": attempt_idx,
                "api_ok": False,
                "parse_ok": False,
                "error": f"{type(e).__name__}:{e}",
            })
            if attempt_idx < FAST_ATTEMPTS:
                time.sleep(min(2.0, 0.5 * (2 ** (attempt_idx - 1))) + random.uniform(0.0, 0.2))

        if FAST_RETRY_SLEEP > 0 and attempt_idx < FAST_ATTEMPTS:
            time.sleep(FAST_RETRY_SLEEP)

    return {
        "bbox": None,
        "status": "failed_after_3",
        "attempt_count": FAST_ATTEMPTS,
        "attempts": attempts,
    }


# =============================================================================
# 5. FAST PHASES
# =============================================================================

def run_fast_phase(
    phase_name: str,
    prompt_builder,
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    limit: Optional[int] = None,
) -> bool:
    records = state[phase_name]
    pending = [k for k in queries if k not in records]
    if limit is not None:
        pending = pending[:limit]

    print(f"\n[{phase_name}] done={len(records)} pending={len(pending)}")
    if not pending:
        return len(records) == len(queries) or limit is not None

    lock = threading.Lock()
    completed = 0
    unsaved = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                run_fast_up_to_three, client, queries[key], image_root, prompt_builder
            ): key
            for key in pending
        }
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": f"worker_error:{type(e).__name__}:{e}",
                    "attempt_count": 0,
                    "attempts": [],
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0

            if completed <= 10 or completed % 100 == 0:
                print(
                    f"  {phase_name} {completed}/{len(pending)} {key} "
                    f"{rec.get('status')} attempts={rec.get('attempt_count')}"
                )

    atomic_write_json(state_path, state)
    if limit is not None:
        return True
    return len(records) == len(queries)


# =============================================================================
# 6. CROSS-PROMPT / CROSS-SCALE CANDIDATE SEARCH + CLUSTERING
# =============================================================================

def resize_long_side(image: Image.Image, target: Optional[int]) -> Image.Image:
    if target is None:
        return image.copy()
    w, h = image.size
    if max(w, h) == target:
        return image.copy()
    scale = float(target) / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return image.resize((nw, nh), Image.Resampling.LANCZOS)


def predict_search_once(
    client: OpenAI,
    image: Image.Image,
    query: str,
    route: str,
    size: Optional[int],
) -> Tuple[Optional[List[float]], str]:
    """One genuine candidate-search request. route is A or D."""
    try:
        proc = resize_long_side(image, size).convert("RGB")
        w, h = proc.size
        prompt = build_a_fast_prompt(query) if route == "A" else build_d_fast_prompt(query)
        response = create_completion(
            client,
            image_to_b64(proc),
            prompt,
            FAST_MAX_TOKENS,
            temperature=SEARCH_TEMPERATURE,
        )
        content = response.choices[0].message.content or ""
        bbox, err = parse_bbox(content, w, h, scene_parser=False)
        if bbox is None:
            return None, f"parse_error:{err};raw={content[:180]!r}"
        return bbox, "success"
    except Exception as e:
        return None, f"api_error:{type(e).__name__}:{e}"


def make_observation(
    bbox: Sequence[float],
    route: str,
    size: Any,
    source: str,
    is_anchor: bool,
) -> Dict[str, Any]:
    return {
        "bbox": [float(x) for x in bbox],
        "route": route,
        "size": size,
        "source": source,
        "is_anchor": bool(is_anchor),
    }


def medoid_box_from_boxes(boxes: Sequence[Sequence[float]]) -> List[float]:
    if len(boxes) == 1:
        return [float(x) for x in boxes[0]]
    scores: List[float] = []
    for i, a in enumerate(boxes):
        score = 0.0
        for j, b in enumerate(boxes):
            if i != j:
                score += bbox_iou(list(a), list(b))
        scores.append(score)
    return [float(x) for x in boxes[int(np.argmax(scores))]]


def refresh_candidate_cluster(cluster: Dict[str, Any], total_observations: int) -> None:
    obs = cluster["observations"]
    boxes = [o["bbox"] for o in obs]
    cluster["rep"] = medoid_box_from_boxes(boxes)
    cluster["votes"] = len(obs)
    cluster["vote_ratio"] = len(obs) / max(1, total_observations)

    cluster["routes"] = sorted(set(str(o.get("route", "?")) for o in obs))
    cluster["anchor_sources"] = [o.get("source") for o in obs if o.get("is_anchor")]

    search_obs = [o for o in obs if not o.get("is_anchor")]
    cluster["search_votes"] = len(search_obs)
    cluster["search_routes"] = sorted(set(str(o.get("route", "?")) for o in search_obs))
    cluster["search_cross_prompt"] = (
        "A" in cluster["search_routes"] and "D" in cluster["search_routes"]
    )

    # native 也算一个独立输入尺度；anchor 不算 search scale。
    search_scales = []
    for o in search_obs:
        size = o.get("size")
        search_scales.append("native" if size is None else str(size))
    cluster["search_scales"] = sorted(set(search_scales))
    cluster["search_scale_support"] = len(cluster["search_scales"])

    pair_ious = [
        bbox_iou(boxes[i], boxes[j])
        for i in range(len(boxes))
        for j in range(i + 1, len(boxes))
    ]
    cluster["mean_iou"] = float(np.mean(pair_ious)) if pair_ious else 1.0
    cluster["rgb_consensus"] = cluster["vote_ratio"] + 0.10 * cluster["mean_iou"]


def cluster_observations(
    observations: List[Dict[str, Any]],
    threshold: float = REFINE_CLUSTER_IOU,
) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []
    total = len(observations)

    for obs in observations:
        box = obs.get("bbox")
        if not valid_bbox(box):
            continue
        best_idx = None
        best_iou = -1.0
        for i, cluster in enumerate(clusters):
            score = bbox_iou(box, cluster["rep"])
            if score > best_iou:
                best_iou = score
                best_idx = i

        if best_idx is not None and best_iou >= threshold:
            clusters[best_idx]["observations"].append(obs)
            refresh_candidate_cluster(clusters[best_idx], total)
        else:
            cluster = {"observations": [obs], "rep": list(box)}
            refresh_candidate_cluster(cluster, total)
            clusters.append(cluster)

    # 第二轮 merge：降低 greedy 顺序把同一实例拆开的概率。
    changed = True
    while changed and len(clusters) >= 2:
        changed = False
        best_pair = None
        best_iou = threshold
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                score = bbox_iou(clusters[i]["rep"], clusters[j]["rep"])
                if score >= best_iou:
                    best_iou = score
                    best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            merged = {"observations": clusters[i]["observations"] + clusters[j]["observations"]}
            refresh_candidate_cluster(merged, total)
            clusters[i] = merged
            del clusters[j]
            changed = True

    clusters.sort(
        key=lambda c: (
            c["votes"],
            int(c["search_cross_prompt"]),
            c["search_scale_support"],
            c["mean_iou"],
        ),
        reverse=True,
    )
    return clusters


def compact_clusters(clusters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in clusters:
        out.append({
            "bbox": [round(float(x), 6) for x in c["rep"]],
            "votes": c["votes"],
            "vote_ratio": round(float(c["vote_ratio"]), 4),
            "mean_iou": round(float(c["mean_iou"]), 4),
            "search_votes": c["search_votes"],
            "search_routes": c["search_routes"],
            "search_cross_prompt": c["search_cross_prompt"],
            "search_scales": c["search_scales"],
            "search_scale_support": c["search_scale_support"],
            "anchor_sources": c["anchor_sources"],
            "sources": [o.get("source") for o in c["observations"]],
        })
    return out


def cluster_index_for_box(
    clusters: Sequence[Dict[str, Any]],
    box: Sequence[float],
) -> Optional[int]:
    if not clusters:
        return None
    scores = [bbox_iou(list(box), c["rep"]) for c in clusters]
    idx = int(np.argmax(scores))
    return idx if scores[idx] >= REFINE_CLUSTER_IOU else None


def significant_clusters(clusters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not clusters:
        return []
    sig = [
        c for c in clusters
        if c["votes"] >= 2
        or c["search_cross_prompt"]
        or bool(c["anchor_sources"])
    ]
    if clusters[0] not in sig:
        sig.insert(0, clusters[0])
    return sig[:REFINE_MAX_SIGNIFICANT_CANDIDATES]


def strong_rgb_consensus(
    clusters: Sequence[Dict[str, Any]],
) -> Tuple[Optional[List[float]], Dict[str, Any]]:
    if not clusters:
        return None, {"route": "strong_rgb_rejected", "reason": "no_clusters"}

    top = clusters[0]
    second_votes = clusters[1]["votes"] if len(clusters) >= 2 else 0
    margin = int(top["votes"] - second_votes)
    meta = {
        "route": "strong_rgb_rejected",
        "top_votes": top["votes"],
        "top_search_votes": top["search_votes"],
        "top_search_cross_prompt": top["search_cross_prompt"],
        "top_search_scale_support": top["search_scale_support"],
        "top_mean_iou": top["mean_iou"],
        "vote_margin": margin,
    }

    passed = (
        top["votes"] >= STRONG_RGB_MIN_TOTAL_VOTES
        and top["search_votes"] >= STRONG_RGB_MIN_SEARCH_VOTES
        and top["search_cross_prompt"]
        and top["search_scale_support"] >= STRONG_RGB_MIN_SEARCH_SCALE_SUPPORT
        and top["mean_iou"] >= STRONG_RGB_MIN_MEAN_IOU
        and margin >= STRONG_RGB_MIN_MARGIN
    )
    if not passed:
        return None, meta

    meta["route"] = "strong_cross_prompt_consensus"
    return list(top["rep"]), meta

# =============================================================================
# 7. DEPTH / IR NUMERIC AUXILIARY
# =============================================================================

def _clip01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _bbox_to_pixels(bbox: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    xa = max(0, min(width - 1, int(round(x1 * width))))
    ya = max(0, min(height - 1, int(round(y1 * height))))
    xb = max(xa + 1, min(width, int(round(x2 * width))))
    yb = max(ya + 1, min(height, int(round(y2 * height))))
    return xa, ya, xb, yb


def _shrink_bbox(bbox: List[float], keep_ratio: float = 0.70) -> List[float]:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1) * keep_ratio
    h = (y2 - y1) * keep_ratio
    return [
        max(0.0, cx - w / 2),
        max(0.0, cy - h / 2),
        min(1.0, cx + w / 2),
        min(1.0, cy + h / 2),
    ]


def _inside_values(arr: np.ndarray, bbox: List[float]) -> np.ndarray:
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = _bbox_to_pixels(bbox, w, h)
    return arr[y1:y2, x1:x2].reshape(-1)


def _inside_and_ring_values(
    arr: np.ndarray,
    bbox: List[float],
    outer_scale: float = 1.35,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = arr.shape[:2]
    ix1, iy1, ix2, iy2 = _bbox_to_pixels(bbox, w, h)

    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = (x2 - x1) * outer_scale, (y2 - y1) * outer_scale
    outer = [
        max(0.0, cx - bw / 2),
        max(0.0, cy - bh / 2),
        min(1.0, cx + bw / 2),
        min(1.0, cy + bh / 2),
    ]
    ox1, oy1, ox2, oy2 = _bbox_to_pixels(outer, w, h)

    inside = arr[iy1:iy2, ix1:ix2].reshape(-1)
    crop = arr[oy1:oy2, ox1:ox2]
    if crop.size == 0:
        return inside, np.array([], dtype=arr.dtype)

    mask = np.ones(crop.shape[:2], dtype=bool)
    rx1, ry1 = max(0, ix1 - ox1), max(0, iy1 - oy1)
    rx2 = min(mask.shape[1], ix2 - ox1)
    ry2 = min(mask.shape[0], iy2 - oy1)
    if rx2 > rx1 and ry2 > ry1:
        mask[ry1:ry2, rx1:rx2] = False
    ring = crop[mask].reshape(-1)
    return inside, ring


def compute_ir_quality(ir_arr: np.ndarray) -> Dict[str, Any]:
    if ir_arr.ndim == 3:
        ir_arr = ir_arr[..., 0]
    ir = ir_arr.astype(np.float32)
    vals = ir[np.isfinite(ir)]
    if vals.size < 10:
        return {"range": 0.0, "good": False}
    p5, p95 = np.percentile(vals, [5, 95])
    rr = float(p95 - p5)
    return {"range": rr, "good": rr >= IR_GOOD_RANGE_THRESHOLD}


def compute_depth_quality(depth_arr: np.ndarray) -> Dict[str, Any]:
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[..., 0]
    depth = depth_arr.astype(np.float32)
    valid_mask = (
        np.isfinite(depth)
        & (depth >= DEPTH_VALID_MIN_MM)
        & (depth <= DEPTH_VALID_MAX_MM)
    )
    valid = depth[valid_mask]
    ratio = float(valid.size / max(1, depth.size))
    if valid.size < 10:
        return {"valid_ratio": ratio, "range_mm": 0.0, "good": False}
    p5, p95 = np.percentile(valid, [5, 95])
    return {
        "valid_ratio": ratio,
        "range_mm": float(p95 - p5),
        "good": ratio >= DEPTH_GLOBAL_MIN_VALID_RATIO,
    }


def depth_candidate_features(depth_arr: np.ndarray, bbox: List[float]) -> Dict[str, Any]:
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[..., 0]
    depth = depth_arr.astype(np.float32)
    core = _shrink_bbox(bbox, 0.70)
    vals = _inside_values(depth, core)
    valid = vals[
        np.isfinite(vals)
        & (vals >= DEPTH_VALID_MIN_MM)
        & (vals <= DEPTH_VALID_MAX_MM)
    ]
    valid_ratio = float(valid.size / max(1, vals.size))
    if valid.size < 4:
        return {"valid_ratio": valid_ratio, "median_mm": None, "mad_mm": None}
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    return {"valid_ratio": valid_ratio, "median_mm": med, "mad_mm": mad}


def ir_candidate_support(ir_arr: np.ndarray, bbox: List[float], global_range: float) -> float:
    if ir_arr.ndim == 3:
        ir_arr = ir_arr[..., 0]
    ir = ir_arr.astype(np.float32)
    core = _shrink_bbox(bbox, 0.70)
    inside = _inside_values(ir, core)
    _, ring = _inside_and_ring_values(ir, bbox, 1.35)
    inside = inside[np.isfinite(inside)]
    ring = ring[np.isfinite(ring)]
    if inside.size < 4 or ring.size < 4 or global_range <= 1e-6:
        return 0.0
    return _clip01((float(np.median(inside)) - float(np.median(ring))) / global_range)


def load_aux_modalities(item: dict, image_root: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    ir_arr = None
    depth_arr = None
    try:
        with Image.open(resolve_image_path(image_root, item["infrared"])) as im:
            ir_arr = np.array(im)
    except Exception:
        pass
    try:
        with Image.open(resolve_image_path(image_root, item["depth"])) as im:
            depth_arr = np.array(im)
    except Exception:
        pass
    return ir_arr, depth_arr


# =============================================================================
# 8. QUERY OPERATOR / AUX ROUTING + CANDIDATE VERIFIER
# =============================================================================

def needs_strong_ir(query: str) -> bool:
    """True only when the referring expression explicitly requires thermal/IR evidence."""
    return bool(STRONG_IR_RE.search(str(query)))


def _depth_ordinal(q: str) -> Optional[int]:
    """Return only an ordinal that actually modifies a depth ordering."""
    depth_word = r"(?:closest|nearest|farthest|furthest)"
    for word, value in DEPTH_ORDINAL_MAP.items():
        if re.search(r"\b" + re.escape(word) + r"\s+" + depth_word + r"\b", q):
            return value
    return None


def _depth_selector_span(query: str, op: Optional[Dict[str, Any]] = None) -> Optional[Tuple[int, int]]:
    """Locate the depth-selection phrase for semantic-role binding.

    This intentionally prefers explicit camera/viewer phrases and depth ordinals.
    The span is used only to inspect what grammatical relation precedes the
    selector; it is not a full dependency parser.
    """
    q = re.sub(r"\s+", " ", str(query).lower()).strip()
    patterns = [
        r"\b(?:closest|nearest|farthest|furthest|closer|farther)\b.{0,90}?\b(?:to|from)\s+(?:the\s+)?(?:camera|viewer|viewpoint|sensor)\b",
        r"\b(?:frontmost|backmost)\b",
        r"\b(?:first|second|third|fourth|forth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th)\b.{0,45}?\bfrom\s+(?:the\s+)?(?:front|back)\b",
        r"\b(?:front[- ]?to[- ]?back|back[- ]?to[- ]?front|from\s+front\s+to\s+back|from\s+back\s+to\s+front)\b",
    ]
    for pat in patterns:
        m = re.search(pat, q)
        if m:
            return m.start(), m.end()

    # Bare T2 and explicit-depth T1 can use the nearest/farthest adjective itself
    # as the selector anchor for semantic-role inspection.
    if op and op.get("type") in {"T1_STRICT", "T2_IMPLICIT"}:
        m = re.search(r"\b(?:closest|nearest|farthest|furthest|closer|farther)\b", q)
        if m:
            return m.start(), m.end()
    return None


def classify_depth_binding(query: str, op: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Classify WHAT the depth phrase selects.

    DIRECT_TARGET:
        the person closest to the camera / the third deer from front
    PARENT_SELECTOR:
        the left shoe of the person closest to the camera
    ANCHOR_SELECTOR:
        the building left of the woman closest to the camera
    UNSAFE_RELATION_CHAIN:
        the hat of the person behind the man closest to the camera

    Only DIRECT_TARGET and PARENT_SELECTOR may use the current numeric Depth
    selector.  Anchor/chain cases fall back to the RGB pipeline.
    """
    q = re.sub(r"\s+", " ", str(query).lower()).strip()
    op = op or classify_depth_query(query)
    if op.get("type") not in {"T1_STRICT", "T2_IMPLICIT"}:
        return {"role": "NONE", "reason": "not_numeric_depth_route"}

    span = _depth_selector_span(q, op)
    if span is None:
        # Bare T2 nearest/farthest can still be direct if there is no relation anchor.
        if op.get("type") == "T2_IMPLICIT" and not DEPTH_RELATION_ANCHOR_RE.search(q):
            return {"role": "DIRECT_TARGET", "reason": "bare_depth_order_no_anchor"}
        return {"role": "UNSAFE_RELATION_CHAIN", "reason": "depth_selector_span_unresolved"}

    start, end = span
    prefix = q[:start].strip()
    suffix = q[end:].strip()

    # A real relation before the depth-selected noun means the depth object is
    # usually an anchor rather than the final target.  If the query also starts
    # with a child/part request, it is a longer relation chain and is even less
    # safe to simplify.
    relation_matches = list(DEPTH_RELATION_ANCHOR_RE.finditer(prefix))
    nested_possession = bool(DEPTH_NESTED_POSSESSION_RE.search(prefix))
    child_before_selector = bool(DEPTH_CHILD_TARGET_RE.search(prefix))
    if relation_matches or nested_possession:
        return {
            "role": "UNSAFE_RELATION_CHAIN" if child_before_selector else "ANCHOR_SELECTOR",
            "reason": "relation_anchor_precedes_depth_selector",
            "selector_span": [start, end],
        }

    # Simple child-of-parent construction: Depth selects the parent, then RGB
    # localizes the requested child/component inside that selected parent.
    # Requiring a known child head avoids treating arbitrary 'X of Y closest...'
    # descriptions as parent-part structure.
    if child_before_selector and re.search(r"\b(?:of|belonging\s+to)\b", prefix):
        return {
            "role": "PARENT_SELECTOR",
            "reason": "simple_child_of_depth_selected_parent",
            "selector_span": [start, end],
        }

    # If there is an unrecognized possessive/relationship before the selector,
    # be conservative rather than returning the depth-selected anchor as answer.
    if re.search(r"\bof\b", prefix) and not child_before_selector:
        return {
            "role": "UNSAFE_RELATION_CHAIN",
            "reason": "unrecognized_of_chain_before_depth_selector",
            "selector_span": [start, end],
        }

    return {
        "role": "DIRECT_TARGET",
        "reason": "depth_selector_modifies_final_target",
        "selector_span": [start, end],
        "suffix": suffix[:120],
    }


def needs_depth_parent_part_refine(query: str) -> bool:
    """Compatibility wrapper used by older audit code."""
    op = classify_depth_query(query)
    return classify_depth_binding(query, op).get("role") == "PARENT_SELECTOR"


def classify_depth_query(query: str) -> Dict[str, Any]:
    """Classify how Depth is allowed to participate.

    T1_STRICT: explicit camera/viewer distance, frontmost/backmost, or front/back ordering.
    T2_IMPLICIT: bare nearest/farthest without another-object anchor (ablation only).
    T3_WEAK: target explicitly located in foreground/background (support only).
    ANCHOR_RELATIVE: closest to tree, behind person, in front of car, etc. Never
    use simple candidate-depth sorting for these.
    """
    q = re.sub(r"\s+", " ", str(query).lower()).strip()
    ordinal = _depth_ordinal(q)

    # Anchor-relative nearest/farthest must be excluded before bare camera-distance logic.
    rel = re.search(
        r"\b(?P<word>closest|nearest|farthest|furthest)\b(?P<middle>.{0,90}?)"
        r"\b(?P<prep>to|from)\s+(?:the\s+)?(?P<ref>[a-z][\w-]*)",
        q,
    )
    if rel:
        ref = rel.group("ref")
        word = rel.group("word")
        if ref in {"camera", "viewer", "viewpoint", "sensor"}:
            mode = "nearest" if word in {"closest", "nearest"} else "farthest"
            return {
                "type": "T1_STRICT",
                "subtype": "camera_distance",
                "mode": mode,
                "ordinal": ordinal or 1,
                "reason": "explicit_camera_reference",
            }
        return {
            "type": "ANCHOR_RELATIVE",
            "reason": "distance_relative_to_other_object",
            "reference": ref,
        }

    explicit_depth = bool(re.search(
        r"\b(?:depth\s+(?:map|image|information|data|ordering|perception)|"
        r"range\s+(?:map|image|data)|based\s+on\s+depth)\b",
        q,
    ))

    # Ordinal depth ordering: third from front, second from back, etc.
    m = re.search(
        r"\b(?P<rank>first|second|third|fourth|forth|fifth|sixth|seventh|eighth|ninth|tenth|"
        r"1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th)\b"
        r".{0,45}?\bfrom\s+(?:the\s+)?(?P<side>front|back)\b",
        q,
    )
    if m:
        depth_rank = DEPTH_ORDINAL_MAP.get(m.group("rank"), 1)
        return {
            "type": "T1_STRICT",
            "subtype": "depth_ordinal",
            "mode": "nearest" if m.group("side") == "front" else "farthest",
            "ordinal": depth_rank,
            "reason": "ordinal_from_front_back",
        }

    if re.search(r"\bfront[- ]?to[- ]?back\b|\bfrom\s+front\s+to\s+back\b", q):
        return {
            "type": "T1_STRICT", "subtype": "depth_order",
            "mode": "nearest", "ordinal": ordinal or 1,
            "reason": "front_to_back",
        }
    if re.search(r"\bback[- ]?to[- ]?front\b|\bfrom\s+back\s+to\s+front\b", q):
        return {
            "type": "T1_STRICT", "subtype": "depth_order",
            "mode": "farthest", "ordinal": ordinal or 1,
            "reason": "back_to_front",
        }

    if re.search(r"\bfrontmost\b", q):
        return {
            "type": "T1_STRICT", "subtype": "depth_extreme",
            "mode": "nearest", "ordinal": 1, "reason": "frontmost",
        }
    if re.search(r"\bbackmost\b", q):
        return {
            "type": "T1_STRICT", "subtype": "depth_extreme",
            "mode": "farthest", "ordinal": 1, "reason": "backmost",
        }

    # Camera/viewer can be separated from nearest/farthest in natural language.
    if re.search(r"\b(?:camera|viewer|viewpoint|sensor)\b", q):
        if re.search(r"\b(?:nearest|closest|closer)\b", q):
            return {
                "type": "T1_STRICT", "subtype": "camera_distance",
                "mode": "nearest", "ordinal": ordinal or 1, "reason": "camera_word",
            }
        if re.search(r"\b(?:farthest|furthest|farther)\b", q):
            return {
                "type": "T1_STRICT", "subtype": "camera_distance",
                "mode": "farthest", "ordinal": ordinal or 1, "reason": "camera_word",
            }

    # Object-relative spatial relations are not reducible to target depth alone.
    if re.search(
        r"\b(?:behind|directly\s+behind|in\s+front\s+of|directly\s+in\s+front\s+of|"
        r"next\s+to|beside|between)\s+(?:the\s+|a\s+|an\s+)?(?!scene\b)",
        q,
    ):
        return {"type": "ANCHOR_RELATIVE", "reason": "object_relative_spatial_relation"}

    # High-precision T3 only when foreground/background actually locates the
    # target.  Phrases such as 'cooler background wall/door' must not trigger.
    t3_near = bool(
        re.search(r"\b(?:in|at|toward|towards)\s+(?:the\s+)?foreground\b", q)
        or re.search(r"^(?:the|a|an)\s+foreground\s+(?:person|pedestrian|man|woman|boy|girl|car|vehicle|object|animal|bird|dog|cat|deer|building)\b", q)
        or re.search(r"\bin\s+(?:the\s+)?front\s+of\s+(?:the\s+)?scene\b", q)
    )
    t3_far = bool(
        re.search(r"\b(?:in|at|toward|towards)\s+(?:the\s+)?background\b", q)
        or re.search(r"^(?:the|a|an)\s+background\s+(?:person|pedestrian|man|woman|boy|girl|car|vehicle|object|animal|bird|dog|cat|deer|building)\b", q)
        or re.search(r"\bin\s+(?:the\s+)?back\s+of\s+(?:the\s+)?scene\b", q)
    )
    if t3_near or t3_far:
        return {
            "type": "T3_WEAK", "subtype": "scene_depth_support",
            "mode": "farthest" if t3_far else "nearest",
            "ordinal": 1, "reason": "target_foreground_background",
        }

    # Explicit depth/range wording WITH a ranking adjective is strong Depth.
    if explicit_depth:
        if re.search(r"\b(?:nearest|closest|closer)\b", q):
            return {
                "type": "T1_STRICT", "subtype": "explicit_depth_rank",
                "mode": "nearest", "ordinal": ordinal or 1,
                "reason": "explicit_depth_with_nearest",
            }
        if re.search(r"\b(?:farthest|furthest|farther)\b", q):
            return {
                "type": "T1_STRICT", "subtype": "explicit_depth_rank",
                "mode": "farthest", "ordinal": ordinal or 1,
                "reason": "explicit_depth_with_farthest",
            }
        return {
            "type": "T1_STRICT", "subtype": "explicit_depth_unspecified",
            "mode": None, "ordinal": ordinal or 1,
            "reason": "explicit_depth_without_rank_operator",
        }

    # Bare nearest/farthest: likely camera distance, but only for an ablation.
    if re.search(r"\b(?:nearest|closest)\b", q):
        return {
            "type": "T2_IMPLICIT", "subtype": "implicit_camera_distance",
            "mode": "nearest", "ordinal": ordinal or 1,
            "reason": "bare_nearest_closest",
        }
    if re.search(r"\b(?:farthest|furthest)\b", q):
        return {
            "type": "T2_IMPLICIT", "subtype": "implicit_camera_distance",
            "mode": "farthest", "ordinal": ordinal or 1,
            "reason": "bare_farthest_furthest",
        }

    return {"type": "NONE", "reason": "no_depth_semantics"}


def classify_query_operator(query: str) -> Dict[str, Any]:
    """Conservative operator parser.

    Important distinction:
    - nearest person / farthest car -> camera-distance semantics are allowed;
    - closest person to the railing / nearest chair to the table -> relation to another object, NOT Depth.
    """
    q = query.lower().strip()
    nearest_pat = r"(?:nearest|closest|closer)"
    farthest_pat = r"(?:farthest|furthest|farther)"
    depth_pat = rf"(?:{nearest_pat}|{farthest_pat})"

    depth_middle_ordinal = re.search(
        r"\b(?:second|third|fourth|fifth|2nd|3rd|4th|5th)\b",
        q,
    )
    has_depth_word = re.search(rf"\b{depth_pat}\b", q)
    if depth_middle_ordinal and has_depth_word:
        return {"type": "general", "reason": "middle_depth_ordinal_not_safe"}

    # Explicit depth-perception language is unambiguous enough.
    if "depth perception" in q:
        if re.search(rf"\b{nearest_pat}\b", q):
            return {"type": "depth_order", "mode": "nearest", "reason": "depth_perception"}
        if re.search(rf"\b{farthest_pat}\b", q):
            return {"type": "depth_order", "mode": "farthest", "reason": "depth_perception"}

    # If nearest/farthest is followed (possibly after the target noun) by to/from,
    # inspect the actual reference. This catches:
    #   closest person to the railing
    #   nearest chair to the table
    #   farthest cone from the tree
    relation = re.search(
        rf"\b(?P<word>{depth_pat})\b(?P<middle>.{{0,80}}?)"
        rf"\b(?P<prep>to|from)\s+(?:the\s+)?(?P<ref>[a-z][\w-]*)",
        q,
    )
    if relation:
        ref = relation.group("ref")
        word = relation.group("word")
        if ref in {"camera", "viewer", "sensor"}:
            mode = "nearest" if re.fullmatch(nearest_pat, word) else "farthest"
            return {"type": "depth_order", "mode": mode, "reason": "explicit_camera_reference"}
        return {
            "type": "general",
            "reason": "nearest_farthest_relative_to_other_object",
            "reference": ref,
        }

    # Explicit camera word elsewhere near a depth term.
    if re.search(r"\b(?:camera|viewer|sensor)\b", q):
        if re.search(rf"\b{nearest_pat}\b", q):
            return {"type": "depth_order", "mode": "nearest", "reason": "camera_word"}
        if re.search(rf"\b{farthest_pat}\b", q):
            return {"type": "depth_order", "mode": "farthest", "reason": "camera_word"}

    # No other reference: nearest wolf / farthest bird is treated as camera distance.
    if re.search(rf"\b{nearest_pat}\b", q):
        return {"type": "depth_order", "mode": "nearest", "reason": "implicit_camera_distance"}
    if re.search(rf"\b{farthest_pat}\b", q):
        return {"type": "depth_order", "mode": "farthest", "reason": "implicit_camera_distance"}

    ordinal_map = {
        "first": 1, "1st": 1,
        "second": 2, "2nd": 2,
        "third": 3, "3rd": 3,
        "fourth": 4, "4th": 4,
        "fifth": 5, "5th": 5,
    }
    ordinal = None
    for word, value in ordinal_map.items():
        if re.search(r"\b" + re.escape(word) + r"\b", q):
            ordinal = value
            break

    if "leftmost" in q:
        return {"type": "spatial_order", "axis": "x", "reverse": False, "ordinal": 1}
    if "rightmost" in q:
        return {"type": "spatial_order", "axis": "x", "reverse": True, "ordinal": 1}
    if "topmost" in q or "uppermost" in q:
        return {"type": "spatial_order", "axis": "y", "reverse": False, "ordinal": 1}
    if "bottommost" in q or "lowermost" in q:
        return {"type": "spatial_order", "axis": "y", "reverse": True, "ordinal": 1}

    if ordinal is not None:
        if "from the left" in q or "from left" in q:
            return {"type": "spatial_order", "axis": "x", "reverse": False, "ordinal": ordinal}
        if "from the right" in q or "from right" in q:
            return {"type": "spatial_order", "axis": "x", "reverse": True, "ordinal": ordinal}
        if "from the top" in q or "from top" in q:
            return {"type": "spatial_order", "axis": "y", "reverse": False, "ordinal": ordinal}
        if "from the bottom" in q or "from bottom" in q:
            return {"type": "spatial_order", "axis": "y", "reverse": True, "ordinal": ordinal}

    return {"type": "general"}


IR_ENTITY_WORDS = [
    "person", "people", "human", "man", "woman", "boy", "girl", "child",
    "pedestrian", "dog", "cat", "horse", "deer", "animal",
]

RGB_SPECIFIC_WORDS = [
    "red", "green", "blue", "yellow", "white", "black", "gray", "grey",
    "brown", "orange", "purple", "pink",
    "wearing", "shirt", "jacket", "coat", "pants", "trousers", "dress", "hat",
    "cap", "backpack", "bag", "glasses", "helmet",
    "holding", "carrying", "riding", "sitting", "standing", "walking", "running",
    "lying", "bending", "looking", "talking",
]

IR_STRONG_SCENE_WORDS = [
    "dark", "night", "dim", "shadow", "low-light", "low light", "thermal", "hot", "warm"
]


def is_ir_semantically_relevant(query: str) -> bool:
    q = query.lower()
    has_entity = any(re.search(r"\b" + re.escape(k) + r"\b", q) for k in IR_ENTITY_WORDS)
    if not has_entity:
        return False
    if any(k in q for k in IR_STRONG_SCENE_WORDS):
        return True
    if any(re.search(r"\b" + re.escape(k) + r"\b", q) for k in RGB_SPECIFIC_WORDS):
        return False
    return classify_query_operator(query)["type"] == "general"


def choose_independent_aux_candidate(
    significant: Sequence[Dict[str, Any]],
    query: str,
    ir_arr: Optional[np.ndarray],
    depth_arr: Optional[np.ndarray],
    anchor1: Sequence[float],
    anchor2: Sequence[float],
    *,
    depth_global_min_valid_ratio: float = DEPTH_GLOBAL_MIN_VALID_RATIO,
    depth_min_valid_ratio: float = DEPTH_MIN_VALID_RATIO,
    depth_min_abs_gap_mm: float = DEPTH_ORDER_MIN_ABS_GAP_MM,
    depth_min_rel_gap: float = DEPTH_ORDER_MIN_REL_GAP,
    depth_max_mad_rel: float = DEPTH_MAX_MAD_REL,
    ir_good_range_threshold: float = IR_GOOD_RANGE_THRESHOLD,
    ir_min_best_support: float = IR_MIN_BEST_SUPPORT,
    ir_min_support_gap: float = IR_MIN_SUPPORT_GAP,
    rgb_max_gap_for_ir_overturn: float = RGB_MAX_GAP_FOR_IR_OVERTURN,
) -> Tuple[Optional[List[float]], Dict[str, Any]]:
    """Return a box only when auxiliary evidence is deliberately strong."""
    if len(significant) < 2:
        return None, {"route": "aux_not_applicable", "reason": "fewer_than_two_candidates"}

    op = classify_query_operator(query)

    # 1) Spatial extreme. Middle ordinals are unsafe with an incomplete candidate pool.
    if op["type"] == "spatial_order":
        if int(op.get("ordinal", 1)) > 1:
            return None, {
                "route": "geometry_rejected",
                "reason": "middle_ordinal_not_safe_with_partial_candidate_pool",
                "operator": op,
            }

        axis = op["axis"]
        def center(c: Dict[str, Any]) -> float:
            b = c["rep"]
            return (b[0] + b[2]) / 2.0 if axis == "x" else (b[1] + b[3]) / 2.0

        chosen = sorted(significant, key=center, reverse=bool(op["reverse"]))[0]
        chosen_box = list(chosen["rep"])

        # Geometry is strongest when selecting an already-observed anchor target.
        # A genuinely new target is also allowed only when search itself has cross-prompt,
        # multi-scale support; this prevents one random 9x-like outlier from winning.
        anchor_supported = (
            bbox_iou(chosen_box, list(anchor1)) >= REFINE_CLUSTER_IOU
            or bbox_iou(chosen_box, list(anchor2)) >= REFINE_CLUSTER_IOU
        )
        search_supported = (
            chosen.get("search_cross_prompt", False)
            and chosen.get("search_scale_support", 0) >= 2
            and chosen.get("search_votes", 0) >= 2
        )
        if not (anchor_supported or search_supported):
            return None, {
                "route": "geometry_rejected",
                "reason": "extreme_candidate_not_anchor_or_crossprompt_supported",
                "operator": op,
                "candidate": chosen_box,
            }
        return chosen_box, {
            "route": "geometry_extreme",
            "operator": op,
            "anchor_supported": anchor_supported,
            "search_supported": search_supported,
        }

    # 2) Camera-distance Depth.
    if op["type"] == "depth_order":
        if depth_arr is None:
            return None, {"route": "depth_rejected", "reason": "depth_image_unavailable", "operator": op}

        dq = compute_depth_quality(depth_arr)
        meta: Dict[str, Any] = {"route": "depth_rejected", "operator": op, "depth_quality": dq}
        if float(dq.get("valid_ratio", 0.0)) < depth_global_min_valid_ratio:
            meta["reason"] = "depth_global_quality_bad"
            return None, meta

        usable: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        detail: List[Dict[str, Any]] = []
        for c in significant:
            feat = depth_candidate_features(depth_arr, c["rep"])
            median_mm = feat.get("median_mm")
            mad_mm = feat.get("mad_mm")
            valid_ratio = float(feat.get("valid_ratio", 0.0))
            mad_rel = None
            if median_mm is not None and mad_mm is not None:
                mad_rel = float(mad_mm) / max(1.0, abs(float(median_mm)))
            detail.append({
                "bbox": c["rep"],
                "median_mm": median_mm,
                "valid_ratio": valid_ratio,
                "mad_mm": mad_mm,
                "mad_rel": mad_rel,
            })
            if (
                median_mm is not None
                and mad_mm is not None
                and valid_ratio >= depth_min_valid_ratio
                and mad_rel is not None
                and mad_rel <= depth_max_mad_rel
            ):
                copied_feat = dict(feat)
                copied_feat["mad_rel"] = mad_rel
                usable.append((c, copied_feat))

        meta["candidates"] = detail
        if len(usable) < 2:
            meta["reason"] = "not_enough_depth_valid_candidates"
            return None, meta

        reverse = op["mode"] == "farthest"
        usable.sort(key=lambda x: x[1]["median_mm"], reverse=reverse)
        best, second = usable[0], usable[1]
        d1 = float(best[1]["median_mm"])
        d2 = float(second[1]["median_mm"])
        gap_abs = abs(d1 - d2)
        gap_rel = gap_abs / max(1.0, min(abs(d1), abs(d2)))
        meta.update({"gap_abs_mm": gap_abs, "gap_rel": gap_rel})
        if gap_abs < depth_min_abs_gap_mm or gap_rel < depth_min_rel_gap:
            meta["reason"] = "depth_not_separated_enough"
            return None, meta

        meta["route"] = "depth_order"
        meta["selected_depth_mm"] = d1
        return list(best[0]["rep"]), meta

    # 3) Conservative IR tie-break.
    if ir_arr is not None and is_ir_semantically_relevant(query):
        iq = compute_ir_quality(ir_arr)
        meta = {"route": "ir_rejected", "ir_quality": iq}
        if float(iq.get("range", 0.0)) < ir_good_range_threshold:
            meta["reason"] = "ir_global_quality_bad"
            return None, meta

        scored: List[Tuple[Dict[str, Any], float]] = [
            (c, ir_candidate_support(ir_arr, c["rep"], iq["range"]))
            for c in significant
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        meta["scores"] = [
            {"bbox": c["rep"], "support": score, "rgb_consensus": c.get("rgb_consensus", 0.0)}
            for c, score in scored
        ]
        if len(scored) < 2:
            meta["reason"] = "not_enough_ir_candidates"
            return None, meta

        best_c, best_score = scored[0]
        second_score = scored[1][1]
        gap = best_score - second_score
        rgb_main = significant[0]
        rgb_gap = float(rgb_main.get("rgb_consensus", 0.0)) - float(best_c.get("rgb_consensus", 0.0))
        meta.update({"best_support": best_score, "gap": gap, "rgb_gap_to_best": rgb_gap})
        if (
            best_score >= ir_min_best_support
            and gap >= ir_min_support_gap
            and rgb_gap <= rgb_max_gap_for_ir_overturn
        ):
            meta["route"] = "ir_tiebreak_overturn"
            return list(best_c["rep"]), meta
        meta["reason"] = "ir_evidence_not_strong_enough"
        return None, meta

    return None, {"route": "no_strong_aux", "operator": op}


# -----------------------------------------------------------------------------
# Candidate verifier: same model, different task.
# -----------------------------------------------------------------------------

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


def parse_choice(text: str, max_label: int) -> Optional[int]:
    obj = load_last_json_candidate(text)
    if isinstance(obj, dict):
        for key in ("choice", "candidate", "index", "label"):
            value = obj.get(key)
            if isinstance(value, int) and 1 <= value <= max_label:
                return value
            if isinstance(value, str) and value.strip().isdigit():
                n = int(value.strip())
                if 1 <= n <= max_label:
                    return n
    m = re.search(r"\b([1-9]\d*)\b", text or "")
    if m:
        n = int(m.group(1))
        if 1 <= n <= max_label:
            return n
    return None


def candidate_verifier_prompt(
    query: str,
    siblings: Sequence[Tuple[str, str]],
    max_label: int,
) -> str:
    context = _ab_relevant_sibling_context(query, siblings)
    ctx = "\n".join(f"- {q}" for q in context)
    return (
        "The RGB image contains numbered candidate bounding boxes for ONE referring-expression target.\n"
        f'TARGET QUERY: "{query}"\n'
        + (f"Other referring expressions from the same image, for context only:\n{ctx}\n" if ctx else "")
        + f"Choose the single candidate number from 1 to {max_label} that best matches the TARGET QUERY. "
          "Judge visual object identity and spatial/part relations. Do not prefer a number because of its label position. "
          "Return ONLY JSON exactly like {\"choice\":2}."
    )


def verify_candidates(
    client: OpenAI,
    image: Image.Image,
    query: str,
    boxes: Sequence[Sequence[float]],
    siblings: Sequence[Tuple[str, str]],
) -> Tuple[Optional[int], Dict[str, Any]]:
    n = len(boxes)
    if n < 2:
        return (0 if n == 1 else None), {"route": "verify_not_needed"}

    base = list(range(n))
    perms = [base, base[1:] + base[:1], list(reversed(base))]
    votes: List[int] = []
    rounds: List[Dict[str, Any]] = []

    for perm in perms:
        label_to_idx = {label + 1: idx for label, idx in enumerate(perm)}
        marked = draw_numbered_candidates(image, boxes, label_to_idx)
        prompt = candidate_verifier_prompt(query, siblings, n)
        try:
            response = create_completion(
                client,
                image_to_b64(marked),
                prompt,
                VERIFY_MAX_TOKENS,
                temperature=0.0,
            )
            text = response.choices[0].message.content or ""
            label = parse_choice(text, n)
            idx = label_to_idx.get(label) if label is not None else None
            rounds.append({
                "perm": perm,
                "label": label,
                "candidate_index": idx,
                "raw_preview": text[:180],
            })
            if idx is not None:
                votes.append(idx)
        except Exception as e:
            rounds.append({"perm": perm, "error": f"{type(e).__name__}:{e}"})

    counts = Counter(votes)
    if counts:
        idx, count = counts.most_common(1)[0]
        if count >= 2:
            return idx, {"route": "verifier_majority", "votes": dict(counts), "rounds": rounds}
    return None, {"route": "verifier_inconclusive", "votes": dict(counts), "rounds": rounds}

# =============================================================================
# 9. CONFLICT REFINEMENT
# =============================================================================

def refine_conflict_one(
    client: OpenAI,
    key: str,
    item: dict,
    image_root: Path,
    anchor1: List[float],
    anchor2: List[float],
    fallback_bbox: List[float],
    conflict_kind: str,
    anchor1_source: str,
    anchor2_source: str,
    siblings: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Unified refinement for A-vs-D or single FAST-vs-Scene conflicts."""
    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return {
            "bbox": fallback_bbox,
            "status": "fallback_anchor_image_error",
            "route": "conflict_refine_failed_keep_fallback",
            "error": f"{type(e).__name__}:{e}",
            "conflict_kind": conflict_kind,
        }

    observations: List[Dict[str, Any]] = [
        make_observation(anchor1, "A" if "a_" in anchor1_source else "anchor", None, anchor1_source, True),
        make_observation(anchor2, "D" if "d_" in anchor2_source else "anchor", None, anchor2_source, True),
    ]
    attempts: List[Dict[str, Any]] = []
    search_success = 0

    def add(route: str, size: Optional[int], source: str) -> None:
        nonlocal search_success
        bbox, status = predict_search_once(client, image, item["query"], route, size)
        attempts.append({
            "route": route,
            "size": "native" if size is None else size,
            "source": source,
            "status": status,
            "bbox": bbox,
        })
        if bbox is not None:
            search_success += 1
            observations.append(make_observation(bbox, route, size, source, False))

    # Stage 1: validated cheap A/D cross-prompt search.
    add("A", None, "search_A_native")
    add("D", None, "search_D_native")
    add("A", 832, "search_A_832")
    add("D", 832, "search_D_832")

    clusters = cluster_observations(observations)
    fallback_idx = cluster_index_for_box(clusters, fallback_bbox)
    top = clusters[0] if clusters else None
    if top is not None and fallback_idx == 0:
        second_votes = clusters[1]["votes"] if len(clusters) >= 2 else 0
        margin = top["votes"] - second_votes
        if (
            top["votes"] >= EARLY_FALLBACK_MIN_VOTES
            and margin >= EARLY_FALLBACK_MIN_MARGIN
            and top["search_cross_prompt"]
            and top["search_scale_support"] >= EARLY_FALLBACK_MIN_SEARCH_SCALES
        ):
            return {
                "bbox": list(fallback_bbox),
                "status": "success",
                "route": "early_reconfirm_fallback",
                "conflict_kind": conflict_kind,
                "search_success": search_success,
                "attempts": attempts,
                "clusters": compact_clusters(clusters),
                "final_vs_anchor1_iou": bbox_iou(fallback_bbox, anchor1),
                "final_vs_anchor2_iou": bbox_iou(fallback_bbox, anchor2),
            }

    # Stage 2: wider A/D multi-scale search.
    add("A", 704, "search_A_704")
    add("D", 704, "search_D_704")
    add("A", 1080, "search_A_1080")
    add("D", 1080, "search_D_1080")

    if search_success < REFINE_MIN_SEARCH_SUCCESS:
        return {
            "bbox": list(fallback_bbox),
            "status": "success",
            "route": "too_few_search_success_keep_fallback",
            "conflict_kind": conflict_kind,
            "search_success": search_success,
            "attempts": attempts,
            "clusters": compact_clusters(cluster_observations(observations)),
        }

    clusters = cluster_observations(observations)
    significant = significant_clusters(clusters)
    compact = compact_clusters(clusters)

    # 1) Explicit independent evidence first.
    ir_arr, depth_arr = load_aux_modalities(item, image_root)
    aux_box, aux_meta = choose_independent_aux_candidate(
        significant,
        item["query"],
        ir_arr,
        depth_arr,
        anchor1,
        anchor2,
    )
    if aux_box is not None:
        return {
            "bbox": aux_box,
            "status": "success",
            "route": aux_meta.get("route", "aux"),
            "conflict_kind": conflict_kind,
            "search_success": search_success,
            "attempts": attempts,
            "clusters": compact,
            "aux": aux_meta,
            "final_vs_fallback_iou": bbox_iou(aux_box, fallback_bbox),
            "final_vs_anchor1_iou": bbox_iou(aux_box, anchor1),
            "final_vs_anchor2_iou": bbox_iou(aux_box, anchor2),
        }

    # 2) Strong RGB consensus can directly change ordinary semantic conflicts,
    #    but only when it is cross-prompt + cross-scale + internally tight.
    strong_box, strong_meta = strong_rgb_consensus(clusters)
    if strong_box is not None:
        # If strong consensus points to the same target as fallback, preserve the historical box
        # instead of changing boundaries for no ACC@0.5 benefit.
        if bbox_iou(strong_box, fallback_bbox) >= AD_AGREE_IOU:
            chosen = list(fallback_bbox)
            route = "strong_rgb_reconfirms_fallback"
        else:
            chosen = strong_box
            route = "strong_cross_prompt_consensus"
        return {
            "bbox": chosen,
            "status": "success",
            "route": route,
            "conflict_kind": conflict_kind,
            "search_success": search_success,
            "attempts": attempts,
            "clusters": compact,
            "aux": aux_meta,
            "strong_rgb": strong_meta,
            "final_vs_fallback_iou": bbox_iou(chosen, fallback_bbox),
            "final_vs_anchor1_iou": bbox_iou(chosen, anchor1),
            "final_vs_anchor2_iou": bbox_iou(chosen, anchor2),
        }

    # 3) Medium/weak RGB evidence -> candidate-level verifier, OBSERVE ONLY in V6.
    #    Verifier is still executed so the exact same inference run can later produce a clean
    #    ablation variant without calling the model again. It never changes the safe bbox here.
    verify_boxes = [list(c["rep"]) for c in significant]
    verifier_idx, verifier_meta = verify_candidates(
        client,
        image,
        item["query"],
        verify_boxes,
        siblings,
    )
    verifier_selected_bbox = (
        list(verify_boxes[verifier_idx])
        if verifier_idx is not None and 0 <= verifier_idx < len(verify_boxes)
        else None
    )
    verifier_would_change_fallback = (
        verifier_selected_bbox is not None
        and bbox_iou(verifier_selected_bbox, fallback_bbox) < AD_AGREE_IOU
    )

    # 4) No strong independent evidence: preserve the known fallback.
    return {
        "bbox": list(fallback_bbox),
        "status": "success",
        "route": "keep_fallback_inconclusive",
        "conflict_kind": conflict_kind,
        "search_success": search_success,
        "attempts": attempts,
        "clusters": compact,
        "aux": aux_meta,
        "strong_rgb": strong_meta,
        "verifier": verifier_meta,
        "verifier_selected_idx": verifier_idx,
        "verifier_selected_bbox": verifier_selected_bbox,
        "verifier_used_for_override": False,
        "verifier_would_change_fallback": verifier_would_change_fallback,
        "final_vs_fallback_iou": 1.0,
        "final_vs_anchor1_iou": bbox_iou(fallback_bbox, anchor1),
        "final_vs_anchor2_iou": bbox_iou(fallback_bbox, anchor2),
    }


def build_conflict_jobs(
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    jobs: Dict[str, Dict[str, Any]] = {}
    scene_verify = state["single_scene_verify"]

    for key in queries:
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))

        if a is not None and d is not None:
            if bbox_iou(a, d) < AD_AGREE_IOU:
                jobs[key] = {
                    "anchor1": a,
                    "anchor2": d,
                    "fallback_bbox": d,
                    "conflict_kind": "a_fast_vs_d_fast",
                    "anchor1_source": "a_fast",
                    "anchor2_source": "d_fast",
                }
            continue

        if (a is None) == (d is None):
            continue
        scene = success_bbox(scene_verify.get(key))
        if scene is None:
            continue

        fast_bbox = a if a is not None else d
        fast_source = "a_fast" if a is not None else "d_fast"
        if fast_bbox is not None and bbox_iou(fast_bbox, scene) < AD_AGREE_IOU:
            jobs[key] = {
                "anchor1": fast_bbox,
                "anchor2": scene,
                "fallback_bbox": fast_bbox,
                "conflict_kind": f"{fast_source}_vs_a_scene",
                "anchor1_source": fast_source,
                "anchor2_source": "a_scene_verify",
            }

    return jobs


def conflict_keys(queries: Dict[str, dict], state: Dict[str, Any]) -> List[str]:
    return list(build_conflict_jobs(queries, state).keys())


def run_conflict_refinement(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
) -> None:
    jobs = build_conflict_jobs(queries, state)
    targets = list(jobs)
    records = state["conflict_refine"]
    scene_groups = build_scene_groups(queries)
    pending = [k for k in targets if success_bbox(records.get(k)) is None]
    print(
        f"\n[conflict_refine] targets={len(targets)} "
        f"done={len(targets)-len(pending)} pending={len(pending)}"
    )
    if not pending:
        return

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for key in pending:
            job = jobs[key]
            futures[
                executor.submit(
                    refine_conflict_one,
                    client,
                    key,
                    queries[key],
                    image_root,
                    job["anchor1"],
                    job["anchor2"],
                    job["fallback_bbox"],
                    job["conflict_kind"],
                    job["anchor1_source"],
                    job["anchor2_source"],
                    scene_groups.get(queries[key]["visible"], []),
                )
            ] = key

        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            job = jobs[key]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": job["fallback_bbox"],
                    "status": "worker_error_keep_fallback",
                    "route": "conflict_refine_worker_error_keep_fallback",
                    "conflict_kind": job["conflict_kind"],
                    "error": f"{type(e).__name__}:{e}",
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= 5:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            print(
                f"  refine {completed}/{len(pending)} {key} "
                f"kind={job['conflict_kind']} route={rec.get('route')} "
                f"search={rec.get('search_success')}"
            )

    atomic_write_json(state_path, state)

# =============================================================================
# 10. DOUBLE-FAIL SCENE RESCUE
# =============================================================================

def build_scene_groups(queries: Dict[str, dict]) -> Dict[str, List[Tuple[str, str]]]:
    groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for key, item in queries.items():
        groups[item["visible"]].append((key, item["query"]))
    return dict(groups)


def request_rescue_prompt(
    client: OpenAI,
    image_b64: str,
    width: int,
    height: int,
    prompt: str,
    max_tokens: int,
) -> Tuple[Optional[List[float]], str, bool]:
    last_status = "unknown_error"
    received = False
    for attempt in range(RESCUE_RETRY_TIMES):
        try:
            response = create_completion(
                client, image_b64, prompt, max_tokens, temperature=TEMPERATURE
            )
            received = True
            content = response.choices[0].message.content or ""
            bbox, err = parse_bbox(content, width, height, scene_parser=True)
            if bbox is not None:
                return bbox, "success", True
            last_status = f"parse_error:{err};raw={content[:180]!r}"
        except Exception as e:
            last_status = f"api_error:{type(e).__name__}:{e}"
        if attempt + 1 < RESCUE_RETRY_TIMES:
            time.sleep(RESCUE_RETRY_BASE_SLEEP * (2 ** attempt) + random.uniform(0.0, 0.7))
    return None, last_status, received


def single_side_keys(queries: Dict[str, dict], state: Dict[str, Any]) -> List[str]:
    out = []
    for key in queries:
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))
        if (a is None) != (d is None):
            out.append(key)
    return out


def run_single_side_scene_verify(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
) -> None:
    """A-only / D-only：只额外跑 A Scene 作为第二证据；不跑 plain fallback。"""
    targets = single_side_keys(queries, state)
    records = state["single_scene_verify"]
    scene_groups = build_scene_groups(queries)
    pending = [k for k in targets if k not in records]

    print(
        f"\n[single_scene_verify] targets={len(targets)} "
        f"done={len(targets)-len(pending)} pending={len(pending)}"
    )
    if not pending:
        return

    def verify_one(key: str) -> Dict[str, Any]:
        item = queries[key]
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))
        fast_bbox = a if a is not None else d
        fast_source = "a_fast" if a is not None else "d_fast"
        assert fast_bbox is not None

        try:
            image = load_rgb(resolve_image_path(image_root, item["visible"]))
        except Exception as e:
            return {
                "bbox": None,
                "status": f"image_error:{type(e).__name__}:{e}",
                "fast_source": fast_source,
                "fast_bbox": fast_bbox,
                "source": "a_scene_verify",
            }

        scene_prompt, context_count = build_a_scene_prompt(
            key,
            item["query"],
            scene_groups.get(item["visible"], [(key, item["query"])]),
        )
        # 没有 sibling 时，Scene 会退化成 A FAST；这里不重复制造一条相同证据。
        if context_count <= 0:
            return {
                "bbox": None,
                "status": "no_scene_context_skip",
                "fast_source": fast_source,
                "fast_bbox": fast_bbox,
                "source": "a_scene_verify",
                "context_count": 0,
            }

        width, height = image.size
        bbox, status, _ = request_rescue_prompt(
            client,
            image_to_b64(image),
            width,
            height,
            scene_prompt,
            RESCUE_TOKEN_BUDGETS[0],
        )
        rec: Dict[str, Any] = {
            "bbox": bbox,
            "status": status if bbox is None else "success",
            "fast_source": fast_source,
            "fast_bbox": fast_bbox,
            "source": "a_scene_verify",
            "context_count": context_count,
        }
        if bbox is not None:
            rec["fast_scene_iou"] = bbox_iou(fast_bbox, bbox)
            rec["relation"] = (
                "agree" if rec["fast_scene_iou"] >= AD_AGREE_IOU else "conflict"
            )
        return rec

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(verify_one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": f"worker_error:{type(e).__name__}:{e}",
                    "source": "a_scene_verify",
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 100 == 0:
                print(
                    f"  single_scene {completed}/{len(pending)} {key} "
                    f"status={rec.get('status')} relation={rec.get('relation')}"
                )

    atomic_write_json(state_path, state)


def rescue_one_budget(
    client: OpenAI,
    key: str,
    item: dict,
    image_root: Path,
    scene_groups: Dict[str, List[Tuple[str, str]]],
    max_tokens: int,
) -> Tuple[str, Optional[List[float]], str, str]:
    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return "transient_failure", None, "none", f"image_error:{type(e).__name__}:{e}"

    width, height = image.size
    image_b64 = image_to_b64(image)
    scene_prompt, context_count = build_a_scene_prompt(
        key,
        item["query"],
        scene_groups.get(item["visible"], [(key, item["query"])]),
    )
    bbox, scene_status, scene_received = request_rescue_prompt(
        client, image_b64, width, height, scene_prompt, max_tokens
    )
    if bbox is not None:
        return "success", bbox, "a_scene", "success"

    plain_status = "not_used"
    plain_received = False
    if context_count > 0:
        bbox, plain_status, plain_received = request_rescue_prompt(
            client,
            image_b64,
            width,
            height,
            build_a_plain_fallback_prompt(item["query"]),
            max_tokens,
        )
        if bbox is not None:
            return "success", bbox, "a_plain_fallback", "success"

    detail = f"scene=({scene_status});plain=({plain_status})"
    if not scene_received and not plain_received:
        return "transient_failure", None, "none", detail
    return "terminal_failure", None, "none", detail


def double_fail_keys(queries: Dict[str, dict], state: Dict[str, Any]) -> List[str]:
    return [
        key for key in queries
        if success_bbox(state["a_fast"].get(key)) is None
        and success_bbox(state["d_fast"].get(key)) is None
    ]


def run_a_rescue_for_double_fail(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
) -> None:
    targets = double_fail_keys(queries, state)
    scene_groups = build_scene_groups(queries)
    rescue = state["a_rescue"]
    exhausted = state["a_exhausted_budgets"]

    print(f"\n[a_rescue] A/D double-fail={len(targets)}, rescued={sum(success_bbox(rescue.get(k)) is not None for k in targets)}")

    for budget in RESCUE_TOKEN_BUDGETS:
        pending = [
            key for key in targets
            if success_bbox(rescue.get(key)) is None
            and all(lower in exhausted.get(key, []) for lower in RESCUE_TOKEN_BUDGETS if lower < budget)
            and budget not in exhausted.get(key, [])
        ]
        if not pending:
            continue
        print(f"  rescue max_tokens={budget} pending={len(pending)}")

        lock = threading.Lock()
        unsaved = 0
        completed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    rescue_one_budget,
                    client,
                    key,
                    queries[key],
                    image_root,
                    scene_groups,
                    budget,
                ): key
                for key in pending
            }
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                try:
                    status, bbox, source, detail = future.result()
                except Exception as e:
                    status, bbox, source, detail = (
                        "transient_failure", None, "none", f"worker_error:{type(e).__name__}:{e}"
                    )
                with lock:
                    if status == "success":
                        rescue[key] = {
                            "bbox": bbox,
                            "status": "success",
                            "source": source,
                            "max_tokens": budget,
                        }
                    elif status == "terminal_failure":
                        used = exhausted.setdefault(key, [])
                        if budget not in used:
                            used.append(budget)
                            used.sort()
                    completed += 1
                    unsaved += 1
                    if unsaved >= CHECKPOINT_EVERY:
                        atomic_write_json(state_path, state)
                        unsaved = 0
                if status == "success" or completed % 25 == 0:
                    print(f"    {completed}/{len(pending)} {key} {status} {source}")

        atomic_write_json(state_path, state)


# =============================================================================
# 11. FINAL ROUTER / OUTPUT
# =============================================================================

def clean_submission_entry(item: dict, bbox: List[float]) -> Dict[str, Any]:
    return {
        "visible": item["visible"],
        "infrared": item["infrared"],
        "depth": item["depth"],
        "query": item["query"],
        "bbox": bbox,
    }


def build_final_submission(
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> Tuple[Dict[str, dict], Dict[str, Any]]:
    final: Dict[str, dict] = {}
    unresolved = []
    route_counts = Counter()
    ad_iou_values = []

    for key, item in queries.items():
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))
        chosen = None
        route = None

        if a is not None and d is not None:
            iou = bbox_iou(a, d)
            ad_iou_values.append(iou)
            if iou >= AD_AGREE_IOU:
                chosen = d
                route = "ad_agree_use_d"
            else:
                refined = state["conflict_refine"].get(key)
                chosen = success_bbox(refined)
                if chosen is None:
                    chosen = d
                    route = "ad_conflict_no_refine_keep_d"
                else:
                    route = "ad_conflict_" + str(refined.get("route", "refined"))

        elif a is not None or d is not None:
            fast_bbox = a if a is not None else d
            fast_source = "a" if a is not None else "d"
            scene_rec = state["single_scene_verify"].get(key)
            scene_bbox = success_bbox(scene_rec)

            if scene_bbox is None:
                chosen = fast_bbox
                route = f"{fast_source}_only_scene_unavailable_keep_{fast_source}"
            else:
                siou = bbox_iou(fast_bbox, scene_bbox)
                if siou >= AD_AGREE_IOU:
                    chosen = fast_bbox
                    route = f"{fast_source}_only_scene_agree_keep_{fast_source}"
                else:
                    refined = state["conflict_refine"].get(key)
                    chosen = success_bbox(refined)
                    if chosen is None:
                        chosen = fast_bbox
                        route = f"{fast_source}_only_scene_conflict_no_refine_keep_{fast_source}"
                    else:
                        route = (
                            f"{fast_source}_only_scene_conflict_"
                            + str(refined.get("route", "refined"))
                        )

        else:
            chosen = success_bbox(state["a_rescue"].get(key))
            if chosen is not None:
                rec = state["a_rescue"].get(key, {})
                route = "double_fail_" + str(rec.get("source", "a_rescue"))
            else:
                unresolved.append(key)
                continue

        if not valid_bbox(chosen):
            unresolved.append(key)
            continue
        final[key] = clean_submission_entry(item, chosen)
        route_counts[route] += 1

    single_keys = single_side_keys(queries, state)
    single_scene_success = 0
    single_scene_conflict = 0
    single_scene_agree = 0
    for key in single_keys:
        rec = state["single_scene_verify"].get(key)
        scene = success_bbox(rec)
        if scene is None:
            continue
        single_scene_success += 1
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))
        fast = a if a is not None else d
        if fast is not None and bbox_iou(fast, scene) >= AD_AGREE_IOU:
            single_scene_agree += 1
        else:
            single_scene_conflict += 1

    refine_route_counts = Counter()
    refine_changed_from_fallback = 0
    jobs = build_conflict_jobs(queries, state)
    for key, job in jobs.items():
        rec = state["conflict_refine"].get(key)
        if not isinstance(rec, dict):
            continue
        refine_route_counts[str(rec.get("route", "missing_route"))] += 1
        rb = success_bbox(rec)
        if rb is not None and bbox_iou(rb, job["fallback_bbox"]) < 0.999:
            refine_changed_from_fallback += 1

    summary = {
        "pipeline_id": PIPELINE_ID,
        "query_count": len(queries),
        "written": len(final),
        "unresolved_count": len(unresolved),
        "unresolved_keys": unresolved,
        "route_counts": dict(route_counts),
        "ad_agree_iou": AD_AGREE_IOU,
        "ad_both_success_count": len(ad_iou_values),
        "ad_conflict_count": sum(v < AD_AGREE_IOU for v in ad_iou_values),
        "ad_agree_count": sum(v >= AD_AGREE_IOU for v in ad_iou_values),
        "single_side_count": len(single_keys),
        "single_scene_success_count": single_scene_success,
        "single_scene_agree_count": single_scene_agree,
        "single_scene_conflict_count": single_scene_conflict,
        "total_refine_targets": len(build_conflict_jobs(queries, state)),
        "refine_route_counts": dict(refine_route_counts),
        "refine_changed_from_fallback_count": refine_changed_from_fallback,
        "double_fail_count": len(double_fail_keys(queries, state)),
    }
    return final, summary


def build_verifier_variant(
    safe_final: Dict[str, dict],
    state: Dict[str, Any],
) -> Tuple[Dict[str, dict], Dict[str, int]]:
    """
    Build the V6 verifier ablation from the SAME checkpoint, with no model calls.

    To keep the ablation focused on target selection rather than harmless boundary jitter,
    only verifier choices that would change target (IoU < AD_AGREE_IOU vs fallback) override.
    Same-target verifier selections preserve the safe historical bbox.
    """
    out = {key: dict(value) for key, value in safe_final.items()}
    stats = {
        "verifier_got_consensus": 0,
        "verifier_would_keep_same_target": 0,
        "verifier_would_change_target": 0,
        "verifier_variant_actual_overrides": 0,
    }

    for key, rec in state.get("conflict_refine", {}).items():
        if not isinstance(rec, dict):
            continue
        sel = rec.get("verifier_selected_bbox")
        if sel is None or not valid_bbox(sel):
            continue

        stats["verifier_got_consensus"] += 1
        would_change = bool(rec.get("verifier_would_change_fallback", False))
        if would_change:
            stats["verifier_would_change_target"] += 1
        else:
            stats["verifier_would_keep_same_target"] += 1
            continue

        if key in out:
            out[key]["bbox"] = list(sel)
            stats["verifier_variant_actual_overrides"] += 1

    return out, stats



# =============================================================================
# 12. V7 INCREMENTAL SCENE-ONLY FALLBACK REPAIR
# =============================================================================

def load_v7_scene_state(
    path: Path,
    queries_sha256: str,
    query_count: int,
    source_state_sha256: str,
) -> Dict[str, Any]:
    if not path.exists():
        return {
            "pipeline_id": V7_PIPELINE_ID,
            "scene_logic_version": V7_SCENE_LOGIC_VERSION,
            "queries_sha256": queries_sha256,
            "query_count": query_count,
            "source_state_sha256": source_state_sha256,
            "scene_repairs": {},
        }
    state = read_json(path)
    if not isinstance(state, dict):
        raise ValueError(f"V7 Scene checkpoint不是JSON对象：{path}")
    if state.get("pipeline_id") != V7_PIPELINE_ID:
        raise ValueError("--v7-state 来自不同脚本，请换新的文件名。")
    if state.get("scene_logic_version") != V7_SCENE_LOGIC_VERSION:
        raise ValueError("--v7-state Scene逻辑版本不匹配，请换新的文件名。")
    if state.get("queries_sha256") != queries_sha256 or state.get("query_count") != query_count:
        raise ValueError("--v7-state 与当前 queries.json 不匹配。")
    if state.get("source_state_sha256") != source_state_sha256:
        raise ValueError(
            "原 V6 checkpoint 在 V7 开始后发生了变化。为避免把新Scene结果套到另一份V6状态，"
            "请使用新的 --v7-state 文件名。"
        )
    if not isinstance(state.get("scene_repairs"), dict):
        state["scene_repairs"] = {}
    return state


def build_v7_scene_targets(
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    A/D都成功时完全不动。其余 A-only、D-only、double-fail 只有在相关性规则
    判断 Scene context 确实提供新增信息时才进入 Scene；否则保持 V6。

    记录 already_scene_max_tokens，V7 只跑更高 budget，绝不重复 V6 已经跑过的 Scene budget。
    """
    targets: Dict[str, Dict[str, Any]] = {}
    for key, item in queries.items():
        a = success_bbox(state["a_fast"].get(key))
        d = success_bbox(state["d_fast"].get(key))

        # A/D都成功：无条件保持V6，不允许Scene接管。
        if a is not None and d is not None:
            continue

        relevance = scene_relevance_reason(key, queries)
        if relevance is None:
            continue

        if a is not None or d is not None:
            scene_rec = state["single_scene_verify"].get(key)
            if success_bbox(scene_rec) is None:
                side = "a" if a is not None else "d"
                original_bbox = a if a is not None else d
                targets[key] = {
                    "reason": f"{side}_only_{relevance}",
                    "original_bbox": list(original_bbox),
                    "already_scene_max_tokens": RESCUE_TOKEN_BUDGETS[0],  # V6 single-side Scene只跑512
                    "previous_scene_status": (scene_rec or {}).get("status") if isinstance(scene_rec, dict) else "missing",
                }
            continue

        # A/D都失败：V6若已经由a_scene成功，底座本来就是Scene，无需再预测。
        # 仅对plain fallback且命中相关性规则的样本追加更高budget Scene。
        rescue_rec = state["a_rescue"].get(key)
        rescue_bbox = success_bbox(rescue_rec)
        if rescue_bbox is None or not isinstance(rescue_rec, dict):
            continue
        if rescue_rec.get("source") != "a_plain_fallback":
            continue
        budget = rescue_rec.get("max_tokens")
        try:
            budget = int(budget)
        except Exception:
            budget = RESCUE_TOKEN_BUDGETS[0]
        targets[key] = {
            "reason": f"double_fail_{relevance}",
            "original_bbox": list(rescue_bbox),
            "already_scene_max_tokens": budget,
            "previous_scene_status": "scene_failed_before_plain_success",
        }
    return targets


def v7_scene_terminal(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    return rec.get("status") in {
        "success",
        "failed_all_new_budgets",
        "no_scene_context_skip",
    }


def run_v7_scene_only_repairs(
    queries: Dict[str, dict],
    base_state: Dict[str, Any],
    v7_state: Dict[str, Any],
    v7_state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    limit: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    targets = build_v7_scene_targets(queries, base_state)
    records = v7_state["scene_repairs"]
    scene_groups = build_scene_groups(queries)

    pending = [k for k in targets if not v7_scene_terminal(records.get(k))]
    if limit is not None:
        pending = pending[: max(0, int(limit))]

    reason_counts = Counter(v["reason"] for v in targets.values())
    print("\n[V7 scene-only incremental repair]")
    print(f"  targets total : {len(targets)}")
    for reason, n in sorted(reason_counts.items()):
        print(f"  {reason:32s}: {n}")
    print(f"  already done  : {sum(v7_scene_terminal(records.get(k)) for k in targets)}")
    print(f"  pending now   : {len(pending)}")

    if not pending:
        return targets

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]
        target_meta = targets[key]
        original_bbox = target_meta["original_bbox"]
        already_max = int(target_meta["already_scene_max_tokens"])

        scene_prompt, context_count = build_a_scene_prompt(
            key,
            item["query"],
            scene_groups.get(item["visible"], [(key, item["query"])]),
        )
        if context_count <= 0:
            return {
                "bbox": None,
                "status": "no_scene_context_skip",
                "source": "v7_scene_only",
                "reason": target_meta["reason"],
                "original_bbox": original_bbox,
                "already_scene_max_tokens": already_max,
                "context_count": 0,
                "budget_results": [],
            }

        try:
            image = load_rgb(resolve_image_path(image_root, item["visible"]))
        except Exception as e:
            # image_error 不做 terminal，重新运行脚本时允许再次尝试。
            return {
                "bbox": None,
                "status": f"image_error:{type(e).__name__}:{e}",
                "source": "v7_scene_only",
                "reason": target_meta["reason"],
                "original_bbox": original_bbox,
                "already_scene_max_tokens": already_max,
                "context_count": context_count,
                "budget_results": [],
            }

        width, height = image.size
        image_b64 = image_to_b64(image)
        new_budgets = [b for b in RESCUE_TOKEN_BUDGETS if b > already_max]
        budget_results: List[Dict[str, Any]] = []

        for budget in new_budgets:
            bbox, status, received = request_rescue_prompt(
                client,
                image_b64,
                width,
                height,
                scene_prompt,
                budget,
            )
            budget_results.append({
                "max_tokens": budget,
                "status": status,
                "received_response": bool(received),
            })
            if bbox is not None:
                return {
                    "bbox": bbox,
                    "status": "success",
                    "source": "v7_scene_only",
                    "reason": target_meta["reason"],
                    "original_bbox": original_bbox,
                    "already_scene_max_tokens": already_max,
                    "success_max_tokens": budget,
                    "context_count": context_count,
                    "budget_results": budget_results,
                    "scene_vs_original_iou": bbox_iou(original_bbox, bbox),
                    "changes_target_vs_original": bbox_iou(original_bbox, bbox) < AD_AGREE_IOU,
                }

        return {
            "bbox": None,
            "status": "failed_all_new_budgets",
            "source": "v7_scene_only",
            "reason": target_meta["reason"],
            "original_bbox": original_bbox,
            "already_scene_max_tokens": already_max,
            "context_count": context_count,
            "budget_results": budget_results,
        }

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": f"worker_error:{type(e).__name__}:{e}",
                    "source": "v7_scene_only",
                    "reason": targets[key]["reason"],
                    "original_bbox": targets[key]["original_bbox"],
                    "already_scene_max_tokens": targets[key]["already_scene_max_tokens"],
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(v7_state_path, v7_state)
                    unsaved = 0
            if rec.get("status") == "success" or completed % 20 == 0:
                print(
                    f"  {completed}/{len(pending)} {key} "
                    f"{rec.get('reason')} status={rec.get('status')} "
                    f"budget={rec.get('success_max_tokens')}"
                )

    atomic_write_json(v7_state_path, v7_state)
    return targets


def scene_collides_with_different_ordinal(
    key: str,
    scene_bbox: List[float],
    queries: Dict[str, dict],
    reference_submission: Dict[str, dict],
) -> bool:
    """Scene 不得与同系列、不同序号 sibling 的已有框高度重合。"""
    query = str(queries[key].get("query", ""))
    if not ORDINAL_RE.search(query):
        return False
    target_norm = normalize_ordinal_query(query)
    target_ordinals = {m.group(0).lower() for m in ORDINAL_RE.finditer(query)}
    for sibling_key, sibling in _same_image_siblings(key, queries):
        sibling_query = str(sibling.get("query", ""))
        if not ORDINAL_RE.search(sibling_query):
            continue
        sibling_ordinals = {m.group(0).lower() for m in ORDINAL_RE.finditer(sibling_query)}
        if sibling_ordinals == target_ordinals:
            continue
        similarity = difflib.SequenceMatcher(
            None, target_norm, normalize_ordinal_query(sibling_query)
        ).ratio()
        sibling_entry = reference_submission.get(sibling_key)
        if similarity >= 0.85 and isinstance(sibling_entry, dict):
            sibling_bbox = sibling_entry.get("bbox")
            if valid_bbox(sibling_bbox) and bbox_iou(scene_bbox, sibling_bbox) >= 0.70:
                return True
    return False


def build_v7_scene_submission(
    queries: Dict[str, dict],
    base_state: Dict[str, Any],
    v7_state: Dict[str, Any],
    allowed_reasons: Optional[set] = None,
) -> Tuple[Dict[str, dict], Dict[str, Any]]:
    # 先完全复现 V6-safe；V7 只在目标 fallback key 上应用新增 Scene 成功框。
    base_final, base_summary = build_final_submission(queries, base_state)
    if base_summary.get("unresolved_count"):
        raise RuntimeError(
            f"原 V6 checkpoint 仍有 {base_summary['unresolved_count']} 个 unresolved，"
            "请先使用完整 V6 checkpoint。"
        )

    out = {k: dict(v) for k, v in base_final.items()}
    targets = build_v7_scene_targets(queries, base_state)
    records = v7_state.get("scene_repairs", {})

    success = 0
    target_changes = 0
    same_target_reboxes = 0
    kept_v6 = 0
    no_context = 0
    failed = 0
    pending = 0
    reason_success = Counter()
    success_budget_counts = Counter()

    for key, meta in targets.items():
        rec = records.get(key)
        if not isinstance(rec, dict):
            pending += 1
            kept_v6 += 1
            continue
        status = rec.get("status")
        if status == "no_scene_context_skip":
            no_context += 1
            kept_v6 += 1
            continue
        bbox = success_bbox(rec)
        if bbox is None:
            if status == "failed_all_new_budgets":
                failed += 1
            else:
                pending += 1
            kept_v6 += 1
            continue

        old_bbox = out[key]["bbox"]
        iou = bbox_iou(old_bbox, bbox)
        out[key]["bbox"] = list(bbox)
        success += 1
        reason_success[meta["reason"]] += 1
        success_budget_counts[str(rec.get("success_max_tokens"))] += 1
        if iou < AD_AGREE_IOU:
            target_changes += 1
        else:
            same_target_reboxes += 1

    # 除A/D都成功外：命中相关性规则且通过安全门才使用Scene；否则恢复第一次V6最终框。
    nonboth_total = 0
    nonboth_rule_matched = 0
    nonboth_scene_used = 0
    nonboth_kept_v6 = 0
    nonboth_same_target_rejected = 0
    nonboth_collision_rejected = 0
    nonboth_reason_counts = Counter()
    nonboth_route_counts = Counter()
    for key in queries:
        a = success_bbox(base_state["a_fast"].get(key))
        d = success_bbox(base_state["d_fast"].get(key))
        if a is not None and d is not None:
            continue
        nonboth_total += 1
        route = "a_only" if a is not None else ("d_only" if d is not None else "double_fail")
        nonboth_route_counts[route] += 1
        base_bbox = list(base_final[key]["bbox"])
        relevance = scene_relevance_reason(key, queries)
        if relevance is not None and allowed_reasons is not None and relevance not in allowed_reasons:
            relevance = None
        if relevance is not None:
            nonboth_rule_matched += 1
            nonboth_reason_counts[f"{route}:{relevance}"] += 1
            new_scene = success_bbox(records.get(key))
            if route == "double_fail":
                rescue_rec = base_state["a_rescue"].get(key)
                old_scene = (
                    success_bbox(rescue_rec)
                    if isinstance(rescue_rec, dict) and rescue_rec.get("source") == "a_scene"
                    else None
                )
            else:
                old_scene = success_bbox(base_state["single_scene_verify"].get(key))
            scene = new_scene if new_scene is not None else old_scene
            if scene is not None:
                # 同一目标的大小框变化对 ACC@0.5 几乎没有收益，继续使用V6。
                if bbox_iou(base_bbox, scene) >= AD_AGREE_IOU:
                    nonboth_same_target_rejected += 1
                    out[key]["bbox"] = base_bbox
                    nonboth_kept_v6 += 1
                    continue
                # 不允许 Scene 抢占另一个明确序号 sibling 的实例。
                if scene_collides_with_different_ordinal(
                    key, scene, queries, base_final
                ):
                    nonboth_collision_rejected += 1
                    out[key]["bbox"] = base_bbox
                    nonboth_kept_v6 += 1
                    continue
                out[key]["bbox"] = list(scene)
                nonboth_scene_used += 1
                continue
        out[key]["bbox"] = base_bbox
        nonboth_kept_v6 += 1

    summary = {
        "pipeline_id": V7_PIPELINE_ID,
        "scene_logic_version": V7_SCENE_LOGIC_VERSION,
        "allowed_reasons": sorted(allowed_reasons) if allowed_reasons is not None else "all",
        "query_count": len(queries),
        "written": len(out),
        "base_v6_unresolved_count": base_summary.get("unresolved_count", 0),
        "target_count": len(targets),
        "target_reason_counts": dict(Counter(v["reason"] for v in targets.values())),
        "scene_success_count": success,
        "scene_success_by_reason": dict(reason_success),
        "scene_success_budget_counts": dict(success_budget_counts),
        "scene_target_change_count": target_changes,
        "scene_same_target_rebox_count": same_target_reboxes,
        "kept_v6_count": kept_v6,
        "no_scene_context_count": no_context,
        "failed_all_new_budgets_count": failed,
        "pending_or_transient_count": pending,
        "base_v6_route_counts": base_summary.get("route_counts", {}),
        "nonboth_filter": {
            "total": nonboth_total,
            "route_counts": dict(nonboth_route_counts),
            "rule_matched": nonboth_rule_matched,
            "matched_by_route_and_reason": dict(nonboth_reason_counts),
            "scene_used": nonboth_scene_used,
            "kept_v6": nonboth_kept_v6,
            "same_target_rejected": nonboth_same_target_rejected,
            "ordinal_collision_rejected": nonboth_collision_rejected,
        },
    }
    return out, summary


# =============================================================================
# 12. CLI / MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "V7非双成功Scene相关性路由：除A/D都成功外，仅同主体部件、同系列序号或明确参照物覆盖允许Scene，"
            "其他全部保留第一次V6最终框；可从空断点完整运行，也可从任意阶段断点续跑。"
        )
    )
    p.add_argument("--queries", default=DEFAULT_QUERIES)
    p.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    p.add_argument("--state", default=DEFAULT_STATE, help="V6主断点；不存在时自动创建并从头运行")
    p.add_argument("--v7-state", default=DEFAULT_V7_STATE, help="V7新增Scene预测的独立断点文件")
    p.add_argument("--baseline-output", default=DEFAULT_BASELINE_OUTPUT, help="纯V6基线提交")
    p.add_argument("--part-output", default=DEFAULT_PART_OUTPUT, help="只启用同主体部件规则")
    p.add_argument("--part-ordinal-output", default=DEFAULT_PART_ORDINAL_OUTPUT, help="启用部件+同系列序号规则")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="启用全部三类规则")
    p.add_argument("--summary", default=DEFAULT_SUMMARY)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--refine-workers", type=int, default=REFINE_WORKERS)
    p.add_argument("--limit", type=int, default=None, help="连通测试：A/D各最多处理前N个pending后退出")
    p.add_argument("--dry-run", action="store_true", help="V6已完整时只统计规则目标，不发模型请求")
    return p.parse_args()


def legacy_main_unused() -> None:
    args = parse_args()
    queries_path = Path(args.queries)
    image_root = Path(args.image_root)
    state_path = Path(args.state)
    v7_state_path = Path(args.v7_state)
    baseline_output_path = Path(args.baseline_output)
    part_output_path = Path(args.part_output)
    part_ordinal_output_path = Path(args.part_ordinal_output)
    output_path = Path(args.output)
    summary_path = Path(args.summary)

    queries = read_json(queries_path)
    if not isinstance(queries, dict) or not queries:
        raise ValueError("queries.json 必须是非空 dict")
    required = {"visible", "infrared", "depth", "query"}
    bad = [
        k for k, v in queries.items()
        if not isinstance(v, dict) or not required.issubset(v)
    ]
    if bad:
        raise ValueError(f"queries字段不完整：{bad[:10]}")
    qhash = sha256_file(queries_path)
    base_state = load_state(state_path, qhash, len(queries))
    clean_state_keys(base_state, queries)
    atomic_write_json(state_path, base_state)

    v6_complete_before = (
        len(base_state.get("a_fast", {})) == len(queries)
        and len(base_state.get("d_fast", {})) == len(queries)
        and not build_final_submission(queries, base_state)[1].get("unresolved_count")
    )

    if args.dry_run and not v6_complete_before:
        raise RuntimeError("--dry-run 不发请求，因此需要已经完整的V6 checkpoint。")

    if not args.dry_run:
        if OpenAI is None:
            raise RuntimeError("未安装 openai Python SDK；请在原V6服务器环境运行。")
        client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL, timeout=API_TIMEOUT)

        print("=" * 92)
        print("FULL V6 -> V7 NON-BOTH-SUCCESS SCENE RELEVANCE")
        print(f"queries={len(queries)} model={MODEL_NAME}")
        print(f"V6 state={state_path.resolve()}")
        print("=" * 92)

        # 完整V6顺序；各函数都读取断点，只处理pending，不会重跑已完成项。
        run_fast_phase(
            "d_fast", build_d_fast_prompt, queries, base_state, state_path,
            image_root, client, args.workers, args.limit,
        )
        run_fast_phase(
            "a_fast", build_a_fast_prompt, queries, base_state, state_path,
            image_root, client, args.workers, args.limit,
        )
        if args.limit is not None:
            print("连通测试完成；去掉 --limit 后用同一断点继续即可。")
            return

        run_single_side_scene_verify(
            queries, base_state, state_path, image_root, client, args.workers
        )
        run_conflict_refinement(
            queries, base_state, state_path, image_root, client, args.refine_workers
        )
        run_a_rescue_for_double_fail(
            queries, base_state, state_path, image_root, client, args.workers
        )

    # V6必须先完整，随后它的最终框成为唯一不可变底座。
    base_final, base_summary = build_final_submission(queries, base_state)
    if base_summary.get("unresolved_count") or len(base_final) != len(queries):
        atomic_write_json(state_path, base_state)
        raise RuntimeError(
            f"V6仍有 {base_summary.get('unresolved_count')} 个 unresolved；"
            "重新运行会继续补齐，不会重跑已完成项。"
        )
    atomic_write_json(state_path, base_state)
    source_state_hash = sha256_file(state_path)

    v7_state = load_v7_scene_state(
        v7_state_path,
        qhash,
        len(queries),
        source_state_hash,
    )
    targets = build_v7_scene_targets(queries, base_state)
    atomic_write_json(v7_state_path, v7_state)

    # 统计严格Scene上下文可用性。
    groups = build_scene_groups(queries)
    no_context = [
        k for k in targets
        if len(groups.get(queries[k]["visible"], [])) <= 1
    ]
    print("=" * 92)
    print("V7 NON-BOTH-SUCCESS SCENE RELEVANCE ROUTER")
    print(f"queries              : {len(queries)}")
    print(f"V6 state             : {state_path.resolve()}")
    print(f"V7 new state         : {v7_state_path.resolve()}")
    print(f"targets              : {len(targets)}")
    print(f"no sibling context   : {len(no_context)}")
    print("V6 is complete; rule-based Scene stage now runs only on selected non-both-success cases.")
    print("=" * 92)

    if args.dry_run:
        reason_counts = Counter(v["reason"] for v in targets.values())
        print("[dry-run] no model calls")
        for reason, n in sorted(reason_counts.items()):
            print(f"  {reason:32s} {n}")
        print(f"  strict Scene impossible(no sibling): {len(no_context)}")
        return

    if OpenAI is None:
        raise RuntimeError("未安装 openai Python SDK；正式预测请在原V6服务器环境运行。")
    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL, timeout=API_TIMEOUT)
    run_v7_scene_only_repairs(
        queries,
        base_state,
        v7_state,
        v7_state_path,
        image_root,
        client,
        args.workers,
        args.limit,
    )

    part_reasons = {"same_parent_part"}
    part_ordinal_reasons = {"same_parent_part", "paired_ordinal_family"}

    part_final, part_summary = build_v7_scene_submission(
        queries, base_state, v7_state, allowed_reasons=part_reasons
    )
    part_ordinal_final, part_ordinal_summary = build_v7_scene_submission(
        queries, base_state, v7_state, allowed_reasons=part_ordinal_reasons
    )
    final, summary = build_v7_scene_submission(
        queries, base_state, v7_state, allowed_reasons=None
    )

    outputs_to_check = {
        "baseline": base_final,
        "part_only": part_final,
        "part_plus_ordinal": part_ordinal_final,
        "all_relevance": final,
    }
    for name, submission in outputs_to_check.items():
        if len(submission) != len(queries) or not all(valid_bbox(v["bbox"]) for v in submission.values()):
            raise RuntimeError(f"{name} submission校验失败")

    combined_summary = {
        "baseline": base_summary,
        "part_only": part_summary,
        "part_plus_ordinal": part_ordinal_summary,
        "all_relevance": summary,
    }

    # 四份JSON来自同一次推理、同一checkpoint；这里只改变最终允许启用的规则集合。
    atomic_write_json(baseline_output_path, base_final)
    atomic_write_json(part_output_path, part_final)
    atomic_write_json(part_ordinal_output_path, part_ordinal_final)
    atomic_write_json(output_path, final)
    atomic_write_json(summary_path, combined_summary)

    print("\n" + "=" * 92)
    print("V7 DONE")
    print(f"  targets total            : {summary['target_count']}")
    for reason, n in sorted(summary["target_reason_counts"].items()):
        print(f"  {reason:25s}: {n}")
    print(f"  new Scene success        : {summary['scene_success_count']}")
    print(f"  target changed vs V6     : {summary['scene_target_change_count']}")
    print(f"  same-target rebox        : {summary['scene_same_target_rebox_count']}")
    print(f"  kept V6 fallback         : {summary['kept_v6_count']}")
    print(f"  no Scene sibling context : {summary['no_scene_context_count']}")
    print(f"  failed all new budgets   : {summary['failed_all_new_budgets_count']}")
    print(f"  pending/transient        : {summary['pending_or_transient_count']}")
    print(f"  non-both total           : {summary['nonboth_filter']['total']}")
    print(f"  rule matched             : {summary['nonboth_filter']['rule_matched']}")
    print(f"  Scene used               : {summary['nonboth_filter']['scene_used']}")
    print(f"  kept original V6         : {summary['nonboth_filter']['kept_v6']}")
    print(f"  same-target rejected     : {summary['nonboth_filter']['same_target_rejected']}")
    print(f"  ordinal collision reject : {summary['nonboth_filter']['ordinal_collision_rejected']}")
    print("  ablation Scene used:")
    print(f"    part only              : {part_summary['nonboth_filter']['scene_used']}")
    print(f"    part + ordinal         : {part_ordinal_summary['nonboth_filter']['scene_used']}")
    print(f"    all relevance          : {summary['nonboth_filter']['scene_used']}")
    print(f"  V6 baseline              : {baseline_output_path.resolve()}")
    print(f"  part only                : {part_output_path.resolve()}")
    print(f"  part + ordinal           : {part_ordinal_output_path.resolve()}")
    print(f"  all relevance            : {output_path.resolve()}")
    print(f"  summary                  : {summary_path.resolve()}")
    print(f"  V7 checkpoint            : {v7_state_path.resolve()}")
    print("=" * 92)


# =============================================================================
# 13. FRESH SEMIFINAL: FULL A / D / SCENE-A SWEEP + ZERO-CALL FUSIONS
# =============================================================================

TRIPLE_PIPELINE_ID = "fresh-semifinal-a-d-scenea-rgb9-v2"
TRIPLE_LOGIC_VERSION = 2
DEPTH_SPECIAL_LOGIC_VERSION = 5
# V5 only changes final fusion/output bases; A/D/Scene/IR/RGB9 and Depth-special checkpoints remain reusable.
# Adaptive token schedule.  Low budgets get more retries because formatting/random
# failures are cheap to retry; very large budgets get fewer retries. 131072 is an
# emergency-only final attempt and is used only after every normal budget returned
# model responses but still failed to yield a parseable bbox.
FULL_TOKEN_BUDGETS = (
    256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
)
FULL_RETRIES_BY_BUDGET = {
    256: 3,
    512: 3,
    1024: 3,
    2048: 3,
    4096: 3,
    8192: 3,
    16384: 2,
    32768: 2,
    65536: 1,
}
FULL_EMERGENCY_MAX_TOKENS = 131072
FULL_EMERGENCY_RETRIES = 1

# Depth enumeration really may need many output boxes, so it gets a wider schedule
# than V5. Existing 1024..8192 attempts are reused; only missing larger budgets run.
DEPTH_ENUM_TOKEN_BUDGETS = (1024, 2048, 4096, 8192, 16384, 32768)
DEPTH_ENUM_RETRIES_BY_BUDGET = {
    1024: 3,
    2048: 3,
    4096: 3,
    8192: 3,
    16384: 2,
    32768: 1,
}

RGB9_TOKEN_BUDGETS = (16384, 32768, 65536, 131072)
RGB9_RETRIES_PER_BUDGET = 3
DEFAULT_TRIPLE_STATE = "./fresh_semifinal_A_D_SceneA_RGB9_checkpoint.json"
DEFAULT_TRIPLE_OUTPUT_DIR = "./FINAL_SUBMISSIONS_CLEAR_NAMES"


def _attempt_count(attempts: Sequence[Dict[str, Any]], budget: int) -> int:
    return sum(
        1 for a in attempts
        if isinstance(a, dict) and a.get("max_tokens") == budget
    )


def _schedule_exhausted(
    attempts: Sequence[Dict[str, Any]],
    budgets: Sequence[int],
    retries_by_budget: Dict[int, int],
) -> bool:
    return all(
        _attempt_count(attempts, int(budget)) >= int(retries_by_budget[int(budget)])
        for budget in budgets
    )


def _emergency_parse_only_eligible(attempts: Sequence[Dict[str, Any]]) -> bool:
    """Only spend 131072 when normal budgets truly returned model replies.

    This intentionally rejects emergency escalation after API/network failures: the
    large token budget is meant to rescue parse/truncation-style failures, not an
    unhealthy serving stack.
    """
    normal = [
        a for a in attempts
        if isinstance(a, dict) and a.get("max_tokens") in FULL_TOKEN_BUDGETS
    ]
    if not _schedule_exhausted(attempts, FULL_TOKEN_BUDGETS, FULL_RETRIES_BY_BUDGET):
        return False
    for budget in FULL_TOKEN_BUDGETS:
        rows = [a for a in normal if a.get("max_tokens") == budget]
        if not rows or not any(a.get("api_ok") is True for a in rows):
            return False
    if any(a.get("api_ok") is False for a in normal):
        return False
    return bool(normal) and all(a.get("parse_ok") is not True for a in normal)


def _full_retry_schedule_complete(attempts: Sequence[Dict[str, Any]]) -> bool:
    if not _schedule_exhausted(attempts, FULL_TOKEN_BUDGETS, FULL_RETRIES_BY_BUDGET):
        return False
    if _emergency_parse_only_eligible(attempts):
        return _attempt_count(attempts, FULL_EMERGENCY_MAX_TOKENS) >= FULL_EMERGENCY_RETRIES
    return True


def _depth_enum_schedule_complete(attempts: Sequence[Dict[str, Any]]) -> bool:
    return _schedule_exhausted(
        attempts, DEPTH_ENUM_TOKEN_BUDGETS, DEPTH_ENUM_RETRIES_BY_BUDGET
    )



def _v74_valid_reusable_best_round(round_rec: Any) -> bool:
    """Whether an old V7.3/V7.2 BEST round can be reused by V7.4.

    V7.4 intentionally throws away every old REJECT round because the negative
    question was shown to create semantic contradictions.  Only positive BEST
    rounds with a parsed physical candidate and non-thinking output are eligible.
    """
    if not isinstance(round_rec, dict):
        return False
    if str(round_rec.get("task", "")) != "best":
        return False
    perm = round_rec.get("perm")
    if perm not in ([0, 1], [1, 0]):
        return False
    if round_rec.get("api_ok") is not True or round_rec.get("parse_ok") is not True:
        return False
    if round_rec.get("supported_candidate_index") not in (0, 1):
        return False
    if int(round_rec.get("reasoning_chars") or 0) != 0:
        return False
    if not str(round_rec.get("raw_preview", "")).strip():
        return False
    return True


def _v74_extract_reusable_best_rounds(record: Any) -> List[Dict[str, Any]]:
    """Keep at most one valid old BEST result per label permutation."""
    if not isinstance(record, dict):
        return []
    rounds = record.get("rounds")
    if not isinstance(rounds, list):
        return []
    by_perm: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for row in rounds:
        if not _v74_valid_reusable_best_round(row):
            continue
        perm = tuple(int(x) for x in row["perm"])
        if perm not in by_perm:
            kept = dict(row)
            kept["variant"] = "primary_reused_pre_v74"
            kept["reused_from_previous_logic"] = True
            by_perm[perm] = kept
    return [by_perm[p] for p in ((0, 1), (1, 0)) if p in by_perm]


def _v74_migrate_ab_pair_cache(records: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Migrate old A/B records without wasting their two positive BEST calls.

    All REJECT evidence is discarded.  Old terminal/success decisions are reopened
    unless they can be re-derived by the new positive-only verifier.  Candidate
    metadata is preserved so downstream audits remain readable.
    """
    migrated: Dict[str, Any] = {}
    stats = Counter()
    for key, record in records.items():
        if not isinstance(record, dict):
            stats["dropped_non_dict"] += 1
            continue
        reusable = _v74_extract_reusable_best_rounds(record)
        base = {
            k: v for k, v in record.items()
            if k not in {
                "status", "route", "selected_candidate_index", "selected_bbox",
                "bbox", "votes", "rounds", "would_override_base10",
            }
        }
        base.update({
            "status": "partial_positive_best_cache",
            "route": "v74_migrated_best_only",
            "selected_candidate_index": None,
            "selected_bbox": None,
            "bbox": None,
            "votes": {},
            "rounds": reusable,
            "would_override_base10": False,
            "migrated_from_ab_logic_version": 4,
        })
        migrated[key] = base
        stats["records_migrated"] += 1
        stats[f"reused_best_rounds_{len(reusable)}"] += 1
        if any(str(r.get("task")) == "reject" for r in record.get("rounds", []) if isinstance(r, dict)):
            stats["records_with_reject_discarded"] += 1
    return migrated, dict(stats)


def new_triple_state(queries_sha256: str, query_count: int) -> Dict[str, Any]:
    return {
        "pipeline_id": TRIPLE_PIPELINE_ID,
        "logic_version": TRIPLE_LOGIC_VERSION,
        "queries_sha256": queries_sha256,
        "query_count": query_count,
        "token_budgets": list(FULL_TOKEN_BUDGETS),
        "token_retries_by_budget": {str(k): int(v) for k, v in FULL_RETRIES_BY_BUDGET.items()},
        "full_emergency_max_tokens": FULL_EMERGENCY_MAX_TOKENS,
        "a_full": {},
        "d_full": {},
        "scene_a_full": {},
        "rgb9_extra": {},
        "ir_joint": {},
        "depth_special": {},
        "depth_special_logic_version": DEPTH_SPECIAL_LOGIC_VERSION,
        "ab_pair_verify": {},
        "ab_pair_logic_version": AB_PAIR_LOGIC_VERSION,
    }


def load_triple_state(path: Path, queries_sha256: str, query_count: int) -> Dict[str, Any]:
    if not path.exists():
        return new_triple_state(queries_sha256, query_count)
    state = read_json(path)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint不是JSON对象：{path}")
    if state.get("pipeline_id") != TRIPLE_PIPELINE_ID:
        raise ValueError("Checkpoint来自不同流程；复赛从零预测请使用新的 --state 文件名。")
    if state.get("logic_version") != TRIPLE_LOGIC_VERSION:
        raise ValueError("Checkpoint逻辑版本不同；请使用新的 --state 文件名。")
    if state.get("queries_sha256") != queries_sha256 or state.get("query_count") != query_count:
        raise ValueError("Checkpoint与当前queries.json不匹配。")
    stored_budgets = tuple(state.get("token_budgets", []))
    if stored_budgets and stored_budgets != FULL_TOKEN_BUDGETS:
        # V6 only EXTENDS the old 256..8192 schedule. Accept an older checkpoint
        # when its schedule is an exact prefix, then continue only missing retries.
        if tuple(FULL_TOKEN_BUDGETS[:len(stored_budgets)]) != stored_budgets:
            raise ValueError(
                f"Checkpoint的token budgets与当前自适应计划不兼容: {stored_budgets}"
            )
        print(
            "[checkpoint] token schedule upgraded: "
            f"{stored_budgets} -> {FULL_TOKEN_BUDGETS}; 已成功结果不重跑，失败项只补缺失高token档"
        )
    state["token_budgets"] = list(FULL_TOKEN_BUDGETS)
    state["token_retries_by_budget"] = {str(k): int(v) for k, v in FULL_RETRIES_BY_BUDGET.items()}
    state["full_emergency_max_tokens"] = FULL_EMERGENCY_MAX_TOKENS
    for field in ("a_full", "d_full", "scene_a_full", "rgb9_extra", "ir_joint", "depth_special", "ab_pair_verify"):
        if not isinstance(state.get(field), dict):
            state[field] = {}
        state[field] = {k: v for k, v in state[field].items()}
    # Preserve all expensive A/D/Scene/IR/RGB9 work. Only invalidate the small
    # Depth-specific cache when its ranking/parser logic changes.
    if state.get("depth_special_logic_version") != DEPTH_SPECIAL_LOGIC_VERSION:
        state["depth_special"] = {}
        state["depth_special_logic_version"] = DEPTH_SPECIAL_LOGIC_VERSION
    # V7.4 A/B migration: keep prior positive BEST rounds, discard every REJECT
    # round, and reopen the decisions under the positive-only voting rule.  All
    # expensive A/D/Scene/RGB9/IR/Depth caches remain untouched.
    old_ab_version = state.get("ab_pair_logic_version")
    if old_ab_version != AB_PAIR_LOGIC_VERSION:
        if old_ab_version in (2, 3, 4):
            migrated, migration_stats = _v74_migrate_ab_pair_cache(state["ab_pair_verify"])
            state["ab_pair_verify"] = migrated
            print(
                f"[checkpoint] A/B logic {old_ab_version} -> {AB_PAIR_LOGIC_VERSION}; "
                f"复用旧BEST、丢弃REJECT: {migration_stats}"
            )
        else:
            print(
                f"[checkpoint] A/B logic {old_ab_version} -> {AB_PAIR_LOGIC_VERSION}; "
                "未知旧格式，清空A/B小缓存；A/D/Scene/RGB9/IR/Depth不受影响"
            )
            state["ab_pair_verify"] = {}
        state["ab_pair_logic_version"] = AB_PAIR_LOGIC_VERSION
    return state


def triple_record_success(record: Any) -> bool:
    return success_bbox(record) is not None


def run_one_prompt_all_budgets(
    client: OpenAI,
    item: dict,
    image_root: Path,
    prompt: str,
    scene_parser: bool,
    context_count: int,
    previous_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    attempts: List[Dict[str, Any]] = (
        list(previous_record.get("attempts", []))
        if isinstance(previous_record, dict) and isinstance(previous_record.get("attempts"), list)
        else []
    )
    received_any = any(a.get("api_ok") is True for a in attempts if isinstance(a, dict))
    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return {
            "bbox": None,
            "status": f"image_error:{type(e).__name__}:{e}",
            "context_count": context_count,
            "attempts": attempts,
        }

    width, height = image.size
    image_b64 = image_to_b64(image)

    def try_one(budget: int, retry_idx: int) -> Optional[Dict[str, Any]]:
        nonlocal received_any
        try:
            response = create_completion(
                client, image_b64, prompt, budget, temperature=TEMPERATURE
            )
            received_any = True
            content = response.choices[0].message.content or ""
            bbox, err = parse_bbox(content, width, height, scene_parser=scene_parser)
            attempts.append({
                "max_tokens": budget,
                "retry": retry_idx,
                "api_ok": True,
                "parse_ok": bbox is not None,
                "parse_error": err if bbox is None else None,
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "raw_preview": content[:300],
                "bbox": bbox,
            })
            if bbox is not None:
                return {
                    "bbox": bbox,
                    "status": "success",
                    "success_max_tokens": budget,
                    "success_retry": retry_idx,
                    "context_count": context_count,
                    "attempts": attempts,
                }
        except Exception as e:
            attempts.append({
                "max_tokens": budget,
                "retry": retry_idx,
                "api_ok": False,
                "parse_ok": False,
                "error": f"{type(e).__name__}:{e}",
            })
            time.sleep(min(2.0, 0.25 * (2 ** max(0, retry_idx - 1))))
        return None

    for budget in FULL_TOKEN_BUDGETS:
        done = _attempt_count(attempts, budget)
        max_retry = FULL_RETRIES_BY_BUDGET[budget]
        for retry_idx in range(done + 1, max_retry + 1):
            result = try_one(budget, retry_idx)
            if result is not None:
                return result

    # One final 131072-token rescue only for pure model-output/parse failures.
    if _emergency_parse_only_eligible(attempts):
        done = _attempt_count(attempts, FULL_EMERGENCY_MAX_TOKENS)
        for retry_idx in range(done + 1, FULL_EMERGENCY_RETRIES + 1):
            result = try_one(FULL_EMERGENCY_MAX_TOKENS, retry_idx)
            if result is not None:
                result["emergency_rescue"] = True
                return result

    return {
        "bbox": None,
        "status": "failed_all_budgets" if received_any else "transient_api_failure",
        "context_count": context_count,
        "attempts": attempts,
        "adaptive_schedule_exhausted": _full_retry_schedule_complete(attempts),
    }


def run_full_prompt_phase(
    phase: str,
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    scene_groups: Dict[str, List[Tuple[str, str]]],
    limit: Optional[int] = None,
) -> None:
    records = state[phase]

    def phase_complete(record: Any) -> bool:
        if not isinstance(record, dict):
            return False
        bbox_ok = triple_record_success(record)
        # A previous Scene->A fallback is submit-ready, but if the old checkpoint
        # has not exhausted the NEW adaptive schedule, let Scene-A try the new
        # high-token tiers before falling back again.
        if phase == "scene_a_full" and record.get("status") == "scene_fallback_to_A":
            attempts = record.get("attempts", []) if isinstance(record.get("attempts"), list) else []
            return bbox_ok and _full_retry_schedule_complete(attempts)
        return bbox_ok

    pending = [k for k in queries if not phase_complete(records.get(k))]
    if limit is not None:
        pending = pending[: max(0, int(limit))]
    print(f"\n[{phase}] success={sum(triple_record_success(records.get(k)) for k in queries)} pending={len(pending)}")
    if not pending:
        return

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]
        if phase == "a_full":
            prompt = build_a_fast_prompt(item["query"])
            context_count = 0
            parser_is_scene = False
        elif phase == "d_full":
            prompt = build_d_fast_prompt(item["query"])
            context_count = 0
            parser_is_scene = False
        elif phase == "scene_a_full":
            prompt, context_count = build_a_scene_prompt(
                key,
                item["query"],
                scene_groups.get(item["visible"], [(key, item["query"])]),
            )
            parser_is_scene = True
        else:
            raise ValueError(f"unknown phase: {phase}")
        rec = run_one_prompt_all_budgets(
            client,
            item,
            image_root,
            prompt,
            parser_is_scene,
            context_count,
            previous_record=records.get(key),
        )
        rec["source"] = phase
        return rec

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": f"worker_error:{type(e).__name__}:{e}",
                    "source": phase,
                    "attempts": [],
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 100 == 0 or not triple_record_success(rec):
                print(
                    f"  {completed}/{len(pending)} {key} status={rec.get('status')} "
                    f"tokens={rec.get('success_max_tokens')}"
                )
    atomic_write_json(state_path, state)


def fill_failed_scene_with_a(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
) -> List[str]:
    """Let an unparseable Scene-A reply fall back to the successful A box."""
    recovered: List[str] = []
    scene_records = state["scene_a_full"]
    for key in queries:
        if triple_record_success(scene_records.get(key)):
            continue
        a_box = success_bbox(state["a_full"].get(key))
        if a_box is None:
            continue
        previous = scene_records.get(key)
        # A missing record means Scene-A has not been attempted yet; do not
        # replace a normal first-pass prediction with A.  Any recorded failed
        # result has already exhausted its retry schedule and may fall back.
        if not isinstance(previous, dict) or not previous.get("status"):
            continue
        previous_attempts = previous.get("attempts", []) if isinstance(previous, dict) else []
        previous_status = previous.get("status") if isinstance(previous, dict) else "no_scene_record"
        scene_records[key] = {
            "bbox": list(a_box),
            "status": "scene_fallback_to_A",
            "source": "scene_a_full",
            "fallback_from": "a_full",
            "fallback_reason": previous_status,
            "context_count": previous.get("context_count", 0) if isinstance(previous, dict) else 0,
            "attempts": previous_attempts,
        }
        recovered.append(key)
    if recovered:
        atomic_write_json(state_path, state)
    return recovered


def call_prompt_on_image_all_budgets(
    client: OpenAI,
    image: Image.Image,
    prompt: str,
    scene_parser: bool,
    previous_record: Optional[Dict[str, Any]] = None,
    retry_failed_api_calls: bool = False,
) -> Dict[str, Any]:
    """对已经缩放好的图逐级升token；成功即停。"""
    width, height = image.size
    image_b64 = image_to_b64(image.convert("RGB"))
    old_attempts = (
        previous_record.get("attempts", [])
        if isinstance(previous_record, dict) and isinstance(previous_record.get("attempts"), list)
        else []
    )
    attempts: List[Dict[str, Any]] = list(old_attempts)
    received_any = any(a.get("api_ok") is True for a in attempts if isinstance(a, dict))
    for budget in RGB9_TOKEN_BUDGETS:
        completed_retries = sum(
            1 for a in attempts
            if isinstance(a, dict)
            and a.get("max_tokens") == budget
            and (not retry_failed_api_calls or a.get("api_ok") is True)
        )
        for retry_idx in range(completed_retries + 1, RGB9_RETRIES_PER_BUDGET + 1):
            try:
                response = create_completion(
                    client, image_b64, prompt, budget, temperature=TEMPERATURE
                )
                received_any = True
                content = response.choices[0].message.content or ""
                bbox, err = parse_bbox(content, width, height, scene_parser=scene_parser)
                attempts.append({
                    "max_tokens": budget,
                    "retry": retry_idx,
                    "api_ok": True,
                    "parse_ok": bbox is not None,
                    "parse_error": err if bbox is None else None,
                    "finish_reason": getattr(response.choices[0], "finish_reason", None),
                    "raw_preview": content[:300],
                    "bbox": bbox,
                })
                if bbox is not None:
                    return {
                        "bbox": bbox,
                        "status": "success",
                        "success_max_tokens": budget,
                        "success_retry": retry_idx,
                        "attempts": attempts,
                    }
            except Exception as e:
                attempts.append({
                    "max_tokens": budget,
                    "retry": retry_idx,
                    "api_ok": False,
                    "parse_ok": False,
                    "error": f"{type(e).__name__}:{e}",
                })
                time.sleep(min(2.0, 0.25 * (2 ** (retry_idx - 1))))
    return {
        "bbox": None,
        "status": "failed_all_budgets" if received_any else "transient_api_failure",
        "attempts": attempts,
    }


def initial_three_all_disagree(a: List[float], d: List[float], s: List[float]) -> bool:
    return (
        bbox_iou(a, d) < AD_AGREE_IOU
        and bbox_iou(a, s) < AD_AGREE_IOU
        and bbox_iou(d, s) < AD_AGREE_IOU
    )


def choose_initial_three_consensus(
    a: List[float], d: List[float], s: List[float]
) -> Tuple[Optional[List[float]], str]:
    """至少一对一致时直接裁决；三路全分歧返回None进入RGB9。"""
    boxes = [a, d, s]
    names = ["A", "D", "SceneA"]
    pair_edges = {
        (0, 1): bbox_iou(a, d),
        (0, 2): bbox_iou(a, s),
        (1, 2): bbox_iou(d, s),
    }
    agreed = [pair for pair, score in pair_edges.items() if score >= AD_AGREE_IOU]
    if not agreed:
        return None, "all_three_disagree"

    total_scores = [
        sum(bbox_iou(boxes[i], boxes[j]) for j in range(3) if i != j)
        for i in range(3)
    ]
    priority = {"D": 2, "A": 1, "SceneA": 0}

    if len(agreed) == 3:
        candidates = [0, 1, 2]
        route = "all_three_agree_medoid"
    elif len(agreed) == 2:
        degrees = [0, 0, 0]
        for i, j in agreed:
            degrees[i] += 1
            degrees[j] += 1
        bridge = int(np.argmax(degrees))
        return list(boxes[bridge]), f"two_edges_bridge_{names[bridge]}"
    else:
        candidates = list(agreed[0])
        route = f"one_agreeing_pair_{names[candidates[0]]}_{names[candidates[1]]}"

    chosen = max(
        candidates,
        key=lambda i: (total_scores[i], priority[names[i]]),
    )
    return list(boxes[chosen]), f"{route}_choose_{names[chosen]}"



def clear_two_vs_one_candidates(
    a: List[float], d: List[float], scene: List[float]
) -> Optional[Dict[str, Any]]:
    """Return an unambiguous 2-vs-1 split only when EXACTLY one pair agrees.

    The agreeing-pair representative is chosen with the exact same medoid/priority
    rule as the historical base-10 initial consensus, so candidate 0 is literally
    the old decision. Candidate 1 is the dissenting RGB route.
    """
    boxes = [list(a), list(d), list(scene)]
    names = ["A", "D", "SceneA"]
    edges = {
        (0, 1): bbox_iou(a, d),
        (0, 2): bbox_iou(a, scene),
        (1, 2): bbox_iou(d, scene),
    }
    agreed = [pair for pair, score in edges.items() if score >= AD_AGREE_IOU]
    if len(agreed) != 1:
        return None

    pair = agreed[0]
    dissent_idx = next(i for i in range(3) if i not in pair)
    total_scores = [
        sum(bbox_iou(boxes[i], boxes[j]) for j in range(3) if i != j)
        for i in range(3)
    ]
    priority = {"D": 2, "A": 1, "SceneA": 0}
    consensus_idx = max(
        pair,
        key=lambda i: (total_scores[i], priority[names[i]]),
    )
    return {
        "consensus_bbox": list(boxes[consensus_idx]),
        "dissent_bbox": list(boxes[dissent_idx]),
        "consensus_rep_source": names[consensus_idx],
        "agreeing_sources": [names[i] for i in pair],
        "dissent_source": names[dissent_idx],
        "pair_ious": {"AD": edges[(0, 1)], "AScene": edges[(0, 2)], "DScene": edges[(1, 2)]},
    }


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


def _run_ab_pair_round(
    client: OpenAI,
    image: Image.Image,
    query: str,
    boxes: Sequence[Sequence[float]],
    siblings: Sequence[Tuple[str, str]],
    perm: Sequence[int],
    variant: str,
) -> Dict[str, Any]:
    label_to_idx = {label + 1: idx for label, idx in enumerate(perm)}
    marked = draw_numbered_candidates(image, boxes, label_to_idx)
    zoom = _ab_zoom_from_marked(marked, boxes)
    prompt = ab_pair_verifier_prompt(query, siblings, variant=variant)
    # Cross-check rounds reverse image order as a second presentation view while
    # keeping the task positive.  Candidate NUMBER mapping is independently
    # swapped by perm, so a simple 1/2 label preference cannot create 3-of-4.
    images = [marked, zoom] if variant == "primary" else [zoom, marked]
    last: Dict[str, Any] = {}
    for attempt in (1, 2):
        try:
            response = create_multi_image_completion(
                client,
                [image_to_b64(im) for im in images],
                prompt,
                AB_PAIR_VERIFY_MAX_TOKENS,
                temperature=0.0,
                disable_thinking=True,
            )
            text = response.choices[0].message.content or ""
            label = parse_choice(text, 2)
            supported_idx = label_to_idx.get(label) if label is not None else None
            last = {
                "task": "best",
                "variant": variant,
                "perm": list(perm),
                "attempt": attempt,
                "label": label,
                "raw_candidate_index": supported_idx,
                "supported_candidate_index": supported_idx,
                "api_ok": True,
                "parse_ok": supported_idx is not None,
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "raw_preview": text[:300],
                "completion_tokens": getattr(getattr(response, "usage", None), "completion_tokens", None),
                "reasoning_chars": len(getattr(response.choices[0].message, "reasoning_content", None) or ""),
                "reused_from_previous_logic": False,
            }
            if supported_idx is not None:
                return last
        except Exception as e:
            last = {
                "task": "best",
                "variant": variant,
                "perm": list(perm),
                "attempt": attempt,
                "api_ok": False,
                "parse_ok": False,
                "error": f"{type(e).__name__}:{e}",
                "reused_from_previous_logic": False,
            }
            time.sleep(0.25 * attempt)
    return last


def _v74_previous_candidates_match(
    previous: Any,
    consensus_bbox: Sequence[float],
    dissent_bbox: Sequence[float],
) -> bool:
    if not isinstance(previous, dict):
        return False
    old_c = previous.get("consensus_bbox")
    old_d = previous.get("dissent_bbox")
    if not valid_bbox(old_c) or not valid_bbox(old_d):
        # Very early cache variants may lack copied candidate metadata.  Reuse is
        # then unsafe because the physical meaning of candidate 0/1 is unknown.
        return False
    return (
        bbox_iou(list(old_c), list(consensus_bbox)) >= 0.999
        and bbox_iou(list(old_d), list(dissent_bbox)) >= 0.999
    )


def _v74_find_reusable_primary_round(
    previous: Any,
    perm: Sequence[int],
    consensus_bbox: Sequence[float],
    dissent_bbox: Sequence[float],
) -> Optional[Dict[str, Any]]:
    if not _v74_previous_candidates_match(previous, consensus_bbox, dissent_bbox):
        return None
    wanted = list(perm)
    rounds = previous.get("rounds", []) if isinstance(previous, dict) else []
    for row in rounds:
        if not _v74_valid_reusable_best_round(row):
            continue
        if list(row.get("perm", [])) != wanted:
            continue
        kept = dict(row)
        kept["task"] = "best"
        kept["variant"] = "primary_reused_pre_v74"
        kept["reused_from_previous_logic"] = True
        return kept
    return None


def verify_ab_pair_v74(
    client: OpenAI,
    image: Image.Image,
    query: str,
    consensus_bbox: List[float],
    dissent_bbox: List[float],
    siblings: Sequence[Tuple[str, str]],
    previous_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """V7.4 positive-only, label-balanced A/B verifier.

    Physical candidate 0 is the historical 2-vs-1 consensus (base10 identity),
    candidate 1 is the dissenting RGB route.

    Primary rounds:
      - BEST with labels [0,1]
      - BEST with labels [1,0]
      Existing valid V7.3 BEST rounds are reused.

    Decision policy:
      * primary 2/2 for candidate 0 -> early reconfirm, no extra calls;
      * otherwise run TWO additional positive cross-check rounds under both label
        permutations (zoom/full presentation order reversed);
      * candidate 1 may override base10 ONLY with all four valid votes and >=3/4;
      * candidate 0 may be recorded as reconfirmed with >=3 positive votes;
      * all other outcomes are inconclusive and therefore keep base10.

    No REJECT/negative prompt exists anywhere in V7.4.
    """
    boxes = [list(consensus_bbox), list(dissent_bbox)]
    rounds: List[Dict[str, Any]] = []

    # Primary balanced pair: reuse old BEST evidence when candidate identities
    # match exactly enough; otherwise make the missing call now.
    for perm in ([0, 1], [1, 0]):
        reused = _v74_find_reusable_primary_round(
            previous_record, perm, consensus_bbox, dissent_bbox
        )
        if reused is not None:
            rounds.append(reused)
        else:
            rounds.append(_run_ab_pair_round(
                client, image, query, boxes, siblings, perm, "primary"
            ))

    primary_votes = [
        int(r["supported_candidate_index"])
        for r in rounds
        if r.get("parse_ok") and r.get("supported_candidate_index") in (0, 1)
    ]
    if len(primary_votes) == 2 and primary_votes[0] == primary_votes[1] == 0:
        return {
            "status": "success",
            "route": "ab_v74_positive_primary_2of2_reconfirm_consensus",
            "selected_candidate_index": 0,
            "selected_bbox": list(boxes[0]),
            "votes": {"0": 2},
            "rounds": rounds,
            "positive_only": True,
            "reject_rounds_used": 0,
        }

    # Anything that could challenge the historical consensus gets a second,
    # positive-only balanced pair.  This is intentionally not a REJECT task.
    for perm in ([0, 1], [1, 0]):
        rounds.append(_run_ab_pair_round(
            client, image, query, boxes, siblings, perm, "crosscheck"
        ))

    votes = [
        int(r["supported_candidate_index"])
        for r in rounds
        if r.get("parse_ok") and r.get("supported_candidate_index") in (0, 1)
    ]
    counts = Counter(votes)

    # Dissent is the only action that changes the proven base10 identity, so it
    # must survive the FULL four positive rounds.  No 3-of-3 partial override.
    dissent_win = (
        len(votes) == 4
        and counts.get(1, 0) >= AB_PAIR_FINAL_MIN_WIN_VOTES
    )
    if dissent_win:
        return {
            "status": "success",
            "route": "ab_v74_positive_3of4_override_dissent",
            "selected_candidate_index": 1,
            "selected_bbox": list(boxes[1]),
            "votes": {str(k): int(v) for k, v in counts.items()},
            "rounds": rounds,
            "positive_only": True,
            "reject_rounds_used": 0,
        }

    # Reconfirming base10 cannot hurt the submission.  Three valid positive votes
    # for consensus are enough to label the verifier result successful; the final
    # bbox is identical to the fallback either way.
    if counts.get(0, 0) >= AB_PAIR_FINAL_MIN_WIN_VOTES:
        return {
            "status": "success",
            "route": "ab_v74_positive_reconfirm_consensus",
            "selected_candidate_index": 0,
            "selected_bbox": list(boxes[0]),
            "votes": {str(k): int(v) for k, v in counts.items()},
            "rounds": rounds,
            "positive_only": True,
            "reject_rounds_used": 0,
        }

    if not votes and any(r.get("api_ok") is False for r in rounds):
        status = "transient_api_failure"
    else:
        status = "terminal_inconclusive"
    return {
        "status": status,
        "route": "ab_v74_positive_inconclusive_keep_base10",
        "selected_candidate_index": None,
        "selected_bbox": None,
        "votes": {str(k): int(v) for k, v in counts.items()},
        "rounds": rounds,
        "positive_only": True,
        "reject_rounds_used": 0,
    }


def ab_pair_record_complete(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    return str(record.get("status", "")) in {
        "success", "terminal_inconclusive"
    }


def ab_pair_targets(
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key in queries:
        a = success_bbox(state.get("a_full", {}).get(key))
        d = success_bbox(state.get("d_full", {}).get(key))
        scene = success_bbox(state.get("scene_a_full", {}).get(key))
        if a is None or d is None or scene is None:
            continue
        split = clear_two_vs_one_candidates(a, d, scene)
        if split is not None:
            out[key] = split
    return out


def run_ab_pair_phase(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    limit: Optional[int] = None,
) -> None:
    records = state["ab_pair_verify"]
    targets = ab_pair_targets(queries, state)
    pending = [k for k in targets if not ab_pair_record_complete(records.get(k))]
    if limit is not None:
        pending = pending[: max(0, int(limit))]

    success = sum(
        isinstance(records.get(k), dict) and records[k].get("status") == "success"
        for k in targets
    )
    inconclusive = sum(
        isinstance(records.get(k), dict) and records[k].get("status") == "terminal_inconclusive"
        for k in targets
    )
    print(
        f"\n[v7_ab_pair] clear_2v1_targets={len(targets)} success={success} "
        f"inconclusive={inconclusive} pending={len(pending)}"
    )
    if not pending:
        return

    scene_groups = build_scene_groups(queries)

    def one(key: str) -> Dict[str, Any]:
        split = targets[key]
        try:
            image = load_rgb(resolve_image_path(image_root, queries[key]["visible"]))
        except Exception as e:
            return {
                **split,
                "bbox": None,
                "status": "terminal_image_error",
                "route": "ab_image_error_keep_base10",
                "error": f"{type(e).__name__}:{e}",
            }
        rec = verify_ab_pair_v74(
            client,
            image,
            str(queries[key].get("query", "")),
            list(split["consensus_bbox"]),
            list(split["dissent_bbox"]),
            scene_groups.get(queries[key]["visible"], []),
            previous_record=records.get(key),
        )
        rec.update(split)
        # bbox mirrors selected_bbox only for compatibility with success_bbox-style tooling.
        rec["bbox"] = list(rec["selected_bbox"]) if rec.get("selected_bbox") is not None else None
        rec["would_override_base10"] = rec.get("selected_candidate_index") == 1
        return rec

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    **targets[key],
                    "bbox": None,
                    "status": "terminal_worker_error",
                    "route": "ab_worker_error_keep_base10",
                    "error": f"{type(e).__name__}:{e}",
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 25 == 0 or rec.get("status") != "success":
                print(
                    f"  v7_ab {completed}/{len(pending)} {key} "
                    f"status={rec.get('status')} route={rec.get('route')} "
                    f"override={rec.get('would_override_base10', False)}"
                )
    atomic_write_json(state_path, state)


def build_v7_ab_submission(
    queries: Dict[str, dict],
    base10_submission: Dict[str, dict],
    state: Dict[str, Any],
) -> Tuple[Dict[str, dict], Dict[str, Any], Dict[str, Any]]:
    """Apply only high-confidence A/B decisions on top of immutable file-10 base."""
    out = {
        key: {**value, "bbox": list(value["bbox"])}
        for key, value in base10_submission.items()
    }
    stats = Counter()
    audit: Dict[str, Any] = {}

    for key, rec in state.get("ab_pair_verify", {}).items():
        if key not in out or not isinstance(rec, dict):
            continue
        stats["records"] += 1
        status = str(rec.get("status", ""))
        stats[f"status_{status}"] += 1
        idx = rec.get("selected_candidate_index")
        old_bbox = list(out[key]["bbox"])
        new_bbox = old_bbox
        action = "keep_base10"
        ordinal_collision_veto = False
        consensus_collision = False
        dissent_collision = False
        if status == "success" and idx == 1 and valid_bbox(rec.get("dissent_bbox")):
            # Hard safety patch: for a high-confidence same-image ordinal family,
            # never introduce a new answer that collapses onto a different ordinal
            # sibling when the old consensus does not. This only vetoes risky AB
            # overrides; it never forces a new bbox by itself.
            if ORDINAL_RE.search(str(queries.get(key, {}).get("query", ""))):
                consensus_collision = scene_collides_with_different_ordinal(
                    key, list(rec["consensus_bbox"]), queries, base10_submission
                ) if valid_bbox(rec.get("consensus_bbox")) else False
                dissent_collision = scene_collides_with_different_ordinal(
                    key, list(rec["dissent_bbox"]), queries, base10_submission
                )
                ordinal_collision_veto = bool(dissent_collision and not consensus_collision)
            if ordinal_collision_veto:
                action = "keep_base10_ordinal_collision_veto"
                stats["ordinal_collision_veto"] += 1
            else:
                new_bbox = list(rec["dissent_bbox"])
                out[key]["bbox"] = new_bbox
                action = "override_with_dissent"
                stats["actual_overrides"] += 1
        elif status == "success" and idx == 0:
            stats["verifier_reconfirmed_consensus"] += 1
        else:
            stats["kept_inconclusive_or_error"] += 1

        audit[key] = {
            "action": action,
            "old_base10_bbox": old_bbox,
            "final_bbox": new_bbox,
            "consensus_bbox": rec.get("consensus_bbox"),
            "dissent_bbox": rec.get("dissent_bbox"),
            "agreeing_sources": rec.get("agreeing_sources"),
            "dissent_source": rec.get("dissent_source"),
            "pair_ious": rec.get("pair_ious"),
            "status": status,
            "route": rec.get("route"),
            "votes": rec.get("votes"),
            "rounds": rec.get("rounds"),
            "ordinal_collision_veto": ordinal_collision_veto,
            "consensus_collides_with_other_ordinal": consensus_collision,
            "dissent_collides_with_other_ordinal": dissent_collision,
        }

    return out, dict(stats), audit


def _v72_rgb_candidate_clusters(key: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """RGB-only candidate identities available to safe auxiliary selectors."""
    obs = build_rgb9_observations(key, state)
    return cluster_observations(obs, threshold=V7_AUX_RGB_MATCH_IOU)


def _v72_select_existing_rgb_candidate(
    key: str,
    aux_bbox: Optional[Sequence[float]],
    current_bbox: Sequence[float],
    state: Dict[str, Any],
    modality: str,
) -> Dict[str, Any]:
    """Map an auxiliary prediction onto an EXISTING RGB candidate identity.

    The aux bbox is evidence only.  The returned final candidate is the RGB cluster
    representative, never the free-form IR/Depth box.
    """
    meta: Dict[str, Any] = {
        "modality": modality,
        "usable": False,
        "selection": "unavailable",
        "aux_bbox": list(aux_bbox) if valid_bbox(aux_bbox) else None,
    }
    if not valid_bbox(aux_bbox):
        return meta
    clusters = _v72_rgb_candidate_clusters(key, state)
    if not clusters:
        meta["selection"] = "no_rgb_candidates"
        return meta
    scores = [bbox_iou(list(aux_bbox), list(c["rep"])) for c in clusters]
    best_idx = int(np.argmax(scores))
    best_iou = float(scores[best_idx])
    meta["max_iou_to_rgb_pool"] = best_iou
    meta["candidate_count"] = len(clusters)
    meta["rgb_candidates"] = compact_clusters(clusters)
    if best_iou < V7_AUX_RGB_MATCH_IOU:
        meta["selection"] = "rejected_no_rgb_candidate_match"
        return meta
    selected = list(clusters[best_idx]["rep"])
    current_iou = bbox_iou(selected, list(current_bbox))
    meta.update({
        "usable": True,
        "selected_cluster_index": best_idx,
        "selected_rgb_bbox": selected,
        "selected_sources": [o.get("source") for o in clusters[best_idx].get("observations", [])],
        "selected_votes": int(clusters[best_idx].get("votes", 0)),
        "selected_vs_current_iou": current_iou,
        "selection": "reconfirm_current" if current_iou >= V7_AUX_RGB_MATCH_IOU else "alternate_rgb_candidate",
    })
    return meta


def _v72_ir_selection(
    key: str, item: Dict[str, Any], current_bbox: Sequence[float], state: Dict[str, Any]
) -> Dict[str, Any]:
    if not needs_strong_ir(str(item.get("query", ""))):
        return {"modality": "ir", "relevant": False, "usable": False, "selection": "not_relevant"}
    rec = state.get("ir_joint", {}).get(key)
    meta = _v72_select_existing_rgb_candidate(key, success_bbox(rec), current_bbox, state, "ir")
    meta["relevant"] = True
    meta["ir_status"] = rec.get("status") if isinstance(rec, dict) else "missing"
    return meta


def _v72_depth_selection(
    key: str, item: Dict[str, Any], current_bbox: Sequence[float], state: Dict[str, Any]
) -> Dict[str, Any]:
    query = str(item.get("query", ""))
    op = classify_depth_query(query)
    ordinal = int(op.get("ordinal") or 1)
    combo_t2 = needs_strong_ir(query) and op.get("type") == "T2_IMPLICIT"
    relevant = (op.get("type") == "T1_STRICT" or combo_t2) and ordinal == 1
    if not relevant:
        return {
            "modality": "depth", "relevant": False, "usable": False,
            "selection": "not_relevant", "operator": op,
        }
    rec = state.get("depth_special", {}).get(key)
    meta = _v72_select_existing_rgb_candidate(key, success_bbox(rec), current_bbox, state, "depth")
    meta.update({
        "relevant": True,
        "operator": op,
        "depth_status": rec.get("status") if isinstance(rec, dict) else "missing",
        "depth_binding": rec.get("binding") if isinstance(rec, dict) else None,
    })
    return meta


def apply_v72_safe_aux_selectors(
    queries: Dict[str, dict],
    ab_submission: Dict[str, dict],
    state: Dict[str, Any],
    ab_audit: Dict[str, Any],
    use_ir: bool,
    use_depth: bool,
) -> Tuple[Dict[str, dict], Dict[str, Any], Dict[str, Any]]:
    """Apply narrow IR/Depth selectors after A/B while protecting A/B overrides.

    - IR/Depth may select only an existing RGB candidate cluster.
    - Same-target evidence keeps the historical RGB bbox (no boundary churn).
    - High-confidence A/B overrides are protected.
    - On genuine IR+Depth conjunction queries, combined mode requires both usable
      selectors to agree on the same RGB candidate identity; otherwise keep A/B.
    """
    out = {k: {**v, "bbox": list(v["bbox"])} for k, v in ab_submission.items()}
    stats = Counter()
    audit: Dict[str, Any] = {}
    protected = {
        k for k, v in ab_audit.items()
        if isinstance(v, dict) and v.get("action") == "override_with_dissent"
    }

    for key, item in queries.items():
        if key not in out:
            continue
        query = str(item.get("query", ""))
        ir_relevant = bool(use_ir and needs_strong_ir(query))
        op = classify_depth_query(query)
        ordinal = int(op.get("ordinal") or 1)
        combo_t2 = needs_strong_ir(query) and op.get("type") == "T2_IMPLICIT"
        depth_relevant = bool(use_depth and (op.get("type") == "T1_STRICT" or combo_t2) and ordinal == 1)
        if not ir_relevant and not depth_relevant:
            continue

        stats["relevant_keys"] += 1
        current = list(out[key]["bbox"])
        row: Dict[str, Any] = {
            "old_ab_bbox": current,
            "final_bbox": current,
            "ir_relevant": ir_relevant,
            "depth_relevant": depth_relevant,
            "action": "keep_ab",
        }
        if V7_AUX_PROTECT_AB_OVERRIDES and key in protected:
            row["action"] = "keep_ab_protected_override"
            stats["protected_ab_override"] += 1
            audit[key] = row
            continue

        ir_sel = _v72_ir_selection(key, item, current, state) if ir_relevant else None
        depth_sel = _v72_depth_selection(key, item, current, state) if depth_relevant else None
        if ir_sel is not None:
            row["ir"] = ir_sel
            stats[f"ir_{ir_sel.get('selection', 'unknown')}"] += 1
        if depth_sel is not None:
            row["depth"] = depth_sel
            stats[f"depth_{depth_sel.get('selection', 'unknown')}"] += 1

        # Queries that genuinely combine thermal evidence and camera-depth ordering
        # require both modalities in the combined submission.  Never let one silently
        # answer only half of the conjunction.
        joint_semantics = bool(
            use_ir and use_depth and needs_strong_ir(query)
            and op.get("type") in {"T1_STRICT", "T2_IMPLICIT"}
            and ordinal == 1
        )
        chosen: Optional[List[float]] = None
        route = "keep_ab"
        if joint_semantics:
            stats["joint_semantic_keys"] += 1
            if ir_sel and depth_sel and ir_sel.get("usable") and depth_sel.get("usable"):
                ib = ir_sel.get("selected_rgb_bbox")
                db = depth_sel.get("selected_rgb_bbox")
                if valid_bbox(ib) and valid_bbox(db) and bbox_iou(list(ib), list(db)) >= V7_AUX_RGB_MATCH_IOU:
                    # Both modalities map to the same RGB identity.  Use the shared
                    # RGB representative; never either free-form auxiliary bbox.
                    chosen = list(ib)
                    route = "ir_depth_agree_rgb_candidate"
                    stats["joint_agree"] += 1
                else:
                    route = "keep_ab_ir_depth_conflict"
                    stats["joint_conflict"] += 1
            else:
                route = "keep_ab_joint_evidence_incomplete"
                stats["joint_incomplete"] += 1
        elif ir_relevant and ir_sel and ir_sel.get("usable"):
            chosen = list(ir_sel["selected_rgb_bbox"])
            route = "safe_ir_rgb_candidate"
        elif depth_relevant and depth_sel and depth_sel.get("usable"):
            # In a Depth-only ablation, do not let Depth alone answer a thermal+Depth
            # conjunction.  The combined variant above is the only place that can.
            if needs_strong_ir(query):
                route = "keep_ab_depth_alone_rejected_on_thermal_query"
                stats["depth_alone_thermal_rejected"] += 1
            else:
                chosen = list(depth_sel["selected_rgb_bbox"])
                route = "strict_depth_rgb_candidate"

        if chosen is not None and valid_bbox(chosen):
            if bbox_iou(chosen, current) < V7_AUX_RGB_MATCH_IOU:
                out[key]["bbox"] = chosen
                row["final_bbox"] = chosen
                row["action"] = route
                stats["actual_overrides"] += 1
                if route.startswith("safe_ir"):
                    stats["ir_actual_overrides"] += 1
                elif route.startswith("strict_depth"):
                    stats["depth_actual_overrides"] += 1
                elif route.startswith("ir_depth"):
                    stats["joint_actual_overrides"] += 1
            else:
                row["action"] = route + "_reconfirm_current"
                stats["reconfirm_current"] += 1
        else:
            row["action"] = route
        audit[key] = row

    return out, dict(stats), audit


def build_ir_joint_prompt(query: str) -> str:
    return (
        "You are given two spatially aligned views of the SAME scene.\n"
        "Image 1 is the RGB image. Image 2 is the infrared/thermal image.\n"
        "The referring expression explicitly depends on thermal/infrared evidence. "
        "Use RGB mainly for object identity, category and visible structure; use the IR image "
        "for thermal intensity / heat-signature evidence. Do NOT interpret ordinary visible "
        "brightness in the RGB image as heat.\n"
        "Both images share the same normalized scene coordinate system. Return coordinates "
        "relative to Image 1, normalized to 0-1000.\n"
        f"TARGET: {query}\n"
        "Return ONLY one valid JSON object exactly as: "
        '{"bbox_2d":[x1,y1,x2,y2]}'
    )


def ir_joint_complete(record: Any) -> bool:
    """Success or a truly exhausted auxiliary failure is complete for resume.

    Old V3/V4/V5 failed_all_budgets records are intentionally reopened when the
    new 16k/32k/65k schedule still has unused attempts.
    """
    if not isinstance(record, dict):
        return False
    if success_bbox(record) is not None:
        return True
    status = str(record.get("status", ""))
    if status in {"terminal_image_error", "terminal_worker_error"}:
        return True
    attempts = record.get("attempts", []) if isinstance(record.get("attempts"), list) else []
    if status in {"terminal_failed_all_budgets", "failed_all_budgets"}:
        return _full_retry_schedule_complete(attempts)
    return False


def run_ir_joint_one(
    client: OpenAI,
    item: dict,
    image_root: Path,
    previous_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if ir_joint_complete(previous_record):
        return dict(previous_record) if isinstance(previous_record, dict) else {
            "bbox": None, "status": "terminal_failed_all_budgets", "attempts": []
        }
    attempts = list(previous_record.get("attempts", [])) if isinstance(previous_record, dict) else []
    try:
        rgb = load_rgb(resolve_image_path(image_root, item["visible"]))
        ir_path = resolve_image_path(image_root, item["infrared"])
        if not ir_path.exists():
            raise FileNotFoundError(str(ir_path))
        with Image.open(ir_path) as im:
            ir = im.convert("RGB")
    except Exception as e:
        return {
            "bbox": None,
            "status": "terminal_image_error",
            "error": f"{type(e).__name__}:{e}",
            "attempts": attempts,
        }

    width, height = rgb.size
    prompt = build_ir_joint_prompt(str(item["query"]))
    images_b64 = [image_to_b64(rgb), image_to_b64(ir)]
    received_any = any(a.get("api_ok") is True for a in attempts if isinstance(a, dict))

    def try_one(budget: int, retry_idx: int) -> Optional[Dict[str, Any]]:
        nonlocal received_any
        try:
            response = create_multi_image_completion(
                client, images_b64, prompt, budget, temperature=TEMPERATURE
            )
            received_any = True
            content = response.choices[0].message.content or ""
            bbox, err = parse_bbox(content, width, height, scene_parser=False)
            attempts.append({
                "max_tokens": budget,
                "retry": retry_idx,
                "api_ok": True,
                "parse_ok": bbox is not None,
                "parse_error": err if bbox is None else None,
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "raw_preview": content[:500],
                "bbox": bbox,
            })
            if bbox is not None:
                return {
                    "bbox": bbox,
                    "status": "success",
                    "success_max_tokens": budget,
                    "success_retry": retry_idx,
                    "attempts": attempts,
                }
        except Exception as e:
            attempts.append({
                "max_tokens": budget, "retry": retry_idx,
                "api_ok": False, "parse_ok": False,
                "error": f"{type(e).__name__}:{e}",
            })
            time.sleep(min(2.0, 0.25 * (2 ** max(0, retry_idx - 1))))
        return None

    for budget in FULL_TOKEN_BUDGETS:
        done = _attempt_count(attempts, budget)
        for retry_idx in range(done + 1, FULL_RETRIES_BY_BUDGET[budget] + 1):
            result = try_one(budget, retry_idx)
            if result is not None:
                return result

    if _emergency_parse_only_eligible(attempts):
        done = _attempt_count(attempts, FULL_EMERGENCY_MAX_TOKENS)
        for retry_idx in range(done + 1, FULL_EMERGENCY_RETRIES + 1):
            result = try_one(FULL_EMERGENCY_MAX_TOKENS, retry_idx)
            if result is not None:
                result["emergency_rescue"] = True
                return result

    # Auxiliary modality failure must never block the 5690-key submission.
    return {
        "bbox": None,
        "status": "terminal_failed_all_budgets",
        "received_any": bool(received_any),
        "attempts": attempts,
        "adaptive_schedule_exhausted": _full_retry_schedule_complete(attempts),
    }


def run_ir_joint_phase(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    limit: Optional[int] = None,
) -> None:
    records = state["ir_joint"]
    targets = [k for k, item in queries.items() if needs_strong_ir(str(item.get("query", "")))]
    pending = [k for k in targets if not ir_joint_complete(records.get(k))]
    if limit is not None:
        pending = pending[: max(0, int(limit))]
    succeeded = sum(success_bbox(records.get(k)) is not None for k in targets)
    terminal_failed = sum(ir_joint_complete(records.get(k)) and success_bbox(records.get(k)) is None for k in targets)
    print(
        f"\n[ir_joint] targets={len(targets)} success={succeeded} "
        f"terminal_failed={terminal_failed} pending={len(pending)}"
    )
    if not pending:
        return

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_ir_joint_one, client, queries[key], image_root, records.get(key)): key
            for key in pending
        }
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": "terminal_worker_error",
                    "error": f"{type(e).__name__}:{e}",
                    "attempts": [],
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 25 == 0 or success_bbox(rec) is None:
                print(f"  ir_joint {completed}/{len(pending)} {key} status={rec.get('status')}")
    atomic_write_json(state_path, state)


def parse_multiple_bboxes(text: str, width: int, height: int) -> Tuple[List[List[float]], str]:
    if not text or not text.strip():
        return [], "empty_response"
    parsed = load_last_json_candidate(text)
    raw_boxes: List[List[float]] = []
    if parsed is not None:
        collect_boxes(parsed, raw_boxes, scene_order=False)
    if not raw_boxes:
        number = r"-?[\d.]+"
        arrays = re.findall(
            rf"\[\s*({number})\s*,\s*({number})\s*,\s*({number})\s*,\s*({number})\s*\]",
            text,
        )
        raw_boxes = [[float(v) for v in arr] for arr in arrays]
    out: List[List[float]] = []
    for raw in raw_boxes[:DEPTH_ENUM_MAX_BOXES]:
        try:
            box = abs_to_normalized(to_abs_xyxy(raw, width, height), width, height)
        except Exception:
            continue
        if (box[2] - box[0]) * (box[3] - box[1]) < DEPTH_ENUM_MIN_BOX_AREA:
            continue
        if any(bbox_iou(box, prev) >= 0.85 for prev in out):
            continue
        out.append(box)
    return out, "" if out else "no_boxes_found"


def build_depth_enumeration_prompt(query: str) -> str:
    return (
        "The query below selects one target using CAMERA DEPTH / front-back ordering.\n"
        "Before applying the depth order, enumerate ALL plausible instances of the SAME semantic "
        "category whose depth should be compared. Do NOT choose the nearest/farthest one yourself.\n"
        "If the final target is a body/object PART of a parent selected by depth (for example, "
        "'legs of the person closest to the camera'), return the PARENT instance boxes (persons), "
        "not the part boxes.\n"
        "Return only JSON in this form: {\"bboxes\":[[x1,y1,x2,y2], ...]}. "
        "Coordinates normalized to 0-1000. Include every plausible same-category instance visible.\n"
        f"QUERY: {query}"
    )


def _merge_unique_boxes(dst: List[List[float]], src: Sequence[List[float]], iou_threshold: float = 0.85) -> None:
    for b in src:
        if not valid_bbox(b):
            continue
        if any(bbox_iou(list(b), prev) >= iou_threshold for prev in dst):
            continue
        dst.append(list(b))
        if len(dst) >= DEPTH_ENUM_MAX_BOXES:
            return


def _previous_enum_payload(previous_record: Optional[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
    """Read both old direct enum records and nested depth_special records."""
    if not isinstance(previous_record, dict):
        return [], []
    nested = previous_record.get("enumeration")
    source = nested if isinstance(nested, dict) else previous_record
    attempts = list(source.get("enum_attempts", [])) if isinstance(source.get("enum_attempts"), list) else []
    boxes: List[List[float]] = []
    for b in source.get("boxes", []) if isinstance(source.get("boxes"), list) else []:
        if valid_bbox(b):
            _merge_unique_boxes(boxes, [list(b)])
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        for b in attempt.get("boxes", []) if isinstance(attempt.get("boxes"), list) else []:
            if valid_bbox(b):
                _merge_unique_boxes(boxes, [list(b)])
    return attempts, boxes


def enumerate_depth_candidates(
    client: OpenAI,
    item: dict,
    image_root: Path,
    previous_record: Optional[Dict[str, Any]] = None,
    required_count: int = 2,
) -> Dict[str, Any]:
    required_count = max(2, int(required_count))
    attempts, merged_boxes = _previous_enum_payload(previous_record)
    if len(merged_boxes) >= required_count:
        return {
            "boxes": merged_boxes,
            "status": "success",
            "required_count": required_count,
            "enum_attempts": attempts,
            "reused_previous_candidates": True,
        }

    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return {
            "boxes": merged_boxes,
            "status": "terminal_image_error",
            "required_count": required_count,
            "error": f"{type(e).__name__}:{e}",
            "enum_attempts": attempts,
        }
    width, height = image.size
    b64 = image_to_b64(image)
    prompt = build_depth_enumeration_prompt(str(item["query"]))
    for budget in DEPTH_ENUM_TOKEN_BUDGETS:
        done = _attempt_count(attempts, budget)
        max_retry = DEPTH_ENUM_RETRIES_BY_BUDGET[budget]
        for retry_idx in range(done + 1, max_retry + 1):
            try:
                response = create_completion(client, b64, prompt, budget, temperature=TEMPERATURE)
                content = response.choices[0].message.content or ""
                boxes, err = parse_multiple_bboxes(content, width, height)
                _merge_unique_boxes(merged_boxes, boxes)
                attempts.append({
                    "max_tokens": budget, "retry": retry_idx,
                    "api_ok": True, "parse_ok": bool(boxes),
                    "parse_error": err if not boxes else None,
                    "finish_reason": getattr(response.choices[0], "finish_reason", None),
                    "raw_preview": content[:800], "boxes": boxes,
                    "merged_count_after": len(merged_boxes),
                })
                # Do not stop on the first box.  Stop only when the query has
                # enough distinct candidates to support the requested rank.
                if len(merged_boxes) >= required_count:
                    return {
                        "boxes": merged_boxes,
                        "status": "success",
                        "required_count": required_count,
                        "enum_attempts": attempts,
                    }
            except Exception as e:
                attempts.append({
                    "max_tokens": budget, "retry": retry_idx,
                    "api_ok": False, "parse_ok": False,
                    "error": f"{type(e).__name__}:{e}",
                    "merged_count_after": len(merged_boxes),
                })
                time.sleep(min(2.0, 0.25 * (2 ** (retry_idx - 1))))

    return {
        "boxes": merged_boxes,
        "status": "terminal_insufficient_candidates",
        "required_count": required_count,
        "enum_attempts": attempts,
    }


def load_metric_depth(item: dict, image_root: Path) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    try:
        path = resolve_image_path(image_root, item["depth"])
        if not path.exists():
            raise FileNotFoundError(str(path))
        with Image.open(path) as im:
            mode = im.mode
            arr = np.array(im)
        ext = path.suffix.lower()
        single_channel = arr.ndim == 2
        # JPEG/8-bit visualizations are not treated as metric depth. 400-mm gates
        # are meaningless on them.
        metric16 = (
            single_channel
            and ext not in {".jpg", ".jpeg"}
            and (arr.dtype == np.uint16 or (np.issubdtype(arr.dtype, np.integer) and float(np.nanmax(arr)) > 255.0))
        )
        return arr, {
            "path": str(path), "extension": ext, "mode": mode,
            "dtype": str(arr.dtype), "shape": list(arr.shape),
            "metric16": bool(metric16),
        }
    except Exception as e:
        return None, {"metric16": False, "error": f"{type(e).__name__}:{e}"}


def robust_depth_features(depth_arr: np.ndarray, bbox: List[float]) -> Dict[str, Any]:
    if depth_arr.ndim != 2:
        return {"reliable": False, "reason": "not_single_channel"}
    depth = depth_arr.astype(np.float32)

    def one(keep_ratio: float) -> Dict[str, Any]:
        core = _shrink_bbox(bbox, keep_ratio)
        vals = _inside_values(depth, core)
        valid = vals[
            np.isfinite(vals)
            & (vals >= DEPTH_VALID_MIN_MM)
            & (vals <= DEPTH_VALID_MAX_MM)
        ]
        ratio = float(valid.size / max(1, vals.size))
        if valid.size < 16:
            return {"valid_ratio": ratio, "median_mm": None, "mad_mm": None, "q25": None, "q75": None}
        med = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med)))
        q25, q75 = [float(v) for v in np.percentile(valid, [25, 75])]
        return {"valid_ratio": ratio, "median_mm": med, "mad_mm": mad, "q25": q25, "q75": q75}

    p = one(DEPTH_PRIMARY_KEEP_RATIO)
    s = one(DEPTH_SECONDARY_KEEP_RATIO)
    if p["median_mm"] is None or s["median_mm"] is None:
        return {"reliable": False, "reason": "insufficient_valid_pixels", "primary": p, "secondary": s}
    med = float(p["median_mm"])
    mad_rel = float(p["mad_mm"]) / max(1.0, abs(med))
    shrink_drift_rel = abs(float(p["median_mm"]) - float(s["median_mm"])) / max(1.0, abs(med))
    reliable = (
        float(p["valid_ratio"]) >= DEPTH_STRICT_MIN_VALID_RATIO
        and float(s["valid_ratio"]) >= DEPTH_STRICT_MIN_VALID_RATIO
        and mad_rel <= DEPTH_STRICT_MAX_MAD_REL
        and shrink_drift_rel <= DEPTH_STRICT_MAX_SHRINK_DRIFT_REL
    )
    return {
        "reliable": bool(reliable), "median_mm": med,
        "mad_rel": mad_rel, "shrink_drift_rel": shrink_drift_rel,
        "primary": p, "secondary": s,
    }


def _depth_pair_separated(d1: float, d2: float) -> Tuple[bool, float, float]:
    gap_abs = abs(float(d1) - float(d2))
    gap_rel = gap_abs / max(1.0, min(abs(float(d1)), abs(float(d2))))
    # STRICT requires meaningful absolute and relative separation.
    passed = gap_abs >= DEPTH_STRICT_MIN_ABS_GAP_MM and gap_rel >= DEPTH_STRICT_MIN_REL_GAP
    return passed, gap_abs, gap_rel


def depth_rank_boxes(
    boxes: Sequence[List[float]],
    depth_arr: np.ndarray,
    op: Dict[str, Any],
    depth_direction: str,
) -> Tuple[Optional[List[float]], Dict[str, Any]]:
    meta: Dict[str, Any] = {"route": "depth_rejected", "operator": op, "candidate_stats": []}
    mode = op.get("mode")
    if mode not in {"nearest", "farthest"}:
        meta["reason"] = "no_numeric_depth_rank_operator"
        return None, meta

    unique: List[List[float]] = []
    for b in boxes:
        if not valid_bbox(b):
            continue
        if any(bbox_iou(b, prev) >= 0.85 for prev in unique):
            continue
        unique.append(list(b))
    if len(unique) < 2:
        meta["reason"] = "fewer_than_two_same_semantic_candidates"
        return None, meta

    usable: List[Tuple[List[float], Dict[str, Any]]] = []
    for b in unique:
        feat = robust_depth_features(depth_arr, b)
        meta["candidate_stats"].append({"bbox": b, **feat})
        if feat.get("reliable") and feat.get("median_mm") is not None:
            usable.append((b, feat))
    ordinal = int(op.get("ordinal") or 1)
    if len(usable) < max(2, ordinal):
        meta["reason"] = "not_enough_reliable_depth_candidates_for_ordinal"
        meta["usable_count"] = len(usable)
        return None, meta

    near_small = depth_direction == "smaller-is-near"
    nearest_reverse = not near_small
    reverse = nearest_reverse if mode == "nearest" else not nearest_reverse
    usable.sort(key=lambda pair: float(pair[1]["median_mm"]), reverse=reverse)
    idx = ordinal - 1
    if idx >= len(usable):
        meta["reason"] = "ordinal_exceeds_candidate_count"
        return None, meta

    # Exact ordinal requires the selected rank to be separated from adjacent ranks.
    required_pairs = []
    if idx > 0:
        required_pairs.append((idx - 1, idx))
    if idx + 1 < len(usable):
        required_pairs.append((idx, idx + 1))
    sep_details = []
    for i, j in required_pairs:
        d1 = float(usable[i][1]["median_mm"])
        d2 = float(usable[j][1]["median_mm"])
        passed, gap_abs, gap_rel = _depth_pair_separated(d1, d2)
        sep_details.append({"rank_pair": [i + 1, j + 1], "gap_abs_mm": gap_abs, "gap_rel": gap_rel, "passed": passed})
        if not passed:
            meta["reason"] = "adjacent_depth_ranks_not_separated"
            meta["separation"] = sep_details
            return None, meta

    chosen, feat = usable[idx]
    meta.update({
        "route": "depth_rank_success",
        "selected_rank": ordinal,
        "selected_depth_mm": feat["median_mm"],
        "usable_count": len(usable),
        "separation": sep_details,
    })
    return list(chosen), meta


def _expand_bbox(b: List[float], margin: float = 0.05) -> List[float]:
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return [max(0.0, x1 - margin*w), max(0.0, y1 - margin*h), min(1.0, x2 + margin*w), min(1.0, y2 + margin*h)]


def refine_part_inside_parent(
    client: OpenAI,
    item: dict,
    image_root: Path,
    parent_box: List[float],
) -> Dict[str, Any]:
    try:
        image = load_rgb(resolve_image_path(image_root, item["visible"]))
    except Exception as e:
        return {"bbox": None, "status": f"image_error:{type(e).__name__}:{e}"}
    parent = _expand_bbox(parent_box, 0.05)
    w, h = image.size
    x1, y1, x2, y2 = _bbox_to_pixels(parent, w, h)
    crop = image.crop((x1, y1, x2, y2)).convert("RGB")
    prompt = (
        "This crop contains the parent instance that has ALREADY been selected using depth. "
        "Ignore the nearest/farthest/front-back selection phrase now. Within this crop, locate ONLY "
        "the final target part/object described by the original query. Do not output the whole parent "
        "unless the original query targets the whole parent. Return only "
        '{"bbox_2d":[x1,y1,x2,y2]} with coordinates normalized to 0-1000 within this crop.\n'
        f"ORIGINAL QUERY: {item['query']}"
    )
    rec = call_prompt_on_image_all_budgets(client, crop, prompt, False)
    cb = success_bbox(rec)
    if cb is None:
        return {"bbox": None, "status": "part_refine_failed", "raw": rec}
    # map crop-normalized bbox back to full-image normalized coordinates
    px1, py1, px2, py2 = parent
    pw, ph = px2 - px1, py2 - py1
    full = [
        px1 + cb[0] * pw,
        py1 + cb[1] * ph,
        px1 + cb[2] * pw,
        py1 + cb[3] * ph,
    ]
    if not valid_bbox(full):
        return {"bbox": None, "status": "part_refine_invalid_mapped_box", "raw": rec}
    return {"bbox": full, "status": "success", "crop_parent": parent, "crop_bbox": cb, "raw": rec}


def depth_special_complete(record: Any, depth_direction: str) -> bool:
    if not isinstance(record, dict):
        return False
    status = str(record.get("status", ""))
    recorded_direction = record.get("depth_direction")
    # If the user later confirms/reverses depth direction, recompute any old result.
    if recorded_direction is not None and recorded_direction != depth_direction:
        return False
    if status == "depth_rejected_direction_unconfirmed":
        return depth_direction == "auto"
    # Enumeration failures from V4/V5 are reopened if the new 16k/32k enum
    # schedule still has unused attempts. Other evidence/semantic failures stay
    # terminal and simply fall back to the RGB base.
    if status == "depth_rejected_enumeration":
        enum = record.get("enumeration") if isinstance(record.get("enumeration"), dict) else {}
        attempts = enum.get("enum_attempts", []) if isinstance(enum.get("enum_attempts"), list) else []
        return _depth_enum_schedule_complete(attempts)
    return status in {
        "success", "depth_rejected_nonmetric",
        "depth_rejected_no_rank_operator", "depth_rejected_numeric_evidence",
        "depth_rejected_part_refine",
        "depth_rejected_unsafe_binding", "depth_rejected_anchor_selector",
        "depth_rejected_relation_chain", "depth_rejected_ordinal_gt1",
    }


def run_depth_special_phase(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    depth_direction: str,
    include_t2: bool = False,
    limit: Optional[int] = None,
) -> None:
    records = state["depth_special"]
    targets = []
    for key, item in queries.items():
        query = str(item.get("query", ""))
        op = classify_depth_query(query)
        # Strong IR + bare nearest/farthest is a genuine multimodal query even
        # when global T2 ablation is disabled (e.g. "warmest farthest pedestrian").
        combo_t2 = needs_strong_ir(query) and op["type"] == "T2_IMPLICIT"
        if op["type"] == "T1_STRICT" or combo_t2 or (include_t2 and op["type"] == "T2_IMPLICIT"):
            targets.append(key)
    pending = [k for k in targets if not depth_special_complete(records.get(k), depth_direction)]
    if limit is not None:
        pending = pending[: max(0, int(limit))]
    print(f"\n[depth_special] targets={len(targets)} complete={len(targets)-len(pending)} pending={len(pending)}")
    if not pending:
        return

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]
        query = str(item["query"])
        op = classify_depth_query(query)
        binding = classify_depth_binding(query, op)

        role = binding.get("role")
        if role == "ANCHOR_SELECTOR":
            return {
                "bbox": None, "status": "depth_rejected_anchor_selector",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        if role == "UNSAFE_RELATION_CHAIN":
            return {
                "bbox": None, "status": "depth_rejected_relation_chain",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        if role not in {"DIRECT_TARGET", "PARENT_SELECTOR"}:
            return {
                "bbox": None, "status": "depth_rejected_unsafe_binding",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        if depth_direction == "auto":
            return {
                "bbox": None, "status": "depth_rejected_direction_unconfirmed",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        if op.get("mode") not in {"nearest", "farthest"}:
            return {
                "bbox": None, "status": "depth_rejected_no_rank_operator",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        # V7.2 safety rule: second/third/etc. depend heavily on complete instance
        # enumeration. Keep only ordinal=1 extremes (closest/farthest/etc.).
        ordinal = int(op.get("ordinal") or 1)
        if ordinal > 1:
            return {
                "bbox": None, "status": "depth_rejected_ordinal_gt1",
                "operator": op, "binding": binding, "depth_direction": depth_direction,
            }
        depth_arr, depth_meta = load_metric_depth(item, image_root)
        if depth_arr is None or not depth_meta.get("metric16"):
            return {
                "bbox": None, "status": "depth_rejected_nonmetric",
                "operator": op, "binding": binding,
                "depth_meta": depth_meta, "depth_direction": depth_direction,
            }

        required_count = max(2, ordinal)
        enum = enumerate_depth_candidates(
            client, item, image_root, records.get(key), required_count=required_count
        )
        boxes = [list(b) for b in enum.get("boxes", []) if valid_bbox(b)]
        if len(boxes) < required_count:
            return {
                "bbox": None, "status": "depth_rejected_enumeration", "operator": op,
                "binding": binding, "depth_meta": depth_meta, "enumeration": enum,
                "depth_direction": depth_direction,
            }

        chosen_parent, rank_meta = depth_rank_boxes(boxes, depth_arr, op, depth_direction)
        if chosen_parent is None:
            return {
                "bbox": None, "status": "depth_rejected_numeric_evidence", "operator": op,
                "binding": binding, "depth_meta": depth_meta, "enumeration": enum,
                "depth_direction": depth_direction, "depth_rank": rank_meta,
            }

        if role == "PARENT_SELECTOR":
            part = refine_part_inside_parent(client, item, image_root, chosen_parent)
            if success_bbox(part) is None:
                return {
                    "bbox": None, "status": "depth_rejected_part_refine", "operator": op,
                    "binding": binding, "depth_meta": depth_meta, "enumeration": enum,
                    "depth_direction": depth_direction, "depth_rank": rank_meta,
                    "selected_parent": chosen_parent, "part_refine": part,
                }
            return {
                "bbox": success_bbox(part), "status": "success", "operator": op,
                "binding": binding, "depth_meta": depth_meta, "enumeration": enum,
                "depth_direction": depth_direction, "depth_rank": rank_meta,
                "selected_parent": chosen_parent, "part_refine": part,
            }

        return {
            "bbox": chosen_parent, "status": "success", "operator": op,
            "binding": binding, "depth_meta": depth_meta, "enumeration": enum,
            "depth_rank": rank_meta, "depth_direction": depth_direction,
        }

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, REFINE_WORKERS))) as executor:
        futures = {executor.submit(one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "bbox": None,
                    "status": "depth_rejected_unsafe_binding",
                    "error": f"worker_error:{type(e).__name__}:{e}",
                    "depth_direction": depth_direction,
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 20 == 0 or rec.get("status") != "success":
                print(f"  depth_special {completed}/{len(pending)} {key} status={rec.get('status')}")
    atomic_write_json(state_path, state)


def depth_medium_t3_choice(
    query: str,
    candidate_clusters: Sequence[Dict[str, Any]],
    item: dict,
    image_root: Path,
    depth_direction: str,
) -> Tuple[Optional[List[float]], Dict[str, Any]]:
    op = classify_depth_query(query)
    if op.get("type") != "T3_WEAK":
        return None, {"route": "depth_medium_not_applicable", "operator": op}
    if depth_direction == "auto":
        return None, {"route": "depth_medium_rejected", "reason": "depth_direction_unconfirmed", "operator": op}
    depth_arr, depth_meta = load_metric_depth(item, image_root)
    if depth_arr is None or not depth_meta.get("metric16"):
        return None, {"route": "depth_medium_rejected", "reason": "nonmetric_depth", "depth_meta": depth_meta, "operator": op}
    boxes = [list(c["rep"]) for c in candidate_clusters if valid_bbox(c.get("rep"))]
    chosen, meta = depth_rank_boxes(boxes, depth_arr, op, depth_direction)
    meta["depth_meta"] = depth_meta
    if chosen is None:
        meta["route"] = "depth_medium_rejected"
        return None, meta
    meta["route"] = "depth_medium_t3_overturn"
    return chosen, meta


def rgb9_target_keys(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    include_depth_t2: bool = False,
) -> List[str]:
    targets = []
    for key, item in queries.items():
        a = success_bbox(state["a_full"].get(key))
        d = success_bbox(state["d_full"].get(key))
        scene = success_bbox(state["scene_a_full"].get(key))
        if a is None or d is None or scene is None:
            continue
        op = classify_depth_query(str(item.get("query", "")))
        # T1/T2 Depth uses a separate all-instance enumeration. Forcing six more
        # RGB9 calls for every Depth query duplicates work and is not consumed by
        # the strict Depth selector.
        if initial_three_all_disagree(a, d, scene):
            targets.append(key)
    return targets


def _prompt_record_terminal(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    if success_bbox(record) is not None:
        return True
    return str(record.get("status", "")) in {
        "failed_all_budgets", "transient_api_failure",
        "terminal_failed_all_budgets", "terminal_image_error", "terminal_worker_error",
    }


def rgb9_extra_complete(record: Any) -> bool:
    """True only when all six extra RGB predictions succeeded."""
    if not isinstance(record, dict):
        return False
    predictions = record.get("predictions")
    if not isinstance(predictions, dict):
        return False
    required = {
        "A_832", "D_832", "SceneA_832",
        "A_1080", "D_1080", "SceneA_1080",
    }
    return all(success_bbox(predictions.get(name)) is not None for name in required)


def rgb9_extra_terminal(record: Any) -> bool:
    """Success or exhausted partial RGB9 is terminal and must not block outputs."""
    if not isinstance(record, dict):
        return False
    predictions = record.get("predictions")
    if not isinstance(predictions, dict):
        return False
    required = {
        "A_832", "D_832", "SceneA_832",
        "A_1080", "D_1080", "SceneA_1080",
    }
    return all(_prompt_record_terminal(predictions.get(name)) for name in required)


def run_rgb9_extra_phase(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    state_path: Path,
    image_root: Path,
    client: OpenAI,
    workers: int,
    scene_groups: Dict[str, List[Tuple[str, str]]],
    limit: Optional[int] = None,
    include_depth_t2: bool = False,
) -> None:
    records = state["rgb9_extra"]
    targets = rgb9_target_keys(queries, state, include_depth_t2=include_depth_t2)
    pending = [key for key in targets if not rgb9_extra_terminal(records.get(key))]
    if limit is not None:
        pending = pending[: max(0, int(limit))]
    full = sum(rgb9_extra_complete(records.get(k)) for k in targets)
    terminal_partial = sum(rgb9_extra_terminal(records.get(k)) and not rgb9_extra_complete(records.get(k)) for k in targets)
    print(
        f"\n[rgb9_extra] targets={len(targets)} full={full} "
        f"terminal_partial={terminal_partial} pending={len(pending)}"
    )
    if not pending:
        return

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]
        old = records.get(key) if isinstance(records.get(key), dict) else {}
        predictions = dict(old.get("predictions", {})) if isinstance(old.get("predictions"), dict) else {}
        try:
            original = load_rgb(resolve_image_path(image_root, item["visible"]))
        except Exception as e:
            # Mark every missing route terminal so this key cannot block resume.
            for size in (832, 1080):
                for route in ("A", "D", "SceneA"):
                    label = f"{route}_{size}"
                    predictions.setdefault(label, {
                        "bbox": None, "status": "terminal_image_error",
                        "error": f"{type(e).__name__}:{e}", "attempts": [],
                    })
            return {"status": "terminal_partial", "predictions": predictions}

        scene_prompt, context_count = build_a_scene_prompt(
            key,
            item["query"],
            scene_groups.get(item["visible"], [(key, item["query"])]),
        )
        prompts = {
            "A": (build_a_fast_prompt(item["query"]), False),
            "D": (build_d_fast_prompt(item["query"]), False),
            "SceneA": (scene_prompt, True),
        }
        for size in (832, 1080):
            resized = resize_long_side(original, size)
            for route in ("A", "D", "SceneA"):
                label = f"{route}_{size}"
                if _prompt_record_terminal(predictions.get(label)):
                    continue
                prompt, scene_parser = prompts[route]
                rec = call_prompt_on_image_all_budgets(
                    client,
                    resized,
                    prompt,
                    scene_parser,
                    previous_record=predictions.get(label),
                )
                # Normalize exhausted failures as terminal auxiliary failures.
                if success_bbox(rec) is None and rec.get("status") in {"failed_all_budgets", "transient_api_failure"}:
                    rec["status"] = "terminal_failed_all_budgets"
                rec.update({"route": route, "size": size, "context_count": context_count if route == "SceneA" else 0})
                predictions[label] = rec
        full_success = all(success_bbox(predictions.get(label)) is not None for label in (
            "A_832", "D_832", "SceneA_832", "A_1080", "D_1080", "SceneA_1080"
        ))
        terminal = all(_prompt_record_terminal(predictions.get(label)) for label in (
            "A_832", "D_832", "SceneA_832", "A_1080", "D_1080", "SceneA_1080"
        ))
        return {
            "status": "success" if full_success else ("terminal_partial" if terminal else "incomplete"),
            "predictions": predictions,
        }

    lock = threading.Lock()
    completed = 0
    unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, key): key for key in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try:
                rec = future.result()
            except Exception as e:
                rec = {
                    "status": "terminal_worker_error",
                    "error": f"{type(e).__name__}:{e}",
                    "predictions": records.get(key, {}).get("predictions", {}),
                }
            with lock:
                records[key] = rec
                completed += 1
                unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state)
                    unsaved = 0
            if completed <= 10 or completed % 20 == 0 or not rgb9_extra_complete(rec):
                print(f"  {completed}/{len(pending)} {key} status={rec.get('status')}")
    atomic_write_json(state_path, state)


def build_rgb9_observations(key: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    observations: List[Dict[str, Any]] = []
    native_specs = [
        ("a_full", "A", "A_native"),
        ("d_full", "D", "D_native"),
        ("scene_a_full", "SceneA", "SceneA_native"),
    ]
    for phase, route, source in native_specs:
        b = success_bbox(state.get(phase, {}).get(key))
        if b is not None:
            observations.append(make_observation(b, route, None, source, False))

    rec = state.get("rgb9_extra", {}).get(key)
    predictions = rec.get("predictions", {}) if isinstance(rec, dict) and isinstance(rec.get("predictions"), dict) else {}
    for size in (832, 1080):
        for route in ("A", "D", "SceneA"):
            label = f"{route}_{size}"
            b = success_bbox(predictions.get(label))
            if b is None:
                continue
            observations.append(make_observation(b, route, size, label, False))
    return observations


def complete_link_rgb9_clusters(
    observations: List[Dict[str, Any]],
    threshold: float = AD_AGREE_IOU,
) -> List[Dict[str, Any]]:
    """枚举最大完全子图，保证簇内任意两框IoU都达到阈值，避免链式误合并。"""
    n = len(observations)
    cliques: List[Tuple[int, ...]] = []
    for size in range(n, 0, -1):
        for combo in itertools.combinations(range(n), size):
            if any(set(combo).issubset(set(existing)) for existing in cliques):
                continue
            if all(
                bbox_iou(observations[i]["bbox"], observations[j]["bbox"]) >= threshold
                for i, j in itertools.combinations(combo, 2)
            ):
                cliques.append(combo)

    clusters: List[Dict[str, Any]] = []
    for combo in cliques:
        obs = [observations[i] for i in combo]
        boxes = [o["bbox"] for o in obs]
        pair_ious = [
            bbox_iou(boxes[i], boxes[j])
            for i in range(len(boxes))
            for j in range(i + 1, len(boxes))
        ]
        routes = sorted(set(o["route"] for o in obs))
        scales = sorted(set("native" if o["size"] is None else str(o["size"]) for o in obs))
        rep = medoid_box_from_boxes(boxes)
        clusters.append({
            "observations": obs,
            "rep": rep,
            "votes": len(obs),
            "routes": routes,
            "prompt_support": len(routes),
            "search_routes": routes,
            "search_cross_prompt": len(routes) >= 2,
            "scales": scales,
            "search_scales": scales,
            "scale_support": len(scales),
            "search_scale_support": len(scales),
            "search_votes": len(obs),
            "mean_iou": float(np.mean(pair_ious)) if pair_ious else 1.0,
            "vote_ratio": len(obs) / max(1, n),
            "rgb_consensus": len(obs) / max(1, n) + 0.10 * (float(np.mean(pair_ious)) if pair_ious else 1.0),
            "sources": [o["source"] for o in obs],
        })
    return clusters


def rank_rgb9_clusters(
    clusters: List[Dict[str, Any]],
    priority: str,
) -> List[Dict[str, Any]]:
    if priority == "prompt_first":
        key_fn = lambda c: (
            c["prompt_support"], c["scale_support"], c["votes"], c["mean_iou"]
        )
    elif priority == "vote_first":
        key_fn = lambda c: (
            c["votes"], c["prompt_support"], c["scale_support"], c["mean_iou"]
        )
    else:
        raise ValueError(priority)
    return sorted(clusters, key=key_fn, reverse=True)


def unique_aux_candidates(ranked: List[Dict[str, Any]], limit: int = 4) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    for cluster in ranked:
        if any(bbox_iou(cluster["rep"], other["rep"]) >= AD_AGREE_IOU for other in selected):
            continue
        selected.append(cluster)
        if len(selected) >= limit:
            break
    return selected


def pick_first_valid(*boxes: Optional[List[float]]) -> Optional[List[float]]:
    for box in boxes:
        if box is not None and valid_bbox(box):
            return list(box)
    return None


def choose_ads_consensus(
    a: List[float],
    d: List[float],
    s: List[float],
    fallback: str,
) -> Tuple[List[float], str]:
    ad = bbox_iou(a, d)
    ass = bbox_iou(a, s)
    ds = bbox_iou(d, s)
    if ad >= AD_AGREE_IOU:
        return list(d), "ad_agree_use_d"
    if ass >= AD_AGREE_IOU and ds < AD_AGREE_IOU:
        return list(a), "as_agree_use_a"
    if ds >= AD_AGREE_IOU and ass < AD_AGREE_IOU:
        return list(d), "ds_agree_use_d"
    if ass >= AD_AGREE_IOU and ds >= AD_AGREE_IOU:
        return list(s), "scene_bridges_a_d"
    selected = {"a": a, "d": d, "scene": s}[fallback]
    return list(selected), f"all_disagree_fallback_{fallback}"


def submission_from_boxes(
    queries: Dict[str, dict],
    selected: Dict[str, List[float]],
) -> Dict[str, dict]:
    return {
        key: clean_submission_entry(item, list(selected[key]))
        for key, item in queries.items()
    }


def build_triple_submissions(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    image_root: Path,
    depth_direction: str = "auto",
    include_depth_t2: bool = False,
) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, Any]]:
    boxes: Dict[str, Dict[str, List[float]]] = {"a": {}, "d": {}, "scene": {}}
    unresolved = []
    for key in queries:
        a = success_bbox(state["a_full"].get(key))
        d = success_bbox(state["d_full"].get(key))
        s = success_bbox(state["scene_a_full"].get(key))
        if a is None or d is None or s is None:
            unresolved.append({
                "key": key,
                "a": a is not None,
                "d": d is not None,
                "scene": s is not None,
            })
            continue
        boxes["a"][key] = a
        boxes["d"][key] = d
        boxes["scene"][key] = s
    if unresolved:
        raise RuntimeError(
            f"三路尚有 {len(unresolved)} 个key未全部成功；重新运行会只重试失败路。"
            f" 示例：{unresolved[:10]}"
        )

    selected: Dict[str, Dict[str, List[float]]] = {
        "01_BASELINE_ONLY_A": {},
        "02_BASELINE_ONLY_D": {},
        "03_BASELINE_ONLY_SCENE_A": {},
        "10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY": {},
        "11_ABLATION_ALL_HARD_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY": {},
        "12_ABLATION_SCENE_RULE_OR_RGB9_NO_DEPTH_IR": {},
        "13_ABLATION_ALL_HARD_RGB9_NO_DEPTH_IR_PROMPT_FIRST": {},
        "14_COMPARE_ALL_HARD_RGB9_NO_DEPTH_IR_VOTE_FIRST": {},
        "15_COMPARE_ALL_HARD_RGB9_WITH_STRICT_DEPTH_IR_GEOMETRY": {},
        "20_MULTIMODAL_IR_DIRECT_DEPTH_STRICT": {},
        "21_MULTIMODAL_IR_DIRECT_DEPTH_MEDIUM": {},
        "22_DEPTH_T2_ABLATION": {},
        "23_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_STRICT": {},
        "24_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_MEDIUM": {},
    }
    route_counts: Dict[str, Counter] = {
        name: Counter() for name in selected
    }
    pair_counts = Counter()
    relevance_counts = Counter()
    per_key_decisions: Dict[str, Any] = {}

    for key in queries:
        a, d, s = boxes["a"][key], boxes["d"][key], boxes["scene"][key]
        ad = bbox_iou(a, d)
        ass = bbox_iou(a, s)
        ds = bbox_iou(d, s)
        if ad >= AD_AGREE_IOU:
            pair_counts["AD_agree"] += 1
        if ass >= AD_AGREE_IOU:
            pair_counts["AS_agree"] += 1
        if ds >= AD_AGREE_IOU:
            pair_counts["DS_agree"] += 1
        if ad < AD_AGREE_IOU and ass < AD_AGREE_IOU and ds < AD_AGREE_IOU:
            pair_counts["all_three_disagree"] += 1

        selected["01_BASELINE_ONLY_A"][key] = list(a)
        selected["02_BASELINE_ONLY_D"][key] = list(d)
        selected["03_BASELINE_ONLY_SCENE_A"][key] = list(s)
        relevance = scene_relevance_reason(key, queries)
        if relevance is not None:
            relevance_counts[relevance] += 1

        initial_box, initial_route = choose_initial_three_consensus(a, d, s)
        if initial_box is not None:
            for name in selected:
                if name.startswith(("01_", "02_", "03_")):
                    continue
                selected[name][key] = list(initial_box)
                route_counts[name][initial_route] += 1
            per_key_decisions[key] = {
                "difficulty": "initial_three_have_agreement",
                "initial_route": initial_route,
                "relevance": relevance,
                "pair_ious": {"AD": ad, "AScene": ass, "DScene": ds},
            }
            continue

        rgb9_record = state["rgb9_extra"].get(key)
        observations = build_rgb9_observations(key, state)
        clusters = complete_link_rgb9_clusters(observations) if observations else []
        ranked_prompt = rank_rgb9_clusters(clusters, "prompt_first") if clusters else []
        ranked_vote = rank_rgb9_clusters(clusters, "vote_first") if clusters else []

        # Auxiliary RGB9 may terminate partially.  Never block a full submission:
        # use whatever successful RGB evidence exists; if there is no useful
        # extra consensus, fall back deterministically to Scene for a validated
        # Scene-relevance shortcut, otherwise D.
        if ranked_prompt and len(observations) >= 4 and ranked_prompt[0].get("votes", 0) >= 2:
            rgb_prompt_box = list(ranked_prompt[0]["rep"])
            rgb_vote_box = list(ranked_vote[0]["rep"]) if ranked_vote else list(rgb_prompt_box)
            rgb9_route = "rgb9_partial" if not rgb9_extra_complete(rgb9_record) else "rgb9_full"
        else:
            rgb_prompt_box = list(s if relevance is not None else d)
            rgb_vote_box = list(rgb_prompt_box)
            rgb9_route = "rgb9_terminal_fallback_scene" if relevance is not None else "rgb9_terminal_fallback_d"
        aux_candidates = unique_aux_candidates(ranked_prompt) if ranked_prompt else []
        ir_arr, depth_arr = load_aux_modalities(queries[key], image_root)
        strict_aux_box, strict_aux_meta = choose_independent_aux_candidate(
            aux_candidates,
            queries[key]["query"],
            ir_arr,
            depth_arr,
            a,
            d,
        )
        relaxed_aux_box, relaxed_aux_meta = choose_independent_aux_candidate(
            aux_candidates,
            queries[key]["query"],
            ir_arr,
            depth_arr,
            a,
            d,
            depth_global_min_valid_ratio=0.20,
            depth_min_valid_ratio=0.25,
            depth_min_abs_gap_mm=400.0,
            depth_min_rel_gap=0.10,
            depth_max_mad_rel=0.30,
            ir_good_range_threshold=15.0,
            ir_min_best_support=0.08,
            ir_min_support_gap=0.08,
            rgb_max_gap_for_ir_overturn=0.15,
        )
        strict_box = list(strict_aux_box) if strict_aux_box is not None else rgb_prompt_box
        relaxed_box = list(relaxed_aux_box) if relaxed_aux_box is not None else rgb_prompt_box
        strict_route = strict_aux_meta.get("route") if strict_aux_box is not None else "rgb9_prompt_first_aux_rejected"
        relaxed_route = relaxed_aux_meta.get("route") if relaxed_aux_box is not None else "rgb9_prompt_first_aux_rejected"

        main_name = "10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"
        if relevance is not None:
            selected[main_name][key] = list(s)
            route_counts[main_name][f"scene_shortcut_{relevance}"] += 1
        else:
            selected[main_name][key] = relaxed_box
            route_counts[main_name][relaxed_route] += 1

        no_shortcut = "11_ABLATION_ALL_HARD_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"
        selected[no_shortcut][key] = relaxed_box
        route_counts[no_shortcut][relaxed_route] += 1

        scene_no_aux = "12_ABLATION_SCENE_RULE_OR_RGB9_NO_DEPTH_IR"
        if relevance is not None:
            selected[scene_no_aux][key] = list(s)
            route_counts[scene_no_aux][f"scene_shortcut_{relevance}"] += 1
        else:
            selected[scene_no_aux][key] = rgb_prompt_box
            route_counts[scene_no_aux]["rgb9_prompt_first"] += 1

        prompt_first = "13_ABLATION_ALL_HARD_RGB9_NO_DEPTH_IR_PROMPT_FIRST"
        selected[prompt_first][key] = rgb_prompt_box
        route_counts[prompt_first]["rgb9_prompt_first"] += 1

        vote_first = "14_COMPARE_ALL_HARD_RGB9_NO_DEPTH_IR_VOTE_FIRST"
        selected[vote_first][key] = rgb_vote_box
        route_counts[vote_first]["rgb9_vote_first"] += 1

        strict_name = "15_COMPARE_ALL_HARD_RGB9_WITH_STRICT_DEPTH_IR_GEOMETRY"
        selected[strict_name][key] = strict_box
        route_counts[strict_name][strict_route] += 1

        per_key_decisions[key] = {
            "difficulty": "all_three_disagree_rgb9",
            "relevance": relevance,
            "rgb9_status": rgb9_route,
            "pair_ious": {"AD": ad, "AScene": ass, "DScene": ds},
            "rgb9_prompt_first": {
                "bbox": rgb_prompt_box,
                "top_cluster": {
                    k: ranked_prompt[0][k]
                    for k in ("votes", "prompt_support", "scale_support", "mean_iou", "routes", "scales", "sources")
                },
            },
            "rgb9_vote_first": {
                "bbox": rgb_vote_box,
                "top_cluster": {
                    k: ranked_vote[0][k]
                    for k in ("votes", "prompt_support", "scale_support", "mean_iou", "routes", "scales", "sources")
                },
            },
            "strict_aux": strict_aux_meta,
            "relaxed_aux": relaxed_aux_meta,
        }

    # ------------------------------------------------------------------
    # New multimodal outputs use TWO immutable bases in the same run:
    #   - file 10 = leaderboard-oriented base (already contains the older relaxed
    #               Depth/IR/Geometry logic on hard RGB cases);
    #   - file 12 = clean RGB-only ablation base (Scene shortcut + RGB9 only).
    #
    # Files 20/21 are the practical leaderboard variants built on file 10.
    # Files 23/24 are clean ablations built on file 12, so the net contribution
    # of the new semantic IR + strict programmatic Depth policy remains measurable.
    #
    # IR: direct RGB+IR re-perception on high-precision thermal queries.
    # Depth: numeric same-class ranking only for DIRECT_TARGET/PARENT_SELECTOR.
    # IR+Depth: both are audited; a combined result is accepted only when the
    # thermal RGB+IR target and the numeric Depth-selected target agree. A
    # conflict never lets one modality blindly erase the other.
    # ------------------------------------------------------------------
    mm_strict = selected["20_MULTIMODAL_IR_DIRECT_DEPTH_STRICT"]
    mm_medium = selected["21_MULTIMODAL_IR_DIRECT_DEPTH_MEDIUM"]
    t2_ablation = selected["22_DEPTH_T2_ABLATION"]
    clean_strict = selected["23_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_STRICT"]
    clean_medium = selected["24_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_MEDIUM"]
    mm_audit: Dict[str, Any] = {}

    leaderboard_base_name = "10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"
    clean_base_name = "12_ABLATION_SCENE_RULE_OR_RGB9_NO_DEPTH_IR"

    for key, item in queries.items():
        leaderboard_base_box = list(selected[leaderboard_base_name][key])
        clean_base_box = list(selected[clean_base_name][key])

        strict_box = list(leaderboard_base_box)
        medium_box = list(leaderboard_base_box)
        t2_box = list(leaderboard_base_box)
        clean_strict_box = list(clean_base_box)
        clean_medium_box = list(clean_base_box)

        query = str(item.get("query", ""))
        ir_needed = needs_strong_ir(query)
        dop = classify_depth_query(query)
        binding = classify_depth_binding(query, dop)
        audit = {
            "leaderboard_base_name": leaderboard_base_name,
            "leaderboard_base_bbox": leaderboard_base_box,
            "clean_base_name": clean_base_name,
            "clean_base_bbox": clean_base_box,
            "ir_needed": ir_needed,
            "depth_operator": dop,
            "depth_binding": binding,
            "strict_route": "leaderboard_base10",
            "medium_route": "leaderboard_base10",
            "t2_route": "leaderboard_base10",
            "clean_strict_route": "clean_base12",
            "clean_medium_route": "clean_base12",
        }

        ir_rec = state["ir_joint"].get(key) if ir_needed else None
        ir_box = success_bbox(ir_rec) if ir_needed else None
        if ir_needed:
            audit["ir_status"] = ir_rec.get("status") if isinstance(ir_rec, dict) else "missing"
            if ir_box is not None:
                strict_box = list(ir_box)
                medium_box = list(ir_box)
                t2_box = list(ir_box)
                clean_strict_box = list(ir_box)
                clean_medium_box = list(ir_box)
                audit["strict_route"] = "ir_joint_direct"
                audit["medium_route"] = "ir_joint_direct"
                audit["t2_route"] = "ir_joint_direct"
                audit["clean_strict_route"] = "ir_joint_direct"
                audit["clean_medium_route"] = "ir_joint_direct"
                audit["ir_bbox"] = ir_box
            else:
                audit["ir_fallback"] = {
                    "leaderboard": "base10",
                    "clean_ablation": "base12",
                }

        depth_rec = state["depth_special"].get(key)
        dbox = success_bbox(depth_rec)
        if isinstance(depth_rec, dict):
            audit["depth_special"] = depth_rec

        # Strong IR + strong camera-depth query: never silently choose one
        # modality over the other. If both independently select the same target,
        # keep the RGB+IR box. If they disagree, keep IR and expose the conflict
        # in the audit for the small dedicated IR+Depth subset.
        if ir_needed and dop.get("type") in {"T1_STRICT", "T2_IMPLICIT"}:
            if ir_box is not None and dbox is not None:
                agree_iou = bbox_iou(ir_box, dbox)
                audit["ir_depth_iou"] = agree_iou
                if agree_iou >= AD_AGREE_IOU:
                    strict_box = list(ir_box)
                    medium_box = list(ir_box)
                    t2_box = list(ir_box)
                    clean_strict_box = list(ir_box)
                    clean_medium_box = list(ir_box)
                    audit["strict_route"] = "ir_depth_agree_keep_ir"
                    audit["medium_route"] = "ir_depth_agree_keep_ir"
                    audit["t2_route"] = "ir_depth_agree_keep_ir"
                    audit["clean_strict_route"] = "ir_depth_agree_keep_ir"
                    audit["clean_medium_route"] = "ir_depth_agree_keep_ir"
                    audit["combined_modalities"] = "IR and Depth agree on target"
                else:
                    audit["combined_modalities"] = "IR/Depth conflict; conservative IR fallback"
                    audit["strict_route"] = "ir_depth_conflict_keep_ir"
                    audit["medium_route"] = "ir_depth_conflict_keep_ir"
                    audit["t2_route"] = "ir_depth_conflict_keep_ir"
                    audit["clean_strict_route"] = "ir_depth_conflict_keep_ir"
                    audit["clean_medium_route"] = "ir_depth_conflict_keep_ir"
            elif ir_box is not None:
                audit["combined_modalities"] = "Depth unavailable/rejected; IR fallback"
            elif dbox is not None:
                # Depth alone cannot answer a thermal query. Each branch returns
                # to its own immutable base rather than borrowing the other base.
                audit["combined_modalities"] = "IR unavailable; Depth alone not allowed; base fallback"
                strict_box = list(leaderboard_base_box)
                medium_box = list(leaderboard_base_box)
                t2_box = list(leaderboard_base_box)
                clean_strict_box = list(clean_base_box)
                clean_medium_box = list(clean_base_box)
                audit["strict_route"] = "ir_failed_depth_alone_rejected_base10"
                audit["medium_route"] = "ir_failed_depth_alone_rejected_base10"
                audit["t2_route"] = "ir_failed_depth_alone_rejected_base10"
                audit["clean_strict_route"] = "ir_failed_depth_alone_rejected_base12"
                audit["clean_medium_route"] = "ir_failed_depth_alone_rejected_base12"

        elif not ir_needed and dop.get("type") == "T1_STRICT":
            if dbox is not None:
                strict_box = list(dbox)
                medium_box = list(dbox)
                clean_strict_box = list(dbox)
                clean_medium_box = list(dbox)
                audit["strict_route"] = "depth_t1_strict"
                audit["medium_route"] = "depth_t1_strict"
                audit["clean_strict_route"] = "depth_t1_strict"
                audit["clean_medium_route"] = "depth_t1_strict"

        if not ir_needed and dop.get("type") == "T2_IMPLICIT" and include_depth_t2:
            if dbox is not None:
                t2_box = list(dbox)
                audit["t2_route"] = "depth_t2_ablation"
            audit["depth_special_t2"] = depth_rec

        # T3 is deliberately weaker: only when the original three RGB prompts all
        # disagreed and at least some extra RGB9 evidence is usable can metric
        # Depth overturn the corresponding base's RGB choice. The same T3 choice
        # is applied to leaderboard and clean-ablation branches; otherwise each
        # branch keeps its own base.
        if not ir_needed and dop.get("type") == "T3_WEAK":
            a = boxes["a"][key]
            d = boxes["d"][key]
            sc = boxes["scene"][key]
            if initial_three_all_disagree(a, d, sc):
                obs = build_rgb9_observations(key, state)
                if len(obs) >= 4:
                    clusters = rank_rgb9_clusters(complete_link_rgb9_clusters(obs), "prompt_first")
                    candidates = unique_aux_candidates(clusters, limit=DEPTH_ENUM_MAX_BOXES)
                    t3_box, t3_meta = depth_medium_t3_choice(
                        query, candidates, item, image_root, depth_direction
                    )
                    audit["depth_t3"] = t3_meta
                    if t3_box is not None:
                        medium_box = list(t3_box)
                        clean_medium_box = list(t3_box)
                        audit["medium_route"] = "depth_t3_medium"
                        audit["clean_medium_route"] = "depth_t3_medium"
                else:
                    audit["depth_t3"] = {
                        "route": "depth_medium_rejected",
                        "reason": "insufficient_rgb9_candidates",
                    }

        if ir_needed and dop.get("type") not in {"NONE", "T1_STRICT", "T2_IMPLICIT"}:
            audit["combined_modalities"] = "IR primary; simple non-T1 Depth override disabled"

        mm_strict[key] = strict_box
        mm_medium[key] = medium_box
        t2_ablation[key] = t2_box if include_depth_t2 else strict_box
        clean_strict[key] = clean_strict_box
        clean_medium[key] = clean_medium_box

        route_counts["20_MULTIMODAL_IR_DIRECT_DEPTH_STRICT"][audit["strict_route"]] += 1
        route_counts["21_MULTIMODAL_IR_DIRECT_DEPTH_MEDIUM"][audit["medium_route"]] += 1
        route_counts["22_DEPTH_T2_ABLATION"][
            audit["t2_route"] if include_depth_t2 else audit["strict_route"]
        ] += 1
        route_counts["23_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_STRICT"][audit["clean_strict_route"]] += 1
        route_counts["24_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_MEDIUM"][audit["clean_medium_route"]] += 1
        mm_audit[key] = audit

    submissions = {
        name: submission_from_boxes(queries, chosen)
        for name, chosen in selected.items()
    }
    budget_counts = {}
    for phase in ("a_full", "d_full", "scene_a_full"):
        budget_counts[phase] = dict(Counter(
            str(state[phase][key].get("success_max_tokens"))
            for key in queries
        ))
    summary = {
        "pipeline_id": TRIPLE_PIPELINE_ID,
        "query_count": len(queries),
        "token_budgets": list(FULL_TOKEN_BUDGETS),
        "retries_by_budget": {str(k): int(v) for k, v in FULL_RETRIES_BY_BUDGET.items()},
        "full_emergency_max_tokens": FULL_EMERGENCY_MAX_TOKENS,
        "full_emergency_retries": FULL_EMERGENCY_RETRIES,
        "depth_enum_token_budgets": list(DEPTH_ENUM_TOKEN_BUDGETS),
        "depth_enum_retries_by_budget": {str(k): int(v) for k, v in DEPTH_ENUM_RETRIES_BY_BUDGET.items()},
        "rgb9_token_budgets": list(RGB9_TOKEN_BUDGETS),
        "rgb9_retries_per_budget": RGB9_RETRIES_PER_BUDGET,
        "success_budget_counts": budget_counts,
        "pair_counts": dict(pair_counts),
        "scene_relevance_counts": dict(relevance_counts),
        "fusion_route_counts": {
            name: dict(counts) for name, counts in route_counts.items()
        },
        "per_key_decisions": per_key_decisions,
        "multimodal_decisions": mm_audit,
        "strong_ir_query_count": sum(1 for item in queries.values() if needs_strong_ir(str(item.get("query", "")))),
        "depth_type_counts": dict(Counter(classify_depth_query(str(item.get("query", ""))).get("type") for item in queries.values())),
        "depth_binding_counts": dict(Counter(
            classify_depth_binding(str(item.get("query", "")), classify_depth_query(str(item.get("query", "")))).get("role")
            for item in queries.values()
        )),
        "strong_ir_depth_combo_count": sum(
            1 for item in queries.values()
            if needs_strong_ir(str(item.get("query", "")))
            and classify_depth_query(str(item.get("query", ""))).get("type") in {"T1_STRICT", "T2_IMPLICIT"}
        ),
        "leaderboard_multimodal_base": leaderboard_base_name,
        "clean_ablation_multimodal_base": clean_base_name,
        "depth_direction": depth_direction,
        "include_depth_t2": include_depth_t2,
    }
    return submissions, summary



# =============================================================================
# 19. V7.3 SEMANTIC ROUTING AUDIT (NO NEW INFERENCE)
# =============================================================================
# Design rule: keep the current V7.2 result as the baseline.  Only modality
# semantics that are explicitly required by the query may propose a change.
# The router is audit-first: by default it writes proposed changes/warnings but
# does NOT create a new leaderboard submission unless --emit-semantic-submission
# is explicitly supplied.
V73_ROUTING_AUDIT_NAME = "00_V7_4_SEMANTIC_ROUTING_AUDIT.json"
V73_ROUTING_SUMMARY_NAME = "00_V7_4_SEMANTIC_ROUTING_SUMMARY.json"
V73_ROUTED_SUBMISSION_NAME = "45_V7_4_SEMANTIC_ROUTER_OPTIONAL"
V73_REGION_PARENT_MIN_CONTAINMENT = 0.70
V73_ORDINAL_COLLISION_IOU = 0.70
V73_ORDINAL_FAMILY_MIN_SIMILARITY = 0.90
V73_ORDER_TOLERANCE = 0.005

THERMAL_REGION_HEAD_RE = re.compile(
    r"^\s*(?:the|a|an)\s+"
    r"(?:[a-z0-9'’-]+[\s,./-]+){0,5}"
    r"(?:region|area|hotspot|hot\s*spot|heat\s*spot|thermal\s*spot|patch|portion)\b",
    re.IGNORECASE,
)
THERMAL_PART_HEAD_RE = re.compile(
    r"^\s*(?:the|a|an)\s+"
    r"(?:(?:warmest|hottest|coldest|coolest|warmer|cooler|colder|thermal|infrared|heated|heat)\s+){1,4}"
    r"(?:part|portion)\b",
    re.IGNORECASE,
)
THERMAL_ENTITY_SELECTOR_RE = re.compile(
    r"\b(?:warmest|hottest|coldest|coolest|warmer|cooler|colder|brightest|darkest|"
    r"strongest\s+(?:thermal|heat)|weakest\s+(?:thermal|heat)|"
    r"heat\s+signature|thermal\s+signature|radiating\s+heat|radiates\s+heat|"
    r"emitting\s+heat|emits\s+heat|heat\s+source|glowing\s+in\s+thermal)\b",
    re.IGNORECASE,
)
THERMAL_DESCRIPTOR_ONLY_RE = re.compile(
    r"\b(?:visible|appearing|appears|looks|shown)\b.{0,40}"
    r"\b(?:thermal|infrared|warm|heated|dark|bright)\b|"
    r"\b(?:thermal|infrared)\b.{0,40}\b(?:view|image|spectrum)\b",
    re.IGNORECASE,
)

def _bbox_area(box: Sequence[float]) -> float:
    if not valid_bbox(list(box)):
        return 0.0
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _containment_ratio(inner: Sequence[float], outer: Sequence[float]) -> float:
    area = _bbox_area(inner)
    if area <= 0:
        return 0.0
    return _intersection_area(inner, outer) / area


def classify_thermal_semantics(query: str) -> str:
    """Classify what IR is allowed to decide.

    REGION_TARGET: the thermal region/area itself is the grounding target, so an
    IR-localized subregion may be the final geometry after parent/alignment checks.
    ENTITY_SELECTOR: thermal evidence is part of selecting which entity is meant;
    IR may select an existing RGB candidate identity but does not own its geometry.
    DESCRIPTOR_ONLY: thermal wording is present but does not conservatively prove
    that it is the selection operator; do not let IR alone change identity.
    NONE: no strong IR semantics.
    """
    q = str(query)
    if not needs_strong_ir(q):
        return "NONE"
    # "region" must be the target head, not merely a later description such as
    # "the monkey ... appearing as a bright thermal spot".  This is deliberately
    # anchored to the opening noun phrase.
    if THERMAL_REGION_HEAD_RE.search(q) or THERMAL_PART_HEAD_RE.search(q):
        return "REGION_TARGET"
    if THERMAL_ENTITY_SELECTOR_RE.search(q):
        return "ENTITY_SELECTOR"
    if THERMAL_DESCRIPTOR_ONLY_RE.search(q):
        return "DESCRIPTOR_ONLY"
    # Conservative default for a bare thermal/infrared mention: audit it, but do
    # not grant automatic instance-changing authority.
    return "DESCRIPTOR_ONLY"


def classify_target_scope(query: str) -> str:
    thermal = classify_thermal_semantics(query)
    if thermal == "REGION_TARGET":
        return "THERMAL_REGION"
    if DEPTH_PART_RE.search(str(query)) or DOUBLE_FAIL_SCENE_BODY_PART_RE.search(str(query)):
        return "PART"
    return "ENTITY"


def _ab_record_health(record: Any) -> Dict[str, Any]:
    """Audit whether the fixed-v2 AB call actually returned usable non-thinking output."""
    if not isinstance(record, dict):
        return {"available": False, "usable": False, "reason": "missing"}
    rounds = record.get("rounds", []) if isinstance(record.get("rounds"), list) else []
    parsed = [r for r in rounds if isinstance(r, dict) and r.get("parse_ok")]
    nonempty = [r for r in parsed if str(r.get("raw_preview", "")).strip()]
    reasoning_zero = all(int(r.get("reasoning_chars") or 0) == 0 for r in parsed)
    usable = str(record.get("status")) == "success" and bool(parsed) and len(nonempty) == len(parsed) and reasoning_zero
    reason = "ok" if usable else "AB output not yet proven usable under fixed-v2 checks"
    return {
        "available": True,
        "usable": usable,
        "status": record.get("status"),
        "parsed_rounds": len(parsed),
        "nonempty_parsed_rounds": len(nonempty),
        "reasoning_zero": reasoning_zero,
        "reason": reason,
    }


def _thermal_region_parent_check(
    key: str,
    ir_box: Sequence[float],
    current_bbox: Sequence[float],
    ab_base_bbox: Sequence[float],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Confirm that a proposed IR subregion lies inside the RGB-selected parent.

    This is geometric alignment evidence, not a proof of object identity.  We
    intentionally require the IR region to be largely contained by a candidate
    that is also compatible with the current/AB parent selection.
    """
    candidates: List[Tuple[str, List[float]]] = []
    if valid_bbox(list(current_bbox)):
        candidates.append(("current_v72", list(current_bbox)))
    if valid_bbox(list(ab_base_bbox)) and bbox_iou(list(ab_base_bbox), list(current_bbox)) < 0.999:
        candidates.append(("ab_base", list(ab_base_bbox)))
    for idx, c in enumerate(_v72_rgb_candidate_clusters(key, state)):
        rep = c.get("rep")
        if valid_bbox(rep):
            candidates.append((f"rgb_cluster_{idx}", list(rep)))

    rows = []
    best = None
    for name, box in candidates:
        containment = _containment_ratio(ir_box, box)
        current_support = max(
            bbox_iou(box, list(current_bbox)),
            _containment_ratio(ir_box, list(current_bbox)),
        )
        row = {
            "source": name,
            "bbox": box,
            "ir_containment": containment,
            "support_vs_current": current_support,
        }
        rows.append(row)
        score = (containment, current_support)
        if best is None or score > best[0]:
            best = (score, row)
    best_row = best[1] if best else None
    confirmed = bool(
        best_row
        and best_row["ir_containment"] >= V73_REGION_PARENT_MIN_CONTAINMENT
        and best_row["support_vs_current"] >= 0.50
    )
    return {
        "confirmed": confirmed,
        "threshold": V73_REGION_PARENT_MIN_CONTAINMENT,
        "best_parent": best_row,
        "candidates": rows,
    }


def _semantic_depth_required(query: str) -> Tuple[bool, Dict[str, Any], Dict[str, Any]]:
    op = classify_depth_query(str(query))
    binding = classify_depth_binding(str(query), op)
    ordinal = int(op.get("ordinal") or 1)
    # User-requested conservative policy: only explicit/strict camera-distance
    # semantics, rank 1.  Bare/implicit T2 and ordinal>1 are audit-only.
    required = op.get("type") == "T1_STRICT" and ordinal == 1
    return required, op, binding


def _ordinal_value(query: str) -> Optional[int]:
    mapping = {
        "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
        "fourth": 4, "forth": 4, "4th": 4, "fifth": 5, "5th": 5,
        "sixth": 6, "6th": 6, "seventh": 7, "7th": 7, "eighth": 8, "8th": 8,
        "ninth": 9, "9th": 9, "tenth": 10, "10th": 10,
    }
    q = str(query).lower()
    for word, value in mapping.items():
        if re.search(r"\b" + re.escape(word) + r"\b", q):
            return value
    return None


def _build_ordinal_consistency_audit(
    queries: Dict[str, dict],
    submission: Dict[str, dict],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Detect sibling collisions/order contradictions. Never auto-reorders boxes."""
    by_image: Dict[str, List[str]] = defaultdict(list)
    for key, item in queries.items():
        by_image[str(item.get("visible"))].append(key)
    per_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    pair_rows: List[Dict[str, Any]] = []
    for _, keys in by_image.items():
        ordered = []
        for key in keys:
            q = str(queries[key].get("query", ""))
            op = classify_query_operator(q)
            ordinal = _ordinal_value(q)
            if op.get("type") != "spatial_order" or ordinal is None:
                continue
            box = submission.get(key, {}).get("bbox")
            if not valid_bbox(box):
                continue
            ordered.append((key, q, op, ordinal, list(box), normalize_ordinal_query(q)))
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                ka, qa, opa, oa, ba, na = ordered[i]
                kb, qb, opb, ob, bb, nb = ordered[j]
                if oa == ob or opa.get("axis") != opb.get("axis") or bool(opa.get("reverse")) != bool(opb.get("reverse")):
                    continue
                similarity = difflib.SequenceMatcher(None, na, nb).ratio()
                if similarity < V73_ORDINAL_FAMILY_MIN_SIMILARITY:
                    continue
                iou = bbox_iou(ba, bb)
                axis = opa["axis"]
                ca = ((ba[0] + ba[2]) / 2) if axis == "x" else ((ba[1] + ba[3]) / 2)
                cb = ((bb[0] + bb[2]) / 2) if axis == "x" else ((bb[1] + bb[3]) / 2)
                if oa < ob:
                    earlier_c, later_c = ca, cb
                else:
                    earlier_c, later_c = cb, ca
                expected_increasing = not bool(opa.get("reverse"))
                order_bad = (
                    earlier_c > later_c + V73_ORDER_TOLERANCE
                    if expected_increasing else
                    earlier_c < later_c - V73_ORDER_TOLERANCE
                )
                collision = iou >= V73_ORDINAL_COLLISION_IOU
                if not collision and not order_bad:
                    continue
                row = {
                    "key_a": ka, "key_b": kb,
                    "query_a": qa, "query_b": qb,
                    "ordinal_a": oa, "ordinal_b": ob,
                    "axis": axis, "reverse": bool(opa.get("reverse")),
                    "family_similarity": similarity,
                    "bbox_iou": iou,
                    "center_a": ca, "center_b": cb,
                    "collision_warning": collision,
                    "order_contradiction_warning": order_bad,
                    "action": "AUDIT_ONLY_NO_AUTOREORDER",
                }
                pair_rows.append(row)
                per_key[ka].append(row)
                per_key[kb].append(row)
    return dict(per_key), {
        "warning_pair_count": len(pair_rows),
        "collision_pair_count": sum(bool(r["collision_warning"]) for r in pair_rows),
        "order_contradiction_pair_count": sum(bool(r["order_contradiction_warning"]) for r in pair_rows),
        "pairs": pair_rows,
    }


def build_v73_semantic_routing_audit(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    v7_ab_submission: Dict[str, dict],
    v72_submission: Dict[str, dict],
    v72_aux_audit: Dict[str, Any],
) -> Tuple[Dict[str, dict], Dict[str, Any], Dict[str, Any]]:
    """Audit-first semantic router built on V7.2 caches; performs no model calls."""
    routed = {k: {**v, "bbox": list(v["bbox"])} for k, v in v72_submission.items()}
    audit: Dict[str, Any] = {}
    counts = Counter()

    for key, item in queries.items():
        query = str(item.get("query", ""))
        current = list(v72_submission[key]["bbox"])
        ab_base = list(v7_ab_submission[key]["bbox"])
        proposed = list(current)
        thermal = classify_thermal_semantics(query)
        scope = classify_target_scope(query)
        depth_required, depth_op, depth_binding = _semantic_depth_required(query)
        row: Dict[str, Any] = {
            "query": query,
            "target_scope": scope,
            "thermal_semantics": thermal,
            "depth_required": depth_required,
            "depth_operator": depth_op,
            "depth_binding": depth_binding,
            "old_bbox": current,
            "proposed_bbox": current,
            "action": "KEEP_V7_2",
            "reason": "ordinary_or_no_new_semantic_authority",
            "existing_v72_aux_action": (v72_aux_audit.get(key) or {}).get("action") if isinstance(v72_aux_audit.get(key), dict) else None,
            "ab_health": _ab_record_health(state.get("ab_pair_verify", {}).get(key)),
        }

        ir_rec = state.get("ir_joint", {}).get(key)
        ir_box = success_bbox(ir_rec)
        ir_sel = _v72_ir_selection(key, item, current, state) if thermal != "NONE" else None
        depth_sel = _v72_depth_selection(key, item, current, state) if depth_required else None
        if ir_sel is not None:
            row["ir_selection"] = ir_sel
        if depth_sel is not None:
            row["depth_selection"] = depth_sel

        # 1) Thermal REGION itself is the target geometry.  IR may own the final
        # bbox only after confirming that the local region lies in the RGB-selected
        # parent.  If explicit Depth is also required, the Depth-selected RGB
        # parent must contain the region too.
        if thermal == "REGION_TARGET":
            if ir_box is None:
                row["reason"] = "thermal_region_ir_unavailable_keep_v72"
            else:
                parent_check = _thermal_region_parent_check(key, ir_box, current, ab_base, state)
                row["thermal_region_parent_check"] = parent_check
                if depth_required:
                    if depth_sel and depth_sel.get("usable") and valid_bbox(depth_sel.get("selected_rgb_bbox")):
                        depth_parent = list(depth_sel["selected_rgb_bbox"])
                        depth_contains = _containment_ratio(ir_box, depth_parent)
                        row["depth_parent_ir_containment"] = depth_contains
                        if parent_check["confirmed"] and depth_contains >= V73_REGION_PARENT_MIN_CONTAINMENT:
                            proposed = list(ir_box)
                            row["action"] = "PROPOSE_THERMAL_REGION_IR_BBOX"
                            row["reason"] = "IR region aligned to RGB parent and explicit Depth-selected parent"
                        else:
                            row["reason"] = "joint_region_depth_parent_not_confirmed_keep_v72"
                    else:
                        row["reason"] = "joint_region_depth_evidence_incomplete_keep_v72"
                elif parent_check["confirmed"]:
                    proposed = list(ir_box)
                    row["action"] = "PROPOSE_THERMAL_REGION_IR_BBOX"
                    row["reason"] = "thermal region is target; IR subregion aligned inside current RGB parent"
                else:
                    row["reason"] = "thermal_region_parent_alignment_not_confirmed_keep_v72"

        # 2) Entity-level thermal selector: IR can select WHICH existing RGB
        # identity, but final geometry remains that RGB candidate.  If explicit
        # Depth is also a necessary selector, both modalities must geometrically
        # support the same candidate; neither may act alone.
        elif thermal == "ENTITY_SELECTOR":
            if depth_required:
                if ir_sel and depth_sel and ir_sel.get("usable") and depth_sel.get("usable"):
                    ib = ir_sel.get("selected_rgb_bbox")
                    db = depth_sel.get("selected_rgb_bbox")
                    row["joint_ir_depth_candidate_iou"] = bbox_iou(list(ib), list(db)) if valid_bbox(ib) and valid_bbox(db) else None
                    if valid_bbox(ib) and valid_bbox(db) and bbox_iou(list(ib), list(db)) >= V7_AUX_RGB_MATCH_IOU:
                        proposed = list(ib)
                        row["action"] = "PROPOSE_IR_DEPTH_SHARED_RGB_CANDIDATE"
                        row["reason"] = "thermal entity selector and explicit Depth support same RGB candidate"
                    else:
                        row["reason"] = "IR_Depth_conflict_keep_v72"
                else:
                    row["reason"] = "IR_Depth_joint_evidence_incomplete_keep_v72"
            elif ir_sel and ir_sel.get("usable") and valid_bbox(ir_sel.get("selected_rgb_bbox")):
                proposed = list(ir_sel["selected_rgb_bbox"])
                row["action"] = "PROPOSE_IR_SELECTED_RGB_ENTITY"
                row["reason"] = "query explicitly needs thermal evidence to select entity identity"
            else:
                row["reason"] = "thermal_entity_selector_ir_unusable_keep_v72"

        # 3) Thermal wording that looks descriptive/ambiguous does not get new
        # instance-changing authority.  If V7.2 changed ONLY because of safe IR,
        # propose reverting that change to the AB/base branch for review.
        elif thermal == "DESCRIPTOR_ONLY":
            existing_action = row.get("existing_v72_aux_action") or ""
            if str(existing_action).startswith("safe_ir_rgb_candidate") and bbox_iou(current, ab_base) < V7_AUX_RGB_MATCH_IOU:
                proposed = list(ab_base)
                row["action"] = "PROPOSE_REVERT_DESCRIPTOR_ONLY_IR_OVERRIDE"
                row["reason"] = "thermal mention is not conservatively parsed as the selection operator"
            else:
                row["reason"] = "thermal_descriptor_only_no_new_override"

        # 4) Explicit camera-distance query without a required thermal selector:
        # Depth selects an existing RGB identity only; its numeric/free bbox is
        # never emitted as final geometry.
        elif depth_required:
            if depth_sel and depth_sel.get("usable") and valid_bbox(depth_sel.get("selected_rgb_bbox")):
                proposed = list(depth_sel["selected_rgb_bbox"])
                row["action"] = "PROPOSE_DEPTH_SELECTED_RGB_ENTITY"
                row["reason"] = "explicit strict camera-distance semantics; Depth selects identity only"
            else:
                row["reason"] = "explicit_depth_evidence_unusable_keep_v72"

        if valid_bbox(proposed):
            row["proposed_bbox"] = list(proposed)
            row["proposed_vs_old_iou"] = bbox_iou(list(proposed), current)
            changed = any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(proposed, current))
            if changed:
                routed[key]["bbox"] = list(proposed)
                counts["proposed_changes"] += 1
                counts[f"change_{row['action']}"] += 1
            else:
                counts["kept"] += 1
                if str(row["action"]).startswith("PROPOSE_"):
                    row["action"] += "_RECONFIRMS_CURRENT"
        else:
            row["action"] = "KEEP_V7_2_INVALID_PROPOSAL"
            row["reason"] = "router produced invalid proposal; fail closed"
            counts["kept_invalid_proposal"] += 1
        counts[f"thermal_{thermal}"] += 1
        counts[f"scope_{scope}"] += 1
        if depth_required:
            counts["explicit_depth_required"] += 1
        audit[key] = row

    ordinal_per_key, ordinal_summary = _build_ordinal_consistency_audit(queries, routed)
    for key, warnings in ordinal_per_key.items():
        audit[key]["ordinal_warnings"] = warnings
        audit[key]["ordinal_action"] = "AUDIT_ONLY_NO_AUTOREORDER"
    counts["ordinal_keys_with_warnings"] = len(ordinal_per_key)
    counts["ordinal_warning_pairs"] = ordinal_summary["warning_pair_count"]

    summary = {
        "policy": "V7.4 positive-only AB baseline; semantic modality authority only when query explicitly requires it; ordinal is audit-only",
        "query_count": len(queries),
        "counts": dict(counts),
        "ordinal_consistency": ordinal_summary,
        "submission_generation_default": "disabled; use --emit-semantic-submission explicitly",
    }
    return routed, summary, audit


def build_cached_v72_for_routing_audit(
    queries: Dict[str, dict],
    state: Dict[str, Any],
    image_root: Path,
    depth_direction: str,
    include_depth_t2: bool,
) -> Tuple[Dict[str, dict], Dict[str, dict], Dict[str, Any], Dict[str, Any]]:
    """Reconstruct V7 AB and V7.2 file-34 from existing caches only."""
    submissions, _ = build_triple_submissions(
        queries, state, image_root,
        depth_direction=depth_direction,
        include_depth_t2=include_depth_t2,
    )
    v7_submission, _, v7_ab_audit = build_v7_ab_submission(
        queries,
        submissions["10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"],
        state,
    )
    v72_both, _, v72_both_audit = apply_v72_safe_aux_selectors(
        queries, v7_submission, state, v7_ab_audit, use_ir=True, use_depth=True
    )
    return v7_submission, v72_both, v7_ab_audit, v72_both_audit

# =============================================================================
# 20. V8 UNIFIED CANDIDATE GRAPH FUSION
# =============================================================================
# V8 does NOT choose among submission-10/11/20/41.  Those leaderboard files are
# experiments only.  Runtime inputs are raw prediction/evidence caches:
#   A / D / SceneA / expanded RGB9 / IR joint / metric Depth / positive A/B.
# Final selection is performed on candidate identities inside each scene.
V8_LOGIC_VERSION = 2
V8_SUBMISSION_NAME = "80_V8_UNIFIED_SCENE_GRAPH"
V8_AUDIT_NAME = "00_V8_UNIFIED_SELECTION_AUDIT.json"
V8_SUMMARY_NAME = "00_V8_UNIFIED_SELECTION_SUMMARY.json"
V8_RGB_CLUSTER_IOU = 0.50
V8_ORDINAL_COLLISION_IOU = 0.70
V8_ORDINAL_FAMILY_SIM = 0.90
V8_ORDER_TOL = 0.005
V8_REGION_PARENT_CONTAINMENT = 0.70

# Entity aliases are used only for SOFT cross-query consistency.  Hard decisions
# are reserved for ordinal-family constraints and explicit thermal/depth semantics.
V8_ENTITY_ALIASES = {
    "person": ["person", "pedestrian", "man", "woman", "boy", "girl", "child", "worker", "cyclist", "rider"],
    "monkey": ["monkey"], "alpaca": ["alpaca"], "ostrich": ["ostrich"],
    "deer": ["deer"], "dog": ["dog"], "cat": ["cat"], "horse": ["horse"],
    "bird": ["bird", "peacock", "duck", "goose", "pigeon"],
    "car": ["car", "sedan", "suv", "van", "vehicle", "truck", "bus"],
    "bicycle": ["bicycle", "bike"], "scooter": ["scooter"],
    "drone": ["drone", "quadcopter"],
    "building": ["building", "library", "store", "shop", "restaurant"],
    "tree": ["tree"], "shrub": ["shrub", "bush"],
    "chair": ["chair"], "umbrella": ["umbrella", "parasol"],
    "roadblock": ["roadblock", "barrier"], "sign": ["sign"],
    "pole": ["pole"], "lamp": ["lamp", "street light"],
    "boat": ["boat"], "stone": ["stone", "rock"], "mask": ["mask"],
    "bench": ["bench"], "trashcan": ["trash can", "trashcan", "bin"],
}
V8_PART_WORDS = {
    "head", "hand", "arm", "leg", "foot", "feet", "eye", "ear", "beak",
    "wing", "tail", "paw", "wheel", "door", "window", "roof", "trunk",
    "branch", "handle", "logo", "letter", "hat", "helmet", "shirt", "pocket",
    "covering", "light", "strap", "screen", "panel", "part", "portion",
}
V8_ANCHOR_PATTERNS = [
    ("left_of", re.compile(r"\b(?:left\s+of|to\s+the\s+left\s+of)\b", re.I)),
    ("right_of", re.compile(r"\b(?:right\s+of|to\s+the\s+right\s+of)\b", re.I)),
    ("above", re.compile(r"\b(?:above|over)\b", re.I)),
    ("below", re.compile(r"\b(?:below|under|beneath)\b", re.I)),
    ("near", re.compile(r"\b(?:closest\s+to|nearest\s+to|next\s+to|beside|near)\b", re.I)),
]


def _v8_box_center(box: Sequence[float]) -> Tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def _v8_norm_center_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = _v8_box_center(a); bx, by = _v8_box_center(b)
    return min(1.5, math.hypot(ax - bx, ay - by))


def _v8_target_entity(query: str) -> Optional[str]:
    """Return the earliest controlled entity mention; used only as soft evidence."""
    q = str(query).lower()
    best: Optional[Tuple[int, str]] = None
    for canon, aliases in V8_ENTITY_ALIASES.items():
        for alias in aliases:
            m = re.search(r"\b" + re.escape(alias) + r"s?\b", q)
            if m is None:
                continue
            item = (m.start(), canon)
            if best is None or item < best:
                best = item
    return best[1] if best else None


def _v8_part_word(query: str) -> Optional[str]:
    q = str(query).lower()
    best: Optional[Tuple[int, str]] = None
    for word in V8_PART_WORDS:
        m = re.search(r"\b" + re.escape(word) + r"\b", q)
        if m is None:
            continue
        item = (m.start(), word)
        if best is None or item < best:
            best = item
    return best[1] if best else None


def _v8_is_part_query(query: str) -> bool:
    """High-precision part-head detector for scene graph edges only.

    Do not reuse the broad legacy PART classifier here: words such as "light" in
    "light-colored rock" can otherwise create false part-parent edges.  The part
    noun must occur before the first controlled entity noun, and an ownership/
    attachment relation must follow it without another entity noun intervening.
    """
    q = str(query).lower()
    part = _v8_part_word(q)
    if part is None:
        return False
    pm = re.search(r"\b" + re.escape(part) + r"\b", q)
    if pm is None:
        return False
    # Earliest controlled entity position.  If a normal entity target appears
    # before the part word, the later part-like adjective/noun is not the target.
    entity_pos = None
    for aliases in V8_ENTITY_ALIASES.values():
        for alias in aliases:
            m = re.search(r"\b" + re.escape(alias) + r"s?\b", q)
            if m is not None and (entity_pos is None or m.start() < entity_pos):
                entity_pos = m.start()
    if entity_pos is not None and entity_pos < pm.start():
        return False
    tail = q[pm.end():]
    rel = re.search(r"\b(?:of\s+(?:the|a|an)|on\s+(?:the|a|an)|attached\s+to|held\s+by|worn\s+by|belonging\s+to)\b", tail)
    if rel is None or rel.start() > 70:
        return False
    # If another concrete entity is named between the part head and relation,
    # the relation probably describes that entity rather than ownership of part.
    middle = tail[:rel.start()]
    for aliases in V8_ENTITY_ALIASES.values():
        for alias in aliases:
            if re.search(r"\b" + re.escape(alias) + r"s?\b", middle):
                return False
    return True


def _v8_local_rgb_score(cluster: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    routes = cluster.get("search_routes", cluster.get("routes", [])) or []
    route_support = len(set(str(x) for x in routes))
    votes = int(cluster.get("votes", 0))
    scale_support = int(cluster.get("search_scale_support", cluster.get("scale_support", 1)) or 1)
    mean_iou = float(cluster.get("mean_iou", 1.0))
    # Correlated model calls are deliberately sub-linear: route diversity matters
    # more than raw vote count.  This prevents six same-family calls from acting
    # like six independent annotators.
    comp = {
        "route_diversity": 0.95 * route_support,
        "vote_support": 0.16 * min(votes, 9),
        "scale_support": 0.22 * min(scale_support, 3),
        "cluster_compactness": 0.28 * max(0.0, min(1.0, mean_iou)),
    }
    return sum(comp.values()), comp


def _v8_ab_strength(record: Any) -> Dict[str, Any]:
    if not isinstance(record, dict):
        return {"available": False, "consensus": 0.0, "dissent": 0.0, "shape": "missing"}
    rounds = [r for r in record.get("rounds", []) if isinstance(r, dict) and r.get("parse_ok") and r.get("supported_candidate_index") in (0, 1)]
    votes = [int(r["supported_candidate_index"]) for r in rounds]
    primary = [int(r["supported_candidate_index"]) for r in rounds if "primary" in str(r.get("variant", ""))]
    cross = [int(r["supported_candidate_index"]) for r in rounds if str(r.get("variant", "")) == "crosscheck"]
    c = Counter(votes)
    out = {"available": bool(votes), "consensus": 0.0, "dissent": 0.0, "shape": "inconclusive", "votes": votes, "primary": primary, "crosscheck": cross}
    # Leaderboard feedback showed A/B is useful but not independently reliable;
    # therefore its prior is intentionally weaker than hard scene constraints.
    if c.get(1, 0) == 4:
        out.update({"dissent": 0.58, "shape": "dissent_4of4"})
    elif c.get(1, 0) == 3 and c.get(0, 0) == 1:
        if primary == [1, 1]:
            out.update({"dissent": 0.42, "shape": "dissent_3of4_primary2of2"})
        elif sorted(primary) == [0, 1] and cross == [1, 1]:
            out.update({"dissent": 0.16, "shape": "dissent_3of4_cross_rescued"})
        else:
            out.update({"dissent": 0.22, "shape": "dissent_3of4_other"})
    elif len(primary) == 2 and primary == [0, 0]:
        out.update({"consensus": 0.42, "shape": "consensus_primary2of2"})
    elif c.get(0, 0) >= 3:
        out.update({"consensus": 0.28, "shape": "consensus_3of4_or_more"})
    return out


def _v8_candidate_evidence_score(
    key: str,
    item: Dict[str, Any],
    candidate: Dict[str, Any],
    state: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    box = list(candidate["bbox"])
    meta: Dict[str, Any] = {"rgb": candidate.get("rgb_components", {})}
    score = float(candidate.get("rgb_score", 0.0))

    ab = _v8_ab_strength(state.get("ab_pair_verify", {}).get(key))
    rec = state.get("ab_pair_verify", {}).get(key)
    if isinstance(rec, dict):
        ciou = bbox_iou(box, rec.get("consensus_bbox")) if valid_bbox(rec.get("consensus_bbox")) else 0.0
        diou = bbox_iou(box, rec.get("dissent_bbox")) if valid_bbox(rec.get("dissent_bbox")) else 0.0
        if ciou >= 0.50 and ciou > diou:
            score += float(ab.get("consensus", 0.0)); meta["ab_prior"] = {"side": "consensus", "iou": ciou, "strength": ab.get("consensus"), "shape": ab.get("shape")}
        elif diou >= 0.50 and diou > ciou:
            score += float(ab.get("dissent", 0.0)); meta["ab_prior"] = {"side": "dissent", "iou": diou, "strength": ab.get("dissent"), "shape": ab.get("shape")}
        else:
            meta["ab_prior"] = {"side": "none", "shape": ab.get("shape")}

    query = str(item.get("query", ""))
    thermal = classify_thermal_semantics(query)
    ir_box = success_bbox(state.get("ir_joint", {}).get(key))
    if thermal == "ENTITY_SELECTOR" and ir_box is not None and candidate.get("kind") == "RGB_ENTITY":
        support = max(bbox_iou(ir_box, box), _containment_ratio(ir_box, box), _containment_ratio(box, ir_box))
        meta["ir_entity_support"] = support
        if support >= 0.70:
            score += 1.15
        elif support >= 0.50:
            score += 0.65
        elif support >= 0.35:
            score += 0.20

    depth_required, dop, binding = _semantic_depth_required(query)
    dbox = success_bbox(state.get("depth_special", {}).get(key)) if depth_required else None
    if depth_required and dbox is not None and candidate.get("kind") == "RGB_ENTITY":
        support = bbox_iou(dbox, box)
        meta["depth_support"] = support
        if support >= 0.70:
            score += 1.25
        elif support >= 0.50:
            score += 0.75
        elif support >= 0.35:
            score += 0.18
    meta["thermal_semantics"] = thermal
    meta["depth_required"] = depth_required
    meta["depth_operator"] = dop
    meta["depth_binding"] = binding
    return score, meta


def _v8_build_candidate_pool(
    key: str,
    item: Dict[str, Any],
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> List[Dict[str, Any]]:
    observations = build_rgb9_observations(key, state)
    clusters = cluster_observations(observations, threshold=V8_RGB_CLUSTER_IOU) if observations else []
    candidates: List[Dict[str, Any]] = []
    # Keep every distinct RGB identity (at most nine from the three prompts at
    # three scales); scene constraints and auxiliary evidence need to be able to
    # select a low-vote candidate too.
    for idx, cluster in enumerate(clusters):
        rgb_score, comps = _v8_local_rgb_score(cluster)
        candidate = {
            "id": f"rgb_{idx}", "kind": "RGB_ENTITY", "bbox": list(cluster["rep"]),
            "cluster": compact_clusters([cluster])[0], "rgb_score": rgb_score,
            "rgb_components": comps,
        }
        # A Scene-A semantic shortcut is only a weak prior now, never a branch.
        relevance = scene_relevance_reason(key, queries)
        scene_box = success_bbox(state.get("scene_a_full", {}).get(key))
        if relevance is not None and scene_box is not None and bbox_iou(candidate["bbox"], scene_box) >= 0.50:
            candidate["rgb_score"] += 0.28
            candidate["rgb_components"]["scene_semantic_prior"] = 0.28
            candidate["scene_relevance"] = relevance
        candidates.append(candidate)

    # Defensive fallback: raw native boxes still form candidates if clustering is
    # unavailable for any unexpected reason.
    if not candidates:
        seen: List[List[float]] = []
        for phase, source in (("a_full", "A"), ("d_full", "D"), ("scene_a_full", "SceneA")):
            b = success_bbox(state.get(phase, {}).get(key))
            if b is None or any(bbox_iou(b, x) >= 0.50 for x in seen):
                continue
            seen.append(list(b))
            candidates.append({"id": f"native_{source}", "kind": "RGB_ENTITY", "bbox": list(b), "rgb_score": 1.0, "rgb_components": {"native_fallback": 1.0}})

    # Thermal region is the one case where IR is allowed to own final geometry.
    query = str(item.get("query", ""))
    if classify_thermal_semantics(query) == "REGION_TARGET":
        ir_box = success_bbox(state.get("ir_joint", {}).get(key))
        if ir_box is not None and candidates:
            parent_rows = [(_containment_ratio(ir_box, c["bbox"]), i, c) for i, c in enumerate(candidates) if c.get("kind") == "RGB_ENTITY"]
            parent_rows.sort(reverse=True, key=lambda x: x[0])
            if parent_rows and parent_rows[0][0] >= V8_REGION_PARENT_CONTAINMENT:
                containment, parent_idx, parent = parent_rows[0]
                candidates.append({
                    "id": "ir_region", "kind": "IR_REGION", "bbox": list(ir_box),
                    "rgb_score": float(parent.get("rgb_score", 0.0)) + 1.35,
                    "rgb_components": {"thermal_region_semantics": 1.35},
                    "parent_candidate_id": parent.get("id"), "parent_containment": containment,
                })

    # Attach local multimodal evidence after every candidate exists.
    for c in candidates:
        local, meta = _v8_candidate_evidence_score(key, item, c, state)
        c["local_score"] = float(local)
        c["evidence"] = meta
    candidates.sort(key=lambda c: (float(c["local_score"]), float(c.get("rgb_score", 0.0))), reverse=True)
    # Re-number only for readability; ids are not used as semantics.
    return candidates


def _v8_ordinal_edge(ka: str, kb: str, queries: Dict[str, dict]) -> Optional[Dict[str, Any]]:
    qa = str(queries[ka].get("query", "")); qb = str(queries[kb].get("query", ""))
    opa = classify_query_operator(qa); opb = classify_query_operator(qb)
    oa = _ordinal_value(qa); ob = _ordinal_value(qb)
    if oa is None or ob is None or oa == ob:
        return None
    if opa.get("type") != "spatial_order" or opb.get("type") != "spatial_order":
        return None
    if opa.get("axis") != opb.get("axis") or bool(opa.get("reverse")) != bool(opb.get("reverse")):
        return None
    sim = difflib.SequenceMatcher(None, normalize_ordinal_query(qa), normalize_ordinal_query(qb)).ratio()
    if sim < V8_ORDINAL_FAMILY_SIM:
        return None
    return {"type": "ordinal", "a": ka, "b": kb, "ordinal_a": oa, "ordinal_b": ob, "axis": opa["axis"], "reverse": bool(opa.get("reverse")), "similarity": sim}


def _v8_part_parent_edge(ka: str, kb: str, queries: Dict[str, dict]) -> Optional[Dict[str, Any]]:
    qa = str(queries[ka].get("query", "")); qb = str(queries[kb].get("query", ""))
    pa = _v8_is_part_query(qa); pb = _v8_is_part_query(qb)
    if pa == pb:
        return None
    part_key, parent_key = (ka, kb) if pa else (kb, ka)
    pq = str(queries[part_key].get("query", "")); eq = str(queries[parent_key].get("query", ""))
    parent_class = _v8_target_entity(eq)
    if parent_class is None:
        return None
    aliases = V8_ENTITY_ALIASES.get(parent_class, [])
    if not any(re.search(r"\b" + re.escape(x) + r"s?\b", pq.lower()) for x in aliases):
        return None
    return {"type": "part_parent", "a": ka, "b": kb, "part_key": part_key, "parent_key": parent_key, "parent_class": parent_class}


def _v8_exclusive_edge(ka: str, kb: str, queries: Dict[str, dict]) -> Optional[Dict[str, Any]]:
    qa = str(queries[ka].get("query", "")); qb = str(queries[kb].get("query", ""))
    if _v8_is_part_query(qa) or _v8_is_part_query(qb):
        return None
    if classify_thermal_semantics(qa) == "REGION_TARGET" or classify_thermal_semantics(qb) == "REGION_TARGET":
        return None
    ca, cb = _v8_target_entity(qa), _v8_target_entity(qb)
    if ca is None or cb is None or ca == cb:
        return None
    return {"type": "exclusive_soft", "a": ka, "b": kb, "class_a": ca, "class_b": cb}


def _v8_anchor_edges(key: str, scene_keys: Sequence[str], queries: Dict[str, dict]) -> List[Dict[str, Any]]:
    q = str(queries[key].get("query", ""))
    out: List[Dict[str, Any]] = []
    for rel, pat in V8_ANCHOR_PATTERNS:
        m = pat.search(q)
        if m is None:
            continue
        tail = q[m.end():].lower()
        anchor_class = _v8_target_entity(tail)
        if anchor_class is None:
            continue
        matches = []
        for other in scene_keys:
            if other == key:
                continue
            if _v8_target_entity(str(queries[other].get("query", ""))) == anchor_class:
                matches.append(other)
        if len(matches) == 1:
            out.append({"type": "anchor_soft", "a": key, "b": matches[0], "relation": rel, "anchor_class": anchor_class})
    return out


def _v8_build_scene_edges(scene_keys: Sequence[str], queries: Dict[str, dict]) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    seen = set()
    for i in range(len(scene_keys)):
        for j in range(i + 1, len(scene_keys)):
            a, b = scene_keys[i], scene_keys[j]
            edge = _v8_ordinal_edge(a, b, queries)
            if edge is None:
                edge = _v8_part_parent_edge(a, b, queries)
            if edge is None:
                edge = _v8_exclusive_edge(a, b, queries)
            if edge is not None:
                sig = (edge["type"], edge["a"], edge["b"])
                if sig not in seen:
                    seen.add(sig); edges.append(edge)
    for k in scene_keys:
        for edge in _v8_anchor_edges(k, scene_keys, queries):
            sig = (edge["type"], edge["a"], edge["b"], edge.get("relation"))
            if sig not in seen:
                seen.add(sig); edges.append(edge)
    return edges


def _v8_pair_score(edge: Dict[str, Any], key: str, cand: Dict[str, Any], other_key: str, other: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    box = cand["bbox"]; obox = other["bbox"]
    typ = edge["type"]
    meta: Dict[str, Any] = {"edge_type": typ, "other_key": other_key}
    if typ == "ordinal":
        iou = bbox_iou(box, obox)
        axis = edge["axis"]
        ca = _v8_box_center(box)[0 if axis == "x" else 1]
        cb = _v8_box_center(obox)[0 if axis == "x" else 1]
        # Recover the edge's a/b orientation regardless of which endpoint is being scored.
        if key == edge["a"]:
            ok, oo = edge["ordinal_a"], edge["ordinal_b"]
            ck, co = ca, cb
        else:
            ok, oo = edge["ordinal_b"], edge["ordinal_a"]
            ck, co = ca, cb
        if ok < oo:
            earlier, later = ck, co
        else:
            earlier, later = co, ck
        expected_inc = not bool(edge["reverse"])
        order_bad = (earlier > later + V8_ORDER_TOL) if expected_inc else (earlier < later - V8_ORDER_TOL)
        score = 0.0
        if iou >= V8_ORDINAL_COLLISION_IOU:
            score -= 5.0
        elif iou >= 0.50:
            score -= 1.6
        else:
            score += 0.28
        if order_bad:
            score -= 4.0
        else:
            score += 0.52
        meta.update({"bbox_iou": iou, "order_bad": order_bad, "score": score})
        return score, meta

    if typ == "part_parent":
        part_box = box if key == edge["part_key"] else obox
        parent_box = obox if key == edge["part_key"] else box
        cont = _containment_ratio(part_box, parent_box)
        if cont >= 0.80:
            score = 0.70
        elif cont >= 0.50:
            score = 0.28
        elif cont < 0.15:
            score = -0.65
        else:
            score = -0.12
        meta.update({"containment": cont, "score": score})
        return score, meta

    if typ == "exclusive_soft":
        ov = bbox_iou(box, obox)
        score = -0.78 if ov >= 0.92 else (-0.38 if ov >= 0.80 else 0.0)
        meta.update({"bbox_iou": ov, "score": score})
        return score, meta

    if typ == "anchor_soft":
        target_box = box if key == edge["a"] else obox
        anchor_box = obox if key == edge["a"] else box
        tx, ty = _v8_box_center(target_box); ax, ay = _v8_box_center(anchor_box)
        rel = edge["relation"]
        score = 0.0
        if rel == "left_of": score = 0.30 if tx < ax else -0.30
        elif rel == "right_of": score = 0.30 if tx > ax else -0.30
        elif rel == "above": score = 0.30 if ty < ay else -0.30
        elif rel == "below": score = 0.30 if ty > ay else -0.30
        elif rel == "near": score = 0.20 * max(0.0, 1.0 - _v8_norm_center_distance(target_box, anchor_box))
        meta.update({"relation": rel, "score": score})
        return score, meta
    return 0.0, meta


def _v8_optimize_scene(
    scene_keys: Sequence[str],
    candidates: Dict[str, List[Dict[str, Any]]],
    edges: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    chosen = {k: 0 for k in scene_keys if candidates.get(k)}
    incident: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in edges:
        incident[e["a"]].append(e); incident[e["b"]].append(e)

    def score_choice(key: str, idx: int) -> Tuple[float, List[Dict[str, Any]]]:
        cand = candidates[key][idx]
        total = float(cand["local_score"])
        rows = []
        for e in incident.get(key, []):
            other_key = e["b"] if e["a"] == key else e["a"]
            if other_key not in chosen or not candidates.get(other_key):
                continue
            other = candidates[other_key][chosen[other_key]]
            s, meta = _v8_pair_score(e, key, cand, other_key, other)
            total += s; rows.append(meta)
        return total, rows

    # Deterministic coordinate ascent.  Hard ordinal penalties are much larger
    # than local priors, so contradictions are repaired without globally sorting
    # incomplete candidate sets.
    for _ in range(8):
        changed = False
        order = sorted(chosen, key=lambda k: (-len(incident.get(k, [])), k))
        for key in order:
            scored = []
            for idx in range(len(candidates[key])):
                sc, rows = score_choice(key, idx)
                scored.append((sc, idx, rows))
            scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
            best_idx = scored[0][1]
            if best_idx != chosen[key] and scored[0][0] > score_choice(key, chosen[key])[0] + 1e-9:
                chosen[key] = best_idx; changed = True
        if not changed:
            break

    audit = {}
    for key, idx in chosen.items():
        final_score, pair_rows = score_choice(key, idx)
        all_rows = []
        for j, c in enumerate(candidates[key]):
            sc, prs = score_choice(key, j)
            all_rows.append({"candidate_index": j, "candidate_id": c.get("id"), "kind": c.get("kind"), "bbox": c.get("bbox"), "local_score": c.get("local_score"), "scene_score": sc, "evidence": c.get("evidence"), "pairwise": prs})
        all_rows.sort(key=lambda r: r["scene_score"], reverse=True)
        audit[key] = {"selected_index": idx, "selected_candidate_id": candidates[key][idx].get("id"), "selected_bbox": candidates[key][idx].get("bbox"), "selected_scene_score": final_score, "candidates": all_rows, "incident_edges": incident.get(key, [])}
    return chosen, audit


def build_v8_unified_submission(
    queries: Dict[str, dict],
    state: Dict[str, Any],
) -> Tuple[Dict[str, dict], Dict[str, Any], Dict[str, Any]]:
    pools: Dict[str, List[Dict[str, Any]]] = {}
    for key, item in queries.items():
        pools[key] = _v8_build_candidate_pool(key, item, queries, state)
        if not pools[key]:
            raise RuntimeError(f"V8 no candidate for {key}")

    by_image: Dict[str, List[str]] = defaultdict(list)
    for key, item in queries.items():
        by_image[str(item.get("visible"))].append(key)

    selected_boxes: Dict[str, List[float]] = {}
    audit: Dict[str, Any] = {}
    summary = Counter()
    scene_summaries = {}
    for image, scene_keys in by_image.items():
        edges = _v8_build_scene_edges(scene_keys, queries)
        chosen, scene_audit = _v8_optimize_scene(scene_keys, pools, edges)
        scene_summaries[image] = {"query_count": len(scene_keys), "edge_count": len(edges), "edges": edges}
        for key in scene_keys:
            idx = chosen[key]
            cand = pools[key][idx]
            selected_boxes[key] = list(cand["bbox"])
            row = scene_audit[key]
            row.update({"query": str(queries[key].get("query", "")), "visible": image, "thermal_semantics": classify_thermal_semantics(str(queries[key].get("query", ""))), "target_scope": classify_target_scope(str(queries[key].get("query", "")))})
            audit[key] = row
            summary[f"selected_kind_{cand.get('kind')}"] += 1
            summary[f"candidate_count_{len(pools[key])}"] += 1
            if row.get("incident_edges"):
                summary["keys_with_scene_edges"] += 1

    submission = submission_from_boxes(queries, selected_boxes)
    out_summary = {
        "logic_version": V8_LOGIC_VERSION,
        "query_count": len(queries),
        "counts": dict(summary),
        "scene_count": len(by_image),
        "scenes_with_edges": sum(1 for x in scene_summaries.values() if x["edge_count"] > 0),
        "total_scene_edges": sum(x["edge_count"] for x in scene_summaries.values()),
        "design": {
            "runtime_inputs": ["A", "D", "SceneA", "expanded_RGB9", "IR_joint", "metric_Depth", "positive_AB", "same_scene_query_graph"],
            "not_runtime_inputs": ["submission10", "submission11", "submission20", "submission41"],
            "depth_policy": "strict ordinal=1 only; identity selector; never free-form geometry",
            "thermal_policy": "REGION_TARGET may use aligned IR region; ENTITY_SELECTOR uses IR as identity evidence",
            "graph_policy": "ordinal hard; part-parent structured; different-entity overlap and anchors soft",
        },
    }
    return submission, out_summary, audit


def v8_rgb9_target_keys(queries: Dict[str, dict], state: Dict[str, Any]) -> List[str]:
    """Generate extra RGB only where identity is genuinely unresolved.

    All-three-disagree is always expanded.  For clear 2-vs-1, stable primary 2/2
    consensus can skip extra calls unless semantics are structurally risky; all
    dissent/inconclusive/crosscheck-resolved cases get RGB9 evidence.
    """
    targets = []
    for key, item in queries.items():
        a = success_bbox(state.get("a_full", {}).get(key)); d = success_bbox(state.get("d_full", {}).get(key)); s = success_bbox(state.get("scene_a_full", {}).get(key))
        if a is None or d is None or s is None:
            continue
        q = str(item.get("query", ""))
        need = initial_three_all_disagree(a, d, s)
        split = clear_two_vs_one_candidates(a, d, s)
        if split is not None:
            rec = state.get("ab_pair_verify", {}).get(key)
            stable_primary_consensus = isinstance(rec, dict) and rec.get("route") == "ab_v74_positive_primary_2of2_reconfirm_consensus"
            structural = (
                classify_query_operator(q).get("type") == "spatial_order"
                or classify_thermal_semantics(q) != "NONE"
                or _semantic_depth_required(q)[0]
                or _v8_is_part_query(q)
            )
            if (not stable_primary_consensus) or structural:
                need = True
        if need:
            targets.append(key)
    return targets


def v8_rgb9_prompt_terminal(record: Any) -> bool:
    """A failed API request never exhausts a V8 RGB9 retry slot.

    Successful but unparseable responses do count. This also reopens old V8
    checkpoint records whose transient failures were marked terminal.
    """
    if success_bbox(record) is not None:
        return True
    if not isinstance(record, dict):
        return False
    if record.get("status") == "terminal_image_error":
        return True
    attempts = record.get("attempts", [])
    if not isinstance(attempts, list):
        return False
    return all(
        sum(
            1 for a in attempts
            if isinstance(a, dict)
            and a.get("max_tokens") == budget
            and a.get("api_ok") is True
        ) >= RGB9_RETRIES_PER_BUDGET
        for budget in RGB9_TOKEN_BUDGETS
    )


def v8_rgb9_extra_terminal(record: Any) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("predictions"), dict):
        return False
    predictions = record["predictions"]
    return all(
        v8_rgb9_prompt_terminal(predictions.get(f"{route}_{size}"))
        for size in (832, 1080)
        for route in ("A", "D", "SceneA")
    )


def run_v8_rgb9_extra_phase(
    queries: Dict[str, dict], state: Dict[str, Any], state_path: Path,
    image_root: Path, client: OpenAI, workers: int,
    scene_groups: Dict[str, List[Tuple[str, str]]], limit: Optional[int] = None,
) -> None:
    records = state["rgb9_extra"]
    targets = v8_rgb9_target_keys(queries, state)
    pending = [k for k in targets if not v8_rgb9_extra_terminal(records.get(k))]
    if limit is not None:
        pending = pending[:max(0, int(limit))]
    print(f"\n[v8_rgb9] targets={len(targets)} complete={len(targets)-len(pending)} pending={len(pending)}")
    if not pending:
        return

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]
        old = records.get(key) if isinstance(records.get(key), dict) else {}
        predictions = dict(old.get("predictions", {})) if isinstance(old.get("predictions"), dict) else {}
        try:
            original = load_rgb(resolve_image_path(image_root, item["visible"]))
        except Exception as e:
            for size in (832, 1080):
                for route in ("A", "D", "SceneA"):
                    predictions.setdefault(f"{route}_{size}", {"bbox": None, "status": "terminal_image_error", "error": f"{type(e).__name__}:{e}", "attempts": []})
            return {"status": "terminal_partial", "predictions": predictions}
        scene_prompt, context_count = build_a_scene_prompt(key, item["query"], scene_groups.get(item["visible"], [(key, item["query"])]))
        prompts = {"A": (build_a_fast_prompt(item["query"]), False), "D": (build_d_fast_prompt(item["query"]), False), "SceneA": (scene_prompt, True)}
        for size in (832, 1080):
            resized = resize_long_side(original, size)
            for route in ("A", "D", "SceneA"):
                label = f"{route}_{size}"
                if v8_rgb9_prompt_terminal(predictions.get(label)):
                    continue
                prompt, scene_parser = prompts[route]
                rec = call_prompt_on_image_all_budgets(
                    client, resized, prompt, scene_parser,
                    previous_record=predictions.get(label),
                    retry_failed_api_calls=True,
                )
                rec.update({"route": route, "size": size, "context_count": context_count if route == "SceneA" else 0})
                predictions[label] = rec
        full_success = all(success_bbox(predictions.get(label)) is not None for label in ("A_832", "D_832", "SceneA_832", "A_1080", "D_1080", "SceneA_1080"))
        return {"status": "success" if full_success else "terminal_partial", "predictions": predictions}

    lock = threading.Lock(); completed = 0; unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(one, k): k for k in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try: rec = future.result()
            except Exception as e: rec = {"status": "terminal_worker_error", "error": f"{type(e).__name__}:{e}", "predictions": records.get(key, {}).get("predictions", {})}
            with lock:
                records[key] = rec; completed += 1; unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state); unsaved = 0
            if completed <= 10 or completed % 25 == 0 or not rgb9_extra_complete(rec):
                print(f"  v8_rgb9 {completed}/{len(pending)} {key} status={rec.get('status')}")
    atomic_write_json(state_path, state)


def v8_depth_target_keys(queries: Dict[str, dict], state: Dict[str, Any]) -> List[str]:
    targets = []
    for key, item in queries.items():
        q = str(item.get("query", "")); op = classify_depth_query(q); ordinal = int(op.get("ordinal") or 1); binding = classify_depth_binding(q, op)
        if op.get("type") != "T1_STRICT" or ordinal != 1 or op.get("mode") not in {"nearest", "farthest"}:
            continue
        if binding.get("role") not in {"DIRECT_TARGET", "PARENT_SELECTOR"}:
            continue
        # Critical V8 speed rule: if RGB evidence has only one identity candidate,
        # Depth cannot change identity and should not enumerate instances at all.
        obs = build_rgb9_observations(key, state)
        clusters = cluster_observations(obs, threshold=V8_RGB_CLUSTER_IOU) if obs else []
        if len(clusters) < 2:
            continue
        targets.append(key)
    return targets


def run_v8_depth_special_phase(
    queries: Dict[str, dict], state: Dict[str, Any], state_path: Path,
    image_root: Path, client: OpenAI, workers: int, depth_direction: str,
    limit: Optional[int] = None,
) -> None:
    records = state["depth_special"]
    targets = v8_depth_target_keys(queries, state)
    pending = [k for k in targets if not depth_special_complete(records.get(k), depth_direction)]
    if limit is not None: pending = pending[:max(0, int(limit))]
    print(f"\n[v8_depth] identity-ambiguous strict targets={len(targets)} complete={len(targets)-len(pending)} pending={len(pending)}")
    if not pending: return

    def one(key: str) -> Dict[str, Any]:
        item = queries[key]; query = str(item["query"]); op = classify_depth_query(query); binding = classify_depth_binding(query, op); role = binding.get("role")
        if depth_direction == "auto":
            return {"bbox": None, "status": "depth_rejected_direction_unconfirmed", "operator": op, "binding": binding, "depth_direction": depth_direction}
        depth_arr, depth_meta = load_metric_depth(item, image_root)
        if depth_arr is None or not depth_meta.get("metric16"):
            return {"bbox": None, "status": "depth_rejected_nonmetric", "operator": op, "binding": binding, "depth_meta": depth_meta, "depth_direction": depth_direction}
        enum = enumerate_depth_candidates(client, item, image_root, records.get(key), required_count=2)
        boxes = [list(b) for b in enum.get("boxes", []) if valid_bbox(b)]
        if len(boxes) < 2:
            return {"bbox": None, "status": "depth_rejected_enumeration", "operator": op, "binding": binding, "depth_meta": depth_meta, "enumeration": enum, "depth_direction": depth_direction}
        chosen_parent, rank_meta = depth_rank_boxes(boxes, depth_arr, op, depth_direction)
        if chosen_parent is None:
            return {"bbox": None, "status": "depth_rejected_numeric_evidence", "operator": op, "binding": binding, "depth_meta": depth_meta, "enumeration": enum, "depth_direction": depth_direction, "depth_rank": rank_meta}
        if role == "PARENT_SELECTOR":
            part = refine_part_inside_parent(client, item, image_root, chosen_parent)
            if success_bbox(part) is None:
                return {"bbox": None, "status": "depth_rejected_part_refine", "operator": op, "binding": binding, "depth_meta": depth_meta, "enumeration": enum, "depth_direction": depth_direction, "depth_rank": rank_meta, "selected_parent": chosen_parent, "part_refine": part}
            return {"bbox": success_bbox(part), "status": "success", "operator": op, "binding": binding, "depth_meta": depth_meta, "enumeration": enum, "depth_direction": depth_direction, "depth_rank": rank_meta, "selected_parent": chosen_parent, "part_refine": part}
        return {"bbox": chosen_parent, "status": "success", "operator": op, "binding": binding, "depth_meta": depth_meta, "enumeration": enum, "depth_rank": rank_meta, "depth_direction": depth_direction}

    lock = threading.Lock(); completed = 0; unsaved = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, REFINE_WORKERS))) as executor:
        futures = {executor.submit(one, k): k for k in pending}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            try: rec = future.result()
            except Exception as e: rec = {"bbox": None, "status": "depth_rejected_unsafe_binding", "error": f"worker_error:{type(e).__name__}:{e}", "depth_direction": depth_direction}
            with lock:
                records[key] = rec; completed += 1; unsaved += 1
                if unsaved >= CHECKPOINT_EVERY:
                    atomic_write_json(state_path, state); unsaved = 0
            if completed <= 10 or completed % 20 == 0 or rec.get("status") != "success":
                print(f"  v8_depth {completed}/{len(pending)} {key} status={rec.get('status')}")
    atomic_write_json(state_path, state)


def triple_parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="V8：A/D/Scene + expanded RGB9 + IR/Depth/A-B evidence + same-scene graph统一生成与选择。"
    )
    p.add_argument("--queries", default="./queries.json")
    p.add_argument("--image-root", default="./autodl-tmp")
    p.add_argument("--state", default=DEFAULT_TRIPLE_STATE)
    p.add_argument("--output-dir", default=DEFAULT_TRIPLE_OUTPUT_DIR)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument(
        "--depth-direction",
        choices=["auto", "smaller-is-near", "larger-is-near"],
        default="smaller-is-near",
        help=("Depth数值方向。V7.2当前复赛数据默认使用已验证的smaller-is-near；"
              "如需审计可显式改为auto或larger-is-near。"),
    )
    p.add_argument(
        "--include-depth-t2", action="store_true",
        help="额外运行bare nearest/farthest的T2消融；默认首轮只做T1 strict + T3 medium。",
    )
    p.add_argument("--limit", type=int, default=None, help="旧全量A/D/Scene连通测试：每一路最多处理N个pending")
    p.add_argument("--ab-limit", type=int, default=None, help="V7.4 A/B连通测试：最多处理N个A/B pending，旧BEST可复用，处理后直接退出")
    p.add_argument(
        "--run-legacy-v6-aux", action="store_true",
        help="兼容旧命令的保留参数；V7.2会按safe-selector策略自动补齐IR/Depth缓存。",
    )
    p.add_argument("--skip-safe-ir", action="store_true", help="不补跑IR缓存；仍会生成已有缓存可支持的文件。")
    p.add_argument("--skip-strict-depth", action="store_true", help="不补跑V7.2 strict Depth缓存。")
    p.add_argument(
        "--routing-audit-only", action="store_true",
        help="V7.4语义路由审计：只读现有checkpoint，零模型调用；输出拟改动、AB健康度与ordinal警告后退出。",
    )
    p.add_argument(
        "--emit-semantic-submission", action="store_true",
        help="显式生成V7.4语义路由候选提交45；默认只写审计，不生成新提交。",
    )
    p.add_argument(
        "--v8-selection-only", action="store_true",
        help="只读取现有checkpoint执行V8统一选择，零模型调用；用于快速重算/audit。",
    )
    p.add_argument(
        "--emit-legacy-ablations", action="store_true",
        help="V8主提交生成后继续输出V7.4旧10/11/20/41-45等消融；默认不生成旧版本。",
    )
    return p.parse_args()


def main() -> None:
    args = triple_parse_args()
    queries_path = Path(args.queries)
    image_root = Path(args.image_root)
    state_path = Path(args.state)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    queries = read_json(queries_path)
    if not isinstance(queries, dict) or not queries:
        raise ValueError("queries.json必须是非空dict")
    required = {"visible", "infrared", "depth", "query"}
    bad = [k for k, v in queries.items() if not isinstance(v, dict) or not required.issubset(v)]
    if bad:
        raise ValueError(f"queries字段不完整：{bad[:10]}")
    qhash = sha256_file(queries_path)
    state = load_triple_state(state_path, qhash, len(queries))
    valid_keys = set(queries)
    for phase in ("a_full", "d_full", "scene_a_full", "rgb9_extra", "ir_joint", "depth_special", "ab_pair_verify"):
        state[phase] = {k: v for k, v in state[phase].items() if k in valid_keys}
    if not args.routing_audit_only:
        atomic_write_json(state_path, state)

    if args.v8_selection_only:
        print("=" * 96)
        print("V8 UNIFIED SELECTION ONLY — CACHE ONLY / ZERO MODEL CALLS")
        v8_submission, v8_summary, v8_audit = build_v8_unified_submission(queries, state)
        atomic_write_json(output_dir / f"submission_{V8_SUBMISSION_NAME}.json", v8_submission)
        atomic_write_json(output_dir / V8_AUDIT_NAME, v8_audit)
        atomic_write_json(output_dir / V8_SUMMARY_NAME, v8_summary)
        print(json.dumps(v8_summary, ensure_ascii=False, indent=2))
        print(f"submission={str((output_dir / ('submission_' + V8_SUBMISSION_NAME + '.json')).resolve())}")
        print("=" * 96)
        return

    if args.routing_audit_only:
        print("=" * 96)
        print("V7.4 SEMANTIC ROUTING AUDIT — CACHE ONLY / ZERO MODEL CALLS")
        print(f"queries={len(queries)} state={state_path.resolve()}")
        v7_cached, v72_cached, v7_cached_audit, v72_cached_aux_audit = build_cached_v72_for_routing_audit(
            queries, state, image_root, args.depth_direction, args.include_depth_t2
        )
        routed, routing_summary, routing_audit = build_v73_semantic_routing_audit(
            queries, state, v7_cached, v72_cached, v72_cached_aux_audit
        )
        atomic_write_json(output_dir / V73_ROUTING_AUDIT_NAME, routing_audit)
        atomic_write_json(output_dir / V73_ROUTING_SUMMARY_NAME, routing_summary)
        if args.emit_semantic_submission:
            atomic_write_json(
                output_dir / f"submission_{V73_ROUTED_SUBMISSION_NAME}.json", routed
            )
        print(json.dumps(routing_summary["counts"], ensure_ascii=False, indent=2))
        print(f"audit={str((output_dir / V73_ROUTING_AUDIT_NAME).resolve())}")
        if args.emit_semantic_submission:
            print(f"candidate={str((output_dir / ('submission_' + V73_ROUTED_SUBMISSION_NAME + '.json')).resolve())}")
        else:
            print("候选提交默认未生成；人工检查audit后，如认可再加 --emit-semantic-submission。")
        print("=" * 96)
        return

    if OpenAI is None:
        raise RuntimeError("未安装openai Python SDK")

    print("=" * 96)
    print("SEMIFINAL V8 — UNIFIED CANDIDATE GENERATION + SAME-SCENE GRAPH SELECTION")
    print(f"queries={len(queries)} model={MODEL_NAME} workers={args.workers}")
    print(f"token budgets={FULL_TOKEN_BUDGETS}")
    print(f"adaptive retries={FULL_RETRIES_BY_BUDGET}; emergency={FULL_EMERGENCY_MAX_TOKENS}x{FULL_EMERGENCY_RETRIES}")
    print(f"depth enum budgets={DEPTH_ENUM_TOKEN_BUDGETS}; retries={DEPTH_ENUM_RETRIES_BY_BUDGET}")
    print(f"state={state_path.resolve()}")
    print("Old preliminary-round predictions are not read or reused.")
    print("=" * 96)

    client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL, timeout=API_TIMEOUT)
    scene_groups = build_scene_groups(queries)
    immediate_baseline_names = {
        "a_full": "01_BASELINE_ONLY_A",
        "d_full": "02_BASELINE_ONLY_D",
        "scene_a_full": "03_BASELINE_ONLY_SCENE_A",
    }
    for phase in ("a_full", "d_full", "scene_a_full"):
        if phase == "scene_a_full" and args.limit is None:
            previous_scene_fallbacks = fill_failed_scene_with_a(queries, state, state_path)
            if previous_scene_fallbacks:
                print(
                    "[scene_a_full] Reused A for prior exhausted Scene-A failures: "
                    f"{previous_scene_fallbacks[:10]}"
                )
        run_full_prompt_phase(
            phase,
            queries,
            state,
            state_path,
            image_root,
            client,
            args.workers,
            scene_groups,
            args.limit,
        )
        if phase == "scene_a_full" and args.limit is None:
            scene_fallback_keys = fill_failed_scene_with_a(queries, state, state_path)
            if scene_fallback_keys:
                print(
                    "[scene_a_full] Scene-A returned no parseable bbox; "
                    f"used A fallback for {len(scene_fallback_keys)} key(s): "
                    f"{scene_fallback_keys[:10]}"
                )
        # Each full-result baseline is independently submit-ready.  Export it
        # immediately instead of waiting for the other prompts and RGB9 fusion.
        if args.limit is None and all(
            triple_record_success(state[phase].get(key)) for key in queries
        ):
            baseline_boxes = {
                key: success_bbox(state[phase][key]) for key in queries
            }
            baseline_submission = submission_from_boxes(queries, baseline_boxes)
            baseline_path = output_dir / (
                f"submission_{immediate_baseline_names[phase]}.json"
            )
            atomic_write_json(baseline_path, baseline_submission)
            print(f"[{phase}] 独立提交已立即生成: {baseline_path.resolve()}")

    if args.limit is not None:
        print("连通测试结束；去掉--limit后用同一checkpoint继续。")
        return

    incomplete = {
        phase: [k for k in queries if not triple_record_success(state[phase].get(k))]
        for phase in ("a_full", "d_full", "scene_a_full")
    }
    incomplete = {k: v for k, v in incomplete.items() if v}
    if incomplete:
        print("三路尚未完整，未生成提交文件。重新运行会只重试下列失败项：")
        for phase, keys in incomplete.items():
            print(f"  {phase}: {len(keys)}  examples={keys[:10]}")
        return

    # ------------------------------------------------------------------
    # V7.4 MAIN CHANGE: positive-only adjudication for the clear 2-vs-1 pool.
    # This happens BEFORE any optional V6 auxiliary work and is the only new layer
    # that may alter the V7 main submission.
    # ------------------------------------------------------------------
    run_ab_pair_phase(
        queries, state, state_path, image_root, client, args.workers, limit=args.ab_limit
    )
    if args.ab_limit is not None:
        print("V7.4 A/B连通测试结束；去掉--ab-limit后用同一checkpoint继续。")
        return

    # V7.2 safe IR: cache the RGB+IR evidence, but final V7.2 output never uses
    # its free-form bbox directly.  It will only map IR evidence onto an RGB candidate.
    if not args.skip_safe_ir:
        run_ir_joint_phase(queries, state, state_path, image_root, client, args.workers)
        ir_failed = [
            key for key, item in queries.items()
            if needs_strong_ir(str(item.get("query", "")))
            and success_bbox(state["ir_joint"].get(key)) is None
        ]
        if ir_failed:
            print(f"safe IR有 {len(ir_failed)} 个key未得到可用证据；这些key自动保持A/B/base10。")
            print(ir_failed[:20])

    # RGB9：为全分歧样本补多尺度候选，同时作为IR/Depth safe selector的候选池。
    run_v8_rgb9_extra_phase(
        queries,
        state,
        state_path,
        image_root,
        client,
        args.workers,
        scene_groups,
    )
    rgb9_partial = [
        key for key in v8_rgb9_target_keys(queries, state)
        if not rgb9_extra_complete(state["rgb9_extra"].get(key))
    ]
    if rgb9_partial:
        print(
            f"V8 RGB9有 {len(rgb9_partial)} 个key未得到完整六个额外框；将使用已成功的RGB9候选，"
            "若证据仍不足则回退Scene/D，不阻塞提交生成。"
        )
        print(rgb9_partial[:20])

    # V7.2 strict Depth: ordinal>1 is rejected before enumeration; successful
    # metric evidence is later used only to choose an existing RGB candidate.
    if not args.skip_strict_depth:
        run_v8_depth_special_phase(
            queries,
            state,
            state_path,
            image_root,
            client,
            args.workers,
            args.depth_direction,
        )

    # ------------------------------------------------------------------
    # V8 MAIN OUTPUT: raw evidence -> candidate pools -> same-scene graph.
    # No submission10/11/20/41 file is read or selected here.
    # ------------------------------------------------------------------
    v8_submission, v8_summary, v8_audit = build_v8_unified_submission(queries, state)
    atomic_write_json(output_dir / f"submission_{V8_SUBMISSION_NAME}.json", v8_submission)
    atomic_write_json(output_dir / V8_AUDIT_NAME, v8_audit)
    atomic_write_json(output_dir / V8_SUMMARY_NAME, v8_summary)
    print("\n" + "=" * 96)
    print("V8 MAIN SUBMISSION GENERATED")
    print(f"submission={str((output_dir / ('submission_' + V8_SUBMISSION_NAME + '.json')).resolve())}")
    print(json.dumps(v8_summary, ensure_ascii=False, indent=2))
    print("=" * 96)
    if not args.emit_legacy_ablations:
        return

    submissions, summary = build_triple_submissions(
        queries,
        state,
        image_root,
        depth_direction=args.depth_direction,
        include_depth_t2=args.include_depth_t2,
    )
    v7_submission, v7_ab_stats, v7_ab_audit = build_v7_ab_submission(
        queries,
        submissions["10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY"],
        state,
    )
    submissions[V7_AB_SUBMISSION_NAME] = v7_submission
    summary["v7_ab_pair"] = {
        "logic_version": AB_PAIR_LOGIC_VERSION,
        "clear_2v1_target_count": len(ab_pair_targets(queries, state)),
        **v7_ab_stats,
    }

    # Generate all useful V7.2 ablations from the SAME caches, so leaderboard
    # submissions can be chosen without rerunning expensive inference.
    v72_ir, v72_ir_stats, v72_ir_audit = apply_v72_safe_aux_selectors(
        queries, v7_submission, state, v7_ab_audit, use_ir=True, use_depth=False
    )
    v72_depth, v72_depth_stats, v72_depth_audit = apply_v72_safe_aux_selectors(
        queries, v7_submission, state, v7_ab_audit, use_ir=False, use_depth=True
    )
    v72_both, v72_both_stats, v72_both_audit = apply_v72_safe_aux_selectors(
        queries, v7_submission, state, v7_ab_audit, use_ir=True, use_depth=True
    )
    submissions[V7_AB_IR_SUBMISSION_NAME] = v72_ir
    submissions[V7_AB_DEPTH_SUBMISSION_NAME] = v72_depth
    submissions[V7_AB_IR_DEPTH_SUBMISSION_NAME] = v72_both
    summary["v7_2_safe_ir"] = v72_ir_stats
    summary["v7_2_strict_depth"] = v72_depth_stats
    summary["v7_2_safe_ir_strict_depth"] = v72_both_stats

    # V7.4 audit-first semantic routing. This stage performs no model calls and
    # does not silently alter file-34. A candidate file is emitted only by flag.
    v73_routed, v73_summary, v73_audit = build_v73_semantic_routing_audit(
        queries, state, v7_submission, v72_both, v72_both_audit
    )
    summary["v7_4_semantic_routing"] = {
        "counts": v73_summary["counts"],
        "submission_emitted": bool(args.emit_semantic_submission),
    }
    atomic_write_json(output_dir / V73_ROUTING_AUDIT_NAME, v73_audit)
    atomic_write_json(output_dir / V73_ROUTING_SUMMARY_NAME, v73_summary)
    if args.emit_semantic_submission:
        submissions[V73_ROUTED_SUBMISSION_NAME] = v73_routed

    for name, submission in submissions.items():
        path = output_dir / f"submission_{name}.json"
        atomic_write_json(path, submission)
    decisions = summary.pop("per_key_decisions")
    multimodal_decisions = summary.pop("multimodal_decisions")
    atomic_write_json(output_dir / "00_ALL_FUSION_DECISIONS.json", decisions)
    atomic_write_json(output_dir / "00_MULTIMODAL_DECISIONS.json", multimodal_decisions)
    atomic_write_json(output_dir / "00_V7_AB_DECISIONS.json", v7_ab_audit)
    atomic_write_json(output_dir / "00_V7_2_SAFE_IR_DECISIONS.json", v72_ir_audit)
    atomic_write_json(output_dir / "00_V7_2_STRICT_DEPTH_DECISIONS.json", v72_depth_audit)
    atomic_write_json(output_dir / "00_V7_2_COMBINED_AUX_DECISIONS.json", v72_both_audit)
    atomic_write_json(output_dir / "00_RUN_SUMMARY.json", summary)
    file_guide = {
        "01_BASELINE_ONLY_A": "只使用A提示词全量结果",
        "02_BASELINE_ONLY_D": "只使用D提示词全量结果",
        "03_BASELINE_ONLY_SCENE_A": "只使用Scene-A提示词全量结果",
        "10_MAIN_SCENE_RULE_OR_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY": "主方案：三路全分歧时，符合Scene规则直接Scene；否则RGB9加宽松Depth/IR/Geometry",
        "11_ABLATION_ALL_HARD_RGB9_WITH_RELAXED_DEPTH_IR_GEOMETRY": "删除Scene快捷规则：所有三路全分歧统一RGB9加宽松Depth/IR/Geometry",
        "12_ABLATION_SCENE_RULE_OR_RGB9_NO_DEPTH_IR": "保留Scene快捷规则；其余困难样本只用RGB9，不用Depth/IR/Geometry",
        "13_ABLATION_ALL_HARD_RGB9_NO_DEPTH_IR_PROMPT_FIRST": "所有三路全分歧只用RGB9；选簇优先提示词覆盖",
        "14_COMPARE_ALL_HARD_RGB9_NO_DEPTH_IR_VOTE_FIRST": "文件13的对照：RGB9选簇优先票数",
        "15_COMPARE_ALL_HARD_RGB9_WITH_STRICT_DEPTH_IR_GEOMETRY": "历史对照：所有三路全分歧统一RGB9加旧严格Depth/IR/Geometry门槛",
        "20_MULTIMODAL_IR_DIRECT_DEPTH_STRICT": "冲榜STRICT：以文件10为底，显式IR题用RGB+IR；仅Depth直接目标/简单父对象允许16bit Depth排序；锚点/关系链回退文件10；IR+Depth冲突不盲覆盖",
        "21_MULTIMODAL_IR_DIRECT_DEPTH_MEDIUM": "冲榜MEDIUM：以文件10为底，在STRICT基础上仅对真正修饰目标的foreground/background在RGB分歧时允许可靠Depth辅助覆盖",
        "22_DEPTH_T2_ABLATION": "以文件10为底的T2 bare nearest/farthest消融；仅--include-depth-t2时额外启用，否则与20号STRICT一致",
        "23_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_STRICT": "纯净消融STRICT：以文件12的Scene+RGB9纯RGB结果为底，只叠加新强IR与严格Depth，用于测新多模态净收益",
        "24_CLEAN_ABLATION_BASE12_IR_DIRECT_DEPTH_MEDIUM": "纯净消融MEDIUM：以文件12为底，在23号基础上加入T3 foreground/background弱Depth仲裁",
        "41_V7_4_AB_POSITIVE4_BASE10": "V7.4 AB-only：base10 + clear 2-vs-1全正向BEST裁决；旧BEST可复用，REJECT全部废弃",
        "42_V7_4_AB_POSITIVE4_PLUS_SAFE_IR_SELECTOR": "V7.4 positive AB + safe IR：IR只从现有RGB候选池选择实体；AB翻盘key受保护",
        "43_V7_4_AB_POSITIVE4_PLUS_STRICT_DEPTH_SELECTOR": "V7.4 positive AB + strict Depth：仅ordinal=1安全Depth selector；不输出Depth自由框",
        "44_V7_4_AB_POSITIVE4_PLUS_SAFE_IR_STRICT_DEPTH": "V7.4主干：positive-only AB + safe IR + strict Depth；联合模态必须支持同一实例",
        "45_V7_4_SEMANTIC_ROUTER_OPTIONAL": "仅显式--emit-semantic-submission时生成：V7.4主干上按语义区分热实体/热区/显式Depth；ordinal只审计不自动重排",
        "00_V7_4_SEMANTIC_ROUTING_AUDIT.json": "V7.4逐key路由审计：原框、拟框、语义类别、IR/Depth证据、positive-only AB健康度、ordinal警告",
        "00_V7_4_SEMANTIC_ROUTING_SUMMARY.json": "V7.4审计总览：拟改动数、各语义类别数量、ordinal冲突统计；默认不生成提交",
        "00_V7_AB_DECISIONS.json": "V7.4 A/B逐key审计：仅正向BEST；候选、来源、label-swap四轮投票、是否覆盖base10",
        "00_V7_2_SAFE_IR_DECISIONS.json": "safe IR逐key审计：IR bbox只作为证据，记录其映射到哪个RGB candidate及是否覆盖",
        "00_V7_2_STRICT_DEPTH_DECISIONS.json": "strict Depth逐key审计：数值Depth结果映射到RGB candidate及是否覆盖",
        "00_V7_2_COMBINED_AUX_DECISIONS.json": "V7.2联合aux审计：AB保护、IR/Depth一致/冲突与最终动作",
        "00_ALL_FUSION_DECISIONS.json": "旧RGB/辅助融合逐key审计",
        "00_MULTIMODAL_DECISIONS.json": "新IR/Depth语义路由、Depth专项状态与最终覆盖逐key审计",
        "00_RUN_SUMMARY.json": "全局数量、token成功档位和各文件路由统计",
    }
    atomic_write_json(output_dir / "00_FILE_GUIDE.json", file_guide)

    print("\n" + "=" * 96)
    print("V8 MAIN COMPLETE + LEGACY V7.4 ABLATIONS EMITTED")
    print(f"AD agree             : {summary['pair_counts'].get('AD_agree', 0)}")
    print(f"AS agree             : {summary['pair_counts'].get('AS_agree', 0)}")
    print(f"DS agree             : {summary['pair_counts'].get('DS_agree', 0)}")
    print(f"all three disagree   : {summary['pair_counts'].get('all_three_disagree', 0)}")
    print(f"outputs              : {output_dir.resolve()}")
    for name in submissions:
        print(f"  submission_{name}.json")
    print("=" * 96)


if __name__ == "__main__":
    main()
