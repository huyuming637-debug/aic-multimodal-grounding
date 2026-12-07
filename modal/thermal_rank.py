from collections import defaultdict
from hashlib import sha256
from numbers import Integral

import numpy as np
from PIL import Image, ImageDraw


def _source(frame):
    if isinstance(frame, Image.Image):
        if frame.mode not in ("L", "RGB", "RGBA"):
            raise ValueError("Expected native 8-bit grayscale, RGB or RGBA IR")
        data = np.asarray(frame)
    elif isinstance(frame, np.ndarray):
        data = frame
    else:
        raise ValueError("Supply the original decoded IR frame")
    if data.dtype != np.uint8 or data.ndim not in (2, 3) or min(data.shape[:2]) < 1:
        raise ValueError("IR image must be a nonempty 8-bit frame")
    if data.ndim == 2:
        return data, None, None
    if data.shape[2] not in (3, 4):
        raise ValueError("Unsupported IR channel layout")
    rgb = data[:, :, :3]
    # RGB containers may carry small chroma variations after image encoding.
    # Colour outside the requested contours cannot affect their ordering.
    channel_spread = np.ptp(rgb, axis=2)
    alpha = data[:, :, 3] if data.shape[2] == 4 else None
    return np.asarray(Image.fromarray(rgb).convert("L")), channel_spread, alpha


def _signed_area2(vertices):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(vertices, vertices[1:] + vertices[:1]))


def _vertices(points, width, height):
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("An IR contour needs at least three vertices")
    norm = []
    for p in points:
        if (
            not isinstance(p, (list, tuple))
            or len(p) != 2
            or any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= 1000 for v in p)
        ):
            raise ValueError("IR contour vertices must be 0..1000 integer pairs")
        xy = tuple(map(int, p))
        if not norm or xy != norm[-1]:
            norm.append(xy)
    if len(norm) > 1 and norm[0] == norm[-1]:
        norm.pop()
    native = [(min(width - 1, x * width // 1000), min(height - 1, y * height // 1000)) for x, y in norm]
    if len(set(native)) < 3 or not _signed_area2(norm) or not _signed_area2(native):
        raise ValueError("Contour has no measurable 2-D extent on original IR pixels")
    return norm, native


def rank_ir(ir_image, candidates, polarity="brightest"):
    """Public result: {'ranking': [[id, ...], ...]}; highest/lowest exact native masked pixel.

    candidates are [{'id':'C1','polygons':[[[x,y],...],...]}]. Multiple polygons are the
    union of visible parts of ONE object, each traced in the IR frame. No holes/subtractions.
    A normalized point maps to (min(W-1,floor(x*W/1000)), min(H-1,floor(y*H/1000))).
    Polygon boundary pixels are included. Ties share a rank; list order inside a tie follows input.
    """
    if polarity not in ("brightest", "coldest"):
        raise ValueError("polarity must be brightest or coldest")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("At least one candidate is required")
    gray, spread, alpha = _source(ir_image)
    h, w = gray.shape
    ordered = defaultdict(list)
    audit = {
        "polarity": polarity,
        "native_size_wh": [w, h],
        "gray_encoding": "8-bit L or PIL 8-bit RGB-to-L",
        "chroma_audit_threshold": 8,
        "vertex_to_pixel": "min(size-1,floor(normalized*size/1000))",
        "mask_rule": "union of solid polygons in native IR; PIL ImageDraw inclusive edges",
        "candidates": {},
    }
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("Each candidate needs a nonempty string ID")
        cid = item["id"]
        if cid in audit["candidates"]:
            raise ValueError("Duplicate candidate ID")
        polygons = item.get("polygons")
        if not isinstance(polygons, (list, tuple)) or not polygons:
            raise ValueError("Each candidate requires a contour in the IR coordinate frame")
        mask_image = Image.new("1", (w, h))
        draw = ImageDraw.Draw(mask_image)
        normalized, pixels = [], []
        for poly in polygons:
            a, b = _vertices(poly, w, h)
            normalized.append(a)
            pixels.append(b)
            draw.polygon(b, fill=1)
        bounds = mask_image.getbbox()
        if bounds is None:
            raise ValueError("Empty object contour")
        l, t, r, b = bounds
        mask = np.asarray(mask_image.crop(bounds), dtype=bool)
        roi = gray[t:b, l:r]
        chroma = int(spread[t:b, l:r][mask].max()) if spread is not None else 0
        coloured = ((spread[t:b, l:r] > 8) & mask) if chroma > 8 else None
        if alpha is not None and np.any(alpha[t:b, l:r][mask] != 255):
            raise ValueError("Non-opaque pixels within IR contour")
        values = roi[mask]
        extreme = int(values.max() if polarity == "brightest" else values.min())
        equals = mask & (roi == extreme)
        y, x = np.unravel_index(int(np.argmax(equals)), equals.shape)
        audit["candidates"][cid] = {
            "pixel_count": int(values.size),
            "extreme_gray": extreme,
            "extreme_xy": [l + int(x), t + int(y)],
            "extreme_tie_pixels": int(np.count_nonzero(equals)),
            "mask_bounds_xyxy_exclusive": list(bounds),
            "contours_1000": normalized,
            "contours_native_xy": pixels,
            "native_mask_sha256": sha256(mask_image.tobytes()).hexdigest(),
            "max_rgb_channel_spread": chroma,
            "coloured_pixel_count": int(np.count_nonzero(coloured)) if coloured is not None else 0,
            "extreme_coloured_tie_pixels": (
                int(np.count_nonzero(equals & coloured)) if coloured is not None else 0
            ),
            "extreme_xy_rgb": (
                list(map(int, np.asarray(ir_image)[t + int(y), l + int(x), :3]))
                if spread is not None
                else None
            ),
            "interpretation": (
                "display_luminance_only_uncalibrated_colour" if chroma > 8 else "relative_gray_level"
            ),
        }
        ordered[extreme].append(cid)
    return {
        "ranking": [ordered[value] for value in sorted(ordered, reverse=polarity == "brightest")]
    }, audit
