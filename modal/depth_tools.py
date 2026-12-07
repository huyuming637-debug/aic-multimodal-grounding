from collections import defaultdict
from hashlib import sha256
from numbers import Integral
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw


MIN_MM = 300


MAX_MM = 19999


DEPTH_LEGEND = (
    "Depth preview: brighter gray = nearer to camera, darker gray = farther; "
    "magenta = no usable depth. All zooms retain the whole frame's scale."
)


INVALID_COLOR = (255, 0, 255)


PREVIEW_ONLY_LEGEND = (
    "Dataset depth-slot preview only: 8-bit display JPEG. Metric depth and "
    "display polarity are unverified. Do not infer depth order from brightness."
)


ALL_INVALID_LEGEND = (
    "Native depth: the entire frame has no usable depth measurement. Magenta = missing. "
    "Use RGB visual evidence; camera-depth ranking is unavailable."
)


def _native(raw):
    a = np.asarray(raw)
    if a.ndim != 2 or not a.size or a.dtype.kind != "u" or a.dtype.itemsize != 2:
        raise ValueError("A single nonempty native uint16 depth channel is required")
    return a


def load_depth(path):
    """Check the native PNG header, including when older Pillow decodes uint16 as 'I'."""
    path = Path(path)
    with path.open("rb") as stream:
        return _decode_depth(stream, path.name)


def load_tensor_and_view(path):
    """Some official depth slots contain 8-bit JPEG previews without native depth."""
    path = Path(path)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        with Image.open(path) as img:
            if img.format != "JPEG":
                raise ValueError("Declared JPEG preview disagrees with the file header")
            view = img.convert("RGB")
        return None, view, PREVIEW_ONLY_LEGEND
    raw = load_depth(path)
    if not _valid(raw).any():
        return None, Image.new("RGB", (raw.shape[1], raw.shape[0]), INVALID_COLOR), ALL_INVALID_LEGEND
    return raw, depth_view(raw), DEPTH_LEGEND


def _decode_depth(stream, name):
    header = stream.read(26)
    if (
        len(header) != 26
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[8:16] != b"\x00\x00\x00\rIHDR"
        or header[24:26] != b"\x10\x00"
    ):
        raise ValueError(f"Expected a native single-channel 16-bit depth PNG: {name}")
    w, h = struct.unpack(">II", header[16:24])
    stream.seek(0)
    with Image.open(stream) as img:
        raw = np.array(img)
    if raw.shape != (h, w):
        raise ValueError("Decoded depth dimensions are inconsistent with PNG header")
    if raw.dtype == np.int32 and int(raw.min()) >= 0 and int(raw.max()) <= 65535:
        raw = raw.astype(np.uint16)
    return _native(raw)


def _valid(raw):
    return (raw >= MIN_MM) & (raw <= MAX_MM)


def depth_view(raw):
    """Make a registered visualization; the two percentile limits affect display only."""
    raw = _native(raw)
    valid = _valid(raw)
    out = np.full((*raw.shape, 3), INVALID_COLOR, dtype=np.uint8)
    if valid.any():
        values = raw[valid]
        lo, hi = np.percentile(values, [2, 98])
        if hi > lo:
            gray = np.rint(235 - 205 * np.clip((values.astype(np.float32) - lo) / (hi - lo), 0, 1))
        else:
            gray = np.full(values.shape, 132)
            gray[values < lo], gray[values > hi] = 235, 30
        out[valid] = gray.astype(np.uint8)[:, None]
    return Image.fromarray(out)


def _point(p):
    if (
        not isinstance(p, (list, tuple))
        or len(p) != 2
        or any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= 1000 for v in p)
    ):
        raise ValueError("Contour coordinates must be integer pairs in 0..1000")
    return tuple(map(int, p))


def _rect(region):
    if not isinstance(region, (list, tuple)) or len(region) != 4:
        raise ValueError("A region needs [left, top, right, bottom] in 0..1000")
    left, top = _point(region[:2])
    right, bottom = _point(region[2:])
    if not left < right or not top < bottom:
        raise ValueError("Region must have positive extent")
    return left, top, right, bottom


def _poly_points(poly, w, h):
    if not isinstance(poly, (list, tuple)) or len(poly) < 3:
        raise ValueError("Trace at least three vertices on the native depth plane")
    points = [_point(p) for p in poly]
    pixels = [(min(w - 1, x * w // 1000), min(h - 1, y * h // 1000)) for x, y in points]
    signed = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pixels, pixels[1:] + pixels[:1]))
    if len(set(pixels)) < 3 or not signed:
        raise ValueError("Contour collapses on native depth pixels")
    return pixels


def _polygons(candidate):
    if "depth_polygons" in candidate:
        return candidate["depth_polygons"]
    if "polygons" in candidate:  # Tool call schema labels this plane explicitly.
        return candidate["polygons"]
    if "depth_polygon" in candidate:
        return [candidate["depth_polygon"]]
    if "depth_box" in candidate:
        l, t, r, b = _rect(candidate["depth_box"])
        return [[(l, t), (r, t), (r, b), (l, b)]]
    raise ValueError("Candidate requires geometry in depth coordinates")


def rank_depth(raw, candidates, direction="nearest"):
    """Return only tied ID groups publicly; omitted candidates have no comparable depth.

    The first group is nearest by minimum valid millimeters or farthest by
    maximum valid millimeters. Independent visible polygons are unioned per ID.
    No RGB box, displayed image, interpolated point or other candidate fills holes.
    """
    if direction not in ("nearest", "farthest"):
        raise ValueError("Choose 'nearest' or 'farthest' relative to the camera")
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("Supply at least one identified depth contour")
    raw = _native(raw)
    h, w = raw.shape
    audit = dict(
        direction=direction,
        valid_mm=[MIN_MM, MAX_MM],
        native_size_wh=[w, h],
        omitted_ids=[],
        candidates={},
    )
    by_depth = defaultdict(list)
    for c in candidates:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"].strip():
            raise ValueError("A nonempty candidate ID is required")
        cid = c["id"]
        if cid in audit["candidates"]:
            raise ValueError("Candidate IDs must be unique")
        polys = _polygons(c)
        if not isinstance(polys, (list, tuple)) or not polys:
            raise ValueError("Each candidate needs a depth contour")
        native = [_poly_points(poly, w, h) for poly in polys]
        # Rasterize in the native coordinates, inclusive of polygon boundary.
        mask_image = Image.new("1", (w, h))
        draw = ImageDraw.Draw(mask_image)
        for vertices in native:
            draw.polygon(vertices, fill=1)
        bounds = mask_image.getbbox()
        l, t, r, b = bounds
        mask = np.asarray(mask_image.crop(bounds), dtype=bool)
        roi = raw[t:b, l:r]
        sample = mask & _valid(roi)
        values = roi[sample]
        entry = dict(
            mask_pixels=int(mask.sum()),
            valid_pixels=int(values.size),
            bounds_xyxy_exclusive=list(bounds),
            polygons_native=native,
            mask_sha256=sha256(mask_image.tobytes()).hexdigest(),
        )
        audit["candidates"][cid] = entry
        if not values.size:
            entry["status"] = "no_valid_depth"
            audit["omitted_ids"].append(cid)
            continue
        lo, hi = int(values.min()), int(values.max())
        extreme = lo if direction == "nearest" else hi
        equal = sample & (roi == extreme)
        y, x = np.unravel_index(int(np.argmax(equal)), equal.shape)
        entry.update(
            status="measured",
            min_mm=lo,
            max_mm=hi,
            extreme_mm=extreme,
            extreme_xy=[l + int(x), t + int(y)],
            extreme_pixel_count=int(equal.sum()),
            median_mm=float(np.median(values)),
        )
        by_depth[extreme].append(cid)
    groups = [by_depth[d] for d in sorted(by_depth, reverse=direction == "farthest")]
    return {"ranking": groups}, audit
