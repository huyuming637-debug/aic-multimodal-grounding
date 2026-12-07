import math

from PIL import Image, ImageDraw


def _box(values):
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("Expected bbox [x1,y1,x2,y2] in units 0..1000.")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("Non-numeric or non-finite coordinates.")
    if not (0 <= values[0] < values[2] <= 1000 and 0 <= values[1] < values[3] <= 1000):
        raise ValueError("Box must have positive extent inside 0..1000.")
    return list(values)


def _pixels(region, image):
    w, h = image.size
    x1, y1, x2, y2 = _box(region)
    return (
        math.floor(x1 * w / 1000),
        math.floor(y1 * h / 1000),
        math.ceil(x2 * w / 1000),
        math.ceil(y2 * h / 1000),
    )


def _native_box(px, size):
    w, h = size
    return [px[0] * 1000 / w, px[1] * 1000 / h, px[2] * 1000 / w, px[3] * 1000 / h]


def _view(source, region, marks=(), enlarge=True):
    px = _pixels(region, source)
    panel = source.crop(px)
    if enlarge:
        scale = min(4, max(1, 630 / max(panel.size)))
        panel = panel.resize(
            (max(1, round(panel.width * scale)), max(1, round(panel.height * scale))),
            Image.Resampling.LANCZOS,
        )
    if marks:
        draw = ImageDraw.Draw(panel)
        sx, sy = panel.width / (px[2] - px[0]), panel.height / (px[3] - px[1])
        for tag, box in marks:
            a, b, c, d = _pixels(box, source)
            pos = [
                round((a - px[0]) * sx),
                round((b - px[1]) * sy),
                math.ceil((c - px[0]) * sx) - 1,
                math.ceil((d - px[1]) * sy) - 1,
            ]
            if pos[0] >= panel.width or pos[1] >= panel.height or pos[2] < 0 or pos[3] < 0:
                continue
            draw.rectangle(pos, outline=(0, 230, 236), width=2)
            draw.text(
                (max(0, pos[0]), max(0, pos[1] - 13)),
                tag,
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
    return panel, _native_box(px, source.size)
