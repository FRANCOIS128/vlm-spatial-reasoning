"""Pixel geometry for the seven crop conditions and duplicate-image control."""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image, ImageOps

Size = tuple[int, int]
Rect = tuple[int, int, int, int]
Box = Sequence[float]
VIEWS = (
    "target",
    "expanded",
    "pair",
    "area_matched",
    "target_shift",
    "expanded_shift",
    "pair_shift",
)


def check(box: Box, size: Size) -> None:
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or any(type(z) not in (int, float) for z in box)
        or not 0 <= box[0] < box[2] <= size[0]
        or not 0 <= box[1] < box[3] <= size[1]
    ):
        raise ValueError("Expected a positive-area xyxy box inside the image")


def pixel_boxes(text: str, size: Size) -> dict[str, list[float] | None]:
    """Recover the first JSON object, including inside Markdown or a list."""
    obj, _ = json.JSONDecoder().raw_decode(text[text.index("{") :])
    if set(obj) != {"target", "reference"}:
        raise ValueError("Expected target and reference boxes")
    for name, box in obj.items():
        if box is not None:
            check(box, (1000, 1000))
            obj[name] = [n * k / 1000 for n, k in zip(box, size * 2)]
    return obj


def _padded(box: Box, margin: float) -> Box:
    x, y, u, v = box
    dx, dy = (u - x) * margin, (v - y) * margin
    return x - dx, y - dy, u + dx, v + dy


def _bounds(box: Box, size: Size) -> Rect:
    x, y, u, v = box
    return (
        max(0, math.floor(x)),
        max(0, math.floor(y)),
        min(size[0], math.ceil(u)),
        min(size[1], math.ceil(v)),
    )


def rectangles(boxes: Mapping[str, Any], size: Size) -> dict[str, Rect]:
    """Use a shared full-frame fallback when either object is missing."""
    target, ref = boxes["target"], boxes["reference"]
    full: Rect = (0, 0, *size)
    if target is None or ref is None:
        return dict.fromkeys((*VIEWS, "duplicate"), full)
    check(target, size)
    check(ref, size)
    w, h = size
    x, y, u, v = target
    shifted = min(w - (u - x), x + 0.15 * w)
    frames = {"duplicate": full}
    for suffix, box in (("", target), ("_shift", (shifted, y, shifted + (u - x), v))):
        union = min(box[0], ref[0]), min(y, ref[1]), max(box[2], ref[2]), max(v, ref[3])
        padded = _padded(box, 0.1)
        frames["target" + suffix] = _bounds(padded, size)
        frames["expanded" + suffix] = _bounds(_padded(padded, 0.5), size)
        frames["pair" + suffix] = _bounds(_padded(union, 0.1), size)
    a, b, c, d = frames["pair"]
    width, height = c - a, d - b
    left = max(0, min(w - width, round((x + u - width) / 2)))
    top = max(0, min(h - height, round((y + v - height) / 2)))
    frames["area_matched"] = left, top, left + width, top + height
    return frames


def render(image: Image.Image, rect: Rect) -> Image.Image:
    check(rect, image.size)
    return ImageOps.pad(
        image.crop(rect).convert("RGB"),
        (256, 256),
        method=Image.Resampling.LANCZOS,
        color="white",
    )
