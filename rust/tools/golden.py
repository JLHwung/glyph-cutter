"""Record what the Python package does, for the Rust tests in `rust/tests/golden.rs`.

    uv run python rust/tools/golden.py [page font]

Writes `rust/tests/golden/expected.json` from `rust/tests/golden/page.jpg`. With a font it draws a new
page first: columns of characters between rules, with notes set two to a column. The models are stubs, so
the tests need no download: a detector that returns recorded boxes, a classifier that reads a crop's mean
grey, and logistic models that weigh every feature, so that each feature's value shows in a probability.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from glyph_cutter import crop, layout, segment, typeset
from glyph_cutter.cut import Cutter, Logistic
from glyph_cutter.schema import Box, Detection, Line

FOLDER = Path(__file__).resolve().parent.parent / "tests" / "golden"
TEXT = "天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往"
SPAN_FEATURES = [
    "kind_box", "kind_part", "kind_merge", "kind_ink", "kind_mixed", "cells", "tall", "wide", "tall_abs",
    "wide_abs", "score", "valley", "top", "entropy", "density", "ink_before", "ink_after", "ink_beside",
    "quality", "quality_given", "shift",
]
FEATURES = SPAN_FEATURES + [
    "cost", "leads", "known", "margin", "log_posterior", "frame", "passed", "before", "after",
    "before_cost", "after_cost", "between", "line_cost", "line_whole", "line_placed", "line_tokens",
    "kana", "mark", "cost_margin", "cost_whole",
]


def draw(font: str) -> tuple[Image.Image, list[dict], list[list[float]]]:
    """A page, its lines, and boxes a detector might find: some joined, some missed, some doubled."""
    random.seed(11)
    width, height, columns = 760, 980, 5
    image = Image.new("RGB", (width, height), (120, 112, 104))
    pen = ImageDraw.Draw(image)
    pen.rectangle((30, 30, width - 30, height - 30), fill=(233, 224, 203))
    left, top, right, bottom = 80, 90, width - 80, height - 90
    pen.rectangle((left, top, right, bottom), outline=(45, 35, 30), width=5)
    big, small = ImageFont.truetype(font, 56), ImageFont.truetype(font, 28)
    pitch = (right - left) / columns
    lines, boxes = [], []

    def put(x: float, y: float, char: str, face) -> list[float]:
        pen.text((x, y), char, font=face, fill=(38, 30, 26))
        x0, y0, x1, y1 = pen.textbbox((x, y), char, font=face)
        return [x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2]

    for column in range(columns):
        centre = right - (column + 0.5) * pitch
        if column:
            rule = right - column * pitch
            pen.line((rule, top, rule, bottom), fill=(60, 50, 40), width=2)
        y, text, own = top + 18, "", []
        while y < bottom - 90:
            if random.random() < 0.15 and y < bottom - 200:
                for row in range(3):
                    for side in (2, -30):
                        char = random.choice(TEXT)
                        text += char
                        own.append(put(centre + side, y + row * 31, char, small))
                y += 104
            else:
                char = random.choice(TEXT + "のゝ、")
                text += char
                own.append(put(centre - 28, y, char, big))
                y += random.randint(57, 74)
        for index, box in enumerate(own):
            chance = random.random()
            if chance < 0.1:
                continue
            if chance < 0.25 and index + 1 < len(own) and abs(own[index + 1][0] - box[0]) < 12:
                after = own[index + 1]
                x0, x1 = min(box[0], after[0]), max(box[0] + box[2], after[0] + after[2])
                boxes.append([x0, box[1], x1 - x0, after[1] + after[3] - box[1]])
                if chance < 0.17:
                    continue
            boxes.append(box)
        strip = [round(centre - pitch / 2) + 5, top + 8, round(pitch) - 10, y - top]
        lines.append({"text": text, "box": strip})
    image = image.filter(ImageFilter.GaussianBlur(0.7))
    noise = np.random.default_rng(3).normal(0, 3, (height, width, 1))
    image = Image.fromarray((np.asarray(image) + noise).clip(0, 255).astype(np.uint8))
    return image, lines, boxes


class Detector:
    """Returns the recorded boxes that lie in a crop, found by its top left corner."""

    def __init__(self, page: Image.Image, detections: list[Detection]):
        self.page, self.detections = np.asarray(page), detections

    def boxes(self, image: Image.Image) -> list[tuple[Box, float]]:
        crop_pixels = np.asarray(image)
        h, w = crop_pixels.shape[:2]
        # Inner areas are cropped out of the page, so the crop is found again by its first rows.
        for y in range(self.page.shape[0] - h + 1):
            for x in range(self.page.shape[1] - w + 1):
                if (self.page[y, x] == crop_pixels[0, 0]).all() and (
                    self.page[y : y + h, x : x + w] == crop_pixels
                ).all():
                    self.origin = (x, y)
                    return [
                        (Box(d.box.x - x, d.box.y - y, d.box.w, d.box.h), d.score)
                        for d in self.detections
                        if x <= d.box.x and y <= d.box.y and d.box.x2 <= x + w and d.box.y2 <= y + h
                    ]
        raise ValueError("the crop is not of this page")

    boxes_sized = boxes


class Classifier:
    def __init__(self, classes: str = "天地玄のゝ"):
        self.classes = [*classes, "other"]

    def probabilities_many(self, crops: list[Image.Image]) -> np.ndarray:
        rows = []
        for image in crops:
            data = np.asarray(image.convert("RGB"))
            mean = int(data.sum()) / (data.size * 255)
            rows.append([mean * 0.5, (1 - mean) * 0.5, mean * 0.2, (1 - mean) * 0.3, 0.05, 0.2 + mean * 0.1])
        return np.array(rows)


def model(names: list[str], scale: float, accept: float) -> dict:
    """A logistic model that weighs each feature a little differently."""
    return {
        "features": names,
        "mean": [round(0.1 + 0.03 * index, 4) for index in range(len(names))],
        "scale": [1.0 + 0.1 * (index % 5) for index in range(len(names))],
        "weights": [round(scale * (0.1 if name == "kind_box" else -4.0 if name.endswith("_abs") else
                                   (0.11 + 0.017 * index) * (-1) ** index), 6)
                    for index, name in enumerate(names)],
        "bias": 0.25,
        "accept": accept,
    }


class PlainLogistic(Logistic):
    """`Logistic` with its products added in order. The BLAS that NumPy calls rounds them its own way on
    each platform, and the last bit decides between paths of equal cost."""

    def probabilities(self, rows):
        terms = [part.tolist() for part in (self.mean, self.scale, self.weights)]
        values = []
        for row in rows:
            # Not `sum`, which has compensated for rounding since Python 3.12.
            total = 0.0
            for name, mean, scale, weight in zip(self.names, *terms, strict=True):
                total += (row[name] - mean) / scale * weight
            values.append(1.0 / (1.0 + math.exp(-(total + self.bias))))
        return np.array(values)


def rect(box: Box) -> list[float]:
    return [float(box.x), float(box.y), float(box.w), float(box.h)]


def pieces(found) -> list[dict]:
    return [
        {"box": rect(p.box), "kind": p.kind, "probability": p.probability, "detections": list(p.detections)}
        for p in found
    ]


def placements(found) -> list[list[dict]]:
    return [
        [
            {
                "text": p.token.text,
                "box": rect(p.box) if p.box else None,
                "kind": p.kind if p.box else None,
                "cost": p.cost if p.box else None,
                "probability": p.probability if p.box else None,
                "accepted": p.accepted,
            }
            for p in placed
        ]
        for placed in found.values()
    ]


def record() -> dict:
    page = Image.open(FOLDER / "page.jpg").convert("RGB")
    given = json.loads((FOLDER / "given.json").read_text(encoding="utf-8"))
    detections = [
        Detection(Box(*map(float, box)), 0.3 + (index % 7) / 10) for index, box in enumerate(given["boxes"])
    ]
    lines = [
        Line(str(n), line["text"], vertical=True, box=Box(*map(float, line["box"])), page_id="p", seq=n)
        for n, line in enumerate(given["lines"], start=1)
    ]
    models = {"frame": model(SPAN_FEATURES, 1.0, 0.5), "gate": model(FEATURES, 0.4, 0.45)}
    with tempfile.TemporaryDirectory() as folder:
        for name, content in models.items():
            (Path(folder) / f"{name}.json").write_text(json.dumps(content))
        cutter = Cutter(Path(folder))
        framing = Logistic(Path(folder) / "frame.json")
        plain = Cutter(Path(folder))
        plain.framing = PlainLogistic(Path(folder) / "frame.json")
    classifier, detector = Classifier(), Detector(page, detections)
    found = layout.analyze(page)
    paper = crop.paper_colour(page)
    crops = []
    for box, size, padding in [
        (detections[0].box, 0, 0.08),
        (detections[3].box, 128, 0.12),
        (Box(0.0, 0.0, 60.0, 90.0), 96, 0.5),
        (Box(700.0, 900.0, 60.0, 80.0), 300, 1.0),
    ]:
        image, square = crop.crop_square(page, box, padding=padding, size=size, paper=paper)
        crops.append({"box": rect(box), "size": size, "padding": padding,
                      "square": [int(square.x), int(square.y), int(square.w)],
                      "sha256": hashlib.sha256(np.asarray(image).tobytes()).hexdigest()})
    cut_page = {}
    for style in ("auto", "kai", "cursive", "print"):
        cut_page[style] = pieces(segment.ordered(
            segment.cut_page(detections, page, classifier, framing, style=style), "rtl"))
    return {
        "page_sha256": hashlib.sha256(np.asarray(page).tobytes()).hexdigest(),
        "detections": [{"box": rect(d.box), "score": d.score} for d in detections],
        "lines": given["lines"],
        "models": models,
        "layout": {
            "page_box": rect(found.page_box),
            "gutter_box": rect(found.gutter_box) if found.gutter_box else None,
            "border_boxes": [rect(b) for b in found.border_boxes],
            "inner_areas": [rect(b) for b in found.inner_areas],
            "is_spread": bool(found.is_spread),
            "has_border": bool(found.has_border),
        },
        "paper": [int(v) for v in paper],
        "crops": crops,
        "typeset": [rect(b) for b in typeset.cut_typeset_page(page, lines)],
        "cut_page": cut_page,
        "cut_inner_areas": pieces(segment.cut_inner_areas(page, detector, classifier, framing, found)),
        "lines_cut": placements(cutter.cut(lines, detections, page, classifier)),
        # The published class list names no character, so every token costs the same and ties abound.
        "lines_cut_unknown": placements(plain.cut(lines, detections, page, Classifier("abcde"))),
    }


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        page, lines, boxes = draw(sys.argv[1])
        page.save(FOLDER / "page.jpg", quality=85)
        (FOLDER / "given.json").write_text(
            json.dumps({"lines": lines, "boxes": boxes}, ensure_ascii=False), encoding="utf-8")
    text = json.dumps(record(), ensure_ascii=False, indent=1)
    (FOLDER / "expected.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
