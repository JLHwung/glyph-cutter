"""Single-class stride-4 FPN headword detector via ONNX Runtime.

Designed for book-specific specialized headword models such as `couvreur_headword_v3.onnx`,
which isolate large Hanzi headwords (字頭) on mixed-script dictionary pages while rejecting
Latin body text, inline gloss Hanzi, section letters, and line-art illustrations.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .schema import Box, Detection

STRIDE = 4
TARGET_WIDTH = 1024
PITCH = 36.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy IoU non-maximum suppression over [x0, y0, x1, y1] boxes."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx1 - xx0) * np.maximum(0.0, yy1 - yy0)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


def decode_predictions(
    output: np.ndarray,
    page_width: int,
    page_height: int,
    scale: float,
    *,
    score_threshold: float = 0.45,
    nms_iou: float = 0.35,
    stride: int = STRIDE,
    pitch: float = PITCH,
) -> list[Detection]:
    """Decode a (5, H, W) stride-4 FPN output tensor into source-pixel Detections."""
    if output.ndim == 4:
        output = output[0]
    if output.shape[0] != 5:
        raise ValueError(f"Expected 5 output channels [logit, dx, dy, w, h], got {output.shape}")
    scores_map = _sigmoid(output[0] - 3.0)
    ys, xs = np.where(scores_map >= score_threshold)
    if len(xs) == 0:
        return []
    vals = output[:, ys, xs].T  # (N, 5)
    mid_x = (xs.astype(np.float32) + 0.5 + vals[:, 1]) * stride
    mid_y = (ys.astype(np.float32) + 0.5 + vals[:, 2]) * stride
    half_w = vals[:, 3] * (pitch / 2.0)
    half_h = vals[:, 4] * (pitch / 2.0)

    x0 = np.clip((mid_x - half_w) / scale, 0.0, float(page_width))
    y0 = np.clip((mid_y - half_h) / scale, 0.0, float(page_height))
    x1 = np.clip((mid_x + half_w) / scale, 0.0, float(page_width))
    y1 = np.clip((mid_y + half_h) / scale, 0.0, float(page_height))
    corners = np.stack([x0, y0, x1, y1], axis=1)
    scores = scores_map[ys, xs].astype(np.float32)
    keep = _nms_xyxy(corners, scores, nms_iou)

    dets: list[Detection] = []
    for k in keep:
        bx0 = float(np.floor(corners[k, 0]))
        by0 = float(np.floor(corners[k, 1]))
        bx1 = float(np.ceil(corners[k, 2]))
        by1 = float(np.ceil(corners[k, 3]))
        if bx1 > bx0 and by1 > by0:
            dets.append(Detection(Box(bx0, by0, bx1 - bx0, by1 - by0), float(scores[k])))
    return dets


def order_three_column(
    detections: Sequence[Detection],
    page_width: int,
    *,
    splits: tuple[float, float] = (0.375, 0.665),
    row_tolerance: float = 0.020,
) -> list[Detection]:
    """Order detections in 3-column dictionary reading order (col 0, 1, 2; top-to-bottom; LTR per row)."""
    cols: list[list[Detection]] = [[], [], []]
    for det in detections:
        cx = det.box.x + 0.5 * det.box.w
        if cx < splits[0] * page_width:
            cols[0].append(det)
        elif cx < splits[1] * page_width:
            cols[1].append(det)
        else:
            cols[2].append(det)

    tol = row_tolerance * page_width
    ordered: list[Detection] = []
    for col_items in cols:
        col_items.sort(key=lambda d: (d.box.y, d.box.x))
        buf: list[Detection] = []
        for det in col_items:
            if not buf or abs(det.box.y - buf[0].box.y) <= tol:
                buf.append(det)
            else:
                ordered.extend(sorted(buf, key=lambda d: d.box.x))
                buf = [det]
        if buf:
            ordered.extend(sorted(buf, key=lambda d: d.box.x))
    return ordered


class HeadwordDetector:
    """ONNX Runtime wrapper for a specialized 1-class stride-4 FPN headword detector."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        target_width: int = TARGET_WIDTH,
        pitch: float = PITCH,
        score_threshold: float = 0.45,
        nms_iou: float = 0.35,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.target_width = target_width
        self.pitch = pitch
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        chosen = list(providers) if providers is not None else ort.get_available_providers()
        self.session = ort.InferenceSession(str(self.model_path), providers=chosen)
        self.input_name = self.session.get_inputs()[0].name

    def detect(
        self,
        image: Image.Image | str | Path,
        *,
        order: str = "three-column",
    ) -> list[Detection]:
        """Run single-pass normalized inference and return ordered headword detections."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as handle:
                rgb_im = handle.convert("RGB")
        else:
            rgb_im = image if image.mode == "RGB" else image.convert("RGB")

        w_orig, h_orig = rgb_im.size
        scale = self.target_width / w_orig
        size_xy = (self.target_width, round(h_orig * scale))
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        rgb = cv2.resize(np.asarray(rgb_im), size_xy, interpolation=method)
        tensor = (rgb.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
        (raw_out,) = self.session.run(None, {self.input_name: tensor})

        dets = decode_predictions(
            raw_out,
            w_orig,
            h_orig,
            scale,
            score_threshold=self.score_threshold,
            nms_iou=self.nms_iou,
            pitch=self.pitch,
        )
        if order == "three-column":
            return order_three_column(dets, w_orig)
        if order == "ltr":
            return sorted(dets, key=lambda d: (round(d.box.y / max(1.0, 0.02 * w_orig)), d.box.x))
        if order == "rtl":
            return sorted(dets, key=lambda d: (-round(d.box.x / max(1.0, 0.04 * w_orig)), d.box.y))
        return dets
