"""Tests for the specialized 1-class stride-4 FPN headword detector."""

from __future__ import annotations

import numpy as np

from glyph_cutter.headwords import PITCH, STRIDE, decode_predictions, order_three_column
from glyph_cutter.schema import Box, Detection


def test_decode_predictions_recovers_box_and_suppresses_duplicates() -> None:
    out = np.full((5, 32, 32), -10.0, dtype=np.float32)
    # Two adjacent cells proposing the same headword box near (x=10, y=12) at stride=4
    out[:, 12, 10] = [6.0, 0.0, 0.0, 1.0, 1.0]
    out[:, 12, 11] = [4.0, -0.8, 0.0, 1.0, 1.0]
    # Softplus-like positive widths already applied by the exported ONNX model
    dets = decode_predictions(out, page_width=2048, page_height=2048, scale=0.5, score_threshold=0.45)
    assert len(dets) == 1
    b = dets[0].box
    expected_center_x = (10 + 0.5) * STRIDE / 0.5
    expected_size = PITCH / 0.5
    assert abs((b.x + b.w / 2) - expected_center_x) <= 2.0
    assert abs(b.w - expected_size) <= 2.0
    assert abs(b.h - expected_size) <= 2.0
    assert dets[0].score > 0.9


def test_order_three_column_groups_columns_and_horizontal_variant_rows() -> None:
    # Page width = 1000 -> col 0 (<375), col 1 (375..665), col 2 (>=665)
    dets = [
        Detection(Box(700, 100, 40, 40), 0.9),  # col 2
        Detection(Box(160, 205, 40, 40), 0.9),  # col 0 row 2 right variant
        Detection(Box(100, 200, 40, 40), 0.9),  # col 0 row 2 left headword
        Detection(Box(420, 120, 40, 40), 0.9),  # col 1
        Detection(Box(100, 80, 40, 40), 0.9),   # col 0 row 1
    ]
    ordered = order_three_column(dets, page_width=1000)
    xs = [int(d.box.x) for d in ordered]
    assert xs == [100, 100, 160, 420, 700]
