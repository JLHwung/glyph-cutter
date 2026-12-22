"""Bootstrap Couvreur (1911) headword proposals and visual overlays for human verification.

Couvreur's dictionary body pages are 3-column movable-type spreads where every headword (字頭)
is ~2x larger than inline gloss Hanzi and Latin text, sitting either at the left edge of a
column (single or vertical stack of variants) or in a horizontal row of variants starting at
the left edge of a column. This module proposes initial boxes on training/validation pages
so they can be visually audited and corrected before training the neural detector.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _find_column_rules(ink: np.ndarray) -> list[int]:
    """Locate the two vertical column divider x-coordinates in a 3-column Couvreur page."""
    h, w = ink.shape
    band = ink[int(0.10 * h) : int(0.90 * h), :]
    col_density = band.mean(axis=0)
    # Divider 1 is near 0.35..0.41*w, divider 2 near 0.63..0.70*w.
    x1_lo, x1_hi = int(0.32 * w), int(0.43 * w)
    x2_lo, x2_hi = int(0.61 * w), int(0.72 * w)
    d1 = x1_lo + int(np.argmax(col_density[x1_lo:x1_hi]))
    d2 = x2_lo + int(np.argmax(col_density[x2_lo:x2_hi]))
    # Fallback if a page has very faint rules
    if col_density[d1] < 0.25:
        d1 = int(0.375 * w)
    if col_density[d2] < 0.25:
        d2 = int(0.665 * w)
    return [d1, d2]


def _erase_vertical_rules(ink: np.ndarray, rules: list[int]) -> np.ndarray:
    """Mask out vertical divider rules so they never bridge adjacent glyphs."""
    cleaned = ink.copy()
    w = ink.shape[1]
    pad = max(3, int(0.004 * w))
    for rx in rules:
        cleaned[:, max(0, rx - pad) : min(w, rx + pad + 1)] = 0
    return cleaned


def _merge_boxes(boxes: list[list[int]], max_w: int, max_h: int, gap_x: int, gap_y: int) -> list[list[int]]:
    """Iteratively merge nearby small components belonging to the same split-radical glyph."""
    active = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        active.sort(key=lambda b: (b[1], b[0]))
        used = [False] * len(active)
        merged: list[list[int]] = []
        for i, a in enumerate(active):
            if used[i]:
                continue
            x0, y0, x1, y1 = a
            used[i] = True
            for j in range(i + 1, len(active)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = active[j]
                if by0 > y1 + gap_y:
                    continue
                nx0, ny0 = min(x0, bx0), min(y0, by0)
                nx1, ny1 = max(x1, bx1), max(y1, by1)
                if (nx1 - nx0) > max_w or (ny1 - ny0) > max_h:
                    continue
                # Require overlap or small gap in both axes
                dx = max(0, max(x0, bx0) - min(x1, bx1))
                dy = max(0, max(y0, by0) - min(y1, by1))
                # Vertical overlap for left-right radicals, or horizontal overlap for top-bottom
                v_ov = min(y1, by1) - max(y0, by0)
                h_ov = min(x1, bx1) - max(x0, bx0)
                if (
                    (dx <= gap_x and v_ov > 0)
                    or (dy <= gap_y and h_ov > 0)
                    or (dx <= gap_x // 2 and dy <= gap_y // 2)
                ):
                    x0, y0, x1, y1 = nx0, ny0, nx1, ny1
                    used[j] = True
                    changed = True
            merged.append([x0, y0, x1, y1])
        active = merged
    return active


def propose_headwords(image: Image.Image) -> list[list[int]]:
    """Return [x0, y0, x1, y1] source-pixel headword proposals in reading order (col 0, 1, 2)."""
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    # Adaptive threshold handles yellowing and uneven scan illumination.
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    block = max(31, int(0.03 * w) | 1)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 18
    )
    ink = (thresh > 0).astype(np.uint8)

    rules = _find_column_rules(ink)
    ink = _erase_vertical_rules(ink, rules)

    # Approximate page margins and column spans.
    # Left margin of col 0 is around 0.08..0.14*w; col 1 starts right after rules[0]; col 2 after rules[1].
    y_top = int(0.068 * h)
    y_bot = int(0.955 * h)
    col_bounds = [
        (int(0.05 * w), rules[0]),
        (rules[0], rules[1]),
        (rules[1], int(0.95 * w)),
    ]

    # Distance transform measures half-stroke width; Couvreur headwords (~24pt) have ~10x more
    # thick-stroke area (dt > 0.00175*w) than 9pt Latin or inline small Hanzi.
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    thick = (dt > 0.00175 * w).astype(np.uint8)

    # Expected headword size relative to page width:
    # At w=1400, headwords are ~44..62 px square (0.031..0.046*w), inline Hanzi ~22..28 px (0.016..0.021*w).
    min_minor = int(0.011 * w)
    max_side = int(0.056 * w)
    max_merge_w = int(0.046 * w)
    max_merge_h = int(0.048 * w)
    gap_x = max(4, int(0.0080 * w))
    gap_y = max(3, int(0.0045 * w))
    min_cc = max(3, int(0.002 * w))

    all_heads: list[list[int]] = []
    for _col_idx, (cx0, cx1) in enumerate(col_bounds):
        sub = ink[y_top:y_bot, cx0:cx1]
        num, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        raw_boxes: list[list[int]] = []
        for k in range(1, num):
            x, y, bw, bh, area = stats[k]
            if area < min_cc * min_cc:
                continue
            if bw > int(0.060 * w) or bh > int(0.060 * w):
                continue
            bx0, by0 = cx0 + int(x), y_top + int(y)
            bx1, by1 = bx0 + int(bw), by0 + int(bh)
            raw_boxes.append([bx0, by0, bx1, by1])

        # Only keep CCs near thick-stroke pixels so thin Latin lines cannot self-merge.
        thick_sub = thick[y_top:y_bot, cx0:cx1]
        near_thick = cv2.dilate(thick_sub, np.ones((max(5, int(0.012 * w) | 1),) * 2, np.uint8))
        raw_boxes = [
            b for b in raw_boxes
            if near_thick[b[1] - y_top : b[3] - y_top, b[0] - cx0 : b[2] - cx0].any()
        ]

        merged = _merge_boxes(raw_boxes, max_merge_w, max_merge_h, gap_x, gap_y)

        # Filter to headword-sized candidates using size + thick-stroke density.
        large: list[list[int]] = []
        for x0, y0, x1, y1 in merged:
            bw, bh = x1 - x0, y1 - y0
            # Headwords are ~0.032..0.046*w tall (narrow 阝 is ~0.015*w wide but still ~0.036*w tall).
            # Requiring bh >= 0.024*w eliminates bold Latin words like "Tch", "K'ou", "Foss" (~0.014*w tall).
            if bh < int(0.024 * w) or bw < min_minor:
                continue
            if bw > max_side or bh > max_side:
                continue
            patch = ink[y0:y1, x0:x1]
            fill = float(patch.mean())
            if fill < 0.14 or fill > 0.75:
                continue
            thick_ratio = float(thick[y0:y1, x0:x1].mean())
            if thick_ratio < 0.005:
                continue
            # Reject 2-line body-text merges: two lines of Latin/inline Hanzi have a clean
            # horizontal gap across the middle of the box and much lower thick-stroke density.
            mid_rows = patch[int(0.25 * bh) : int(0.75 * bh), :].sum(axis=1)
            has_h_split = int((mid_rows == 0).sum()) >= max(2, int(0.06 * bh))
            if has_h_split and thick_ratio < 0.025:
                continue
            aspect = bw / max(bh, 1)
            if aspect < 0.28 or aspect > 1.85:
                continue
            large.append([x0, y0, x1, y1])

        if not large:
            continue

        col_w = cx1 - cx0
        left_cands = [b[0] for b in large if b[0] < cx0 + 0.35 * col_w]
        if not left_cands:
            continue
        left_edge = float(np.percentile(left_cands, 15))
        left_tol = int(0.030 * w)

        # Seed with column-left headwords, then chain horizontally adjacent headwords (variant rows).
        selected_idx: set[int] = set()
        for idx, b in enumerate(large):
            if abs(b[0] - left_edge) <= left_tol:
                selected_idx.add(idx)

        chain_changed = True
        max_h_gap = int(0.032 * w)
        while chain_changed:
            chain_changed = False
            for idx, b in enumerate(large):
                if idx in selected_idx:
                    continue
                bx0, by0, bx1, by1 = b
                bcy = 0.5 * (by0 + by1)
                for s_idx in list(selected_idx):
                    _sx0, sy0, sx1, sy1 = large[s_idx]
                    scy = 0.5 * (sy0 + sy1)
                    if abs(bcy - scy) <= int(0.018 * w) and 0 <= bx0 - sx1 <= max_h_gap:
                        selected_idx.add(idx)
                        chain_changed = True
                        break

        col_heads = [large[i] for i in selected_idx]
        # Sort top-to-bottom (grouping horizontal rows by y-band), then left-to-right.
        row_tol = int(0.020 * w)
        col_heads.sort(key=lambda b: (b[1], b[0]))
        ordered: list[list[int]] = []
        row_buf: list[list[int]] = []
        for b in col_heads:
            if not row_buf:
                row_buf = [b]
            elif abs(b[1] - row_buf[0][1]) <= row_tol:
                row_buf.append(b)
            else:
                ordered.extend(sorted(row_buf, key=lambda r: r[0]))
                row_buf = [b]
        if row_buf:
            ordered.extend(sorted(row_buf, key=lambda r: r[0]))
        all_heads.extend(ordered)

    return all_heads


def draw_overlay(image: Image.Image, boxes: list[list[int]], color: str = "#00c853") -> Image.Image:
    """Draw numbered bounding boxes on a copy of the page for visual inspection."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        draw.text((x0 + 2, max(0, y0 - 14)), str(i), fill="#d50000")
    return out
