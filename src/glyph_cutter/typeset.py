"""Cut movable-type pages from line boxes with no transcription.

A line box is all this needs. The ink inside each vertical or horizontal strip is projected
onto the reading axis and split at the gaps between characters; double-column inline
annotations (割註 / warichū) are recognised from their pixel geometry alone and cut
right-to-left, top-to-bottom. No character model, detector or recogniser is involved.

The input `Line` records carry a box, reading direction and optional text. When the text is
present its length estimates the character pitch; without it the line's cross size is used.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np
from PIL import Image

from .schema import Box, Line


@dataclass(frozen=True, slots=True)
class _WarichuRow:
    s: int
    e: int
    split_x: int
    ix1: int
    ix2: int


@dataclass(frozen=True, slots=True)
class _Block:
    kind: str
    s: int
    e: int
    rows: tuple[_WarichuRow, ...] = ()


def _strip_bounds(gray: np.ndarray, line: Line, pad: int) -> tuple[int, int, int, int] | None:
    """The line box padded by `pad`, intersected with the image; None if it lies outside."""
    if line.box is None:
        return None
    ih, iw = gray.shape[:2]
    x1 = max(0, round(line.box.x) - pad)
    y1 = max(0, round(line.box.y) - pad)
    x2 = min(iw, round(line.box.x2) + pad)
    y2 = min(ih, round(line.box.y2) + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _find_dominant_column_window(
    col_proj: np.ndarray,
    win: int,
    margin: int,
    min_width: int,
) -> tuple[int, int]:
    w = len(col_proj)
    cs = np.concatenate(([0.0], np.cumsum(col_proj)))
    win_sums = cs[win:] - cs[:-win]
    max_sum = float(win_sums.max())
    if max_sum <= 0.0:
        return 0, w
    center = 0.5 * (w - win)
    best_xs = np.flatnonzero(win_sums >= max_sum - 1e-6)
    best_x = int(min(best_xs, key=lambda idx: abs(idx - center)))

    left_lo = max(0, best_x - margin)
    left_hi = min(w, best_x + 4)
    left_slice = col_proj[left_lo:left_hi]
    cx1 = left_lo + int(len(left_slice) - 1 - np.argmin(left_slice[::-1]))

    right_lo = max(0, best_x + win - 4)
    right_hi = min(w, best_x + win + margin)
    right_slice = col_proj[right_lo:right_hi]
    cx2 = right_lo + int(np.argmin(right_slice)) + 1

    if cx2 - cx1 < min_width:
        return 0, w
    return cx1, min(w, cx2)


def _has_warichu_block(sub: np.ndarray, pitch: float) -> bool:
    if sub.shape[1] < 24 or pitch < 24.0:
        return False
    runs = _extract_1d_runs(sub.sum(axis=1))
    if not runs:
        return False
    blocks = _detect_vertical_warichu_blocks(sub, runs, pitch)
    total_h = sum(b.e - b.s for b in blocks)
    if total_h <= 0:
        return False
    warichu_h = sum(b.e - b.s for b in blocks if b.kind == "warichu")
    return warichu_h >= 0.35 * total_h


def _split_wide_horizontal_pair(sub: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """If a vertical segment is a wide horizontal rectangle containing two side-by-side characters
    (e.g. an unsplit warichū row or adjacent sub-column pair), return `((rx1, rx2), (lx1, lx2))`
    column ranges in reading order (right half, then left half).
    """
    ys_nz = np.flatnonzero(sub.any(axis=1))
    xs_nz = np.flatnonzero(sub.any(axis=0))
    if ys_nz.size == 0 or xs_nz.size == 0:
        return None
    iy1, iy2 = int(ys_nz[0]), int(ys_nz[-1]) + 1
    ix1, ix2 = int(xs_nz[0]), int(xs_nz[-1]) + 1
    ink_h = iy2 - iy1
    ink_w = ix2 - ix1
    if ink_h < 14 or ink_w < 34 or ink_w < 1.38 * ink_h:
        return None

    patch = sub[iy1:iy2, ix1:ix2]
    hproj = patch.sum(axis=0)
    lo = max(4, round(0.25 * ink_w))
    hi = min(ink_w - 4, round(0.75 * ink_w))
    if hi <= lo:
        return None
    split_x = lo + int(np.argmin(hproj[lo:hi]))
    max_gutter_ink = 1 if ink_h >= 24 else 0
    if int(hproj[split_x]) > max_gutter_ink:
        return None

    left = patch[:, :split_x]
    right = patch[:, split_x + 1 :]
    l_xs = np.flatnonzero(left.any(axis=0))
    r_xs = np.flatnonzero(right.any(axis=0))
    l_ys = np.flatnonzero(left.any(axis=1))
    r_ys = np.flatnonzero(right.any(axis=1))
    if l_xs.size == 0 or r_xs.size == 0 or l_ys.size == 0 or r_ys.size == 0:
        return None

    w_left = int(l_xs[-1]) - int(l_xs[0]) + 1
    w_right = int(r_xs[-1]) - int(r_xs[0]) + 1
    h_left = int(l_ys[-1]) - int(l_ys[0]) + 1
    h_right = int(r_ys[-1]) - int(r_ys[0]) + 1
    min_half_w = max(7, round(0.28 * ink_h))
    min_half_h = max(8, round(0.35 * ink_h))
    if w_left < min_half_w or w_right < min_half_w:
        return None
    if h_left < min_half_h or h_right < min_half_h:
        return None
    if min(w_left, w_right) / max(w_left, w_right) < 0.25:
        return None

    total_ink = int(patch.sum())
    if total_ink <= 0 or min(int(left.sum()), int(right.sum())) < 0.12 * total_ink:
        return None

    rx1 = ix1 + split_x + 1 + int(r_xs[0])
    rx2 = ix1 + split_x + 1 + int(r_xs[-1]) + 1
    lx1 = ix1 + int(l_xs[0])
    lx2 = ix1 + int(l_xs[-1]) + 1
    return (rx1, rx2), (lx1, lx2)


def _trim_wide_vertical_strip(
    mask: np.ndarray,
    est_pitch: float,
    n_chars: int,
) -> tuple[int, int]:
    """Crop a vertical strip that is much wider than `est_pitch` to its dominant character column.

    NDL OCR-Lite occasionally emits vertical line boxes that include adjacent ruby or neighboring
    columns (2x+ the character pitch). Cropping to the highest-ink window snapped to the flanking
    inter-column valleys prevents neighbor ink from filling inter-character gaps or inflating pitch.
    When the strip's main ink cluster already forms a double-column warichū block (where `n_chars`
    counts two half-glyphs per row and shrinks `est_pitch`), keep both sub-columns intact.
    """
    w = mask.shape[1]
    if w <= max(16, round(est_pitch * 1.65)):
        return 0, w

    # Preserve warichū columns whose text-derived pitch underestimates main-column width.
    eb1, eb2 = _trim_edge_bleed(mask, est_pitch)
    eb_w = eb2 - eb1
    if 24 <= eb_w <= max(120, round(est_pitch * 4.5)) and _has_warichu_block(
        mask[:, eb1:eb2], min(float(eb_w), max(32.0, est_pitch * 2.1))
    ):
        return eb1, eb2

    col_proj = mask.sum(axis=0).astype(np.float64)
    win = max(12, min(w, round(est_pitch * 1.15)))
    margin = max(4, round(est_pitch * 0.25))
    cx1, cx2 = _find_dominant_column_window(col_proj, win, margin, max(8, round(est_pitch * 0.5)))

    # If the narrow window only accounts for roughly half the characters, check whether a
    # warichū-width window retains a valid double-column warichū block (e.g. warichū + bleed).
    if cx1 > 0 or cx2 < w:
        v_runs = _extract_1d_runs(mask[:, cx1:cx2].sum(axis=1))
        if 2 <= len(v_runs) <= 0.65 * n_chars:
            win2 = max(win, min(w, round(est_pitch * 2.3)))
            if win2 > win:
                wx1, wx2 = _find_dominant_column_window(
                    col_proj, win2, max(margin, round(est_pitch * 0.35)), max(24, round(est_pitch * 1.2))
                )
                if _has_warichu_block(mask[:, wx1:wx2], float(wx2 - wx1)):
                    return wx1, wx2

    return cx1, cx2


def _line_pitch(
    line: Line,
    span_len: int,
    mask: np.ndarray,
    line_cross: float,
    *,
    was_wide_trimmed: bool = False,
) -> float:
    """Return the character pitch used for segmentation and warichū detection.

    On vertical lines the text count includes warichū half-glyphs as full cells, which can shrink
    the text-derived pitch below the main column pitch. The main-column estimate (at least the
    trimmed horizontal ink extent) is used there so a main glyph is not split in two. When a wide
    strip was trimmed, use the median per-run horizontal ink width so skewed columns do not inflate
    pitch while preserving wider cleaned columns and warichū widths.
    """
    n_chars = len(line.text.strip())
    est_pitch = (span_len / n_chars) if n_chars >= 2 else line_cross
    pitch = max(12.0, min(line_cross * 1.35, est_pitch))
    if not line.vertical:
        return pitch
    if was_wide_trimmed and n_chars >= 8:
        v_runs = _extract_1d_runs(mask.sum(axis=1))
        run_widths = [
            int(xs[-1]) - int(xs[0]) + 1
            for s, e in v_runs
            if (xs := np.flatnonzero(mask[s:e, :].any(axis=0))).size > 0
        ]
        if len(run_widths) >= 2:
            cross_est = float(median(run_widths))
            return max(12.0, min(line_cross * 1.35, max(est_pitch, cross_est)))
        return max(12.0, est_pitch)
    ix1, ix2 = _trim_edge_bleed(mask, pitch)
    cross_est = float(ix2 - ix1)
    return max(12.0, min(line_cross * 1.35, max(est_pitch, cross_est)))


def _extract_1d_runs(proj: np.ndarray) -> list[list[int]]:
    runs: list[list[int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(proj):
        if val > 0 and not in_run:
            start = idx
            in_run = True
        elif val == 0 and in_run:
            runs.append([start, idx])
            in_run = False
    if in_run:
        runs.append([start, len(proj)])
    return runs


def _merge_and_split_runs(
    runs: list[list[int]],
    proj: np.ndarray,
    pitch: float,
    *,
    merge_span_ratio: float = 0.92,
    merge_gap_ratio: float = 0.28,
    split_ratio: float = 1.55,
) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged: list[list[int]] = [list(runs[0])]
    for s, e in runs[1:]:
        prev_s, prev_e = merged[-1]
        if (e - prev_s) <= merge_span_ratio * pitch and (s - prev_e) <= max(4.0, merge_gap_ratio * pitch):
            merged[-1][1] = e
        else:
            merged.append([s, e])

    segments: list[tuple[int, int]] = []
    for s, e in merged:
        length = e - s
        if length >= split_ratio * pitch:
            k = max(2, round(length / pitch))
            cuts = [s]
            for i in range(1, k):
                target = s + (length * i) / k
                lo = max(cuts[-1] + 4, round(target - 0.3 * (length / k)))
                hi = min(e - 4, round(target + 0.3 * (length / k)))
                if hi > lo:
                    cuts.append(lo + int(np.argmin(proj[lo:hi])))
            cuts.append(e)
            for a, b in itertools.pairwise(cuts):
                if b > a:
                    segments.append((a, b))
        else:
            segments.append((s, e))
    return segments


def _trim_edge_bleed(sub: np.ndarray, pitch: float) -> tuple[int, int]:
    """Return `(ix1, ix2)` of the main column ink cluster inside `sub`, stripping neighbor-column bleed.

    Wide line strips on skewed pages occasionally include a narrow sliver of an adjacent vertical
    column separated by a wide inter-column white gap (`> 0.30 * pitch`). Grouping horizontal ink
    runs by gaps `<= 0.30 * pitch` and selecting the cluster with the largest ink mass isolates
    the target column while keeping double-column warichū halves together (whose central gutter
    is typically `<= 0.22 * pitch`).
    """
    hproj = sub.sum(axis=0)
    c_runs = _extract_1d_runs(hproj)
    if not c_runs:
        return 0, 0
    if len(c_runs) == 1:
        return c_runs[0][0], c_runs[0][1]
    gap_thresh = max(10.0, 0.30 * pitch)
    clusters: list[tuple[int, int, int]] = []  # (start, end, ink_mass)
    cur_s, cur_e = c_runs[0]
    cur_mass = int(hproj[cur_s:cur_e].sum())
    for s, e in c_runs[1:]:
        if (s - cur_e) > gap_thresh:
            clusters.append((cur_s, cur_e, cur_mass))
            cur_s, cur_e = s, e
            cur_mass = int(hproj[s:e].sum())
        else:
            cur_e = e
            cur_mass += int(hproj[s:e].sum())
    clusters.append((cur_s, cur_e, cur_mass))
    best = max(clusters, key=lambda c: c[2])
    return best[0], best[1]


def _is_vertical_paren_arch(band: np.ndarray, *, top: bool) -> bool:
    """Return True if `band` has the continuous curved arch geometry of `︵` (top) or `︶` (bottom)."""
    bh, bw = band.shape[:2]
    if bh < 4 or bw < 12:
        return False
    col_cov = float((band.sum(axis=0) > 0).mean())
    if col_cov < 0.75:
        return False
    third = max(1, bw // 3)
    ys = np.arange(bh, dtype=np.float32)[:, None]

    def _mean_y(sl: np.ndarray) -> float | None:
        tot = int(sl.sum())
        if tot == 0:
            return None
        return float((sl * ys).sum() / tot)

    ly = _mean_y(band[:, :third])
    cy = _mean_y(band[:, third : bw - third])
    ry = _mean_y(band[:, bw - third :])
    if ly is None or cy is None or ry is None:
        return False
    # `︵` curves downward at the outer thirds (center higher than both ends);
    # `︶` curves upward at the outer thirds (center lower than both ends).
    if top:
        return (min(ly, ry) - cy) >= 1.2
    return (cy - max(ly, ry)) >= 1.2


def _peel_vertical_paren_arc(sub: np.ndarray, pitch: float) -> tuple[int, int]:
    """Detect a curved vertical parenthesis arc (`︵` at top or `︶` at bottom) touching a warichū row.

    Returns `(trim_top, trim_bot)` row offsets to peel off before checking for a central vertical gutter.
    """
    h, w = sub.shape[:2]
    if h < 0.65 * pitch or w < 0.70 * pitch:
        return 0, 0
    max_trim = min(h // 2, round(0.42 * pitch))
    trim_top = 0
    trim_bot = 0
    # Check if peeling a thin top band (︵) exposes a clean central vertical zero-ink gutter.
    ix1, ix2 = _trim_edge_bleed(sub, pitch)
    ink_w = ix2 - ix1
    if ink_w < 0.70 * pitch:
        return 0, 0
    lo = ix1 + max(4, round(0.30 * ink_w))
    hi = ix1 + min(ink_w - 4, round(0.70 * ink_w))
    if hi <= lo:
        return 0, 0
    full_min = int(sub.sum(axis=0)[lo:hi].min())
    if full_min > 0:
        vproj = sub[:, ix1:ix2].sum(axis=1)
        for t in range(4, max_trim + 1):
            if int(sub[t:, :].sum(axis=0)[lo:hi].min()) == 0:
                # Advance t to the local ink-projection valley so the full curved ︵ arch is peeled cleanly.
                valley_hi = min(max_trim, t + 14)
                if valley_hi > t:
                    t = t + int(np.argmin(vproj[t : valley_hi + 1]))
                top_band = sub[:t, ix1:ix2]
                if (
                    top_band.mean() < 0.48
                    and t <= 0.40 * pitch
                    and _is_vertical_paren_arch(top_band, top=True)
                ):
                    trim_top = t
                break
        if trim_top == 0:
            for b in range(4, max_trim + 1):
                if int(sub[: h - b, :].sum(axis=0)[lo:hi].min()) == 0:
                    valley_hi = min(max_trim, b + 14)
                    if valley_hi > b:
                        rev_slice = vproj[h - valley_hi : h - b + 1][::-1]
                        b = b + int(np.argmin(rev_slice))
                    bot_band = sub[h - b :, ix1:ix2]
                    if (
                        bot_band.mean() < 0.48
                        and b <= 0.40 * pitch
                        and _is_vertical_paren_arch(bot_band, top=False)
                    ):
                        trim_bot = b
                    break
    return trim_top, trim_bot


def _has_split_evidence(proj: np.ndarray, segments: list[tuple[int, int]]) -> bool:
    """Whether a sub-column has an ink gap or a marked valley between two stacked glyphs."""
    for (a1, b1), (a2, b2) in itertools.pairwise(segments):
        if a2 > b1:
            return True
        boundary = min(b1, len(proj) - 1)
        valley = float(proj[boundary])
        left_peak = float(proj[a1 : b1 + 1].max()) if b1 >= a1 else 0.0
        right_peak = float(proj[a2 : b2 + 1].max()) if b2 >= a2 else 0.0
        if min(left_peak, right_peak) > 0 and valley <= 0.60 * min(left_peak, right_peak):
            return True
    return False


def _find_warichu_split_x(sub: np.ndarray, pitch: float) -> tuple[int, bool, int, int] | None:
    """Detect a vertical double-column warichū slice purely from pixels.

    Returns `(split_x, is_strong, ix1, ix2)` where `split_x` is the column index of the central
    vertical gutter inside `sub`, `is_strong` is True when both halves contain >= 2 vertically
    stacked small glyphs (unambiguously warichū) vs a single short-wide candidate row, and
    `(ix1, ix2)` are the bleed-trimmed horizontal bounds of the warichū column.
    """
    h, w = sub.shape[:2]
    if h < 12 or w < 24:
        return None
    ix1, ix2 = _trim_edge_bleed(sub, pitch)
    ink_w = ix2 - ix1
    if ink_w < 0.70 * pitch or ink_w > 1.60 * pitch:
        return None

    lo = ix1 + max(4, round(0.30 * ink_w))
    hi = ix1 + min(ink_w - 4, round(0.70 * ink_w))
    if hi <= lo:
        return None
    hproj = sub.sum(axis=0)
    split_x = lo + int(np.argmin(hproj[lo:hi]))
    # Require a clean vertical gutter (0 ink pixels, or <= 1px noise on taller multi-row blocks).
    if int(hproj[split_x]) > (1 if h >= 0.9 * pitch else 0):
        return None

    left = sub[:, ix1:split_x]
    right = sub[:, split_x + 1 : ix2]
    l_xs = np.flatnonzero(left.any(axis=0))
    r_xs = np.flatnonzero(right.any(axis=0))
    if l_xs.size == 0 or r_xs.size == 0:
        return None
    w_left = int(l_xs[-1]) - int(l_xs[0]) + 1
    w_right = int(r_xs[-1]) - int(r_xs[0]) + 1
    if w_left < 0.22 * pitch or w_right < 0.22 * pitch:
        return None
    if min(w_left, w_right) / max(w_left, w_right) < 0.42:
        return None

    # Case A: Merged multi-row warichū block with >= 2 stacked half-size glyphs in BOTH left
    # and right sub-columns; never triggers on a single left-right kanji like 海/距/橋.
    # A block taller than one kanji is strong evidence. Between 0.95 and 1.25 pitch a single
    # kanji is ambiguous, so require an ink gap or marked valley in both sub-columns before
    # treating two touching rows as warichū.
    if h >= 0.95 * pitch:
        half_pitch = max(10.0, 0.52 * pitch)
        l_proj = left.sum(axis=1)
        r_proj = right.sum(axis=1)
        l_runs = _merge_and_split_runs(_extract_1d_runs(l_proj), l_proj, half_pitch, split_ratio=1.65)
        r_runs = _merge_and_split_runs(_extract_1d_runs(r_proj), r_proj, half_pitch, split_ratio=1.65)
        if len(l_runs) >= 2 and len(r_runs) >= 2:
            l_med = median([b - a for a, b in l_runs])
            r_med = median([b - a for a, b in r_runs])
            if (
                0.25 * pitch <= l_med <= 0.75 * pitch
                and 0.25 * pitch <= r_med <= 0.75 * pitch
                and (
                    h >= 1.25 * pitch
                    or (_has_split_evidence(l_proj, l_runs) and _has_split_evidence(r_proj, r_runs))
                )
            ):
                return split_x, True, ix1, ix2

    # Case B: Single short-wide warichū row (e.g. 加於, 倍保, ら和, ん地, かな): half-size glyph height
    # (0.36..0.68 * pitch, rejecting thin radicals like 艹/丷 or full kanji like 往), with two roughly
    # square halves separated by a central vertical gutter.
    l_ys = np.flatnonzero(left.any(axis=1))
    r_ys = np.flatnonzero(right.any(axis=1))
    h_left = int(l_ys[-1]) - int(l_ys[0]) + 1 if l_ys.size else 0
    h_right = int(r_ys[-1]) - int(r_ys[0]) + 1 if r_ys.size else 0
    if (
        0.36 * pitch <= h <= 0.68 * pitch
        and min(h_left, h_right) >= 0.22 * pitch
        and max(h_left, h_right) >= 0.34 * pitch
        and ink_w >= 1.25 * h
        and 0.45 <= (w_left / max(1, h)) <= 1.85
        and 0.45 <= (w_right / max(1, h)) <= 1.85
    ):
        return split_x, False, ix1, ix2
    return None


def _detect_vertical_warichu_blocks(
    mask: np.ndarray,
    raw_runs: list[list[int]],
    pitch: float,
) -> list[_Block]:
    """Classify vertical 1D ink runs into normal runs and warichū blocks with per-row gutters."""
    run_info: list[tuple[int, int, tuple[int, bool, int, int] | None]] = []
    for s, e in raw_runs:
        sub = mask[s:e, :]
        winfo = _find_warichu_split_x(sub, pitch)
        if winfo is None:
            # Check if a touching vertical parenthesis arc (︵ or ︶) bridged across the central gutter.
            tt, tb = _peel_vertical_paren_arc(sub, pitch)
            if tt > 0 or tb > 0:
                inner_w = _find_warichu_split_x(mask[s + tt : e - tb, :], pitch)
                if inner_w is not None:
                    if tt > 0:
                        run_info.append((s, s + tt, None))
                    run_info.append((s + tt, e - tb, inner_w))
                    if tb > 0:
                        run_info.append((e - tb, e, None))
                    continue
        run_info.append((s, e, winfo))

    # Group contiguous warichū runs (a strong multi-row block, or >= 2 horizontally-aligned short rows).
    blocks: list[_Block] = []
    i = 0
    while i < len(run_info):
        s, e, winfo = run_info[i]
        if winfo is not None:
            rows = [_WarichuRow(s, e, winfo[0], winfo[2], winfo[3])]
            splits = [winfo[0]]
            has_strong = winfo[1]
            prev_e = e
            j = i + 1
            while (
                j < len(run_info)
                and run_info[j][2] is not None
                and (run_info[j][0] - prev_e) <= 0.60 * pitch
                and abs(run_info[j][2][0] - median(splits)) <= 0.22 * pitch
            ):
                ws, we, wrow = run_info[j]
                assert wrow is not None
                rows.append(_WarichuRow(ws, we, wrow[0], wrow[2], wrow[3]))
                splits.append(wrow[0])
                has_strong = has_strong or wrow[1]
                prev_e = we
                j += 1
            if (has_strong or (j - i) >= 2) and (prev_e - s) >= 0.95 * pitch:
                blocks.append(_Block("warichu", s, prev_e, tuple(rows)))
                i = j
                continue
        blocks.append(_Block("normal", s, e))
        i += 1
    return blocks


def _cut_warichu_subcolumn(
    sub_mask: np.ndarray,
    *,
    x_origin: int,
    y_origin: int,
    half_pitch: float,
    iw: int,
    ih: int,
    pad: int,
) -> list[Box]:
    vproj = sub_mask.sum(axis=1)
    segs = _merge_and_split_runs(
        _extract_1d_runs(vproj),
        vproj,
        half_pitch,
        merge_span_ratio=1.05,
        merge_gap_ratio=0.32,
        split_ratio=1.60,
    )
    boxes: list[Box] = []
    for s, e in segs:
        patch = sub_mask[s:e, :]
        if not patch.any():
            continue
        ys_nz = np.flatnonzero(patch.any(axis=1))
        xs_nz = np.flatnonzero(patch.any(axis=0))
        if ys_nz.size == 0 or xs_nz.size == 0:
            continue
        bx1 = max(0, x_origin + int(xs_nz[0]) - pad)
        by1 = max(0, y_origin + s + int(ys_nz[0]) - pad)
        bx2 = min(iw, x_origin + int(xs_nz[-1]) + 1 + pad)
        by2 = min(ih, y_origin + s + int(ys_nz[-1]) + 1 + pad)
        bw, bh = bx2 - bx1, by2 - by1
        if max(bw, bh) >= 6 and min(bw, bh) >= 3:
            boxes.append(Box(float(bx1), float(by1), float(bw), float(bh)))
    return boxes


def cut_line_characters(
    gray: np.ndarray,
    line: Line,
    *,
    pad: int = 2,
) -> list[Box]:
    """Segment every character inside a movable-type `Line` strip via 1D ink projection.

    Automatically detects and splits double-column inline annotations (割註 / warichū) purely
    from pixel geometry (right sub-column top-to-bottom, then left sub-column top-to-bottom).
    There are no area or aspect-ratio drop gates; the only size floor is a 3 px dust filter on
    the padded box, so thin strokes and narrow kana survive under the default `pad=2`.
    """
    bounds = _strip_bounds(gray, line, pad)
    if bounds is None:
        return []
    x1, y1, x2, y2 = bounds
    ih, iw = gray.shape[:2]
    strip = gray[y1:y2, x1:x2]
    if strip.size == 0:
        return []

    bg = float(np.percentile(strip, 85))
    thresh = max(30.0, bg - 40.0)
    mask = strip < thresh
    if not mask.any():
        return []

    assert line.box is not None
    was_wide_trimmed = False
    if line.vertical:
        n_chars = len(line.text.strip())
        if n_chars >= 8:
            est_pitch = mask.shape[0] / n_chars
            cx1, cx2 = _trim_wide_vertical_strip(mask, est_pitch, n_chars)
            if cx1 > 0 or cx2 < mask.shape[1]:
                mask = mask[:, cx1:cx2]
                x1 += cx1
                was_wide_trimmed = True
                if not mask.any():
                    return []

    proj = mask.sum(axis=1) if line.vertical else mask.sum(axis=0)
    span_len = len(proj)
    line_cross = max(
        1.0,
        (float(mask.shape[1]) if was_wide_trimmed else line.box.w) if line.vertical else line.box.h,
    )
    pitch = _line_pitch(line, span_len, mask, line_cross, was_wide_trimmed=was_wide_trimmed)

    raw_runs = _extract_1d_runs(proj)
    if not raw_runs:
        return []

    # For vertical lines, detect warichū (double-column inline annotation) runs before normal merging,
    # so short warichū rows (加於 + 倍保, ら和 + ん地 + かな) are cut into right/left sub-columns
    # instead of merged into a single wide box.
    if line.vertical:
        blocks = _detect_vertical_warichu_blocks(mask, raw_runs, pitch)
        boxes: list[Box] = []
        normal_buf: list[list[int]] = []

        def _flush_normal() -> None:
            if not normal_buf:
                return
            segs = _merge_and_split_runs(normal_buf, proj, pitch)
            normal_buf.clear()
            for s, e in segs:
                sub = mask[s:e, :]
                if not sub.any():
                    continue
                ys_nz = np.flatnonzero(sub.any(axis=1))
                xs_nz = np.flatnonzero(sub.any(axis=0))
                if ys_nz.size == 0 or xs_nz.size == 0:
                    continue
                cross_span = int(xs_nz[-1]) - int(xs_nz[0]) + 1
                if cross_span > 1.35 * pitch:
                    col_mask = sub.any(axis=0)
                    center = sub.shape[1] / 2.0
                    c_runs = _extract_1d_runs(col_mask.astype(np.uint8))
                    if len(c_runs) > 1:
                        anchor = min(c_runs, key=lambda r: abs((r[0] + r[1] - 1) / 2.0 - center))
                        ac = (anchor[0] + anchor[1] - 1) / 2.0
                        kept_runs = [r for r in c_runs if abs((r[0] + r[1] - 1) / 2.0 - ac) <= 0.65 * pitch]
                        if kept_runs:
                            xs_nz = np.array([kept_runs[0][0], kept_runs[-1][1] - 1])
                sub_crop = sub[:, int(xs_nz[0]) : int(xs_nz[-1]) + 1]
                pair = _split_wide_horizontal_pair(sub_crop)
                if pair is not None:
                    x_off = int(xs_nz[0])
                    for hx1, hx2 in pair:
                        hpatch = sub_crop[:, hx1:hx2]
                        hys = np.flatnonzero(hpatch.any(axis=1))
                        if hys.size == 0:
                            continue
                        bx1 = max(0, x1 + x_off + hx1 - pad)
                        by1 = max(0, y1 + s + int(hys[0]) - pad)
                        bx2 = min(iw, x1 + x_off + hx2 + pad)
                        by2 = min(ih, y1 + s + int(hys[-1]) + 1 + pad)
                        bw, bh = bx2 - bx1, by2 - by1
                        if max(bw, bh) >= 6 and min(bw, bh) >= 3:
                            boxes.append(Box(float(bx1), float(by1), float(bw), float(bh)))
                    continue
                bx1 = max(0, x1 + int(xs_nz[0]) - pad)
                by1 = max(0, y1 + s + int(ys_nz[0]) - pad)
                bx2 = min(iw, x1 + int(xs_nz[-1]) + 1 + pad)
                by2 = min(ih, y1 + s + int(ys_nz[-1]) + 1 + pad)
                bw, bh = bx2 - bx1, by2 - by1
                if max(bw, bh) >= 6 and min(bw, bh) >= 3:
                    boxes.append(Box(float(bx1), float(by1), float(bw), float(bh)))

        half_pitch = max(10.0, 0.55 * pitch)
        for block in blocks:
            if block.kind == "normal":
                normal_buf.append([block.s, block.e])
                continue
            _flush_normal()
            # Reading order: right sub-column top-to-bottom, then left sub-column top-to-bottom.
            # Each row keeps its own gutter; a median split can cross a glyph when rows skew.
            right_boxes: list[Box] = []
            left_boxes: list[Box] = []
            for row in block.rows:
                right_boxes.extend(
                    _cut_warichu_subcolumn(
                        mask[row.s : row.e, row.split_x + 1 : row.ix2],
                        x_origin=x1 + row.split_x + 1,
                        y_origin=y1 + row.s,
                        half_pitch=half_pitch,
                        iw=iw,
                        ih=ih,
                        pad=pad,
                    )
                )
                left_boxes.extend(
                    _cut_warichu_subcolumn(
                        mask[row.s : row.e, row.ix1 : row.split_x],
                        x_origin=x1 + row.ix1,
                        y_origin=y1 + row.s,
                        half_pitch=half_pitch,
                        iw=iw,
                        ih=ih,
                        pad=pad,
                    )
                )
            boxes.extend(right_boxes)
            boxes.extend(left_boxes)
        _flush_normal()
        return boxes

    segments = _merge_and_split_runs(raw_runs, proj, pitch)
    boxes = []
    for s, e in segments:
        sub = mask[:, s:e]
        if not sub.any():
            continue
        ys_nz = np.flatnonzero(sub.any(axis=1))
        xs_nz = np.flatnonzero(sub.any(axis=0))
        if ys_nz.size == 0 or xs_nz.size == 0:
            continue
        bx1 = max(0, x1 + s + int(xs_nz[0]) - pad)
        by1 = max(0, y1 + int(ys_nz[0]) - pad)
        bx2 = min(iw, x1 + s + int(xs_nz[-1]) + 1 + pad)
        by2 = min(ih, y1 + int(ys_nz[-1]) + 1 + pad)
        bw, bh = bx2 - bx1, by2 - by1
        if max(bw, bh) >= 6 and min(bw, bh) >= 3:
            boxes.append(Box(float(bx1), float(by1), float(bw), float(bh)))
    return boxes


def _box_iou_and_overlap(a: Box, b: Box) -> tuple[float, float]:
    shared = a.intersection(b)
    if shared <= 0:
        return 0.0, 0.0
    area_a = max(1.0, a.area)
    area_b = max(1.0, b.area)
    return shared / max(1.0, area_a + area_b - shared), shared / min(area_a, area_b)


@dataclass(frozen=True, slots=True)
class WarichuBlock:
    """One detected double-column 割註 region and its individual character boxes in reading order."""

    box: Box
    boxes: tuple[Box, ...]


def find_line_warichu_blocks(
    gray: np.ndarray,
    line: Line,
    *,
    pad: int = 2,
) -> list[WarichuBlock]:
    """Return every detected pixel-only double-column 割註 block inside a vertical `Line`."""
    if not line.vertical:
        return []
    bounds = _strip_bounds(gray, line, pad)
    if bounds is None:
        return []
    x1, y1, x2, y2 = bounds
    ih, iw = gray.shape[:2]
    strip = gray[y1:y2, x1:x2]
    if strip.size == 0:
        return []
    bg = float(np.percentile(strip, 85))
    mask = strip < max(30.0, bg - 40.0)
    if not mask.any():
        return []
    assert line.box is not None
    was_wide_trimmed = False
    n_chars = len(line.text.strip())
    if n_chars >= 8:
        est_pitch = mask.shape[0] / n_chars
        cx1, cx2 = _trim_wide_vertical_strip(mask, est_pitch, n_chars)
        if cx1 > 0 or cx2 < mask.shape[1]:
            mask = mask[:, cx1:cx2]
            x1 += cx1
            was_wide_trimmed = True
            if not mask.any():
                return []
    proj = mask.sum(axis=1)
    pitch = _line_pitch(
        line,
        len(proj),
        mask,
        max(1.0, float(mask.shape[1]) if was_wide_trimmed else line.box.w),
        was_wide_trimmed=was_wide_trimmed,
    )
    raw_runs = _extract_1d_runs(proj)
    if not raw_runs:
        return []

    half_pitch = max(10.0, 0.55 * pitch)
    blocks: list[WarichuBlock] = []
    for block in _detect_vertical_warichu_blocks(mask, raw_runs, pitch):
        if block.kind != "warichu":
            continue
        right_boxes: list[Box] = []
        left_boxes: list[Box] = []
        for row in block.rows:
            right_boxes.extend(
                _cut_warichu_subcolumn(
                    mask[row.s : row.e, row.split_x + 1 : row.ix2],
                    x_origin=x1 + row.split_x + 1,
                    y_origin=y1 + row.s,
                    half_pitch=half_pitch,
                    iw=iw,
                    ih=ih,
                    pad=pad,
                )
            )
            left_boxes.extend(
                _cut_warichu_subcolumn(
                    mask[row.s : row.e, row.ix1 : row.split_x],
                    x_origin=x1 + row.ix1,
                    y_origin=y1 + row.s,
                    half_pitch=half_pitch,
                    iw=iw,
                    ih=ih,
                    pad=pad,
                )
            )
        all_boxes = tuple(right_boxes + left_boxes)
        if len(all_boxes) >= 2:
            bx1 = min(b.x for b in all_boxes)
            by1 = min(b.y for b in all_boxes)
            bx2 = max(b.x2 for b in all_boxes)
            by2 = max(b.y2 for b in all_boxes)
            blocks.append(WarichuBlock(Box(bx1, by1, bx2 - bx1, by2 - by1), all_boxes))
    return blocks


def _inner_box(box: Box, pad: int) -> Box:
    """The unpadded ink box behind a box emitted by `cut_line_characters`."""
    x1 = box.x + pad
    y1 = box.y + pad
    x2 = max(x1 + 1.0, box.x2 - pad)
    y2 = max(y1 + 1.0, box.y2 - pad)
    return Box(x1, y1, x2 - x1, y2 - y1)


def _find_vertical_seam_x(mask_band: np.ndarray, *, step_y: int = 24) -> np.ndarray:
    """Find a smooth minimum-ink vertical seam `x(y)` across a `(H, W)` binary ink band via DP."""
    h, w = mask_band.shape
    if w <= 1 or h == 0:
        return np.zeros(h, dtype=np.int32)
    n_blocks = max(1, (h + step_y - 1) // step_y)
    costs = np.zeros((n_blocks, w), dtype=np.float32)
    center = 0.5 * (w - 1)
    xs = np.arange(w, dtype=np.float32)
    center_bias = 0.08 * np.abs(xs - center)
    for b in range(n_blocks):
        y0 = b * step_y
        y1 = min(h, (b + 1) * step_y)
        col_ink = mask_band[y0:y1, :].sum(axis=0).astype(np.float32)
        padded = np.pad(col_ink, 1, mode="edge")
        costs[b] = col_ink + 0.35 * (padded[:-2] + padded[2:]) + center_bias

    dp = np.zeros_like(costs)
    back = np.zeros((n_blocks, w), dtype=np.int32)
    dp[0] = costs[0]
    for b in range(1, n_blocks):
        for x in range(w):
            lo = max(0, x - 2)
            hi = min(w, x + 3)
            prev = dp[b - 1, lo:hi] + 0.6 * np.abs(np.arange(lo, hi) - x)
            best_rel = int(np.argmin(prev))
            dp[b, x] = costs[b, x] + prev[best_rel]
            back[b, x] = lo + best_rel

    path = np.zeros(n_blocks, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for b in range(n_blocks - 2, -1, -1):
        path[b] = back[b + 1, path[b + 1]]
    return np.repeat(path, step_y)[:h]


def _compute_vertical_column_seams(
    gray: np.ndarray,
    lines: Sequence[Line],
) -> dict[int, list[tuple[int, int, str, np.ndarray]]]:
    """Partition horizontally overlapping vertical lines (e.g. warichū sub-columns or wide NDL
    boxes) along smooth minimum-ink vertical seams so each column is cut without neighbor bleed.
    """
    ih, iw = gray.shape[:2]
    clips: dict[int, list[tuple[int, int, str, np.ndarray]]] = {i: [] for i in range(len(lines))}
    vlines = [(i, ln) for i, ln in enumerate(lines) if ln.vertical and ln.box is not None]
    vlines.sort(key=lambda t: t[1].box.x + t[1].box.w / 2.0)  # type: ignore[union-attr]

    for a_idx in range(len(vlines)):
        i, la = vlines[a_idx]
        ba = la.box
        assert ba is not None
        cxa = ba.x + ba.w / 2.0
        for b_idx in range(a_idx + 1, len(vlines)):
            j, lb = vlines[b_idx]
            bb = lb.box
            assert bb is not None
            cxb = bb.x + bb.w / 2.0
            if bb.x > ba.x2 + 4:
                continue
            # Skip duplicate detections of the same column.
            if (cxb - cxa) < 12.0:
                continue
            h_inter = max(0.0, min(ba.x2, bb.x2) - max(ba.x, bb.x))
            h_union = max(1.0, max(ba.x2, bb.x2) - min(ba.x, bb.x))
            if h_inter / h_union >= 0.75:
                continue

            oy1 = max(0, int(round(max(ba.y, bb.y))))
            oy2 = min(ih, int(round(min(ba.y2, bb.y2))))
            if oy2 - oy1 < 30:
                continue

            bx1 = max(0, int(round(max(min(ba.x, bb.x), cxa - 4.0))))
            bx2 = min(iw, int(round(min(max(ba.x2, bb.x2), cxb + 4.0))))
            if bx2 - bx1 < 6:
                continue

            patch = gray[oy1:oy2, bx1:bx2]
            bg = float(np.percentile(patch, 85))
            mask_band = patch < max(30.0, bg - 40.0)
            seam_abs = bx1 + _find_vertical_seam_x(mask_band, step_y=24)

            # Extend seam endpoints slightly when two sub-columns start/end within one glyph height.
            top_ext = max(0, int(round(min(ba.y, bb.y)))) if abs(ba.y - bb.y) <= 32 else oy1
            bot_ext = min(ih, int(round(max(ba.y2, bb.y2)))) if abs(ba.y2 - bb.y2) <= 32 else oy2
            if top_ext < oy1 or bot_ext > oy2:
                parts = []
                if top_ext < oy1:
                    parts.append(np.full(oy1 - top_ext, seam_abs[0], dtype=np.int32))
                parts.append(seam_abs)
                if bot_ext > oy2:
                    parts.append(np.full(bot_ext - oy2, seam_abs[-1], dtype=np.int32))
                seam_abs = np.concatenate(parts)
                oy1, oy2 = top_ext, bot_ext

            clips[i].append((oy1, oy2, "right", seam_abs))
            clips[j].append((oy1, oy2, "left", seam_abs))
    return clips


def cut_typeset_page(
    image: Image.Image,
    lines: Sequence[Line],
    existing_boxes: Sequence[Box] = (),
) -> list[Box]:
    """Cut all non-overlapping missing characters across all line strips on a typeset page."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    ih, iw = gray.shape[:2]
    pad = 2
    clips = _compute_vertical_column_seams(gray, lines)
    selected: list[tuple[Box, Box]] = []
    for idx, line in enumerate(lines):
        if not clips[idx] or line.box is None:
            line_boxes = cut_line_characters(gray, line, pad=pad)
        else:
            b = line.box
            x1 = max(0, round(b.x) - pad)
            y1 = max(0, round(b.y) - pad)
            x2 = min(iw, round(b.x2) + pad)
            y2 = min(ih, round(b.y2) + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            strip = gray[y1:y2, x1:x2].copy()
            bg = int(np.percentile(strip, 85))
            cols = np.arange(x2 - x1)[None, :]
            for oy1, oy2, side, seam_abs in clips[idx]:
                ry1 = max(y1, oy1)
                ry2 = min(y2, oy2)
                if ry2 <= ry1:
                    continue
                s_slice = seam_abs[ry1 - oy1 : ry2 - oy1] - x1
                region = strip[ry1 - y1 : ry2 - y1, :]
                if side == "right":
                    strip[ry1 - y1 : ry2 - y1, :] = np.where(cols >= s_slice[:, None], bg, region)
                else:
                    strip[ry1 - y1 : ry2 - y1, :] = np.where(cols <= s_slice[:, None], bg, region)
            local_line = Line(
                id=line.id,
                text=line.text,
                vertical=line.vertical,
                box=Box(b.x - x1, b.y - y1, b.w, b.h),
            )
            local_boxes = cut_line_characters(strip, local_line, pad=pad)
            line_boxes = [Box(lb.x + x1, lb.y + y1, lb.w, lb.h) for lb in local_boxes]

        for box in line_boxes:
            inner = _inner_box(box, pad)
            if any(
                iou >= 0.15 or ov >= 0.35
                for eb in existing_boxes
                for iou, ov in (_box_iou_and_overlap(inner, eb),)
            ):
                continue
            if any(
                iou >= 0.30 or ov >= 0.50
                for _, sb in selected
                for iou, ov in (_box_iou_and_overlap(inner, sb),)
            ):
                continue
            selected.append((box, inner))
    return [box for box, _ in selected]
