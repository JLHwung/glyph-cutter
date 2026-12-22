"""Tests for the pixel-only typeset line-strip cutter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from glyph_cutter import typeset
from glyph_cutter.schema import Box, Line


def _line(x1: int, y1: int, x2: int, y2: int, *, text: str = "", vertical: bool = True) -> Line:
    return Line(id="line", text=text, vertical=vertical, box=Box(x1, y1, x2 - x1, y2 - y1))


def test_cut_line_characters_segments_thin_yi_split_er_and_narrow_ku():
    img = Image.new("L", (200, 400), 255)
    dr = ImageDraw.Draw(img)
    # 1. 一 (thin horizontal bar)
    dr.rectangle([65, 40, 125, 48], fill=20)
    # 2. 二 (two horizontal bars with a small vertical gap)
    dr.rectangle([72, 100, 118, 108], fill=20)
    dr.rectangle([65, 116, 125, 124], fill=20)
    # 3. く (narrow full-height hiragana)
    dr.rectangle([85, 175, 105, 225], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(60, 30, 130, 240, text="一二く")

    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 3
    assert all(isinstance(box, Box) for box in boxes)
    # cut_typeset_page skips only boxes overlapping existing crops
    new_only = typeset.cut_typeset_page(img.convert("RGB"), [line], existing_boxes=[boxes[0]])
    assert len(new_only) == 2


def test_cut_line_characters_splits_pixel_only_warichu_and_parenthesized_warichu():
    # Build a synthetic vertical column: 壁 + [於保 | 加倍] + ︵[和地な | らんか]︶
    img = Image.new("L", (120, 480), 255)
    dr = ImageDraw.Draw(img)
    # Full-width main kanji 壁 (y=10..68, x=28..88)
    dr.rectangle([28, 10, 88, 68], fill=20)
    # 2x2 warichū 於保 | 加倍 (left col x=24..52, right col x=60..88)
    dr.rectangle([60, 84, 88, 114], fill=20)  # 於 (right top)
    dr.rectangle([60, 126, 88, 156], fill=20)  # 保 (right bottom)
    dr.rectangle([24, 84, 52, 114], fill=20)  # 加 (left top)
    dr.rectangle([24, 126, 52, 156], fill=20)  # 倍 (left bottom)
    # Parenthesized 3x2 warichū: curved ︵ arc touching top row ら和
    dr.arc([22, 180, 90, 212], start=180, end=360, fill=20, width=4)
    for y0 in (198, 236, 274):
        dr.rectangle([60, y0, 86, y0 + 28], fill=20)  # right: 和, 地, な
        dr.rectangle([24, y0, 50, y0 + 28], fill=20)  # left: ら, ん, か
    dr.arc([22, 304, 90, 330], start=0, end=180, fill=20, width=4)

    gray = np.asarray(img, dtype=np.uint8)
    line = _line(20, 0, 92, 350)
    boxes = typeset.cut_line_characters(gray, line)

    # First box is 壁 (wide), next 4 are 於, 保, 加, 倍 in right-then-left reading order
    assert boxes[0].w >= 55
    warichu_4 = boxes[1:5]
    # Right column (x >= 55) comes before left column (x < 55)
    assert warichu_4[0].x >= 55 and warichu_4[1].x >= 55
    assert warichu_4[2].x < 55 and warichu_4[3].x < 55
    assert warichu_4[0].y < warichu_4[1].y
    assert warichu_4[2].y < warichu_4[3].y

    # Parenthesized 3x2 warichū: 6 small boxes (3 right then 3 left) between the 2 paren arcs
    small_after = [b for b in boxes[5:] if b.w <= 42 and b.h <= 42]
    assert len(small_after) == 6
    assert all(b.x >= 55 for b in small_after[:3])
    assert all(b.x < 55 for b in small_after[3:])


def test_find_line_warichu_blocks_strips_edge_bleed_and_skips_single_kanji():
    # Wide skewed strip (x=0..115) with a 5px neighbor-column bleed on far left (x=0..4),
    # a single left-right kanji like 海/距 (two halves separated by a central gutter, h=58),
    # a kanji with a flat top bar like 五 (h=52), and a genuine 2x2 warichū block (x=52..112).
    img = Image.new("L", (140, 420), 255)
    dr = ImageDraw.Draw(img)

    # Single left-right kanji (e.g. 海/距): h=56, left radical + right component
    dr.rectangle([52, 20, 72, 76], fill=20)
    dr.rectangle([80, 20, 112, 76], fill=20)

    # Single kanji with flat horizontal top bar (e.g. 五): h=50
    dr.rectangle([54, 100, 110, 106], fill=20)
    dr.rectangle([60, 106, 74, 150], fill=20)
    dr.rectangle([88, 106, 104, 150], fill=20)

    # Genuine 2x2 warichū block with neighbor-column bleed at x=2..6 on top row
    dr.rectangle([2, 182, 6, 212], fill=20)  # neighbor-column bleed
    dr.rectangle([86, 182, 114, 214], fill=20)  # 於
    dr.rectangle([86, 232, 114, 264], fill=20)  # 保
    dr.rectangle([52, 182, 80, 214], fill=20)  # 加
    dr.rectangle([52, 232, 80, 264], fill=20)  # 倍

    gray = np.asarray(img, dtype=np.uint8)
    line = _line(0, 0, 116, 300, text="海五於保加")
    blocks = typeset.find_line_warichu_blocks(gray, line)

    # Only the genuine 2x2 warichū block is detected (neither 海/距 nor 五 is split, and bleed is ignored).
    assert len(blocks) == 1
    blk = blocks[0]
    assert len(blk.boxes) == 4
    assert blk.box.x >= 48
    assert blk.boxes[0].x >= 80 and blk.boxes[1].x >= 80
    assert blk.boxes[2].x < 80 and blk.boxes[3].x < 80


def test_typeset_cli_cuts_line_boxes_without_models(tmp_path: Path):
    from typer.testing import CliRunner

    from glyph_cutter.cli import app

    image_path = tmp_path / "page.png"
    image = Image.new("RGB", (120, 240), "white")
    dr = ImageDraw.Draw(image)
    dr.rectangle([30, 20, 90, 78], fill="black")
    dr.rectangle([30, 130, 90, 188], fill="black")
    image.save(image_path)
    lines = tmp_path / "lines.jsonl"
    lines.write_text(
        '{"file":"page.png","page":1,"box":[20,10,80,190],"vertical":true}\n',
        encoding="utf-8",
    )
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "cut",
            str(image_path),
            "--mode",
            "typeset",
            "--lines",
            str(lines),
            "--out",
            str(out),
            "--size",
            "0",
            "--no-layout",
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest) == 2
    assert '"mode": "typeset"' in manifest[0]


def test_warichu_detection_uses_main_pitch_when_line_text_counts_half_glyphs():
    # Tall two-component main glyph plus a 2x2 warichu 於保 | 加倍 inside a 60px-wide strip.
    # The 5 text cells shrink the plain text-derived pitch below the main column pitch; normal
    # segmentation must keep the main glyph whole and cover both of its components.
    img = Image.new("L", (100, 220), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([22, 8, 38, 62], fill=20)
    dr.rectangle([44, 8, 74, 62], fill=20)
    dr.rectangle([20, 72, 46, 102], fill=20)
    dr.rectangle([20, 114, 46, 144], fill=20)
    dr.rectangle([50, 72, 76, 102], fill=20)
    dr.rectangle([50, 114, 76, 144], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(20, 5, 80, 165, text="壁於保加倍")

    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 5
    main = boxes[0]
    assert main.x <= 22 and main.x2 >= 75
    assert main.y <= 8 and main.y2 >= 63
    warichu = boxes[1:5]
    assert warichu[0].x >= 48 and warichu[1].x >= 48
    assert warichu[2].x < 48 and warichu[3].x < 48
    assert warichu[0].y < warichu[1].y
    assert warichu[2].y < warichu[3].y


def test_touching_warichu_rows_with_offset_gaps_are_split():
    # Each sub-column has two stacked half-glyphs with its own gap, but no row is blank
    # across the whole block, so the block is one raw vertical run of roughly one pitch.
    img = Image.new("L", (100, 200), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([20, 70, 46, 99], fill=20)
    dr.rectangle([20, 101, 46, 130], fill=20)
    dr.rectangle([50, 70, 76, 100], fill=20)
    dr.rectangle([50, 102, 76, 130], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(20, 5, 80, 180)

    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 4
    assert boxes[0].x >= 48 and boxes[1].x >= 48 and boxes[0].y < boxes[1].y
    assert boxes[2].x < 48 and boxes[3].x < 48 and boxes[2].y < boxes[3].y
    assert len(typeset.find_line_warichu_blocks(gray, line)) == 1


def test_grouped_warichu_keeps_each_rows_own_gutter():
    # Two skewed warichu rows: row 1 gutter sits left of row 2's gutter. A shared median
    # split would cross row 1's right glyph and row 2's left glyph.
    img = Image.new("L", (120, 140), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([10, 20, 30, 52], fill=20)
    dr.rectangle([36, 20, 66, 52], fill=20)
    dr.rectangle([20, 70, 44, 102], fill=20)
    dr.rectangle([50, 70, 76, 102], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(8, 5, 86, 115)

    boxes = typeset.cut_line_characters(gray, line)
    glyphs = [(36, 20, 66, 52), (50, 70, 76, 102), (10, 20, 30, 52), (20, 70, 44, 102)]
    assert len(boxes) == 4
    for box, (gx1, gy1, gx2, gy2) in zip(boxes, glyphs, strict=True):
        assert box.x <= gx1 and box.x2 >= gx2
        assert box.y <= gy1 and box.y2 >= gy2


def test_strips_outside_the_image_return_no_boxes():
    img = Image.new("L", (40, 40), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 39, 9], fill=20)
    gray = np.asarray(img, dtype=np.uint8)
    outside = _line(10, -20, 30, -10)
    assert typeset.cut_line_characters(gray, outside) == []
    assert typeset.find_line_warichu_blocks(gray, outside) == []
    partial = _line(10, -5, 30, 15)
    assert typeset.cut_line_characters(gray, partial)


def test_thin_stroke_survives_default_padding():
    img = Image.new("L", (100, 60), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([20, 20, 60, 20], fill=20)  # one-pixel horizontal stroke
    gray = np.asarray(img, dtype=np.uint8)
    line = _line(10, 10, 70, 40)
    assert len(typeset.cut_line_characters(gray, line)) == 1
    assert typeset.cut_line_characters(gray, line, pad=0) == []


def test_cut_typeset_page_deduplicates_repeated_line_strips():
    img = Image.new("RGB", (100, 160), "white")
    dr = ImageDraw.Draw(img)
    dr.rectangle([30, 20, 70, 60], fill="black")
    dr.rectangle([30, 90, 70, 130], fill="black")
    line = _line(20, 10, 80, 150)
    boxes = typeset.cut_typeset_page(img, [line, line])
    assert len(boxes) == 2


def test_cut_typeset_page_compares_unpadded_bounds_for_duplicates(monkeypatch):
    # Padded boxes overlap by 60% of the smaller one, while the underlying glyphs are 1px apart.
    boxes = [Box(8.0, 8.0, 15.0, 20.0), Box(20.0, 8.0, 5.0, 20.0)]

    def fake_cut(gray, line, *, pad=2):
        return boxes

    monkeypatch.setattr(typeset, "cut_line_characters", fake_cut)
    image = Image.new("RGB", (100, 100), "white")
    line = Line(id="line", text="", vertical=True, box=Box(0, 0, 100, 100))
    assert typeset.cut_typeset_page(image, [line]) == boxes


def test_wide_vertical_strip_with_neighbor_bleed_keeps_single_char_boxes():
    # A 94px-wide NDL vertical line box around 10 36px-tall characters (pitch ~38px) that also
    # catches flanking ink from left and right adjacent columns. Without wide-strip trimming, the
    # horizontal ink extent (~94px) inflates pitch to ~94px and merges 2-3 characters into giant boxes.
    img = Image.new("L", (140, 420), 255)
    dr = ImageDraw.Draw(img)
    # Main center column: 10 characters at x=50..82, pitch=38px (y=12..392)
    for i in range(10):
        y = 14 + i * 38
        dr.rectangle([52, y, 82, y + 30], fill=20)
    # Flanking neighbor columns bleeding into the strip at x=20..36 and x=98..112 (staggered vertically)
    for i in range(10):
        y = 26 + i * 38
        dr.rectangle([22, y, 36, min(410, y + 26)], fill=20)
        dr.rectangle([98, y, 112, min(410, y + 26)], fill=20)

    gray = np.asarray(img, dtype=np.uint8)
    line = _line(20, 10, 114, 396, text="一二三四五六七八九十")
    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 10
    assert all(b.w <= 48 and b.h <= 48 for b in boxes)


def test_pure_warichu_eight_chars_preserves_both_subcolumns():
    # Pure 4-row double-column warichū (8 chars) has text-derived pitch ~21px while the column
    # spans 57px. Wide-strip trimming must keep both sub-columns intact instead of cropping one half.
    img = Image.new("L", (100, 180), 255)
    dr = ImageDraw.Draw(img)
    for y1, y2 in [(10, 40), (52, 82), (94, 124), (136, 166)]:
        dr.rectangle([20, y1, 46, y2], fill=20)
        dr.rectangle([50, y1, 76, y2], fill=20)

    gray = np.asarray(img, dtype=np.uint8)
    line = Line(id="warichu", text="於保加倍和地かな", vertical=True, box=Box(20, 5, 60, 165))
    boxes = typeset.cut_line_characters(gray, line)
    blocks = typeset.find_line_warichu_blocks(gray, line)
    assert len(boxes) == 8
    assert len(blocks) == 1
    assert len(blocks[0].boxes) == 8


def test_wide_trimmed_mixed_line_retains_cleaned_column_pitch():
    # Wide box with blank margins around 4 tall main glyphs (50x75) + 2 warichū rows (50x25).
    # Text-derived est_pitch is 48px, which would split each 75px main glyph (> 1.55 * 48 = 74.4)
    # unless the cleaned 50px column ink width is retained for pitch estimation.
    img = Image.new("L", (130, 400), 255)
    dr = ImageDraw.Draw(img)
    for y1, y2 in [(10, 84), (90, 164), (170, 244), (250, 324)]:
        dr.rectangle([40, y1, 89, y2], fill=20)
    for y1, y2 in [(330, 354), (360, 384)]:
        dr.rectangle([40, y1, 61, y2], fill=20)
        dr.rectangle([68, y1, 89, y2], fill=20)

    gray = np.asarray(img, dtype=np.uint8)
    line = Line(id="mixed", text="壁壁壁壁於保加倍", vertical=True, box=Box(10, 5, 100, 380))
    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 8


def test_overlapping_warichu_subcolumn_splits_wide_horizontal_pairs():
    # A vertical warichū sub-column strip where one row catches the adjacent warichū sub-column
    # (42x28 wide horizontal pair with a clean central gutter) without forming a multi-row warichū
    # block. `_flush_normal` must still split the pair into two single-character boxes (right, left).
    img = Image.new("L", (80, 120), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([34, 10, 53, 37], fill=20)  # single glyph in right sub-column
    dr.rectangle([12, 46, 29, 73], fill=20)  # left warichū glyph (18x28)
    dr.rectangle([36, 46, 53, 73], fill=20)  # right warichū glyph (18x28)

    gray = np.asarray(img, dtype=np.uint8)
    line = Line(id="subcol", text="阿蘭", vertical=True, box=Box(10, 8, 46, 70))
    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 3
    assert all(b.w <= 24 for b in boxes)
    # The wide pair row emits right glyph before left glyph.
    assert boxes[1].x > boxes[2].x


def test_square_left_right_kanji_is_not_split_by_wide_pair_guard():
    # A normal square left-right kanji (e.g. 明: two 14x30 radicals with 3px gap -> 31x30)
    # must never be split by `_split_wide_horizontal_pair`.
    img = Image.new("L", (80, 80), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([20, 20, 33, 49], fill=20)
    dr.rectangle([37, 20, 50, 49], fill=20)

    gray = np.asarray(img, dtype=np.uint8)
    line = Line(id="kanji", text="明", vertical=True, box=Box(16, 16, 40, 40))
    boxes = typeset.cut_line_characters(gray, line)
    assert len(boxes) == 1


def test_cut_typeset_page_seam_partitions_overlapping_skewed_warichu_subcolumns():
    # Two adjacent warichū sub-columns whose NDL line boxes overlap heavily horizontally (by 30px)
    # and drift right by 8px from top to bottom (skew), with staggered y-starts by 6px.
    # Page-level DP seam partitioning must cleanly separate both sub-columns without dropping either
    # column or merging side-by-side characters.
    img = Image.new("RGB", (140, 340), "white")
    dr = ImageDraw.Draw(img)
    for i in range(8):
        drift = i  # 1px/row horizontal skew
        y_l = 16 + i * 38
        y_r = 10 + i * 38
        dr.rectangle([28 + drift, y_l, 48 + drift, y_l + 26], fill="black")  # left sub-column (21x27)
        dr.rectangle([58 + drift, y_r, 78 + drift, y_r + 26], fill="black")  # right sub-column (21x27)

    # Overlapping line boxes covering both sub-columns (as NDL OCR-Lite emits on dense warichū).
    left_line = Line(id="left", text="一二三四五六七八", vertical=True, box=Box(24, 14, 62, 310))
    right_line = Line(id="right", text="甲乙丙丁戊己庚辛", vertical=True, box=Box(44, 8, 62, 310))
    boxes = typeset.cut_typeset_page(img, [right_line, left_line])
    assert len(boxes) == 16
    assert all(b.w <= 30 and b.h <= 34 for b in boxes)
