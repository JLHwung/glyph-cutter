"""Tests for the layout annotation store and sample loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from glyph_cutter.annotate import HTML_PAGE, AnnotationStore, load_samples


def test_load_samples_diverse_jsonl(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    rows = []
    for book in ("A", "B"):
        for i in range(3):
            p = tmp_path / "img" / f"{book}_{i}.jpg"
            Image.new("RGB", (100, 120), (230, 220, 200)).save(p)
            rows.append({"id": f"{book}:{i}", "title": book, "image": f"img/{book}_{i}.jpg"})
    listing = tmp_path / "pages.jsonl"
    listing.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    samples = load_samples(listing, limit=4, diverse=True)
    assert [s.id for s in samples] == ["A:0", "B:0", "A:1", "B:1"]


def test_annotation_store_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "ann.jsonl"
    store = AnnotationStore(out)
    store.save(
        {"id": "p2", "status": "accepted", "page_box": [0, 0, 100, 100], "inner_areas": [[10, 10, 80, 80]]}
    )
    store.save(
        {"id": "p1", "status": "corrected", "page_box": [5, 5, 90, 90], "inner_areas": [[12, 12, 76, 76]]}
    )
    reloaded = AnnotationStore(out)
    assert sorted(reloaded.records) == ["p1", "p2"]
    assert reloaded.records["p1"]["status"] == "corrected"


def test_pages_of_the_same_name_have_their_own_ids(tmp_path: Path) -> None:
    for name in ("a/p1.png", "b/p1.png", "b/p2.jpg", "b/p2.png", "c.d.png"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    ids = [s.id for s in load_samples(tmp_path)]
    assert ids == ["a/p1", "b/p1", "b/p2.jpg", "b/p2.png", "c.d"]
    assert [s.id for s in load_samples(tmp_path, limit=3)] == ids[:3]

    listing = tmp_path / "pages.jsonl"
    listing.write_text('{"id": 1, "image": "a/p1.png"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="several pages have the id '1'"):
        load_samples(listing)


def test_a_verdict_that_was_not_written_is_not_kept(tmp_path: Path) -> None:
    out = tmp_path / "ann.jsonl"
    store = AnnotationStore(out)
    store.save({"id": "a", "status": "accepted"})
    # A directory in the partial file's place stops the write.
    (tmp_path / "ann.jsonl.part").mkdir()
    for sid in ("a", "b"):
        with pytest.raises(OSError):
            store.save({"id": sid, "status": "rejected"})
    assert store.records == AnnotationStore(out).records


def test_the_rust_port_serves_the_same_page() -> None:
    port = Path(__file__).parent.parent / "rust" / "src" / "annotate.html"
    assert port.read_text(encoding="utf-8") == HTML_PAGE
