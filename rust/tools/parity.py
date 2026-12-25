"""Compare the Rust port with the Python package it was ported from.

    uv run python rust/tools/parity.py primitives page.jpg ...
    uv run python rust/tools/parity.py runs <python out dir> <rust out dir>

`primitives` runs every image primitive of the port against Pillow and OpenCV on the given images.
`runs` compares two output directories of the same `glyph-cutter` command: every manifest row, and
every crop pixel. Build the port first: `cargo build --release --examples` in `rust/`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

RUST = Path(__file__).resolve().parent.parent


def reference(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """What Pillow and OpenCV give for each primitive of `examples/primitives.rs`."""
    h, w = rgb.shape[:2]
    page = Image.fromarray(rgb)
    grey = page.convert("L")
    grey_array = np.asarray(grey)

    def rect(width: int, height: int) -> np.ndarray:
        return cv2.getStructuringElement(cv2.MORPH_RECT, (width, height))

    def area(array: np.ndarray, width: int, height: int) -> np.ndarray:
        return cv2.resize(array, (width, height), interpolation=cv2.INTER_AREA)

    cv_grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    even = np.ascontiguousarray(grey_array[: h // 6 * 6, : w // 6 * 6])
    small = area(grey_array, w // 2, h // 2)
    ink = cv2.adaptiveThreshold(
        cv_grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, (min(w, h) // 20) | 1, 12
    )
    return {
        "pil_gray": grey_array,
        "pil_median3": np.asarray(grey.filter(ImageFilter.MedianFilter(3))),
        "pil_lanczos_down": np.asarray(page.resize((w // 3, h // 4), Image.Resampling.LANCZOS)),
        "pil_lanczos_up": np.asarray(page.resize((w * 5 // 3, h * 5 // 3), Image.Resampling.LANCZOS)),
        "pil_bicubic": np.asarray(page.resize((min(w, 128), min(h, 128)))),
        "pil_bilinear": np.asarray(grey.resize((96, 96), Image.Resampling.BILINEAR)),
        "cv_gray": cv_grey,
        "cv_lab": cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB),
        "cv_area": area(rgb, w * 10 // 23, h * 10 // 23),
        "cv_area_2": area(even, even.shape[1] // 2, even.shape[0] // 2),
        "cv_area_3": area(even, even.shape[1] // 3, even.shape[0] // 3),
        "cv_linear": cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR),
        "cv_cubic": cv2.resize(rgb, (w * 13 // 10, h * 13 // 10), interpolation=cv2.INTER_CUBIC),
        "cv_median31": cv2.medianBlur(small, 31),
        "cv_adaptive": ink,
        "cv_erode": cv2.erode(cv_grey, rect(3, 1)),
        "cv_dilate": cv2.dilate(cv_grey, rect(5, 4)),
        "cv_open": cv2.morphologyEx(ink, cv2.MORPH_OPEN, rect(25, 1)),
        "cv_open_even": cv2.morphologyEx(ink, cv2.MORPH_OPEN, rect(1, 26)),
        "cv_close": cv2.morphologyEx(ink, cv2.MORPH_CLOSE, rect(9, 9)),
    }


def primitives(images: list[Path]) -> bool:
    """Print how each primitive differs; True when none does."""
    program = RUST / "target" / "release" / "examples" / "primitives"
    fine = True
    for image in images:
        rgb = np.asarray(Image.open(image).convert("RGB"))
        h, w = rgb.shape[:2]
        print(f"{image.name} {w}x{h}")
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "raw"
            raw.write_bytes(rgb.tobytes())
            subprocess.run([program, raw, str(w), str(h), folder], check=True)
            expected = reference(rgb)
            for name, want in expected.items():
                got = np.fromfile(Path(folder) / name, np.uint8).reshape(want.shape)
                away = np.abs(got.astype(int) - want.astype(int))
                worst, share = int(away.max()), float((away > 0).mean())
                verdict = "exact" if worst == 0 else f"max {worst}, {share:.4%} of values differ"
                print(f"  {name:<18} {verdict}")
                fine &= worst == 0
            grey = np.asarray(Image.fromarray(rgb).convert("L"))
            level, _ = cv2.threshold(grey[grey > 12], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            same = float((Path(folder) / "cv_otsu").read_text()) == level
            print(f"  {'cv_otsu':<18} {'exact' if same else 'differs'}")
            ink = np.fromfile(Path(folder) / "cv_adaptive", np.uint8).reshape(h, w)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            mine = np.fromfile(Path(folder) / "cv_labels", np.uint32).reshape(h, w)
            pairs = np.unique(np.stack([labels.ravel(), mine.ravel()]), axis=1)
            parts = [tuple(map(int, line.split())) for line in
                     (Path(folder) / "cv_components").read_text().splitlines()]
            theirs = sorted((x, y, x + a, y + b, n) for x, y, a, b, n in stats[1:].tolist())
            matched = pairs.shape[1] == len(stats) and sorted(parts) == theirs
            print(f"  {'cv_components':<18} {'exact' if matched else 'differs'}")
            fine &= same and matched
    return fine


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pixels(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def runs(python: Path, rust: Path) -> bool:
    """Print how two output directories differ; True when they do not, but for probabilities within 1e-5."""
    names = ("manifest.jsonl", "layout.jsonl", "run.json")
    written, others = ({name for name in names if (folder / name).is_file()} for folder in (python, rust))
    if written != others or not written - {"run.json"}:
        print(f"  not comparable: {sorted(written)} in {python}, {sorted(others)} in {rust}")
        return False
    fine = True
    for name in names[:2]:
        if name not in written:
            continue
        want, got = rows(python / name), rows(rust / name)
        same = byte_equal = 0
        drift = 0.0
        for a, b in zip(want, got, strict=False):
            byte_equal += a == b
            keys = list(a) == list(b)
            p, q = a.pop("probability", None), b.pop("probability", None)
            if p != q:
                drift = max(drift, float("inf") if p is None or q is None else abs(p - q))
            same += a == b and keys
        fine &= len(want) == len(got) == same and drift <= 1e-5
        print(f"  {name}: {len(want)} and {len(got)} rows, {same} the same, {byte_equal} with the same"
              f" probability (largest difference {drift:.1e})")
    files = sorted(p.relative_to(python) for p in python.rglob("*") if p.suffix in (".png", ".jpg", ".webp"))
    theirs = sorted(p.relative_to(rust) for p in rust.rglob("*") if p.suffix in (".png", ".jpg", ".webp"))
    exact, worst = 0, 0
    for file in set(files) & set(theirs):
        a, b = pixels(python / file), pixels(rust / file)
        away = int(np.abs(a - b).max()) if a.shape == b.shape else 255
        exact += away == 0
        worst = max(worst, away)
    print(f"  images: {len(files)} and {len(theirs)}, {exact} the same (largest difference {worst})")
    fine &= files == theirs and exact == len(files)
    if "run.json" in written:
        a, b = (json.loads((folder / "run.json").read_text(encoding="utf-8")) for folder in (python, rust))
        a.pop("seconds"), b.pop("seconds")
        print(f"  run.json: {'the same' if a == b else 'differs'}")
        fine &= a == b
    return fine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("primitives").add_argument("images", nargs="+", type=Path)
    pair = commands.add_parser("runs")
    pair.add_argument("python", type=Path)
    pair.add_argument("rust", type=Path)
    args = parser.parse_args()
    fine = primitives(args.images) if args.command == "primitives" else runs(args.python, args.rust)
    return 0 if fine else 1


if __name__ == "__main__":
    sys.exit(main())
