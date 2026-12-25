"""Time the Rust port against the Python package.

    uv run python rust/tools/bench.py stages
    uv run python rust/tools/bench.py commands -- cut pages/ --mode typeset --lines lines.jsonl

`stages` runs the criterion benchmark and times the same stages of the Python package on the same page.
`commands` runs a whole `glyph-cutter` command with each, `--repeat` times, and gives the fastest run:
start-up, model loading, decoding, cutting and writing. Build the port first: `cargo build --release`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUST = Path(__file__).resolve().parent.parent


def typical(work, seconds: float = 1.0) -> float:
    """The median time of `work` in milliseconds, over at least `seconds` and three calls."""
    times: list[float] = []
    work()
    while len(times) < 3 or sum(times) < seconds:
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2] * 1e3


def python_stages() -> dict[str, float]:
    from PIL import Image

    from glyph_cutter import crop, layout, typeset
    from glyph_cutter.ink import ink_map
    from glyph_cutter.schema import Box, Line

    folder = RUST / "tests" / "golden"
    data = (folder / "page.jpg").read_bytes()
    page = Image.open(io.BytesIO(data)).convert("RGB")
    given = json.loads((folder / "given.json").read_text(encoding="utf-8"))
    lines = [Line(id=str(n), text="", vertical=True, box=Box(*map(float, line["box"])), page_id="p", seq=n)
             for n, line in enumerate(given["lines"], start=1)]
    boxes = [Box(*map(float, box)) for box in given["boxes"]]
    paper = crop.paper_colour(page)

    def square(box: Box, size: int) -> Image.Image:
        return crop.crop_square(page, box, padding=0.08, size=size, paper=paper)[0]

    cut = square(boxes[0], 384)
    stages = {
        "decode_jpeg": lambda: Image.open(io.BytesIO(data)).convert("RGB"),
        "ink_map": lambda: ink_map(page),
        "layout": lambda: layout.analyze(page),
        "typeset": lambda: typeset.cut_typeset_page(page, lines),
        "crop_384": lambda: square(boxes[0], 384),
        "png_384": lambda: cut.save(io.BytesIO(), format="PNG", optimize=True),
        "jpeg_384": lambda: cut.save(io.BytesIO(), format="JPEG", quality=92, optimize=True, subsampling=0),
        "webp_384": lambda: cut.save(io.BytesIO(), format="WEBP", quality=92, method=4),
    }
    if models := os.environ.get("GLYPH_CUTTER_MODELS"):
        from glyph_cutter.classify import Classifier
        from glyph_cutter.detect import Detector

        cpu = ["CPUExecutionProvider"]
        detector = Detector(Path(models) / "detector.onnx", score=0.02, nms=0.2, providers=cpu)
        classifier = Classifier(Path(models) / "classifier.onnx", providers=cpu)
        crops = [square(boxes[at % len(boxes)], 0) for at in range(64)]
        stages["detect_page"] = lambda: detector.boxes(page)
        stages["classify_64"] = lambda: classifier.probabilities_many(crops)
    return {name: typical(work) for name, work in stages.items()}


def stages() -> None:
    subprocess.run(["cargo", "bench", "--bench", "stages"], cwd=RUST, check=True, stdout=subprocess.DEVNULL)
    python = python_stages()
    print("| stage | Python, ms | Rust, ms | ratio |\n|---|---:|---:|---:|")
    for name, slow in python.items():
        estimates = RUST / "target" / "criterion" / "stages" / name / "new" / "estimates.json"
        fast = json.loads(estimates.read_text())["median"]["point_estimate"] / 1e6
        print(f"| {name} | {slow:.2f} | {fast:.2f} | {slow / fast:.1f}x |")


def commands(arguments: list[str], repeat: int) -> None:
    tools = {
        "Python": [sys.executable, "-m", "glyph_cutter"],
        "Rust": [str(RUST / "target" / "release" / "glyph-cutter")],
    }
    seconds = {}
    for name, tool in tools.items():
        runs = []
        for _ in range(repeat):
            with tempfile.TemporaryDirectory() as folder:
                start = time.perf_counter()
                subprocess.run([*tool, *arguments, "--out", folder], check=True, stdout=subprocess.DEVNULL)
                runs.append(time.perf_counter() - start)
        seconds[name] = min(runs)
        print(f"{name:<7} {min(runs):8.2f} s", flush=True)
    print(f"ratio   {seconds['Python'] / seconds['Rust']:8.1f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    choices = parser.add_subparsers(dest="command", required=True)
    choices.add_parser("stages")
    whole = choices.add_parser("commands")
    whole.add_argument("--repeat", type=int, default=3)
    whole.add_argument("arguments", nargs="+")
    args = parser.parse_args()
    if args.command == "stages":
        stages()
    else:
        commands(args.arguments, args.repeat)


if __name__ == "__main__":
    main()
