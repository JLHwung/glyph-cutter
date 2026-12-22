"""The `glyph-cutter` command line."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer

from . import annotate, crop, headwords, layout, models, segment, transcript, typeset
from .classify import Classifier
from .cut import Cutter
from .detect import Detector
from .schema import Box, Detection, Piece, Placement
from .sources import Page, iter_pages, parse_pages

app = typer.Typer(
    help="Cut square character crops out of scanned classical books.",
    no_args_is_help=True,
    add_completion=False,
)

VERSION = "0.2.0"


def _providers(device: str) -> list[str] | None:
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


def _model_directory(directory: Path | None, fetch: bool) -> Path:
    try:
        return models.ensure(
            directory,
            download=fetch,
            progress=models.progress_to_stderr() if fetch else None,
        )
    except (FileNotFoundError, RuntimeError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


@app.command("fetch")
def fetch_models(
    models_dir: Annotated[
        Path | None, typer.Option("--models", help="directory to put the model files in")
    ] = None,
    specialist: Annotated[
        str | None,
        typer.Option("--specialist", help="download a named specialist headword model (e.g. couvreur)"),
    ] = None,
    force: Annotated[bool, typer.Option("--force/--no-force", help="download every file again")] = False,
) -> None:
    """Download the detector, classifier and cutter models, or a named specialist model."""
    target = (models_dir or models.default_directory()).expanduser()
    if specialist is not None:
        try:
            path = models.ensure_specialist(
                specialist, target, download=True, force=force, progress=models.progress_to_stderr()
            )
        except (ValueError, RuntimeError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
        spec = models.SPECIALISTS[specialist]
        typer.echo(f"{path.name:<28} {spec['bytes']:>12,} bytes  {str(spec['sha256'])[:12]}")
        typer.echo(f"specialist in {path}")
        return
    try:
        models.ensure(target, download=True, force=force, progress=models.progress_to_stderr())
    except RuntimeError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    for name, record in models.FILES.items():
        typer.echo(f"{name:<18} {record['bytes']:>12,} bytes  {record['sha256'][:12]}")
    typer.echo(f"models in {target}")


@app.command("cut")
def cut_book(
    inputs: Annotated[list[Path], typer.Argument(help="PDF, image, or directory of images")],
    out: Annotated[Path, typer.Option(help="directory for crops, manifest.jsonl and run.json")] = Path("out"),
    mode: Annotated[
        str,
        typer.Option(
            help="page: cut a page with no transcription; lines: cut supplied transcribed lines; "
            "typeset: cut pixel-only from supplied line boxes"
        ),
    ] = "page",
    lines: Annotated[
        Path | None,
        typer.Option(help="JSON or JSONL line boxes for --mode lines or --mode typeset"),
    ] = None,
    models_dir: Annotated[
        Path | None, typer.Option("--models", help="directory holding the model files")
    ] = None,
    fetch: Annotated[bool, typer.Option("--fetch/--no-fetch", help="download missing model files")] = False,
    dpi: Annotated[int, typer.Option(min=72, max=1200, help="PDF rendering resolution")] = 300,
    pages: Annotated[str | None, typer.Option(help="pages to read, e.g. 1-5,8")] = None,
    max_pages: Annotated[int | None, typer.Option(help="stop after this many pages")] = None,
    reading: Annotated[
        str,
        typer.Option(help="page mode: rtl, ltr or none: the order crops are numbered in"),
    ] = "rtl",
    size: Annotated[
        int, typer.Option(min=0, max=4096, help="side of an output crop in pixels; 0 keeps the source square")
    ] = 384,
    padding: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="paper added to each side, as a share of the box")
    ] = 0.08,
    format: Annotated[str, typer.Option(help="png, jpeg or webp")] = "png",
    quality: Annotated[int, typer.Option(min=1, max=100, help="JPEG or WebP quality")] = 92,
    score: Annotated[float, typer.Option(min=0.0, max=1.0, help="lowest detector score kept")] = 0.02,
    nms: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="IoU above which a duplicate detection is dropped")
    ] = 0.2,
    device: Annotated[str, typer.Option(help="auto, cpu or cuda")] = "auto",
    sized: Annotated[
        bool, typer.Option("--sized/--no-sized", help="enlarge a page of small writing before detecting")
    ] = True,
    use_layout: Annotated[
        bool,
        typer.Option(
            "--layout/--no-layout",
            help="detect page, book borders and inner areas first, and cut only inside inner areas",
        ),
    ] = True,
    style: Annotated[
        str,
        typer.Option(
            help="page mode: script regularity route ('auto', 'kai', or 'cursive')",
        ),
    ] = "auto",
    margin: Annotated[
        float | None,
        typer.Option(
            min=0.0,
            max=5.0,
            help="page mode: override log-odds margin required to split/merge boxes (default: by style)",
        ),
    ] = None,
    min_prob: Annotated[
        float | None,
        typer.Option(
            "--min-prob",
            min=0.0,
            max=1.0,
            help="page mode: override framing probability cutoff (default: by style)",
        ),
    ] = None,
    accepted_only: Annotated[
        bool, typer.Option("--accepted/--all", help="lines mode: keep only accepted placements")
    ] = True,
) -> None:
    """Cut characters from the pages of a book into square crops."""
    if mode not in ("page", "lines", "typeset"):
        raise typer.BadParameter(f"mode must be page, lines or typeset, got {mode!r}")
    if mode in ("lines", "typeset") and lines is None:
        raise typer.BadParameter(f"--mode {mode} needs --lines")
    if reading not in ("rtl", "ltr", "none"):
        raise typer.BadParameter(f"reading must be rtl, ltr or none, got {reading!r}")
    if format.lower() not in ("png", "jpeg", "jpg", "webp"):
        raise typer.BadParameter(f"format must be png, jpeg or webp, got {format!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise typer.BadParameter(f"device must be auto, cpu or cuda, got {device!r}")
    try:
        selected = parse_pages(pages)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    records = transcript.load(lines, require_text=mode != "typeset") if lines is not None else []
    providers = _providers(device)
    started = time.time()
    directory: Path | None = None
    detector: Detector | None = None
    classifier: Classifier | None = None
    cutter: Cutter | None = None
    if mode != "typeset":
        directory = _model_directory(models_dir, fetch)
        typer.echo(f"models     {directory}")
        try:
            detector = Detector(directory / "detector.onnx", score=score, nms=nms, providers=providers)
            classifier = Classifier(directory / "classifier.onnx", providers=providers)
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("onnxruntime"):
                typer.echo(
                    "onnxruntime is not installed; install glyph-cutter[cpu] or glyph-cutter[gpu]",
                    err=True,
                )
                raise typer.Exit(1) from error
            raise
        cutter = Cutter(directory)
        typer.echo(f"detector   {', '.join(detector.providers())}")
        typer.echo(f"classifier {', '.join(classifier.providers())}")
    manifest = crop.Manifest(out)
    crop_count = 0
    page_count = 0
    skipped = 0
    try:
        for page in iter_pages(inputs, dpi=dpi, pages=selected, max_pages=max_pages):
            page_count += 1
            image = page.image
            paper = crop.paper_colour(image)
            page_dir = out / "crops" / page.source_id / f"p{page.number:04d}"
            if mode == "page":
                if cutter.framing is None:
                    raise RuntimeError(f"no frame.json in {directory}")
                if use_layout:
                    page_layout = layout.analyze(image)
                    pieces = segment.cut_inner_areas(
                        image,
                        detector,
                        classifier,
                        cutter.framing,
                        page_layout,
                        sized=sized,
                        reading=reading,
                        margin=margin,
                        min_probability=min_prob,
                        style=style,
                    )
                else:
                    found = detector.boxes_sized(image) if sized else detector.boxes(image)
                    detections = [Detection(box, value) for box, value in found]
                    pieces = segment.ordered(
                        segment.cut_page(
                            detections,
                            image,
                            classifier,
                            cutter.framing,
                            margin=margin,
                            min_probability=min_prob,
                            style=style,
                        ),
                        reading,
                    )
                if not pieces:
                    typer.echo(f"{page.source.name} p{page.number}: no characters found", err=True)
                    skipped += 1
                    continue
                for index, piece in enumerate(pieces, start=1):
                    crop_count += _write_piece(
                        manifest,
                        image,
                        paper,
                        piece,
                        page,
                        page_dir,
                        index,
                        size,
                        padding,
                        format,
                        quality,
                        out,
                    )
            elif mode == "lines":
                assert detector is not None and classifier is not None and cutter is not None
                found = detector.boxes_sized(image) if sized else detector.boxes(image)
                detections = [Detection(box, value) for box, value in found]
                page_lines = transcript.for_page(
                    records, source=page.source, source_id=page.source_id, page=page.number
                )
                if not page_lines:
                    typer.echo(f"{page.source.name} p{page.number}: no transcribed lines", err=True)
                    skipped += 1
                    continue
                placements = cutter.cut(page_lines, detections, image, classifier)
                index = 0
                for line in page_lines:
                    for placement in placements.get(line.id, []):
                        if placement.box is None or (accepted_only and not placement.accepted):
                            continue
                        index += 1
                        crop_count += _write_placement(
                            manifest,
                            image,
                            paper,
                            placement,
                            line,
                            page,
                            page_dir,
                            index,
                            size,
                            padding,
                            format,
                            quality,
                            out,
                        )
            else:
                page_lines = transcript.for_page(
                    records, source=page.source, source_id=page.source_id, page=page.number
                )
                if not page_lines:
                    typer.echo(f"{page.source.name} p{page.number}: no line boxes", err=True)
                    skipped += 1
                    continue
                boxes = typeset.cut_typeset_page(image, page_lines)
                if not boxes:
                    typer.echo(f"{page.source.name} p{page.number}: no characters found", err=True)
                    skipped += 1
                    continue
                for index, box in enumerate(boxes, start=1):
                    crop_count += _write_box(
                        manifest,
                        image,
                        paper,
                        box,
                        page,
                        page_dir,
                        index,
                        size,
                        padding,
                        format,
                        quality,
                        out,
                    )
            typer.echo(f"{page.source.name} p{page.number:<4} {page_count:>5} pages  {crop_count:>7} crops")
    finally:
        manifest.close(
            {
                "tool": "glyph-cutter",
                "version": VERSION,
                "mode": mode,
                "options": {
                    "dpi": dpi,
                    "pages": pages,
                    "reading": reading,
                    "size": size,
                    "padding": padding,
                    "format": format,
                    "quality": quality,
                    "score": score,
                    "nms": nms,
                    "sized": sized,
                    "layout": use_layout,
                    "style": style,
                    "margin": margin,
                    "min_prob": min_prob,
                    "accepted_only": accepted_only,
                },
                "models": models.describe(directory) if directory is not None else None,
                "sources": [str(path) for path in inputs],
                "pages": page_count,
                "crops": crop_count,
                "skipped": skipped,
                "seconds": round(time.time() - started, 1),
            }
        )
    typer.echo(f"{crop_count} crops from {page_count} pages -> {out / 'manifest.jsonl'}")


def _common_row(page: Page, image, out: Path, path: Path, square: Box, size: tuple[int, int]) -> dict:
    return {
        "source": str(page.source),
        "source_id": page.source_id,
        "page": page.number,
        "page_size": [image.width, image.height],
        "file": str(path.relative_to(out)),
        "crop": [int(square.x), int(square.y), int(square.w)],
        "size": [size[0], size[1]],
    }


def _write_box(
    manifest: crop.Manifest,
    image,
    paper,
    box: Box,
    page: Page,
    page_dir: Path,
    index: int,
    size: int,
    padding: float,
    format: str,
    quality: int,
    out: Path,
) -> int:
    square_image, square = crop.crop_square(image, box, padding=padding, size=size, paper=paper)
    path = page_dir / f"{index:04d}.{crop.extension(format)}"
    crop.save_crop(square_image, path, format=format, quality=quality)
    manifest.add(
        {
            "mode": "typeset",
            **_common_row(page, image, out, path, square, square_image.size),
            "index": index,
            "box": [round(box.x), round(box.y), round(box.w), round(box.h)],
        }
    )
    return 1


def _write_piece(
    manifest: crop.Manifest,
    image,
    paper,
    piece: Piece,
    page: Page,
    page_dir: Path,
    index: int,
    size: int,
    padding: float,
    format: str,
    quality: int,
    out: Path,
) -> int:
    square_image, square = crop.crop_square(image, piece.box, padding=padding, size=size, paper=paper)
    path = page_dir / f"{index:04d}.{crop.extension(format)}"
    crop.save_crop(square_image, path, format=format, quality=quality)
    manifest.add(
        {
            "mode": "page",
            **_common_row(page, image, out, path, square, square_image.size),
            "index": index,
            "box": [round(piece.box.x), round(piece.box.y), round(piece.box.w), round(piece.box.h)],
            "probability": round(piece.probability, 6),
            "kind": piece.kind,
            "detections": list(piece.detections),
        }
    )
    return 1


def _write_placement(
    manifest: crop.Manifest,
    image,
    paper,
    placement: Placement,
    line,
    page: Page,
    page_dir: Path,
    index: int,
    size: int,
    padding: float,
    format: str,
    quality: int,
    out: Path,
) -> int:
    square_image, square = crop.crop_square(image, placement.box, padding=padding, size=size, paper=paper)
    path = page_dir / f"{index:04d}.{crop.extension(format)}"
    crop.save_crop(square_image, path, format=format, quality=quality)
    manifest.add(
        {
            "mode": "lines",
            **_common_row(page, image, out, path, square, square_image.size),
            "index": index,
            "line": line.id,
            "seq": line.seq,
            "text": placement.token.text,
            "box": [
                round(placement.box.x),
                round(placement.box.y),
                round(placement.box.w),
                round(placement.box.h),
            ],
            "kind": placement.kind,
            "accepted": placement.accepted,
            "probability": round(placement.probability, 6),
        }
    )
    return 1


@app.command("layout")
def inspect_layout(
    inputs: Annotated[list[Path], typer.Argument(help="PDF, image, or directory of images")],
    out: Annotated[Path, typer.Option(help="directory for layout.jsonl and optional overlays")] = Path(
        "layout-out"
    ),
    dpi: Annotated[int, typer.Option(min=72, max=1200, help="PDF rendering resolution")] = 300,
    pages: Annotated[str | None, typer.Option(help="pages to read, e.g. 1-5,8")] = None,
    max_pages: Annotated[int | None, typer.Option(help="stop after this many pages")] = None,
    overlay: Annotated[
        bool, typer.Option("--overlay/--no-overlay", help="save debug layout overlays")
    ] = True,
) -> None:
    """Detect outside-book areas, pages, book borders (kyokaku) and inner text areas."""
    try:
        selected = parse_pages(pages)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    out.mkdir(parents=True, exist_ok=True)
    if overlay:
        (out / "overlays").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "layout.jsonl"
    count = 0
    with manifest_path.open("w", encoding="utf-8") as handle:
        for page in iter_pages(inputs, dpi=dpi, pages=selected, max_pages=max_pages):
            count += 1
            res = layout.analyze(page.image)
            row = {
                "source": str(page.source),
                "source_id": page.source_id,
                "page": page.number,
                "page_size": list(res.page_size),
                "is_spread": res.is_spread,
                "has_border": res.has_border,
                "page_box": list(res.page_box.rounded()),
                "gutter_box": list(res.gutter_box.rounded()) if res.gutter_box else None,
                "border_boxes": [list(b.rounded()) for b in res.border_boxes],
                "inner_areas": [list(b.rounded()) for b in res.inner_areas],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if overlay:
                vis = layout.draw_debug(page.image, res)
                vis.save(out / "overlays" / f"{page.source_id}_p{page.number:04d}.jpg", quality=88)
    typer.echo(f"{count} pages -> {manifest_path}")


@app.command("annotate")
def annotate_layout(
    source: Annotated[Path, typer.Argument(help="directory of page images or benchmark JSONL")],
    out: Annotated[Path, typer.Option(help="JSONL file to save human annotations")] = Path(
        "annotations.jsonl"
    ),
    host: Annotated[str, typer.Option(help="bind host")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1024, max=65535, help="HTTP port")] = 8765,
    limit: Annotated[int, typer.Option(min=1, help="maximum pages to load")] = 40,
    diverse: Annotated[
        bool, typer.Option("--diverse/--sequential", help="round-robin across books for JSONL inputs")
    ] = True,
) -> None:
    """Launch a local browser UI to judge and correct page, border and inner-area boxes."""
    annotate.serve(source, out, host=host, port=port, limit=limit, diverse=diverse)


@app.command("headwords")
def cut_headwords(
    inputs: Annotated[list[Path], typer.Argument(help="PDF, image, or directory of images")],
    out: Annotated[Path, typer.Option(help="directory for crops, manifest.jsonl and run.json")] = Path("out"),
    specialist: Annotated[
        str, typer.Option(help="named specialist headword model (e.g. couvreur)")
    ] = "couvreur",
    model_path: Annotated[
        Path | None, typer.Option("--model", help="local ONNX path overriding --specialist")
    ] = None,
    models_dir: Annotated[
        Path | None, typer.Option("--models", help="directory holding downloaded model files")
    ] = None,
    fetch: Annotated[
        bool, typer.Option("--fetch/--no-fetch", help="download specialist model if absent")
    ] = False,
    dpi: Annotated[int, typer.Option(min=72, max=1200, help="PDF rendering resolution")] = 300,
    pages: Annotated[str | None, typer.Option(help="pages to read, e.g. 1-5,8")] = None,
    max_pages: Annotated[int | None, typer.Option(help="stop after this many pages")] = None,
    order: Annotated[
        str, typer.Option(help="reading order: three-column, ltr, rtl or none")
    ] = "three-column",
    score: Annotated[float, typer.Option(min=0.0, max=1.0, help="minimum headword center score")] = 0.45,
    nms: Annotated[float, typer.Option(min=0.0, max=1.0, help="IoU cutoff for duplicate suppression")] = 0.35,
    size: Annotated[
        int, typer.Option(min=0, max=4096, help="side of an output crop in pixels; 0 keeps source square")
    ] = 0,
    padding: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="paper added to each side, as a share of the box")
    ] = 0.12,
    format: Annotated[str, typer.Option(help="png, jpeg or webp")] = "png",
    quality: Annotated[int, typer.Option(min=1, max=100, help="JPEG or WebP quality")] = 92,
    device: Annotated[str, typer.Option(help="auto, cpu or cuda")] = "auto",
) -> None:
    """Cut dictionary headwords (字頭) using a specialized 1-class stride-4 FPN ONNX model."""
    if order not in ("three-column", "ltr", "rtl", "none"):
        raise typer.BadParameter(f"order must be three-column, ltr, rtl or none, got {order!r}")
    if format.lower() not in ("png", "jpeg", "jpg", "webp"):
        raise typer.BadParameter(f"format must be png, jpeg or webp, got {format!r}")
    if device not in ("auto", "cpu", "cuda"):
        raise typer.BadParameter(f"device must be auto, cpu or cuda, got {device!r}")
    try:
        selected = parse_pages(pages)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    if model_path is not None:
        onnx_path = model_path.expanduser()
        if not onnx_path.is_file():
            typer.echo(f"model not found: {onnx_path}", err=True)
            raise typer.Exit(1)
    else:
        try:
            onnx_path = models.ensure_specialist(
                specialist,
                models_dir,
                download=fetch,
                progress=models.progress_to_stderr() if fetch else None,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error

    try:
        detector = headwords.HeadwordDetector(
            onnx_path,
            providers=_providers(device),
            score_threshold=score,
            nms_iou=nms,
        )
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("onnxruntime"):
            typer.echo(
                "onnxruntime is not installed; install glyph-cutter[cpu] or glyph-cutter[gpu]",
                err=True,
            )
            raise typer.Exit(1) from error
        raise

    started = time.time()
    manifest = crop.Manifest(out)
    crop_count = 0
    page_count = 0
    try:
        for page in iter_pages(inputs, dpi=dpi, pages=selected, max_pages=max_pages):
            page_count += 1
            image = page.image
            paper = crop.paper_colour(image)
            page_dir = out / "crops" / page.source_id / f"p{page.number:04d}"
            dets = detector.detect(image, order=order)
            for index, det in enumerate(dets, start=1):
                square = crop.square(det.box, image.size, padding=padding)
                cut_im = crop.cut(image, square, size=size, paper=paper)
                file_path = crop.save(cut_im, page_dir / f"{index:04d}", fmt=format, quality=quality)
                manifest.add(
                    {
                        "source": str(page.source),
                        "source_id": page.source_id,
                        "page": page.number,
                        "index": index,
                        "box": list(det.box.rounded()),
                        "square": list(square.rounded()),
                        "page_size": list(image.size),
                        "score": round(det.score, 4),
                        "crop": str(file_path.relative_to(out)),
                    }
                )
                crop_count += 1
    finally:
        manifest.close()

    run_info = {
        "version": VERSION,
        "mode": "headwords",
        "model": str(onnx_path),
        "pages": page_count,
        "crops": crop_count,
        "score": score,
        "nms": nms,
        "order": order,
        "padding": padding,
        "size": size,
        "seconds": round(time.time() - started, 2),
    }
    (out / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"{page_count} pages, {crop_count} headword crops -> {out} ({run_info['seconds']}s)")


@app.command("info")
def info() -> None:
    """Print the version, the default model directory and the model checksums."""
    typer.echo(
        json.dumps({"version": VERSION, "models": str(models.default_directory())}, ensure_ascii=False)
    )
    typer.echo(models.index())


@app.command("version")
def version() -> None:
    """Print the version."""
    typer.echo(VERSION)
