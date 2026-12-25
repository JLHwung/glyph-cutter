//! The `glyph-cutter` command line.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::error::ErrorKind;
use clap::{Args, CommandFactory, Parser, Subcommand};
use serde_json::{Value, json};

use crate::classify::Classifier;
use crate::codec::{self, Format};
use crate::crop::{self, Manifest};
use crate::cut::Cutter;
use crate::detect::{Detector, FindBoxes};
use crate::headwords::{HeadwordDetector, Order};
use crate::json::{dumps, dumps_indented};
use crate::layout::{self, Profile};
use crate::num::round_digits;
use crate::onnx::Device;
use crate::pool::{self, cores};
use crate::raster::Rgb;
use crate::schema::Rect;
use crate::segment::{self, Reading, Style};
use crate::sources::{Page, Selection, each_page, expand_user, normal_path, parse_pages};
use crate::{annotate, models, transcript, typeset};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Cut square character crops out of scanned classical books.
#[derive(Parser)]
#[command(name = "glyph-cutter", arg_required_else_help = true, disable_help_subcommand = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download the detector, classifier and cutter models, or a named specialist model
    Fetch(FetchArgs),
    /// Cut characters from the pages of a book into square crops
    Cut(CutArgs),
    /// Detect outside-book areas, pages, book borders (kyokaku) and inner text areas
    Layout(LayoutArgs),
    /// Launch a local browser UI to judge and correct page, border and inner-area boxes
    Annotate(AnnotateArgs),
    /// Cut dictionary headwords (字頭) with a specialised single-class ONNX model
    Headwords(HeadwordArgs),
    /// Print the version, the default model directory and the model checksums
    Info,
    /// Print the version
    Version,
}

#[derive(Args)]
#[command(args_override_self = true)]
struct FetchArgs {
    /// Directory to put the model files in
    #[arg(long = "models", value_name = "PATH")]
    models_dir: Option<PathBuf>,
    /// Download a named specialist headword model (e.g. couvreur)
    #[arg(long, value_name = "NAME")]
    specialist: Option<String>,
    /// Download every file again
    #[arg(long, overrides_with = "no_force")]
    force: bool,
    #[arg(long, hide = true)]
    no_force: bool,
}

/// The pages a command reads.
#[derive(Args)]
struct PageArgs {
    /// PDF, image, or directory of images
    #[arg(required = true, value_name = "INPUTS")]
    inputs: Vec<PathBuf>,
    /// PDF rendering resolution
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u32).range(72..=1200))]
    dpi: u32,
    /// Pages to read, e.g. 1-5,8
    #[arg(long)]
    pages: Option<String>,
    /// Stop after this many pages
    #[arg(long, value_name = "COUNT", allow_negative_numbers = true)]
    max_pages: Option<i64>,
}

impl PageArgs {
    fn selection(&self) -> Selection {
        let pages = parse_pages(self.pages.as_deref()).unwrap_or_else(|error| refuse(&error.to_string()));
        Selection { dpi: self.dpi, pages, max_pages: self.max_pages }
    }

    fn sources(&self) -> Vec<String> {
        self.inputs.iter().map(|path| text(path)).collect()
    }
}

/// How crops are written.
#[derive(Args)]
struct CropArgs {
    /// png, jpeg or webp
    #[arg(long, default_value = "png")]
    format: String,
    /// JPEG or WebP quality
    #[arg(long, default_value_t = 92, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
    /// auto, cpu or cuda
    #[arg(long, default_value = "auto")]
    device: String,
}

impl CropArgs {
    fn format(&self) -> Format {
        match self.format.to_lowercase().as_str() {
            "png" => Format::Png,
            "jpeg" | "jpg" => Format::Jpeg,
            "webp" => Format::Webp,
            _ => refuse(&format!("format must be png, jpeg or webp, got '{}'", self.format)),
        }
    }

    fn device(&self) -> Device {
        match self.device.as_str() {
            "auto" => Device::Auto,
            "cpu" => Device::Cpu,
            "cuda" => Device::Cuda,
            other => refuse(&format!("device must be auto, cpu or cuda, got '{other}'")),
        }
    }
}

#[derive(Args)]
#[command(args_override_self = true)]
struct CutArgs {
    #[command(flatten)]
    pages: PageArgs,
    #[command(flatten)]
    crops: CropArgs,
    /// Directory for crops, manifest.jsonl and run.json
    #[arg(long, default_value = "out", value_name = "PATH")]
    out: PathBuf,
    /// page: cut a page with no transcription; lines: cut supplied transcribed lines; typeset: cut
    /// pixel-only from supplied line boxes
    #[arg(long, default_value = "page")]
    mode: String,
    /// JSON or JSONL line boxes for --mode lines or --mode typeset
    #[arg(long, value_name = "PATH")]
    lines: Option<PathBuf>,
    /// Directory holding the model files
    #[arg(long = "models", value_name = "PATH")]
    models_dir: Option<PathBuf>,
    /// Download missing model files
    #[arg(long, overrides_with = "no_fetch")]
    fetch: bool,
    #[arg(long, hide = true)]
    no_fetch: bool,
    /// Page mode: rtl, ltr or none: the order crops are numbered in
    #[arg(long, default_value = "rtl")]
    reading: String,
    /// Side of an output crop in pixels; 0 keeps the source square
    #[arg(long, default_value_t = 384, value_parser = clap::value_parser!(u32).range(0..=4096))]
    size: u32,
    /// Paper added to each side, as a share of the box
    #[arg(long, default_value_t = 0.08, value_parser = share)]
    padding: f64,
    /// Lowest detector score kept
    #[arg(long, default_value_t = 0.02, value_parser = share)]
    score: f64,
    /// IoU above which a duplicate detection is dropped
    #[arg(long, default_value_t = 0.2, value_parser = share)]
    nms: f64,
    /// Detect at the page's own size, without enlarging a page of small writing first
    #[arg(long, overrides_with = "sized")]
    no_sized: bool,
    #[arg(long, hide = true)]
    sized: bool,
    /// Cut the whole page, without finding its borders and inner areas first
    #[arg(long, overrides_with = "layout")]
    no_layout: bool,
    #[arg(long, hide = true)]
    layout: bool,
    /// Page mode: script regularity route ('auto', 'kai', or 'cursive')
    #[arg(long, default_value = "auto")]
    style: String,
    /// Page mode: override the log-odds margin required to split or merge boxes (default: by style)
    #[arg(long, value_parser = margin)]
    margin: Option<f64>,
    /// Page mode: override the framing probability cutoff (default: by style)
    #[arg(long, value_parser = share)]
    min_prob: Option<f64>,
    /// Lines mode: keep every placement, not only the accepted ones
    #[arg(long, overrides_with = "accepted")]
    all: bool,
    #[arg(long, hide = true)]
    accepted: bool,
}

#[derive(Args)]
#[command(args_override_self = true)]
struct LayoutArgs {
    #[command(flatten)]
    pages: PageArgs,
    /// Directory for layout.jsonl and optional overlays
    #[arg(long, default_value = "layout-out", value_name = "PATH")]
    out: PathBuf,
    /// Save no debug layout overlays
    #[arg(long, overrides_with = "overlay")]
    no_overlay: bool,
    #[arg(long, hide = true)]
    overlay: bool,
}

#[derive(Args)]
#[command(args_override_self = true)]
struct AnnotateArgs {
    /// Directory of page images or benchmark JSONL
    source: PathBuf,
    /// JSONL file to save human annotations
    #[arg(long, default_value = "annotations.jsonl", value_name = "PATH")]
    out: PathBuf,
    /// Bind host
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// HTTP port
    #[arg(long, default_value_t = 8765, value_parser = clap::value_parser!(u16).range(1024..))]
    port: u16,
    /// Maximum pages to load
    #[arg(long, default_value_t = 40, value_parser = clap::value_parser!(u32).range(1..))]
    limit: u32,
    /// Take a JSONL listing in its own order, not round-robin across books
    #[arg(long, overrides_with = "diverse")]
    sequential: bool,
    #[arg(long, hide = true)]
    diverse: bool,
}

#[derive(Args)]
#[command(args_override_self = true)]
struct HeadwordArgs {
    #[command(flatten)]
    pages: PageArgs,
    #[command(flatten)]
    crops: CropArgs,
    /// Directory for crops, manifest.jsonl and run.json
    #[arg(long, default_value = "out", value_name = "PATH")]
    out: PathBuf,
    /// Named specialist headword model (e.g. couvreur)
    #[arg(long, default_value = "couvreur", value_name = "NAME")]
    specialist: String,
    /// Local ONNX path overriding --specialist
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,
    /// Directory holding downloaded model files
    #[arg(long = "models", value_name = "PATH")]
    models_dir: Option<PathBuf>,
    /// Download the specialist model if absent
    #[arg(long, overrides_with = "no_fetch")]
    fetch: bool,
    #[arg(long, hide = true)]
    no_fetch: bool,
    /// Reading order: three-column, ltr, rtl or none
    #[arg(long, default_value = "three-column")]
    order: String,
    /// Minimum headword centre score
    #[arg(long, default_value_t = 0.45, value_parser = share)]
    score: f64,
    /// IoU cutoff for duplicate suppression
    #[arg(long, default_value_t = 0.35, value_parser = share)]
    nms: f64,
    /// Side of an output crop in pixels; 0 keeps the source square
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=4096))]
    size: u32,
    /// Paper added to each side, as a share of the box
    #[arg(long, default_value_t = 0.12, value_parser = share)]
    padding: f64,
}

fn between(text: &str, most: f64) -> Result<f64, String> {
    let value: f64 = text.parse().map_err(|_| "not a number".to_owned())?;
    if (0.0..=most).contains(&value) { Ok(value) } else { Err(format!("must be between 0 and {most}")) }
}

fn share(text: &str) -> Result<f64, String> {
    between(text, 1.0)
}

fn margin(text: &str) -> Result<f64, String> {
    between(text, 5.0)
}

/// Ends the program over a parameter with no meaning, as clap does over one it cannot parse.
fn refuse(message: &str) -> ! {
    Cli::command().error(ErrorKind::InvalidValue, message).exit()
}

fn say(line: impl std::fmt::Display) -> Result<()> {
    writeln!(std::io::stdout(), "{line}").context("writing to the standard output")
}

/// A path as Python prints it.
fn text(path: &Path) -> String {
    normal_path(path).display().to_string()
}

/// A count with a comma between thousands.
fn grouped(count: u64) -> String {
    let digits = count.to_string();
    let groups: Vec<&str> =
        digits.as_bytes().rchunks(3).rev().filter_map(|group| std::str::from_utf8(group).ok()).collect();
    groups.join(",")
}

/// Runs the command the program's arguments name.
pub fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Fetch(args) => fetch(&args),
        Command::Cut(args) => cut(&args),
        Command::Layout(args) => layout(&args),
        Command::Annotate(args) => annotate::serve(
            &normal_path(&args.source),
            &normal_path(&args.out),
            &args.host,
            args.port,
            args.limit as usize,
            !args.sequential,
        ),
        Command::Headwords(args) => headwords(&args),
        Command::Info => {
            let models = models::default_directory();
            say(dumps(&json!({"version": VERSION, "models": models.display().to_string()})))?;
            say(dumps_indented(&models::index()))
        }
        Command::Version => say(VERSION),
    }
}

fn fetch(args: &FetchArgs) -> Result<()> {
    let target = args.models_dir.as_deref().map(expand_user).unwrap_or_else(models::default_directory);
    if let Some(name) = &args.specialist {
        let path = models::ensure_specialist(name, Some(&target), true, args.force)?;
        let file = models::specialist(name)?;
        say(format_args!("{:<28} {:>12} bytes  {}", file.name, grouped(file.bytes), &file.sha256[..12]))?;
        return say(format_args!("specialist in {}", path.display()));
    }
    models::ensure(Some(&target), true, args.force)?;
    for file in models::FILES {
        say(format_args!("{:<18} {:>12} bytes  {}", file.name, grouped(file.bytes), &file.sha256[..12]))?;
    }
    say(format_args!("models in {}", target.display()))
}

/// The models of page mode and lines mode.
struct Models {
    directory: PathBuf,
    detector: Detector,
    classifier: Classifier,
    cutter: Cutter,
}

impl Models {
    fn load(args: &CutArgs, device: Device) -> Result<Self> {
        let directory = models::ensure(args.models_dir.as_deref(), args.fetch, false)?;
        say(format_args!("models     {}", directory.display()))?;
        let (detector, classifier) = std::thread::scope(|scope| {
            let classifier = scope.spawn(|| Classifier::load(&directory.join("classifier.onnx"), device));
            let detector = Detector::load(&directory.join("detector.onnx"), args.score, args.nms, device);
            (detector, classifier.join().expect("loading the classifier does not panic"))
        });
        let (detector, classifier) = (detector?, classifier?);
        let cutter = Cutter::load(&directory)?;
        say(format_args!("detector   {}", detector.providers().join(", ")))?;
        say(format_args!("classifier {}", classifier.providers().join(", ")))?;
        Ok(Self { directory, detector, classifier, cutter })
    }

    fn boxes(&mut self, image: &Rgb, sized: bool) -> Result<Vec<crate::schema::Detection>> {
        if sized { self.detector.boxes_sized(image) } else { self.detector.boxes(image) }
    }
}

/// Writes the crops of a run, one page at a time, and their manifest rows.
struct Writer {
    out: PathBuf,
    manifest: Manifest,
    padding: f64,
    size: usize,
    format: Format,
    quality: u8,
    crops: usize,
}

impl Writer {
    /// Writes every box of a page as a numbered crop. `row` describes a crop to the manifest, given the
    /// box's position, the file relative to the output directory, the square cut and the crop's side.
    fn page(
        &mut self,
        page: &Page,
        rects: &[Rect],
        row: impl Fn(usize, String, crop::Square, usize) -> Value,
    ) -> Result<()> {
        let paper = crop::paper_colour(&page.image);
        let folder = format!("crops/{}/p{:04}", page.source_id, page.number);
        let write = |at: usize| -> Result<(String, crop::Square, usize)> {
            let (cut, square) = crop::crop_square(&page.image, &rects[at], self.padding, self.size, paper);
            let file = format!("{folder}/{:04}.{}", at + 1, self.format.extension());
            crop::save_crop(&cut, &self.out.join(&file), self.format, self.quality)?;
            Ok((file, square, cut.width))
        };
        // Compression takes most of a run's time, so every core takes the next crop until none is left.
        let mut workers = vec![(); cores()];
        for (at, crop) in pool::share(&mut workers, rects.len(), |(), at| write(at)).into_iter().enumerate() {
            let (file, square, side) = crop?;
            self.manifest.add(&row(at, file, square, side))?;
            self.crops += 1;
        }
        Ok(())
    }
}

/// The fields every row of a `cut` manifest starts with.
fn common_row(mode: &str, page: &Page, file: String, square: crop::Square, side: usize) -> Value {
    json!({
        "mode": mode,
        "source": page.source.display().to_string(),
        "source_id": page.source_id,
        "page": page.number,
        "page_size": [page.image.width, page.image.height],
        "file": file,
        "crop": [square.x, square.y, square.side],
        "size": [side, side],
    })
}

/// `row` with the fields of `more` after its own.
fn extended(mut row: Value, more: Value) -> Value {
    if let (Value::Object(row), Value::Object(more)) = (&mut row, more) {
        row.extend(more);
    }
    row
}

/// How page mode cuts.
struct PageMode {
    reading: Reading,
    options: segment::Options,
    sized: bool,
    layout: bool,
}

/// Counts of a run.
#[derive(Default)]
struct Tally {
    pages: usize,
    skipped: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Page,
    Lines,
    Typeset,
}

fn cut(args: &CutArgs) -> Result<()> {
    let mode = match args.mode.as_str() {
        "page" => Mode::Page,
        "lines" => Mode::Lines,
        "typeset" => Mode::Typeset,
        other => refuse(&format!("mode must be page, lines or typeset, got '{other}'")),
    };
    if mode != Mode::Page && args.lines.is_none() {
        refuse(&format!("--mode {} needs --lines", args.mode));
    }
    let page_mode = PageMode {
        reading: match args.reading.as_str() {
            "rtl" => Reading::Rtl,
            "ltr" => Reading::Ltr,
            "none" => Reading::None,
            other => refuse(&format!("reading must be rtl, ltr or none, got '{other}'")),
        },
        options: segment::Options {
            style: match args.style.as_str() {
                "auto" => None,
                "kai" => Some(Style::Kai),
                "cursive" => Some(Style::Cursive),
                _ => Some(Style::Other),
            },
            margin: args.margin,
            min_probability: args.min_prob,
        },
        sized: !args.no_sized,
        layout: !args.no_layout,
    };
    let format = args.crops.format();
    let device = args.crops.device();
    let selection = args.pages.selection();
    let records = match &args.lines {
        Some(path) => transcript::load(path, mode != Mode::Typeset)?,
        None => Vec::new(),
    };
    let started = Instant::now();
    let mut models = if mode == Mode::Typeset { None } else { Some(Models::load(args, device)?) };
    let out = normal_path(&args.out);
    let mut writer = Writer {
        manifest: Manifest::create(&out)?,
        out,
        padding: args.padding,
        size: args.size as usize,
        format,
        quality: args.crops.quality,
        crops: 0,
    };
    let mut tally = Tally::default();
    let done = each_page(&args.pages.inputs, &selection, |page| {
        tally.pages += 1;
        let before = writer.crops;
        let nothing = match (&mut models, mode) {
            (Some(models), Mode::Page) => {
                cut_page(&page, models, &page_mode, &mut writer)?;
                "no characters found"
            }
            (Some(models), _) => {
                let lines = transcript::for_page(&records, &page.source, &page.source_id, page.number);
                if !lines.is_empty() {
                    cut_lines(&page, &lines, models, page_mode.sized, !args.all, &mut writer)?;
                }
                // A page whose placements were all refused still counts as cut.
                if lines.is_empty() { "no transcribed lines" } else { "" }
            }
            (None, _) => {
                let lines = transcript::for_page(&records, &page.source, &page.source_id, page.number);
                let rects = typeset::cut_typeset_page(&page.image, &lines, &[]);
                writer.page(&page, &rects, |at, file, square, side| {
                    let row = common_row("typeset", &page, file, square, side);
                    extended(row, json!({"index": at + 1, "box": rects[at].rounded()}))
                })?;
                if lines.is_empty() { "no line boxes" } else { "no characters found" }
            }
        };
        if writer.crops == before && !nothing.is_empty() {
            eprintln!("{} p{}: {nothing}", page.name(), page.number);
            tally.skipped += 1;
            return Ok(());
        }
        let (name, number) = (page.name(), page.number);
        say(format_args!("{name} p{number:<4} {:>5} pages  {:>7} crops", tally.pages, writer.crops))
    });
    let Writer { out, manifest, crops, .. } = writer;
    let run = json!({
        "tool": "glyph-cutter",
        "version": VERSION,
        "mode": args.mode,
        "options": {
            "dpi": args.pages.dpi,
            "pages": args.pages.pages,
            "reading": args.reading,
            "size": args.size,
            "padding": args.padding,
            "format": args.crops.format,
            "quality": args.crops.quality,
            "score": args.score,
            "nms": args.nms,
            "sized": page_mode.sized,
            "layout": page_mode.layout,
            "style": args.style,
            "margin": args.margin,
            "min_prob": args.min_prob,
            "accepted_only": !args.all,
        },
        "models": models.map(|models| models::describe(&models.directory)),
        "sources": args.pages.sources(),
        "pages": tally.pages,
        "crops": crops,
        "skipped": tally.skipped,
        "seconds": round_digits(started.elapsed().as_secs_f64(), 1),
    });
    // A run that failed midway still leaves its record.
    let closed = close(manifest, &out, &run);
    done.and(closed)?;
    say(format_args!("{crops} crops from {} pages -> {}", tally.pages, out.join("manifest.jsonl").display()))
}

/// Closes a manifest and writes the run's record beside it.
fn close(manifest: Manifest, out: &Path, run: &Value) -> Result<()> {
    manifest.close()?;
    let path = out.join("run.json");
    std::fs::write(&path, dumps_indented(run) + "\n").with_context(|| format!("writing {}", path.display()))
}

fn cut_page(page: &Page, models: &mut Models, mode: &PageMode, writer: &mut Writer) -> Result<()> {
    let image = &page.image;
    if models.cutter.framing.is_none() {
        bail!("no frame.json in {}", models.directory.display());
    }
    let detections = if mode.layout { Vec::new() } else { models.boxes(image, mode.sized)? };
    let Models { detector, classifier, cutter, directory } = models;
    let framing =
        cutter.framing.as_ref().with_context(|| format!("no frame.json in {}", directory.display()))?;
    let pieces = if mode.layout {
        let layout = layout::analyze(image, Profile::Auto);
        let (sized, reading) = (mode.sized, mode.reading);
        segment::cut_inner_areas(
            image,
            detector,
            classifier,
            framing,
            &layout,
            sized,
            reading,
            &mode.options,
        )?
    } else {
        let pieces = segment::cut_page(&detections, image, classifier, framing, &mode.options)?;
        segment::ordered(pieces, mode.reading)
    };
    let rects: Vec<Rect> = pieces.iter().map(|piece| piece.rect).collect();
    writer.page(page, &rects, |at, file, square, side| {
        let piece = &pieces[at];
        let row = common_row("page", page, file, square, side);
        extended(
            row,
            json!({
                "index": at + 1,
                "box": piece.rect.rounded(),
                "probability": round_digits(piece.probability, 6),
                "kind": piece.kind.name(),
                "detections": piece.detections,
            }),
        )
    })
}

fn cut_lines(
    page: &Page,
    lines: &[crate::schema::Line],
    models: &mut Models,
    sized: bool,
    accepted_only: bool,
    writer: &mut Writer,
) -> Result<()> {
    let detections = models.boxes(&page.image, sized)?;
    let placements = models.cutter.cut(lines, &detections, &page.image, &mut models.classifier)?;
    let placed: Vec<_> = lines
        .iter()
        .zip(&placements)
        .flat_map(|(line, own)| own.iter().map(move |placement| (line, placement)))
        .filter(|(_, placement)| placement.accepted || !accepted_only)
        .filter_map(|(line, placement)| Some((line, placement, placement.placed?)))
        .collect();
    let rects: Vec<Rect> = placed.iter().map(|(_, _, (rect, _))| *rect).collect();
    writer.page(page, &rects, |at, file, square, side| {
        let (line, placement, (rect, kind)) = placed[at];
        let row = common_row("lines", page, file, square, side);
        extended(
            row,
            json!({
                "index": at + 1,
                "line": line.id,
                "seq": line.seq,
                "text": placement.token.text,
                "box": rect.rounded(),
                "kind": kind.name(),
                "accepted": placement.accepted,
                "probability": round_digits(placement.probability, 6),
            }),
        )
    })
}

fn layout(args: &LayoutArgs) -> Result<()> {
    let selection = args.pages.selection();
    let out = normal_path(&args.out);
    let overlays = out.join("overlays");
    let folder = if args.no_overlay { &out } else { &overlays };
    std::fs::create_dir_all(folder).with_context(|| format!("creating {}", folder.display()))?;
    let path = out.join("layout.jsonl");
    let file = std::fs::File::create(&path).with_context(|| format!("creating {}", path.display()))?;
    let mut rows = std::io::BufWriter::new(file);
    let mut count = 0;
    each_page(&args.pages.inputs, &selection, |page| {
        count += 1;
        let found = layout::analyze(&page.image, Profile::Auto);
        let rounded = |rects: &[Rect]| rects.iter().map(Rect::rounded).collect::<Vec<_>>();
        let row = json!({
            "source": page.source.display().to_string(),
            "source_id": page.source_id,
            "page": page.number,
            "page_size": [found.page_size.0, found.page_size.1],
            "is_spread": found.is_spread,
            "has_border": found.has_border,
            "page_box": found.page_box.rounded(),
            "gutter_box": found.gutter_box.map(|rect| rect.rounded()),
            "border_boxes": rounded(&found.border_boxes),
            "inner_areas": rounded(&found.inner_areas),
        });
        writeln!(rows, "{}", dumps(&row))?;
        if !args.no_overlay {
            let drawn = layout::draw_debug(&page.image, &found, 1000);
            let bytes = codec::encode_jpeg(&drawn, 88, turbojpeg::Subsamp::Sub2x2, false)?;
            let path = overlays.join(format!("{}_p{:04}.jpg", page.source_id, page.number));
            std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
        }
        Ok(())
    })?;
    rows.flush()?;
    say(format_args!("{count} pages -> {}", path.display()))
}

fn headwords(args: &HeadwordArgs) -> Result<()> {
    let order = match args.order.as_str() {
        "three-column" => Order::ThreeColumn,
        "ltr" => Order::Ltr,
        "rtl" => Order::Rtl,
        "none" => Order::None,
        other => refuse(&format!("order must be three-column, ltr, rtl or none, got '{other}'")),
    };
    let format = args.crops.format();
    let device = args.crops.device();
    let selection = args.pages.selection();
    let model = match &args.model {
        Some(path) => {
            let path = expand_user(path);
            if !path.is_file() {
                bail!("model not found: {}", path.display());
            }
            path
        }
        None => models::ensure_specialist(&args.specialist, args.models_dir.as_deref(), args.fetch, false)?,
    };
    let mut detector = HeadwordDetector::load(&model, args.score, args.nms, device)?;
    let started = Instant::now();
    let out = normal_path(&args.out);
    let mut writer = Writer {
        manifest: Manifest::create(&out)?,
        out,
        padding: args.padding,
        size: args.size as usize,
        format,
        quality: args.crops.quality,
        crops: 0,
    };
    let mut pages = 0;
    let done = each_page(&args.pages.inputs, &selection, |page| {
        pages += 1;
        let found = detector.detect(&page.image, order)?;
        let rects: Vec<Rect> = found.iter().map(|found| found.rect).collect();
        writer.page(&page, &rects, |at, file, square, _| {
            json!({
                "source": page.source.display().to_string(),
                "source_id": page.source_id,
                "page": page.number,
                "index": at + 1,
                "box": rects[at].rounded(),
                "square": [square.x, square.y, square.side as i64, square.side as i64],
                "page_size": [page.image.width, page.image.height],
                "score": round_digits(found[at].score, 4),
                "crop": file,
            })
        })
    });
    let seconds = round_digits(started.elapsed().as_secs_f64(), 2);
    let Writer { out, manifest, crops, .. } = writer;
    if let Err(error) = done {
        manifest.close()?;
        return Err(error);
    }
    let run = json!({
        "version": VERSION,
        "mode": "headwords",
        "model": model.display().to_string(),
        "pages": pages,
        "crops": crops,
        "score": args.score,
        "nms": args.nms,
        "order": args.order,
        "padding": args.padding,
        "size": args.size,
        "seconds": seconds,
    });
    close(manifest, &out, &run)?;
    let seconds = crate::json::float(seconds);
    say(format_args!("{pages} pages, {crops} headword crops -> {} ({seconds}s)", out.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut_args(line: &str) -> Result<CutArgs, clap::Error> {
        match Cli::try_parse_from(["glyph-cutter", "cut"].into_iter().chain(line.split(' ')))?.command {
            Command::Cut(args) => Ok(args),
            _ => unreachable!("cut was named"),
        }
    }

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn the_last_of_a_pair_of_flags_wins() {
        let args =
            cut_args("a.png --no-layout --layout --fetch --no-fetch --accepted --all --size 1 --size 2");
        let args = args.unwrap();
        assert!(!args.no_layout && !args.fetch && args.all);
        assert_eq!(args.size, 2);
        assert!(cut_args("a.png --layout --no-layout").unwrap().no_layout);
    }

    #[test]
    fn values_out_of_range_are_refused() {
        for line in
            ["a.png --size 4097", "a.png --padding 1.1", "a.png --dpi 71", "a.png --margin nan", "--size 2"]
        {
            assert_eq!(cut_args(line).err().map(|error| error.exit_code()), Some(2), "{line}");
        }
    }

    #[test]
    fn counts_are_grouped() {
        assert_eq!([0, 999, 41170, 80845313].map(grouped), ["0", "999", "41,170", "80,845,313"]);
    }
}
