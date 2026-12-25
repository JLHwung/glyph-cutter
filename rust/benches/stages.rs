//! Times each stage of a cut on the golden test page. No stage needs a download, except the models'
//! own, which run when `GLYPH_CUTTER_MODELS` names a directory that holds them.
//!
//! `tools/bench.py stages` times the same stages in Python and prints both.

use std::hint::black_box;
use std::path::Path;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use glyph_cutter::classify::{Classifier, Classify};
use glyph_cutter::codec::{self, Format};
use glyph_cutter::detect::{Detector, FindBoxes};
use glyph_cutter::ink::{PageInk, ink_map};
use glyph_cutter::layout::{self, Profile};
use glyph_cutter::onnx::Device;
use glyph_cutter::schema::{Line, Rect};
use glyph_cutter::{crop, typeset};
use serde_json::Value;

/// Crops in one classifier batch.
const BATCH: usize = 64;

fn rect(value: &Value) -> Rect {
    let side = |at: usize| value[at].as_f64().expect("a box side");
    Rect::new(side(0), side(1), side(2), side(3))
}

fn stages(c: &mut Criterion) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden");
    let given = std::fs::read_to_string(folder.join("given.json")).expect("reading given.json");
    let given: Value = serde_json::from_str(&given).expect("parsing given.json");
    let bytes = std::fs::read(folder.join("page.jpg")).expect("reading page.jpg");
    let page = codec::decode(&bytes).expect("decoding page.jpg");
    let lines: Vec<Line> = given["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(at, line)| Line {
            id: at.to_string(),
            text: String::new(),
            vertical: true,
            rect: Some(rect(&line["box"])),
            seq: at + 1,
        })
        .collect();
    let boxes: Vec<Rect> = given["boxes"].as_array().into_iter().flatten().map(rect).collect();
    let paper = crop::paper_colour(&page);

    let mut group = c.benchmark_group("stages");
    group.sample_size(20).warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(2));
    group.bench_function("decode_jpeg", |b| b.iter(|| codec::decode(black_box(&bytes))));
    group.bench_function("ink_map", |b| b.iter(|| PageInk::new(ink_map(black_box(&page)))));
    group.bench_function("layout", |b| b.iter(|| layout::analyze(black_box(&page), Profile::Auto)));
    group.bench_function("typeset", |b| b.iter(|| typeset::cut_typeset_page(black_box(&page), &lines, &[])));
    group.bench_function("crop_384", |b| {
        b.iter(|| crop::crop_square(black_box(&page), &boxes[0], 0.08, 384, paper))
    });
    let (cut, _) = crop::crop_square(&page, &boxes[0], 0.08, 384, paper);
    for (name, format) in [("png_384", Format::Png), ("jpeg_384", Format::Jpeg), ("webp_384", Format::Webp)] {
        group.bench_function(name, |b| b.iter(|| codec::encode(black_box(&cut), format, 92)));
    }

    if let Some(models) = std::env::var_os("GLYPH_CUTTER_MODELS") {
        let models = Path::new(&models);
        let mut detector =
            Detector::load(&models.join("detector.onnx"), 0.02, 0.2, Device::Cpu).expect("the detector");
        let mut classifier =
            Classifier::load(&models.join("classifier.onnx"), Device::Cpu).expect("the classifier");
        let crops: Vec<_> = (0..BATCH)
            .map(|at| crop::crop_square(&page, &boxes[at % boxes.len()], 0.08, 0, paper).0)
            .collect();
        group.sample_size(10).measurement_time(Duration::from_secs(8));
        group.bench_function("detect_page", |b| b.iter(|| detector.boxes(black_box(&page))));
        group.bench_function("classify_64", |b| b.iter(|| classifier.probabilities(black_box(&crops))));
    }
    group.finish();
}

criterion_group!(benches, stages);
criterion_main!(benches);
