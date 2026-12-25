//! Holds the port to what the Python package gives on a drawn page. `tools/golden.py` records it.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Result;
use glyph_cutter::classify::Classify;
use glyph_cutter::cut::{Cutter, Logistic};
use glyph_cutter::detect::FindBoxes;
use glyph_cutter::layout::{self, Profile};
use glyph_cutter::raster::Rgb;
use glyph_cutter::schema::{Detection, Line, PageLayout, Piece, Rect};
use glyph_cutter::segment::{self, Options, Reading, Style};
use glyph_cutter::{codec, crop, typeset};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// How far a probability may lie from Python's: NumPy sums and exponentiates in its own way.
const TOLERANCE: f64 = 1e-9;

static EXPECTED: LazyLock<Value> = LazyLock::new(|| {
    let text = std::fs::read_to_string(folder().join("expected.json")).expect("reading expected.json");
    serde_json::from_str(&text).expect("parsing expected.json")
});
static PAGE: LazyLock<Rgb> =
    LazyLock::new(|| codec::open(&folder().join("page.jpg")).expect("reading page.jpg"));

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or_else(|| panic!("not a number: {value}"))
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap_or_else(|| panic!("not a list: {value}"))
}

fn rect(value: &Value) -> Rect {
    let sides = list(value);
    Rect::new(number(&sides[0]), number(&sides[1]), number(&sides[2]), number(&sides[3]))
}

fn rects(value: &Value) -> Vec<Rect> {
    list(value).iter().map(rect).collect()
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn detections() -> Vec<Detection> {
    let found = list(&EXPECTED["detections"]).iter();
    found.map(|found| Detection { rect: rect(&found["box"]), score: number(&found["score"]) }).collect()
}

fn lines() -> Vec<Line> {
    let line = |(at, line): (usize, &Value)| Line {
        id: at.to_string(),
        text: line["text"].as_str().expect("a line's text").to_owned(),
        vertical: true,
        rect: Some(rect(&line["box"])),
        seq: at + 1,
    };
    list(&EXPECTED["lines"]).iter().enumerate().map(line).collect()
}

fn framing() -> Logistic {
    Logistic::parse(&EXPECTED["models"]["frame"]).expect("the framing model")
}

/// The classifier of `tools/golden.py`: probabilities from a crop's mean grey.
struct MeanGrey(Vec<String>);

impl MeanGrey {
    fn new() -> Self {
        Self::naming("天地玄のゝ")
    }

    fn naming(classes: &str) -> Self {
        Self(classes.chars().map(String::from).chain(["other".into()]).collect())
    }
}

impl Classify for MeanGrey {
    fn classes(&self) -> &[String] {
        &self.0
    }

    fn probabilities(&mut self, crops: &[Rgb]) -> Result<Vec<Vec<f64>>> {
        let row = |image: &Rgb| {
            let sum: u64 = image.data.iter().map(|&value| value as u64).sum();
            let mean = sum as f64 / (image.data.len() * 255) as f64;
            vec![mean * 0.5, (1.0 - mean) * 0.5, mean * 0.2, (1.0 - mean) * 0.3, 0.05, 0.2 + mean * 0.1]
        };
        Ok(crops.iter().map(row).collect())
    }
}

/// Returns the recorded boxes that lie in the page's one inner area.
struct Recorded {
    origin: (f64, f64),
    detections: Vec<Detection>,
}

impl FindBoxes for Recorded {
    fn boxes(&mut self, image: &Rgb) -> Result<Vec<Detection>> {
        let (x, y) = self.origin;
        let (x2, y2) = (x + image.width as f64, y + image.height as f64);
        let inside = |r: &Rect| x <= r.x && y <= r.y && r.x2() <= x2 && r.y2() <= y2;
        let shifted = |r: Rect| Rect::new(r.x - x, r.y - y, r.w, r.h);
        let own = self.detections.iter().filter(|found| inside(&found.rect));
        Ok(own.map(|found| Detection { rect: shifted(found.rect), ..*found }).collect())
    }

    fn boxes_sized(&mut self, image: &Rgb) -> Result<Vec<Detection>> {
        self.boxes(image)
    }
}

fn assert_pieces(name: &str, got: &[Piece], want: &Value) {
    let want = list(want);
    assert_eq!(got.len(), want.len(), "{name}: the number of pieces");
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        assert_eq!(got.rect, rect(&want["box"]), "{name}: box {at}");
        assert_eq!(got.kind.name(), want["kind"], "{name}: kind {at}");
        let away = (got.probability - number(&want["probability"])).abs();
        assert!(away < TOLERANCE, "{name}: probability {at} is {away:e} away");
        let detections: Vec<u64> = list(&want["detections"]).iter().filter_map(Value::as_u64).collect();
        assert_eq!(
            got.detections,
            detections.iter().map(|&at| at as usize).collect::<Vec<_>>(),
            "{name}: {at}"
        );
    }
}

#[test]
fn a_jpeg_decodes_to_the_same_pixels() {
    assert_eq!(sha256(&PAGE.data), EXPECTED["page_sha256"]);
}

#[test]
fn layout_finds_the_same_page() {
    let PageLayout { page_box, gutter_box, border_boxes, inner_areas, is_spread, has_border, .. } =
        layout::analyze(&PAGE, Profile::Auto);
    let want = &EXPECTED["layout"];
    assert_eq!(page_box, rect(&want["page_box"]));
    assert_eq!(gutter_box, want["gutter_box"].as_array().map(|_| rect(&want["gutter_box"])));
    assert_eq!(border_boxes, rects(&want["border_boxes"]));
    assert_eq!(inner_areas, rects(&want["inner_areas"]));
    assert_eq!((is_spread, has_border), (want["is_spread"] == true, want["has_border"] == true));
}

#[test]
fn crops_have_the_same_pixels() {
    let paper = crop::paper_colour(&PAGE);
    assert_eq!(Value::from(paper.to_vec()), EXPECTED["paper"]);
    for want in list(&EXPECTED["crops"]) {
        let size = number(&want["size"]) as usize;
        let (cut, square) =
            crop::crop_square(&PAGE, &rect(&want["box"]), number(&want["padding"]), size, paper);
        assert_eq!(Value::from(vec![square.x, square.y, square.side as i64]), want["square"]);
        assert_eq!(sha256(&cut.data), want["sha256"], "{want}");
    }
}

#[test]
fn typeset_lines_cut_the_same() {
    assert_eq!(typeset::cut_typeset_page(&PAGE, &lines(), &[]), rects(&EXPECTED["typeset"]));
}

#[test]
fn an_untranscribed_page_cuts_the_same_in_every_style() {
    let styles = [
        ("auto", None),
        ("kai", Some(Style::Kai)),
        ("cursive", Some(Style::Cursive)),
        ("print", Some(Style::Other)),
    ];
    for (name, style) in styles {
        let options = Options { style, ..Options::default() };
        let pieces = segment::cut_page(&detections(), &PAGE, &mut MeanGrey::new(), &framing(), &options);
        let pieces = segment::ordered(pieces.expect("cutting the page"), Reading::Rtl);
        assert_pieces(name, &pieces, &EXPECTED["cut_page"][name]);
    }
}

#[test]
fn inner_areas_cut_the_same() {
    let layout = layout::analyze(&PAGE, Profile::Auto);
    // `cut_inner_areas` crops eight pixels round the area.
    let origin = (layout.inner_areas[0].x - 8.0, layout.inner_areas[0].y - 8.0);
    let mut detector = Recorded { origin, detections: detections() };
    let pieces = segment::cut_inner_areas(
        &PAGE,
        &mut detector,
        &mut MeanGrey::new(),
        &framing(),
        &layout,
        true,
        Reading::Rtl,
        &Options::default(),
    );
    assert_pieces("inner areas", &pieces.expect("cutting the areas"), &EXPECTED["cut_inner_areas"]);
}

#[test]
fn transcribed_lines_place_the_same() {
    assert_lines(MeanGrey::new(), &EXPECTED["lines_cut"]);
}

#[test]
fn lines_of_unknown_characters_break_ties_the_same() {
    assert_lines(MeanGrey::naming("abcde"), &EXPECTED["lines_cut_unknown"]);
}

fn assert_lines(mut classifier: MeanGrey, want: &Value) {
    let gate = Logistic::parse(&EXPECTED["models"]["gate"]).expect("the gate");
    let cutter = Cutter { framing: Some(framing()), gate: Some(gate) };
    let placed = cutter.cut(&lines(), &detections(), &PAGE, &mut classifier).expect("cutting the lines");
    let want = list(want);
    assert_eq!(placed.len(), want.len());
    for (line, (got, want)) in placed.iter().zip(want).enumerate() {
        assert_eq!(got.len(), list(want).len(), "line {line}: the number of tokens");
        for (at, (got, want)) in got.iter().zip(list(want)).enumerate() {
            let name = format!("line {line}, token {at}");
            assert_eq!(got.token.text, want["text"], "{name}");
            let Some((found, kind)) = got.placed else {
                assert!(want["box"].is_null(), "{name}: not placed, but {want}");
                continue;
            };
            assert_eq!(found, rect(&want["box"]), "{name}");
            assert_eq!(kind.name(), want["kind"], "{name}");
            assert_eq!(Value::from(got.accepted), want["accepted"], "{name}");
            // The gate weighs every feature, so one that differs shows here.
            for (value, key) in [(got.cost, "cost"), (got.probability, "probability")] {
                let away = (value - number(&want[key])).abs();
                assert!(away < TOLERANCE, "{name}: {key} is {away:e} away");
            }
        }
    }
}
