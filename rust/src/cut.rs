//! Cut a transcribed line into its characters.
//!
//! The transcription says how many characters a line holds; the page says where the ink is. A line's
//! detections are laid out as *cells* down the line: a detection, the parts of a detection tall enough
//! for two or three characters, and the runs of ink the detector left unboxed. A token of the
//! transcription may take any short run of neighbouring cells, so a box over two characters is cut, two
//! boxes over one character are joined, and a character the detector missed is found in its ink.
//!
//! The alignment is the cheapest path through tokens and cells. A placement costs the classifier's
//! negative log probability of the token and the framing model's negative log probability that the
//! candidate frames one character at all. A second model, the gate, accepts a placement for output.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::classify::Classify;
use crate::ink::{Frame, GAP, PageInk, Range, TALL, columns_of, ink_map, valleys};
use crate::num::{argmax, mean, median, min_by_key, round_even, sum_f64};
use crate::raster::Rgb;
use crate::schema::{Detection, Kind, Line, Rect};

const PROBABILITY_FLOOR: f64 = 1e-4;
/// The most cells of a line one candidate takes, unless a detection was cut into more parts.
const RUN: usize = 3;

const SKIP_TOKEN: f64 = 8.0;
const SKIP_DETECTION: f64 = 6.0;
const SKIP_INK: f64 = 1.5;
const GAP_COST: f64 = 3.0;
const LOOSE: f64 = 2.0;

/// The cost of a token the classifier gives no probability.
fn floor_cost() -> f64 {
    -PROBABILITY_FLOOR.ln()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Detection,
    Part,
    Ink,
}

/// One piece of a line a token may take, alone or with its neighbours.
#[derive(Clone, Debug)]
pub struct Cell {
    pub along: Range,
    pub across: Range,
    pub source: Source,
    pub score: f64,
    pub detection: Option<usize>,
    /// How many cells the detection was cut into.
    pub parts: usize,
    pub column: usize,
    /// How much ink the cut runs through, as a share of the profile's mean.
    pub valley: f64,
    /// The whole detection a part belongs to.
    pub whole: Option<(Range, Range)>,
}

/// What the logistic models read, by name. A row of features is an array in this order.
pub const FEATURES: [&str; 41] = [
    "kind_box",
    "kind_part",
    "kind_merge",
    "kind_ink",
    "kind_mixed",
    "cells",
    "tall",
    "wide",
    "tall_abs",
    "wide_abs",
    "score",
    "valley",
    "top",
    "entropy",
    "density",
    "ink_before",
    "ink_after",
    "ink_beside",
    "quality",
    "quality_given",
    "shift",
    "cost",
    "leads",
    "known",
    "margin",
    "log_posterior",
    "frame",
    "passed",
    "before",
    "after",
    "before_cost",
    "after_cost",
    "between",
    "line_cost",
    "line_whole",
    "line_placed",
    "line_tokens",
    "kana",
    "mark",
    "cost_margin",
    "cost_whole",
];
const KIND_BOX: usize = 0;
const TOP: usize = 12;
const ENTROPY: usize = 13;
/// The features of a box refiner, which this tool does not ship.
const REFINER: std::ops::Range<usize> = 18..21;
/// Where the features of a placement follow those of its candidate box.
const PLACED: usize = 21;

pub type Features = [f64; FEATURES.len()];

/// A run of cells as one candidate box.
#[derive(Clone, Debug)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub along: Range,
    pub across: Range,
    pub kind: Kind,
    pub score: f64,
    pub valley: f64,
    pub penalty: f64,
    pub features: Features,
    /// Whether the features hold the classifier's verdict, and not a stand-in for it.
    pub read: bool,
    /// The classifier reads the box by itself: see `Classify::last_is_alone`.
    pub alone: bool,
}

/// One unit of a transcription the lattice may place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub text: String,
    /// The characters the token may be read as.
    pub code_points: Vec<char>,
    pub kind: TokenKind,
    pub kana: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Char,
    Gap,
    Iteration,
    Voicing,
    Ligature,
    Punctuation,
}

/// Where one token was placed, and what the models said about it.
#[derive(Clone, Debug)]
pub struct Placement {
    pub token: Token,
    /// The box and its kind; `None` when the token took no ink.
    pub placed: Option<(Rect, Kind)>,
    pub cost: f64,
    pub features: Features,
    pub probability: f64,
    pub accepted: bool,
}

/// One line with everything the alignment reads.
pub struct Work<'a> {
    pub tokens: Vec<Token>,
    pub cells: Vec<Cell>,
    pub spans: Vec<Span>,
    /// The cost of each token over each span.
    pub costs: Vec<Vec<f64>>,
    pub known: Vec<bool>,
    pub frame: Frame<'a>,
    /// The median extent of the line's characters, along it and across it.
    pub sizes: (f64, f64),
}

impl<'a> Work<'a> {
    pub fn new(tokens: Vec<Token>, cells: Vec<Cell>, frame: Frame<'a>, sizes: (f64, f64)) -> Self {
        let spans = spans_of(&cells, sizes);
        Self { tokens, cells, spans, costs: Vec::new(), known: Vec::new(), frame, sizes }
    }

    /// The box of one candidate, on the page.
    fn rect(&self, index: usize) -> Rect {
        let span = &self.spans[index];
        self.frame.rect(span.along, span.across)
    }
}

fn length(range: Range) -> i64 {
    range.1 - range.0
}

/// The runs of ink in a stretch of a line no detection covers, each a cell.
fn ink_cells(frame: &Frame, along: Range, across: Range, sizes: (f64, f64), column: usize) -> Vec<Cell> {
    let (height, width) = sizes;
    let patch = frame.patch(along, across);
    if patch.is_empty() {
        return Vec::new();
    }
    let rows = patch.row_sums();
    let top = along.0.max(0);
    let pause = ((0.1 * height) as i64).max(2) as usize;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (row, _) in rows.iter().enumerate().filter(|(_, ink)| **ink > 0) {
        match runs.last_mut() {
            Some(run) if row - run.1 <= pause => run.1 = row + 1,
            _ => runs.push((row, row + 1)),
        }
    }
    let mut cells = Vec::new();
    for (start, end) in runs {
        let ink: u32 = rows[start..end].iter().sum();
        if (ink as f64) < 0.02 * height * width || end - start < 3 {
            continue;
        }
        let extent = (end - start) as f64;
        let mut edges = vec![start];
        if extent > TALL.0 * height {
            let count = round_even(extent / height).clamp(2, 6) as usize;
            edges.extend(valleys(&rows[start..end], count).iter().map(|(cut, _)| start + cut));
        }
        edges.push(end);
        for pair in edges.windows(2) {
            let piece = (top + pair[0] as i64, top + pair[1] as i64);
            if let Some((along, across)) = frame.tight(piece, across) {
                cells.push(Cell {
                    along,
                    across,
                    source: Source::Ink,
                    score: 0.0,
                    detection: None,
                    parts: 1,
                    column,
                    valley: 0.0,
                    whole: None,
                });
            }
        }
    }
    cells
}

/// Each detection that holds others, with the ones it holds, in the order they were found.
pub fn nested(detections: &[Detection]) -> Vec<(usize, Vec<usize>)> {
    let size = |index: usize| detections[index].rect.w * detections[index].rect.h;
    let mut order: Vec<usize> = (0..detections.len()).collect();
    order.sort_by(|&a, &b| size(b).total_cmp(&size(a)));
    let mut held = vec![false; detections.len()];
    let mut holders = Vec::new();
    for (position, &outer) in order.iter().enumerate() {
        if held[outer] {
            continue;
        }
        let mut inside = Vec::new();
        for &inner in &order[position + 1..] {
            let rect = &detections[inner].rect;
            if !held[inner] && detections[outer].rect.intersection(rect) >= 0.7 * rect.area() {
                inside.push(inner);
                held[inner] = true;
            }
        }
        if !inside.is_empty() {
            holders.push((outer, inside));
        }
    }
    holders
}

/// A line's cells in reading order and the median extent of its characters.
pub fn cells_of(
    vertical: bool,
    limits: Option<&Rect>,
    detections: &[Detection],
    frame: &Frame,
    sizes: (f64, f64),
    max_parts: usize,
) -> (Vec<Cell>, (f64, f64)) {
    let limits = limits.map(|rect| frame.of(rect));
    if detections.is_empty() {
        return match limits {
            Some((along, across)) if length(across) as f64 <= 2.4 * sizes.1 => {
                (ink_cells(frame, along, across, sizes, 0), sizes)
            }
            _ => (Vec::new(), sizes),
        };
    }
    let holders: HashMap<usize, Vec<usize>> = nested(detections).into_iter().collect();
    let mut inside = vec![false; detections.len()];
    holders.values().flatten().for_each(|&inner| inside[inner] = true);
    let kept: Vec<usize> = (0..detections.len()).filter(|&index| !inside[index]).collect();
    let extents: Vec<(Range, Range)> = detections.iter().map(|found| frame.of(&found.rect)).collect();
    let middle = |indices: &[usize], of: &dyn Fn(usize) -> f64| {
        median(&indices.iter().map(|&index| of(index)).collect::<Vec<_>>())
    };
    let breadth = |index: usize| length(extents[index].1) as f64;
    let sizes = if kept.len() >= 3 {
        (middle(&kept, &|index| length(extents[index].0) as f64), middle(&kept, &breadth))
    } else {
        sizes
    };
    let (height, width) = sizes;
    let mut columns: Vec<Vec<usize>> = if vertical && kept.len() > 1 {
        let rects: Vec<Rect> = kept.iter().map(|&index| detections[index].rect).collect();
        columns_of(&rects).into_iter().map(|run| run.into_iter().map(|at| kept[at]).collect()).collect()
    } else {
        vec![kept]
    };
    for column in &mut columns {
        column.sort_by_key(|&index| extents[index].0.0);
    }
    // Ink before the first box and after the last is searched only where the line's box bounds it.
    let bounds = limits.filter(|_| columns.len() == 1).map(|(along, _)| along);
    let mut cells: Vec<Cell> = Vec::new();
    for (number, column) in columns.iter().enumerate() {
        let centre = middle(column, &|index| (extents[index].1.0 + extents[index].1.1) as f64 / 2.0);
        let half = 0.65 * width.max(middle(column, &breadth));
        let strip = ((centre - half) as i64, (centre + half) as i64);
        let mut cursor = bounds.map(|along| along.0);
        for &index in column {
            let (along, across) = extents[index];
            if let Some(from) = cursor.filter(|&from| (along.0 - from) as f64 >= GAP * height) {
                cells.extend(ink_cells(frame, (from, along.0), strip, sizes, number));
            }
            let mut inner = holders.get(&index).cloned().unwrap_or_default();
            inner.sort_by_key(|&index| extents[index].0.0);
            let parts: Vec<Cell> = inner
                .iter()
                .map(|&part| Cell {
                    along: extents[part].0,
                    across: extents[part].1,
                    source: Source::Part,
                    score: detections[part].score,
                    detection: Some(index),
                    parts: inner.len(),
                    column: number,
                    valley: 0.0,
                    whole: Some((along, across)),
                })
                .collect();
            if (2..=RUN).contains(&parts.len()) && parts.windows(2).all(|pair| stacked(&pair[0], &pair[1])) {
                cells.extend(parts);
            } else {
                let score = detections[index].score;
                cells.extend(detection_cells(frame, along, across, score, index, number, height, max_parts));
            }
            // A cursor at 0 counts as none, as in the reference implementation.
            cursor = Some(cursor.filter(|&from| from != 0).unwrap_or(along.1).max(along.1));
        }
        if let (Some(along), Some(from)) = (bounds, cursor)
            && (along.1 - from) as f64 >= GAP * height
        {
            cells.extend(ink_cells(frame, (from, along.1), strip, sizes, number));
        }
    }
    (cells, sizes)
}

/// A detection as one cell, or as its parts when it is long enough for several characters.
#[allow(clippy::too_many_arguments)]
fn detection_cells(
    frame: &Frame,
    along: Range,
    across: Range,
    score: f64,
    index: usize,
    column: usize,
    height: f64,
    max_parts: usize,
) -> Vec<Cell> {
    let tall = length(along) as f64 / height.max(1.0);
    let parts = if tall < TALL.0 {
        1
    } else if max_parts > 3 && tall >= TALL.1 {
        max_parts.min(round_even(tall).max(3) as usize)
    } else if tall >= TALL.1 {
        3
    } else {
        2
    };
    let whole = Cell {
        along,
        across,
        source: Source::Detection,
        score,
        detection: Some(index),
        parts: 1,
        column,
        valley: 0.0,
        whole: None,
    };
    if parts == 1 {
        return vec![whole];
    }
    let cuts = valleys(&frame.patch(along, across).row_sums(), parts);
    if cuts.len() != parts - 1 {
        return vec![whole];
    }
    let top = along.0.max(0);
    let mut edges = vec![along.0];
    edges.extend(cuts.iter().map(|(cut, _)| top + *cut as i64));
    edges.push(along.1);
    let depth = cuts.iter().map(|(_, share)| *share).fold(f64::NEG_INFINITY, f64::max);
    let pieces: Option<Vec<Cell>> = edges
        .windows(2)
        .map(|pair| {
            let tight = frame.tight((pair[0], pair[1]), across)?;
            Some(Cell {
                along: tight.0,
                across: tight.1,
                source: Source::Part,
                parts,
                valley: depth,
                whole: Some((along, across)),
                ..whole.clone()
            })
        })
        .collect();
    pieces.unwrap_or_else(|| vec![whole])
}

/// The runs of neighbouring cells of one column that stack down the line.
pub fn spans_of(cells: &[Cell], sizes: (f64, f64)) -> Vec<Span> {
    let mut spans = Vec::new();
    for start in 0..cells.len() {
        let most = cells.len().min(start + RUN.max(cells[start].parts));
        for end in start + 1..=most {
            let run = &cells[start..end];
            let last = &run[run.len() - 1];
            if last.column != run[0].column || (run.len() > 1 && !stacked(&run[run.len() - 2], last)) {
                break;
            }
            let cover = |of: fn(&Cell) -> Range| {
                let low = run.iter().map(|cell| of(cell).0).min().unwrap_or(0);
                (low, run.iter().map(|cell| of(cell).1).max().unwrap_or(0))
            };
            let (mut along, mut across) = (cover(|cell| cell.along), cover(|cell| cell.across));
            let kind = kind_of(run);
            if let (Kind::Box, Some(whole)) = (kind, run[0].whole) {
                (along, across) = whole;
            } else if kind != Kind::Box && length(along) as f64 > 2.8 * sizes.0 {
                continue;
            }
            spans.push(Span {
                start,
                end,
                along,
                across,
                kind,
                score: run.iter().map(|cell| cell.score).fold(f64::INFINITY, f64::min),
                valley: run.iter().map(|cell| cell.valley).fold(0.0, f64::max),
                penalty: 0.0,
                features: [0.0; FEATURES.len()],
                read: false,
                alone: false,
            });
        }
    }
    spans
}

/// Whether two cells follow each other down the line rather than standing side by side.
fn stacked(first: &Cell, second: &Cell) -> bool {
    let shared = first.across.1.min(second.across.1) - first.across.0.max(second.across.0);
    let narrow = length(first.across).min(length(second.across));
    shared as f64 >= 0.3 * narrow as f64
        && second.along.0 as f64 >= first.along.0 as f64 + 0.5 * length(first.along) as f64
}

fn kind_of(run: &[Cell]) -> Kind {
    let ink = run.iter().filter(|cell| cell.source == Source::Ink).count();
    if ink == run.len() {
        return Kind::Ink;
    }
    if ink > 0 {
        return Kind::Mixed;
    }
    let mut detections: Vec<(Option<usize>, usize, usize)> = Vec::new();
    for cell in run {
        match detections.iter_mut().find(|(found, ..)| *found == cell.detection) {
            Some((_, count, _)) => *count += 1,
            None => detections.push((cell.detection, 1, cell.parts)),
        }
    }
    let whole = detections.iter().all(|(_, count, parts)| count == parts);
    match (whole, detections.len()) {
        (true, 1) => Kind::Box,
        (true, _) => Kind::Merge,
        (false, 1) => Kind::Part,
        (false, _) => Kind::Mixed,
    }
}

/// A transition of the lattice between `(token, cell boundary)` states.
#[derive(Clone, Copy, Debug)]
struct Edge {
    from: (usize, usize),
    to: (usize, usize),
    cost: f64,
    span: Option<usize>,
}

impl Edge {
    /// Whether the edge consumes a token.
    fn places(&self) -> bool {
        self.to.0 > self.from.0
    }
}

/// From each cell boundary, the ways to leave cells without a token.
fn skips(cells: &[Cell]) -> Vec<Vec<(usize, f64)>> {
    cells
        .iter()
        .enumerate()
        .map(|(index, cell)| {
            let own = if cell.source == Source::Ink { SKIP_INK } else { SKIP_DETECTION };
            let mut moves = vec![(index + 1, own)];
            // A detection cut into parts may be left whole for the price of one.
            if cell.source == Source::Part && (index == 0 || cells[index - 1].detection != cell.detection) {
                let parts = cells[index..].iter().take_while(|next| next.detection == cell.detection).count();
                if parts > 1 {
                    moves.push((index + parts, SKIP_DETECTION));
                }
            }
            moves
        })
        .collect()
}

/// Every transition of the lattice, grouped by its first state in row order.
fn edges_of(work: &Work) -> Vec<Edge> {
    let skips = skips(&work.cells);
    let boundaries = work.cells.len() + 1;
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); boundaries];
    for (index, span) in work.spans.iter().enumerate() {
        starts[span.start].push(index);
    }
    let mut edges = Vec::new();
    for i in 0..=work.tokens.len() {
        for (c, starting) in starts.iter().enumerate() {
            if let Some(token) = work.tokens.get(i) {
                let gap = token.kind == TokenKind::Gap;
                let free = if gap { GAP_COST } else { SKIP_TOKEN };
                edges.push(Edge { from: (i, c), to: (i + 1, c), cost: free, span: None });
                if !gap {
                    edges.extend(starting.iter().map(|&index| {
                        let span = &work.spans[index];
                        let cost = work.costs[i][index] + span.penalty;
                        Edge { from: (i, c), to: (i + 1, span.end), cost, span: Some(index) }
                    }));
                }
            }
            for &(target, cost) in skips.get(c).into_iter().flatten() {
                edges.push(Edge { from: (i, c), to: (i, target), cost, span: None });
            }
        }
    }
    edges
}

/// `-log(exp(-a) + exp(-b))`.
fn soft_min(a: f64, b: f64) -> f64 {
    let (x, y) = (-a, -b);
    if x == y {
        return -(x + std::f64::consts::LN_2);
    }
    let gap = x - y;
    if gap > 0.0 { -(x + (-gap).exp().ln_1p()) } else { -(y + gap.exp().ln_1p()) }
}

/// The cheapest path's edge for each token, how much dearer the next choice was, and the edge's posterior.
struct Route {
    chosen: Vec<Option<Edge>>,
    margins: Vec<f64>,
    posteriors: Vec<f64>,
}

fn cheapest_path(work: &Work) -> Route {
    let edges = edges_of(work);
    let (n, m) = (work.tokens.len(), work.cells.len());
    let at = |(i, c): (usize, usize)| i * (m + 1) + c;
    let states = (n + 1) * (m + 1);
    let mut best = vec![f64::INFINITY; states];
    let mut total = vec![f64::INFINITY; states];
    let mut back: Vec<Option<usize>> = vec![None; states];
    (best[0], total[0]) = (0.0, 0.0);
    // Edges only lead to later states, and their list is ordered by the state they leave.
    for (index, edge) in edges.iter().enumerate() {
        let (from, to) = (at(edge.from), at(edge.to));
        if best[from].is_infinite() {
            continue;
        }
        if best[from] + edge.cost < best[to] {
            best[to] = best[from] + edge.cost;
            back[to] = Some(index);
        }
        total[to] = soft_min(total[to], total[from] + edge.cost);
    }
    let mut after = vec![f64::INFINITY; states];
    let mut rest = vec![f64::INFINITY; states];
    let last = at((n, m));
    (after[last], rest[last]) = (0.0, 0.0);
    for group in edges.chunk_by(|a, b| a.from == b.from).rev() {
        for edge in group {
            let (from, to) = (at(edge.from), at(edge.to));
            after[from] = after[from].min(after[to] + edge.cost);
            rest[from] = soft_min(rest[from], rest[to] + edge.cost);
        }
    }
    let mut taken: Vec<Option<usize>> = vec![None; n];
    let mut state = (n, m);
    while let Some(index) = back[at(state)].filter(|_| state != (0, 0)) {
        let edge = &edges[index];
        if edge.places() {
            taken[edge.from.0] = Some(index);
        }
        state = edge.from;
    }
    let mut margins = vec![f64::INFINITY; n];
    let mut posteriors = vec![0.0; n];
    for (index, edge) in edges.iter().enumerate().filter(|(_, edge)| edge.places()) {
        let (i, from, to) = (edge.from.0, at(edge.from), at(edge.to));
        if taken[i] == Some(index) {
            let mass = total[from] + edge.cost + rest[to];
            posteriors[i] = (total[last] - mass).min(0.0).exp();
        } else {
            margins[i] = margins[i].min(best[from] + edge.cost + after[to] - best[last]);
        }
    }
    let chosen = taken.into_iter().map(|index| index.map(|index| edges[index])).collect();
    Route { chosen, margins, posteriors }
}

/// What the features take from a classifier's row: its highest probability and its entropy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    top: f64,
    entropy: f64,
}

impl Verdict {
    fn of(probabilities: &[f64]) -> Self {
        let terms: Vec<f64> = probabilities.iter().map(|&p| p * p.max(1e-12).ln()).collect();
        let top = probabilities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self { top, entropy: -sum_f64(&terms) }
    }
}

/// What is known about a candidate box before any token is put on it.
fn describe(span: &Span, frame: &Frame, sizes: (f64, f64), verdict: Verdict) -> Features {
    let (along, across) = (span.along, span.across);
    let before = frame.patch((along.0 - 3, along.0 - 1), across).columns_inked();
    let after = frame.patch((along.1 + 1, along.1 + 3), across).columns_inked();
    let left = frame.patch(along, (across.0 - 3, across.0 - 1)).rows_inked();
    let right = frame.patch(along, (across.1 + 1, across.1 + 3)).rows_inked();
    let tall = (length(along).max(1) as f64 / sizes.0.max(1.0)).ln();
    let wide = (length(across).max(1) as f64 / sizes.1.max(1.0)).ln();
    let mut features = [0.0; FEATURES.len()];
    for (slot, kind) in features.iter_mut().zip(Kind::ALL) {
        *slot = (span.kind == kind) as u8 as f64;
    }
    features[Kind::ALL.len()..REFINER.start].copy_from_slice(&[
        (span.end - span.start) as f64,
        tall,
        wide,
        tall.abs(),
        wide.abs(),
        span.score,
        span.valley.min(2.0),
        verdict.top,
        verdict.entropy,
        frame.patch(along, across).density(),
        before,
        after,
        left.max(right),
    ]);
    features
}

/// A logistic regression read from a JSON file: standardised features, weights, a bias.
#[derive(Clone, Debug)]
pub struct Logistic {
    /// For each term, the feature's index, mean, scale and weight.
    terms: Vec<(usize, f64, f64, f64)>,
    bias: f64,
    /// The probability from which a placement is accepted.
    pub accept: f64,
}

impl Logistic {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(Into::into)
            .and_then(|model| Self::parse(&model))
            .with_context(|| format!("{}", path.display()))
    }

    pub fn parse(model: &Value) -> Result<Self> {
        let numbers = |key: &str| -> Result<Vec<f64>> {
            let list = model[key].as_array().with_context(|| format!("no list of {key}"))?;
            list.iter().map(|v| v.as_f64().with_context(|| format!("{key} holds a non-number"))).collect()
        };
        let names = model["features"].as_array().context("no list of features")?;
        let (mean, scale, weights) = (numbers("mean")?, numbers("scale")?, numbers("weights")?);
        if [mean.len(), scale.len(), weights.len()] != [names.len(); 3] {
            bail!("features, mean, scale and weights differ in length");
        }
        let terms = names
            .iter()
            .enumerate()
            .map(|(term, name)| {
                let index = FEATURES.iter().position(|known| name == known);
                let index = index.with_context(|| format!("unknown feature {name}"))?;
                Ok((index, mean[term], scale[term], weights[term]))
            })
            .collect::<Result<_>>()?;
        let bias = model["bias"].as_f64().context("no bias")?;
        Ok(Self { terms, bias, accept: model["accept"].as_f64().unwrap_or(0.5) })
    }

    pub fn probability(&self, features: &Features) -> f64 {
        let sum: f64 =
            self.terms.iter().map(|&(at, mean, scale, weight)| (features[at] - mean) / scale * weight).sum();
        1.0 / (1.0 + (-(sum + self.bias)).exp())
    }

    /// The verdict that gives a box the highest probability any row of `classes` probabilities could.
    fn most_favourable(&self, classes: usize) -> Verdict {
        // Wide enough for the rounding of a row's sum and of everything worked out from it.
        const SLACK: f64 = 1e-4;
        let favours = |feature: usize| {
            let of =
                |&(at, _, scale, weight): &(usize, f64, f64, f64)| (at == feature).then_some(weight / scale);
            self.terms.iter().filter_map(of).sum::<f64>() > 0.0
        };
        // No term of an entropy is over 1/e.
        let most = classes as f64 / std::f64::consts::E;
        Verdict {
            top: if favours(TOP) { 1.0 + SLACK } else { -SLACK },
            entropy: if favours(ENTROPY) { most + SLACK } else { -SLACK },
        }
    }

    /// Sets the refiner's features to the means the model was fitted at, which keeps them out of the
    /// comparison between candidates in a run without a refiner.
    fn neutralise(&self, features: &mut Features) {
        for &(at, mean, ..) in self.terms.iter().filter(|(at, ..)| REFINER.contains(at)) {
            features[at] = mean;
        }
    }
}

/// The page's median character height and width.
pub fn page_sizes(detections: &[Detection]) -> (f64, f64) {
    if detections.is_empty() {
        return (48.0, 48.0);
    }
    let middle =
        |of: fn(&Rect) -> f64| median(&detections.iter().map(|found| of(&found.rect)).collect::<Vec<_>>());
    (middle(|rect| rect.h), middle(|rect| rect.w))
}

/// The pixels of a candidate box.
fn crop_of(image: &Rgb, rect: &Rect) -> Rgb {
    image.crop_padded(rect.x as i64, rect.y as i64, rect.x2() as i64, rect.y2() as i64)
}

/// Corners of a candidate box, by which boxes of the same pixels are known.
type Place = [i64; 4];

fn place_of(rect: &Rect) -> Place {
    [rect.x, rect.y, rect.x2(), rect.y2()].map(|v| v as i64)
}

/// Marks the candidate the classifier reads by itself when it reads every one of a page.
fn mark_alone(works: &mut [&mut Work], classifier: &dyn Classify) {
    let count = works.iter().map(|work| work.spans.len()).sum();
    let last = works.iter_mut().rev().find_map(|work| work.spans.last_mut());
    if let Some(last) = last.filter(|_| classifier.last_is_alone(count)) {
        last.alone = true;
    }
}

/// Reads candidate boxes only as they are needed to choose between them.
///
/// The classifier takes most of a page's time, and most candidates lose to their rivals whatever it makes
/// of them. So a candidate starts with the verdict that favours it most. When the best choice holds only
/// candidates that were read, no reading of the others could change it.
pub struct Reader<'a> {
    image: &'a Rgb,
    classifier: &'a mut dyn Classify,
    framing: &'a Logistic,
    verdicts: HashMap<Place, Verdict>,
}

impl<'a> Reader<'a> {
    pub fn new(image: &'a Rgb, classifier: &'a mut dyn Classify, framing: &'a Logistic) -> Self {
        Self { image, classifier, framing, verdicts: HashMap::new() }
    }

    /// Describes every candidate of a page's lines as if the classifier favoured it.
    pub fn favour(&self, works: &mut [&mut Work]) {
        mark_alone(works, self.classifier);
        let verdict = self.framing.most_favourable(self.classifier.classes().len());
        for work in works {
            for span in &mut work.spans {
                span.features = describe(span, &work.frame, work.sizes, verdict);
                self.framing.neutralise(&mut span.features);
            }
        }
    }

    /// Has the classifier read the candidates `wanted` of each line.
    pub fn read(&mut self, wanted: &mut [(&mut Work, Vec<usize>)]) -> Result<()> {
        let mut places = Vec::new();
        let mut crops = Vec::new();
        let mut asked = HashSet::new();
        for (work, spans) in wanted.iter() {
            for &index in spans.iter().filter(|&&index| !work.spans[index].alone) {
                let rect = work.rect(index);
                let place = place_of(&rect);
                if !self.verdicts.contains_key(&place) && asked.insert(place) {
                    places.push(place);
                    crops.push(crop_of(self.image, &rect));
                }
            }
        }
        let rows = self.classifier.probabilities(&crops)?;
        self.verdicts.extend(places.into_iter().zip(rows.iter().map(|row| Verdict::of(row))));
        for (work, spans) in wanted {
            for &index in spans.iter() {
                let rect = work.rect(index);
                let verdict = if work.spans[index].alone {
                    Verdict::of(&self.classifier.probabilities_alone(&crop_of(self.image, &rect))?)
                } else {
                    self.verdicts[&place_of(&rect)]
                };
                let span = &mut work.spans[index];
                (span.features[TOP], span.features[ENTROPY]) = (verdict.top, verdict.entropy);
                span.read = true;
            }
        }
        Ok(())
    }
}

/// Has the classifier read every candidate box, and describes it for the logistic models.
pub fn read(
    works: &mut [&mut Work],
    image: &Rgb,
    classifier: &mut dyn Classify,
    framing: Option<&Logistic>,
) -> Result<()> {
    mark_alone(works, classifier);
    // Lines may share boxes, and each is read once.
    let mut known: HashMap<Place, usize> = HashMap::new();
    let mut crops: Vec<Rgb> = Vec::new();
    let mut alone: Option<Rgb> = None;
    let mut places = Vec::new();
    for work in works.iter() {
        for (index, span) in work.spans.iter().enumerate() {
            let rect = work.rect(index);
            if span.alone {
                // The page's last, so its row follows the others.
                alone = Some(crop_of(image, &rect));
                places.push(crops.len());
                continue;
            }
            places.push(*known.entry(place_of(&rect)).or_insert_with(|| {
                crops.push(crop_of(image, &rect));
                crops.len() - 1
            }));
        }
    }
    let mut rows = classifier.probabilities(&crops)?;
    if let Some(crop) = alone {
        rows.push(classifier.probabilities_alone(&crop)?);
    }
    let mut places = places.into_iter();
    let index: HashMap<&str, usize> =
        classifier.classes().iter().enumerate().map(|(at, name)| (name.as_str(), at)).collect();
    for work in works {
        let own: Vec<&[f64]> = places.by_ref().take(work.spans.len()).map(|at| &*rows[at]).collect();
        for token in &work.tokens {
            let mut buffer = [0; 4];
            // The published class list names classes `U+306E`, not `の`, so no token is found in it and
            // every token costs the floor. The Python package behaves so too; see "A quirk kept as it
            // is" in the README.
            let positions: Vec<usize> = token
                .code_points
                .iter()
                .filter_map(|point| index.get(&*point.encode_utf8(&mut buffer)).copied())
                .collect();
            work.known.push(!positions.is_empty());
            work.costs.push(if positions.is_empty() {
                vec![floor_cost(); work.spans.len()]
            } else {
                let mass = |row: &[f64]| positions.iter().map(|&at| row[at]).sum::<f64>();
                own.iter().map(|row| -mass(row).max(PROBABILITY_FLOOR).ln()).collect()
            });
        }
        for (span, row) in work.spans.iter_mut().zip(&own) {
            span.features = describe(span, &work.frame, work.sizes, Verdict::of(row));
            span.read = true;
            if let Some(framing) = framing {
                framing.neutralise(&mut span.features);
            }
        }
    }
    Ok(())
}

/// Places a line's tokens on its cells and describes each placement.
fn place(work: &mut Work, framing: Option<&Logistic>) -> Vec<Placement> {
    for span in &mut work.spans {
        span.penalty = match framing {
            Some(framing) => (-framing.probability(&span.features).max(1e-6).ln()).min(8.0),
            None if span.kind == Kind::Box => 0.0,
            None => LOOSE,
        };
    }
    let path = cheapest_path(work);
    let mut placements: Vec<Placement> = work
        .tokens
        .iter()
        .enumerate()
        .map(|(i, token)| {
            let index = path.chosen[i].and_then(|edge| edge.span);
            let span = index.map(|index| &work.spans[index]);
            Placement {
                token: token.clone(),
                placed: span.map(|span| (work.frame.rect(span.along, span.across), span.kind)),
                cost: index.map_or(0.0, |index| work.costs[i][index]),
                features: [0.0; FEATURES.len()],
                probability: 0.0,
                accepted: false,
            }
        })
        .collect();
    let count = placements.len().max(1) as f64;
    let boxed: Vec<f64> = placements.iter().filter(|p| p.placed.is_some()).map(|p| p.cost).collect();
    let line_cost = if boxed.is_empty() { floor_cost() } else { mean(boxed.iter().copied()) };
    let is_box = |p: &Placement| p.placed.is_some_and(|(_, kind)| kind == Kind::Box);
    let whole = placements.iter().filter(|p| is_box(p)).count() as f64 / count;
    let line_placed = boxed.len() as f64 / count;
    let flag = |value: bool| value as u8 as f64;
    for i in 0..placements.len() {
        let Some((edge, index)) = path.chosen[i].and_then(|edge| Some((edge, edge.span?))) else {
            continue;
        };
        let span = &work.spans[index];
        let before = i.checked_sub(1).map(|at| &placements[at]);
        let after = placements.get(i + 1);
        let start = i.checked_sub(1).and_then(|at| path.chosen[at]).map_or(0, |edge| edge.to.1);
        let passed = edge.from.1.saturating_sub(start);
        let set = |near: Option<&Placement>| near.filter(|p| p.placed.is_some()).map(|p| p.cost);
        let cost = placements[i].cost;
        let margin = path.margins[i].min(20.0);
        let mark = !matches!(work.tokens[i].kind, TokenKind::Char | TokenKind::Gap);
        let mut features = span.features;
        features[PLACED..].copy_from_slice(&[
            cost,
            flag((-cost).exp() >= span.features[TOP] - 1e-6),
            flag(work.known[i]),
            margin,
            path.posteriors[i].max(1e-6).ln(),
            span.penalty,
            passed as f64,
            flag(set(before).is_some()),
            flag(set(after).is_some()),
            set(before).unwrap_or(floor_cost()),
            set(after).unwrap_or(floor_cost()),
            flag(before.is_some_and(is_box) && after.is_some_and(is_box)),
            line_cost,
            whole,
            line_placed,
            count.ln(),
            flag(work.tokens[i].kana),
            flag(mark),
            cost * margin.min(10.0),
            cost * span.features[KIND_BOX],
        ]);
        placements[i].features = features;
    }
    placements
}

/// The models a cut of transcribed lines reads: the framing model and the acceptance model.
pub struct Cutter {
    pub framing: Option<Logistic>,
    pub gate: Option<Logistic>,
}

impl Cutter {
    /// Reads `frame.json` and `gate.json` from a model directory; either may be absent.
    pub fn load(directory: &Path) -> Result<Self> {
        let read = |name: &str| {
            let path = directory.join(name);
            path.exists().then(|| Logistic::load(&path)).transpose()
        };
        Ok(Self { framing: read("frame.json")?, gate: read("gate.json")? })
    }

    /// Every line of a page cut into its tokens' placements, in the lines' order.
    pub fn cut(
        &self,
        lines: &[Line],
        detections: &[Detection],
        image: &Rgb,
        classifier: &mut dyn Classify,
    ) -> Result<Vec<Vec<Placement>>> {
        let ink = PageInk::new(ink_map(image));
        let (height, width) = page_sizes(detections);
        let mut works: Vec<Work> = lines
            .iter()
            .zip(assign_page(lines, detections))
            .map(|(line, own)| {
                let frame = ink.frame(line.vertical);
                let sizes = if line.vertical { (height, width) } else { (width, height) };
                let (cells, sizes) = cells_of(line.vertical, line.rect.as_ref(), &own, &frame, sizes, 3);
                Work::new(tokens_of(&line.text), cells, frame, sizes)
            })
            .collect();
        read(&mut works.iter_mut().collect::<Vec<_>>(), image, classifier, self.framing.as_ref())?;
        Ok(works
            .iter_mut()
            .map(|work| {
                let mut placements = place(work, self.framing.as_ref());
                for placement in placements.iter_mut().filter(|p| p.placed.is_some()) {
                    if let Some(gate) = &self.gate {
                        placement.probability = gate.probability(&placement.features);
                        placement.accepted = placement.probability >= gate.accept;
                    } else {
                        placement.accepted = true;
                    }
                }
                placements
            })
            .collect())
    }
}

/// Each line's own detections, by containment first and overlap second.
fn assign_page(lines: &[Line], detections: &[Detection]) -> Vec<Vec<Detection>> {
    let mut own: Vec<Vec<Detection>> = vec![Vec::new(); lines.len()];
    let boxes: Vec<(usize, Rect)> =
        lines.iter().enumerate().filter_map(|(at, line)| Some((at, line.rect?))).collect();
    for found in detections {
        let holders = boxes.iter().filter(|(_, rect)| rect.contains(found.rect.centre()));
        if let Some((at, _)) = min_by_key(holders, |(_, rect)| rect.area()) {
            own[*at].push(*found);
            continue;
        }
        let overlaps: Vec<f64> = boxes.iter().map(|(_, rect)| rect.iou(&found.rect)).collect();
        if !overlaps.is_empty() {
            let best = argmax(&overlaps);
            if overlaps[best] >= 0.1 {
                own[boxes[best].0].push(*found);
            }
        }
    }
    for (line, own) in lines.iter().zip(&mut own) {
        own.sort_by(|a, b| {
            let ((ax, ay), (bx, by)) = (a.rect.centre(), b.rect.centre());
            if line.vertical {
                ay.total_cmp(&by).then(ax.total_cmp(&bx))
            } else {
                ax.total_cmp(&bx).then(ay.total_cmp(&by))
            }
        });
    }
    own
}

/// Python's `str.isspace` for one character.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn kind_of_char(c: char) -> TokenKind {
    match c as u32 {
        0x3005 | 0x3031 | 0x3032 | 0x309D | 0x309E | 0x30FD | 0x30FE => TokenKind::Iteration,
        0x3099..=0x309C => TokenKind::Voicing,
        0x309F | 0x30FF => TokenKind::Ligature,
        0x3001..=0x3003 | 0x30FB | 0xFF0C | 0xFF0E => TokenKind::Punctuation,
        _ => TokenKind::Char,
    }
}

/// The tokens of a line in reading order, with the characters each may stand for.
///
/// A space is a gap, and a voicing mark joins the character before it.
pub fn tokens_of(text: &str) -> Vec<Token> {
    let mut tokens: Vec<Token> = Vec::new();
    for c in text.nfc() {
        if is_space(c) {
            let (text, code_points) = (String::new(), Vec::new());
            tokens.push(Token { text, code_points, kind: TokenKind::Gap, kana: false });
            continue;
        }
        let kind = kind_of_char(c);
        if kind == TokenKind::Voicing
            && let Some(base) = tokens.last_mut().filter(|base| base.kind != TokenKind::Gap)
        {
            base.text.push(c);
            if !base.code_points.contains(&c) {
                base.code_points.push(c);
            }
            base.kind = TokenKind::Char;
            continue;
        }
        let kana = matches!(c as u32, 0x3041..=0x309F | 0x30A1..=0x30FF);
        tokens.push(Token { text: c.to_string(), code_points: vec![c], kind, kana });
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::Gray;
    use serde_json::json;

    fn found(x: f64, y: f64, w: f64, h: f64) -> Detection {
        Detection { rect: Rect::new(x, y, w, h), score: 0.9 }
    }

    /// Black boxes on an empty ink map.
    fn ink(width: usize, height: usize, boxes: &[(usize, usize, usize, usize)]) -> PageInk {
        let mut map = Gray::new(width, height, [0]);
        for &(x, y, w, h) in boxes {
            for row in y..y + h {
                map.row_mut(row)[x..x + w].fill(1);
            }
        }
        PageInk::new(map)
    }

    #[test]
    fn tokens_follow_the_text() {
        let kinds = |text| tokens_of(text).iter().map(|t| (t.text.clone(), t.kind)).collect::<Vec<_>>();
        assert_eq!(
            kinds("東 々。"),
            [
                ("東".into(), TokenKind::Char),
                (String::new(), TokenKind::Gap),
                ("々".into(), TokenKind::Iteration),
                ("。".into(), TokenKind::Punctuation),
            ]
        );
        // か and a combining mark compose; あ and a mark stay two characters in one token.
        assert_eq!(kinds("か\u{3099}"), [("が".into(), TokenKind::Char)]);
        assert_eq!(kinds("あ\u{3099}"), [("あ\u{3099}".into(), TokenKind::Char)]);
        assert!(tokens_of("の")[0].kana && !tokens_of("野")[0].kana);
    }

    #[test]
    fn a_tall_detection_is_cut_at_its_valley() {
        let ink = ink(60, 200, &[(10, 10, 30, 36), (10, 54, 30, 36)]);
        let frame = ink.frame(true);
        let (cells, _) = cells_of(true, None, &[found(10.0, 10.0, 30.0, 80.0)], &frame, (40.0, 30.0), 3);
        assert_eq!(cells.iter().map(|cell| cell.along).collect::<Vec<_>>(), [(10, 46), (54, 90)]);
        let kinds: Vec<Kind> = spans_of(&cells, (40.0, 30.0)).iter().map(|span| span.kind).collect();
        assert_eq!(kinds, [Kind::Part, Kind::Box, Kind::Part]);
    }

    #[test]
    fn unboxed_ink_inside_the_line_becomes_a_cell() {
        let ink = ink(60, 200, &[(10, 10, 30, 30), (10, 60, 30, 30), (10, 110, 30, 30)]);
        let frame = ink.frame(true);
        let detections = [found(10.0, 10.0, 30.0, 30.0), found(10.0, 110.0, 30.0, 30.0)];
        let line = Rect::new(5.0, 5.0, 40.0, 140.0);
        let (cells, _) = cells_of(true, Some(&line), &detections, &frame, (30.0, 30.0), 3);
        let sources: Vec<Source> = cells.iter().map(|cell| cell.source).collect();
        assert_eq!(sources, [Source::Detection, Source::Ink, Source::Detection]);
        assert_eq!(cells[1].along, (60, 90));
    }

    #[test]
    fn a_detection_that_holds_others_is_their_holder() {
        let detections =
            [found(0.0, 0.0, 10.0, 10.0), found(0.0, 0.0, 10.0, 30.0), found(0.0, 15.0, 10.0, 10.0)];
        assert_eq!(nested(&detections), [(1, vec![0, 2])]);
    }

    #[test]
    fn logistic_models_reject_unknown_features() {
        let model = |name: &str| json!({"features": [name], "mean": [1.0], "scale": [2.0], "weights": [3.0], "bias": 0.5});
        let mut features = [0.0; FEATURES.len()];
        features[5] = 1.0;
        let logistic = Logistic::parse(&model("cells")).unwrap();
        assert_eq!(logistic.probability(&features), 1.0 / (1.0 + (-0.5f64).exp()));
        assert_eq!(logistic.accept, 0.5);
        assert!(Logistic::parse(&model("nonsense")).is_err());
    }

    struct Fixed(Vec<String>, Vec<f64>);

    impl Classify for Fixed {
        fn classes(&self) -> &[String] {
            &self.0
        }

        fn probabilities(&mut self, crops: &[Rgb]) -> Result<Vec<Vec<f64>>> {
            Ok(vec![self.1.clone(); crops.len()])
        }
    }

    #[test]
    fn a_line_places_one_token_on_each_box() {
        let mut page = Rgb::new(60, 200, [235, 230, 215]);
        for y in (20..50).chain(70..100).chain(120..150) {
            page.row_mut(y)[15 * 3..45 * 3].fill(15);
        }
        let detections = [20.0, 70.0, 120.0].map(|y| found(15.0, y, 30.0, 30.0));
        let line = Line {
            id: "l".into(),
            text: "一二三".into(),
            vertical: true,
            rect: Some(Rect::new(5.0, 10.0, 50.0, 160.0)),
            seq: 1,
        };
        let mut classifier = Fixed(vec!["一".into(), "other".into()], vec![0.5, 0.5]);
        let cutter = Cutter { framing: None, gate: None };
        let placed = cutter.cut(&[line], &detections, &page, &mut classifier).unwrap();
        let boxes: Vec<_> = placed[0].iter().map(|p| p.placed.unwrap()).collect();
        assert_eq!(boxes, detections.map(|found| (found.rect, Kind::Box)));
        assert_eq!(placed[0][0].cost, -0.5f64.ln());
        assert!(placed[0].iter().all(|p| p.accepted));
    }
}
