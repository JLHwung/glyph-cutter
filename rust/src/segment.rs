//! Cut the columns of a page that has no transcription.
//!
//! Nothing says how many characters a column holds, so the framing model decides: it gives every
//! candidate box the probability that it frames one character, and a column is cut into the candidates
//! whose odds multiply highest. A box becomes its parts when those frame characters better than the
//! whole, two boxes become one when their union does, and unboxed ink becomes a box when it is more
//! likely a character than not.
//!
//! A box the column leaves whole is then read alone, by its own shape, down it or across it, so two small
//! characters in a column of large ones, or two side by side, are cut apart.

use std::collections::HashMap;

use anyhow::Result;

use crate::classify::Classify;
use crate::cut::{self, Logistic, Reader, Work};
use crate::detect::FindBoxes;
use crate::ink::{PageInk, TALL, ink_map};
use crate::num::{median, min_by_key, std_f64};
use crate::raster::Rgb;
use crate::schema::{Detection, Kind, PageLayout, Piece, Rect};

/// The cost, in log odds, of leaving a detection out of a column.
const DROP: f64 = 30.0;
/// How far a box's centre may lie from its column's last, as a share of the page's character size.
const ALIGN: f64 = 0.45;
/// Pixels kept round an inner area when it is cropped for the detector.
const INNER_PAD: i64 = 8;

/// The spread of box shapes under which writing is regular; cursive ligatures vary far more.
const KAI_SPREAD: f64 = 0.43;
const COLUMN_KAI_SPREAD: f64 = 0.35;
const COLUMN_STYLE_LEAST: usize = 8;

/// How regular a script is, which sets how readily boxes are split, merged and dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Regular writing or print on a grid.
    Kai,
    /// Kuzushiji and other cursive hands.
    Cursive,
    /// Neither: what the command line makes of a style it has no settings for.
    Other,
}

impl Style {
    /// The log odds a cut must win by.
    fn margin(self) -> f64 {
        match self {
            Style::Kai => 0.0,
            Style::Cursive => 1.0,
            Style::Other => 0.5,
        }
    }

    /// The least framing probability kept.
    fn min_probability(self) -> f64 {
        match self {
            Style::Kai | Style::Other => 0.0,
            Style::Cursive => 0.2,
        }
    }

    /// The most characters one box is cut into.
    fn max_parts(self) -> usize {
        match self {
            Style::Kai => 6,
            Style::Cursive | Style::Other => 3,
        }
    }
}

/// How a page is cut. `None` leaves a choice to the page's and each column's style.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub style: Option<Style>,
    pub margin: Option<f64>,
    pub min_probability: Option<f64>,
}

/// The order pieces are numbered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// Columns right to left, each top to bottom: a classical Chinese, Japanese or Korean book.
    Rtl,
    /// Top to bottom, then left to right.
    Ltr,
    /// As found.
    None,
}

/// The spread of `ln(h / w)` over the boxes, when there are at least `least` of them.
fn shape_spread(rects: impl Iterator<Item = Rect>, least: usize) -> Option<f64> {
    let shapes: Vec<f64> =
        rects.filter(|rect| rect.w > 0.0 && rect.h > 0.0).map(|rect| (rect.h / rect.w).ln()).collect();
    (shapes.len() >= least).then(|| std_f64(&shapes))
}

/// A page's style, from how alike its boxes' shapes are.
pub fn detect_style(detections: &[Detection]) -> Style {
    match shape_spread(detections.iter().map(|found| found.rect), 10) {
        Some(spread) if spread < KAI_SPREAD => Style::Kai,
        _ => Style::Cursive,
    }
}

/// A column's style: a very regular column of a cursive page is print, such as a header.
///
/// A regular page's column is never taken for cursive. Its shapes vary because boxes hold several
/// characters, and the cursive cutoff would drop rare characters there.
pub fn detect_column_style(rects: impl Iterator<Item = Rect>, page: Style) -> Style {
    match shape_spread(rects, COLUMN_STYLE_LEAST) {
        Some(spread) if spread < COLUMN_KAI_SPREAD => Style::Kai,
        _ => page,
    }
}

/// A run of the page's detections read as one line, down the page or across one box.
struct Column<'a> {
    work: Work<'a>,
    /// The page's detections in the column.
    members: Vec<usize>,
    /// The detections each member holds.
    held: HashMap<usize, Vec<usize>>,
    style: Style,
    /// The column is one long or wide box, read by itself.
    alone: bool,
}

/// Boxes chained top to bottom into columns, as indices: each joins the column whose last box is centred
/// nearest it, within `ALIGN` of `size`, or starts a column.
fn chain(rects: &[Rect], size: f64) -> Vec<Vec<usize>> {
    let centre = |index: usize| rects[index].centre().0;
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&a, &b| rects[a].y.total_cmp(&rects[b].y));
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for index in order {
        let away = |chain: &Vec<usize>| (centre(chain[chain.len() - 1]) - centre(index)).abs();
        let near = chains.iter_mut().filter(|chain| away(chain) < ALIGN * size);
        match min_by_key(near, |chain| away(chain)) {
            Some(chain) => chain.push(index),
            None => chains.push(vec![index]),
        }
    }
    chains
}

fn column<'a>(
    ink: &'a PageInk,
    vertical: bool,
    members: Vec<usize>,
    detections: &[Detection],
    sizes: (f64, f64),
    style: Style,
    alone: bool,
) -> Column<'a> {
    let frame = ink.frame(vertical);
    let own: Vec<Detection> = members.iter().map(|&index| detections[index]).collect();
    let (cells, sizes) = cut::cells_of(vertical, None, &own, &frame, sizes, style.max_parts());
    let held = cut::nested(&own)
        .into_iter()
        .map(|(outer, inner)| (members[outer], inner.into_iter().map(|index| members[index]).collect()))
        .collect();
    Column { work: Work::new(Vec::new(), cells, frame, sizes), members, held, style, alone }
}

/// The page's detections as columns of cells, then every long or wide box as a line of its own.
fn columns_of<'a>(detections: &[Detection], ink: &'a PageInk, style: Option<Style>) -> Vec<Column<'a>> {
    let sizes = cut::page_sizes(detections);
    let rects: Vec<Rect> = detections.iter().map(|found| found.rect).collect();
    let size = median(&rects.iter().map(|rect| rect.w.max(rect.h)).collect::<Vec<_>>());
    let page_style = style.unwrap_or_else(|| detect_style(detections));
    let mut styles = vec![page_style; rects.len()];
    let mut found = Vec::new();
    for members in chain(&rects, size) {
        let own = members.iter().map(|&index| rects[index]);
        let style = style.unwrap_or_else(|| detect_column_style(own, page_style));
        members.iter().for_each(|&index| styles[index] = style);
        found.push(column(ink, true, members, detections, sizes, style, false));
    }
    let mut inside = vec![false; rects.len()];
    found.iter().flat_map(|column| column.held.values().flatten()).for_each(|&index| inside[index] = true);
    for (index, rect) in rects.iter().enumerate().filter(|(index, _)| !inside[*index]) {
        for (vertical, extent, breadth) in [(true, rect.h, rect.w), (false, rect.w, rect.h)] {
            if extent < TALL.0 * breadth {
                continue;
            }
            let sizes = (breadth, breadth);
            let alone = column(ink, vertical, vec![index], detections, sizes, styles[index], true);
            if alone.work.cells.len() > 1 {
                found.push(alone);
            }
        }
    }
    found
}

/// The candidates of a column whose odds of framing a character multiply highest, in order, with their
/// probabilities.
fn choose(work: &Work, framing: &Logistic, margin: f64) -> Vec<(usize, f64)> {
    let count = work.cells.len();
    let framed: Vec<f64> = work.spans.iter().map(|span| framing.probability(&span.features)).collect();
    let mut starts: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (index, span) in work.spans.iter().enumerate() {
        starts[span.start].push(index);
    }
    let mut best = vec![0.0; count + 1];
    let mut taken: Vec<Option<usize>> = vec![None; count];
    for boundary in (0..count).rev() {
        let ink = work.cells[boundary].source == cut::Source::Ink;
        best[boundary] = best[boundary + 1] - if ink { 0.0 } else { DROP };
        for &index in &starts[boundary] {
            let span = &work.spans[index];
            let p = framed[index].clamp(1e-6, 1.0 - 1e-6);
            if !matches!(span.kind, Kind::Box | Kind::Part) && p < 0.5 {
                continue;
            }
            let price = if span.kind == Kind::Box { 0.0 } else { margin };
            let odds = (p / (1.0 - p)).ln() - price + best[span.end];
            if odds > best[boundary] {
                (best[boundary], taken[boundary]) = (odds, Some(index));
            }
        }
    }
    let mut chosen = Vec::new();
    let mut boundary = 0;
    while boundary < count {
        match taken[boundary] {
            Some(index) => {
                chosen.push((index, framed[index]));
                boundary = work.spans[index].end;
            }
            None => boundary += 1,
        }
    }
    chosen
}

/// The boxes chosen in one column.
fn column_pieces(column: &Column, framing: &Logistic, margin: f64) -> Vec<Piece> {
    let work = &column.work;
    choose(work, framing, margin)
        .into_iter()
        .map(|(index, probability)| {
            let span = &work.spans[index];
            let mut detections: Vec<usize> = Vec::new();
            for index in work.cells[span.start..span.end].iter().filter_map(|cell| cell.detection) {
                let member = column.members[index];
                if !detections.contains(&member) {
                    detections.push(member);
                    detections.extend(column.held.get(&member).into_iter().flatten());
                }
            }
            Piece { rect: work.frame.rect(span.along, span.across), kind: span.kind, probability, detections }
        })
        .collect()
}

impl Column<'_> {
    /// The log odds a cut of this column must win by.
    fn margin(&self, options: &Options) -> f64 {
        // A box read alone was already found long or wide, so its split pays no margin.
        if self.alone { 0.0 } else { options.margin.unwrap_or(self.style.margin()) }
    }
}

/// Has the classifier read what decides the columns' cuts: `pieces_of` then finds the pieces it would find
/// had every candidate been read.
fn settle(found: &mut [Column], reader: &mut Reader, framing: &Logistic, options: &Options) -> Result<()> {
    reader.favour(&mut found.iter_mut().map(|column| &mut column.work).collect::<Vec<_>>());
    let alone: HashMap<usize, usize> = found
        .iter()
        .enumerate()
        .filter(|(_, column)| column.alone)
        .map(|(at, column)| (column.members[0], at))
        .collect();
    let mut open: Vec<usize> = (0..found.len()).filter(|&at| !found[at].alone).collect();
    loop {
        let mut wanted: HashMap<usize, Vec<usize>> = HashMap::new();
        while let Some(at) = open.pop() {
            let column = &found[at];
            let mut chosen = choose(&column.work, framing, column.margin(options));
            chosen.retain(|&(index, _)| !column.work.spans[index].read);
            if !chosen.is_empty() {
                wanted.insert(at, chosen.into_iter().map(|(index, _)| index).collect());
            } else if !column.alone {
                // The boxes this column leaves whole are read alone next.
                let whole = column_pieces(column, framing, column.margin(options));
                let whole = whole.iter().filter(|piece| piece.kind == Kind::Box);
                open.extend(whole.filter_map(|piece| alone.get(piece.detections.first()?)));
            }
        }
        if wanted.is_empty() {
            return Ok(());
        }
        let mut works: Vec<(&mut Work, Vec<usize>)> = found
            .iter_mut()
            .enumerate()
            .filter_map(|(at, column)| {
                Some((&mut column.work, wanted.remove(&at)?)).inspect(|_| open.push(at))
            })
            .collect();
        reader.read(&mut works)?;
    }
}

/// The boxes chosen in columns the models have read.
fn pieces_of(found: &[Column], framing: &Logistic, options: &Options) -> Vec<Piece> {
    // Of a box read both down and across, the later reading stands.
    let alone: HashMap<usize, &Column> =
        found.iter().filter(|column| column.alone).map(|column| (column.members[0], column)).collect();
    let mut pieces = Vec::new();
    for column in found.iter().filter(|column| !column.alone) {
        let least = options.min_probability.unwrap_or(column.style.min_probability());
        let mut own = Vec::new();
        for piece in column_pieces(column, framing, column.margin(options)) {
            let single = piece.detections.first().filter(|_| piece.kind == Kind::Box);
            let parts = single
                .and_then(|index| alone.get(index))
                .map(|column| column_pieces(column, framing, column.margin(options)))
                .unwrap_or_default();
            if parts.len() > 1 { own.extend(parts) } else { own.push(piece) }
        }
        pieces.extend(own.into_iter().filter(|piece| least <= 0.0 || piece.probability >= least));
    }
    pieces
}

/// The character boxes of a page with no transcription.
pub fn cut_page(
    detections: &[Detection],
    image: &Rgb,
    classifier: &mut dyn Classify,
    framing: &Logistic,
    options: &Options,
) -> Result<Vec<Piece>> {
    if detections.is_empty() {
        return Ok(Vec::new());
    }
    cut_on_ink(detections, image, &PageInk::new(ink_map(image)), classifier, framing, options)
}

fn cut_on_ink(
    detections: &[Detection],
    image: &Rgb,
    ink: &PageInk,
    classifier: &mut dyn Classify,
    framing: &Logistic,
    options: &Options,
) -> Result<Vec<Piece>> {
    let mut found = columns_of(detections, ink, options.style);
    settle(&mut found, &mut Reader::new(image, classifier, framing), framing, options)?;
    Ok(pieces_of(&found, framing, options))
}

/// Detects and cuts characters inside each inner text area of a page's layout.
///
/// Cropping to the area first keeps the detector's thresholds clear of scanner beds, borders and blank
/// leaves, and reads fewer tiles.
#[allow(clippy::too_many_arguments)]
pub fn cut_inner_areas(
    image: &Rgb,
    detector: &mut dyn FindBoxes,
    classifier: &mut dyn Classify,
    framing: &Logistic,
    layout: &PageLayout,
    sized: bool,
    reading: Reading,
    options: &Options,
) -> Result<Vec<Piece>> {
    let mut areas = layout.inner_areas.clone();
    let side = if reading == Reading::Rtl { -1.0 } else { 1.0 };
    areas.sort_by(|a, b| (side * a.x).total_cmp(&(side * b.x)));
    // The ink map is the whole page's, so the leaves of a spread share it.
    let mut ink: Option<PageInk> = None;
    let mut pieces = Vec::new();
    for area in areas {
        let x0 = (area.x as i64 - INNER_PAD).max(0);
        let y0 = (area.y as i64 - INNER_PAD).max(0);
        let x1 = (area.x2() as i64 + INNER_PAD).min(image.width as i64);
        let y1 = (area.y2() as i64 + INNER_PAD).min(image.height as i64);
        if x1 <= x0 + 4 || y1 <= y0 + 4 {
            continue;
        }
        let crop = image.crop(x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let found = if sized { detector.boxes_sized(&crop)? } else { detector.boxes(&crop)? };
        let detections: Vec<Detection> = found
            .into_iter()
            .map(|found| {
                let Rect { x, y, w, h } = found.rect;
                Detection { rect: Rect::new(x + x0 as f64, y + y0 as f64, w, h), ..found }
            })
            .filter(|found| {
                let size = found.rect.area();
                size > 0.0 && found.rect.intersection(&area) / size >= 0.5
            })
            .collect();
        if detections.is_empty() {
            continue;
        }
        let ink = ink.get_or_insert_with(|| PageInk::new(ink_map(image)));
        let own = cut_on_ink(&detections, image, ink, classifier, framing, options)?;
        pieces.extend(ordered(own, reading));
    }
    Ok(pieces)
}

/// Pieces in reading order.
pub fn ordered(mut pieces: Vec<Piece>, reading: Reading) -> Vec<Piece> {
    if reading == Reading::None || pieces.is_empty() {
        return pieces;
    }
    if reading == Reading::Ltr {
        pieces.sort_by(|a, b| a.rect.y.total_cmp(&b.rect.y).then(a.rect.x.total_cmp(&b.rect.x)));
        return pieces;
    }
    let width = median(&pieces.iter().map(|piece| piece.rect.w.max(piece.rect.h)).collect::<Vec<_>>());
    let centre = |piece: &Piece| piece.rect.centre().0;
    pieces.sort_by(|a, b| centre(b).total_cmp(&centre(a)));
    // A column may drift a little without splitting in two.
    pieces
        .chunk_by_mut(|a, b| (centre(a) - centre(b)).abs() <= 0.5 * width)
        .for_each(|column| column.sort_by(|a, b| a.rect.y.total_cmp(&b.rect.y)));
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(x: f64, y: f64) -> Piece {
        Piece { rect: Rect::new(x, y, 20.0, 20.0), kind: Kind::Box, probability: 1.0, detections: vec![] }
    }

    #[test]
    fn reading_orders() {
        let pieces = vec![piece(0.0, 0.0), piece(100.0, 50.0), piece(105.0, 0.0), piece(2.0, 50.0)];
        let places = |reading| {
            let ordered = ordered(pieces.clone(), reading);
            ordered.iter().map(|piece| (piece.rect.x, piece.rect.y)).collect::<Vec<_>>()
        };
        assert_eq!(places(Reading::Rtl), [(105.0, 0.0), (100.0, 50.0), (0.0, 0.0), (2.0, 50.0)]);
        assert_eq!(places(Reading::Ltr), [(0.0, 0.0), (105.0, 0.0), (2.0, 50.0), (100.0, 50.0)]);
        assert_eq!(places(Reading::None), [(0.0, 0.0), (100.0, 50.0), (105.0, 0.0), (2.0, 50.0)]);
    }

    #[test]
    fn style_follows_the_spread_of_shapes() {
        let page = |heights: &[f64]| -> Vec<Detection> {
            heights.iter().map(|&h| Detection { rect: Rect::new(0.0, 0.0, 20.0, h), score: 1.0 }).collect()
        };
        assert_eq!(detect_style(&page(&[20.0; 12])), Style::Kai);
        assert_eq!(detect_style(&page(&[20.0; 9])), Style::Cursive);
        let mixed = page(&[10.0, 80.0].repeat(6));
        assert_eq!(detect_style(&mixed), Style::Cursive);
        let rects = |page: Vec<Detection>| page.into_iter().map(|found| found.rect);
        assert_eq!(detect_column_style(rects(page(&[20.0; 8])), Style::Cursive), Style::Kai);
        assert_eq!(detect_column_style(rects(mixed), Style::Kai), Style::Kai);
    }

    #[test]
    fn boxes_chain_into_columns() {
        let rects =
            [(0.0, 0.0), (100.0, 5.0), (3.0, 40.0), (98.0, 45.0)].map(|(x, y)| Rect::new(x, y, 20.0, 20.0));
        assert_eq!(chain(&rects, 20.0), [vec![0, 2], vec![1, 3]]);
    }

    /// A classifier whose verdicts vary from sure to clueless with a crop's place and size.
    struct Erratic(Vec<String>, usize);

    impl Classify for Erratic {
        fn classes(&self) -> &[String] {
            &self.0
        }

        fn probabilities(&mut self, crops: &[Rgb]) -> Result<Vec<Vec<f64>>> {
            self.1 += crops.len();
            let row = |crop: &Rgb| {
                let sum: usize = crop.data.iter().map(|&value| value as usize).sum();
                let draw = (sum * 31 + crop.width * 7919 + crop.height * 104_729) % 1000;
                let top = (draw as f64 / 1000.0).max(0.02);
                let others = self.0.len() - 1;
                let rest = std::iter::repeat_n((1.0 - top) / others as f64, others);
                std::iter::once(top).chain(rest).collect()
            };
            Ok(crops.iter().map(row).collect())
        }

        fn probabilities_alone(&mut self, crop: &Rgb) -> Result<Vec<f64>> {
            let mut row = self.probabilities(std::slice::from_ref(crop))?.remove(0);
            row[0] *= 0.99;
            Ok(row)
        }

        fn last_is_alone(&self, _count: usize) -> bool {
            true
        }
    }

    #[test]
    fn reading_only_what_decides_changes_nothing() {
        // Columns of blots of many heights, some tall or wide, on paper whose shade varies by row.
        let mut page = Rgb::new(900, 1500, [235; 3]);
        let mut state = 7u64;
        let mut draw = |most: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % most) as usize
        };
        let mut detections = Vec::new();
        for column in 0..8 {
            let mut y = 20;
            while y < 1350 {
                let (x, w) = (20 + column * 110 + draw(12), 24 + draw(56));
                let h = if draw(5) == 0 { 90 + draw(50) } else { 14 + draw(50) };
                for row in (y..y + h).filter(|row| row % 23 > 2) {
                    page.row_mut(row)[x * 3..(x + w) * 3].fill(20 + (row % 90) as u8);
                }
                if draw(9) > 0 {
                    let rect = Rect::new(x as f64, y as f64, w as f64, h as f64);
                    detections.push(Detection { rect, score: 0.5 });
                }
                y += h + 2 + draw(14);
            }
        }
        let ink = PageInk::new(ink_map(&page));
        let model = |entropy: f64, top: f64| {
            let model = serde_json::json!({
                "features": ["kind_merge", "tall_abs", "top", "entropy", "density"],
                "mean": [0.4, 0.4, 0.7, 1.6, 0.2], "scale": [0.5, 0.3, 0.3, 2.1, 0.1],
                "weights": [-0.3, -1.4, top, entropy, 0.6], "bias": 0.5,
            });
            Logistic::parse(&model).unwrap()
        };
        for (framing, style) in [
            (model(-1.9, 0.3), Some(Style::Kai)),
            (model(-1.9, 0.3), Some(Style::Cursive)),
            (model(-0.6, -0.9), None),
            (model(0.8, 1.5), Some(Style::Other)),
        ] {
            let options = Options { style, ..Options::default() };
            let mut classifier = Erratic((0..40).map(|at| at.to_string()).collect(), 0);
            let mut every = columns_of(&detections, &ink, style);
            let mut works: Vec<&mut Work> = every.iter_mut().map(|column| &mut column.work).collect();
            cut::read(&mut works, &page, &mut classifier, Some(&framing)).unwrap();
            let all = std::mem::take(&mut classifier.1);
            let mut found = columns_of(&detections, &ink, style);
            let mut reader = Reader::new(&page, &mut classifier, &framing);
            settle(&mut found, &mut reader, &framing, &options).unwrap();
            let (want, got) = (pieces_of(&every, &framing, &options), pieces_of(&found, &framing, &options));
            assert!(want.len() > 100, "{} pieces", want.len());
            assert_eq!(got, want);
            assert!(classifier.1 < all, "{} of {all} read", classifier.1);
        }
    }
}
