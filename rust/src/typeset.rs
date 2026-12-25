//! Cut movable-type pages from line boxes with no transcription.
//!
//! The ink inside each line strip is projected onto the reading axis and split at the gaps between
//! characters. Double-column inline annotations (割註 / *warichū*) are recognised from their pixel
//! geometry alone and cut right column first. No model is involved.
//!
//! A line's text, when it has any, only estimates the character pitch; without it the line's cross size
//! is used.

use crate::num::{Histogram, argmin, median, min_by_key, percentile_f64, round_even};
use crate::raster::{Gray, Rgb};
use crate::schema::{Line, Rect};

/// Pixels added round a character's ink.
pub const PAD: i64 = 2;

type Run = (usize, usize);

/// A window onto a mask of ink (1) and paper (0).
#[derive(Clone, Copy)]
struct Mask<'a> {
    ink: &'a Gray,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

impl<'a> Mask<'a> {
    fn whole(ink: &'a Gray) -> Self {
        Self { ink, x0: 0, y0: 0, w: ink.width, h: ink.height }
    }

    /// Rows `[from, to)`, clamped as a Python slice is.
    fn rows(self, from: usize, to: usize) -> Self {
        let from = from.min(self.h);
        Self { y0: self.y0 + from, h: to.min(self.h).saturating_sub(from), ..self }
    }

    /// Columns `[from, to)`, clamped as a Python slice is.
    fn columns(self, from: usize, to: usize) -> Self {
        let from = from.min(self.w);
        Self { x0: self.x0 + from, w: to.min(self.w).saturating_sub(from), ..self }
    }

    fn lines(self) -> impl DoubleEndedIterator<Item = &'a [u8]> + ExactSizeIterator {
        (self.y0..self.y0 + self.h).map(move |y| &self.ink.row(y)[self.x0..self.x0 + self.w])
    }

    fn row_sums(self) -> Vec<u32> {
        self.lines().map(|line| line.iter().map(|&v| v as u32).sum()).collect()
    }

    fn column_sums(self) -> Vec<u32> {
        let mut sums = vec![0u32; self.w];
        for line in self.lines() {
            sums.iter_mut().zip(line).for_each(|(sum, &v)| *sum += v as u32);
        }
        sums
    }

    fn total(self) -> u32 {
        self.row_sums().iter().sum()
    }

    /// The first and past-the-last inked rows.
    fn inked_rows(self) -> Option<Run> {
        extent(&self.row_sums())
    }

    /// The first and past-the-last inked columns.
    fn inked_columns(self) -> Option<Run> {
        extent(&self.column_sums())
    }
}

fn extent(sums: &[u32]) -> Option<Run> {
    let first = sums.iter().position(|&v| v > 0)?;
    let last = sums.iter().rposition(|&v| v > 0)?;
    Some((first, last + 1))
}

/// `max(least, round(value))`.
fn at_least(least: usize, value: f64) -> usize {
    least.max(round_even(value).max(0) as usize)
}

fn runs_of(sums: &[u32]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (index, _) in sums.iter().enumerate().filter(|(_, v)| **v > 0) {
        match runs.last_mut() {
            Some(run) if run.1 == index => run.1 = index + 1,
            _ => runs.push((index, index + 1)),
        }
    }
    runs
}

/// When runs join and when a run is split, in shares of the pitch.
struct Joining {
    merge_span: f64,
    merge_gap: f64,
    split: f64,
}

const NORMAL: Joining = Joining { merge_span: 0.92, merge_gap: 0.28, split: 1.55 };

fn merge_and_split(runs: &[Run], sums: &[u32], pitch: f64, joining: &Joining) -> Vec<Run> {
    let mut merged: Vec<Run> = Vec::new();
    for &(start, end) in runs {
        match merged.last_mut() {
            Some(last)
                if (end - last.0) as f64 <= joining.merge_span * pitch
                    && (start as f64 - last.1 as f64) <= (joining.merge_gap * pitch).max(4.0) =>
            {
                last.1 = end;
            }
            _ => merged.push((start, end)),
        }
    }
    let mut segments = Vec::new();
    for (start, end) in merged {
        let length = (end - start) as f64;
        if length < joining.split * pitch {
            segments.push((start, end));
            continue;
        }
        let parts = at_least(2, length / pitch);
        let share = length / parts as f64;
        let mut cuts = vec![start];
        for part in 1..parts {
            let target = start as f64 + (length * part as f64) / parts as f64;
            let low = round_even(target - 0.3 * share).max(cuts[cuts.len() - 1] as i64 + 4) as usize;
            let high = round_even(target + 0.3 * share).min(end as i64 - 4).max(0) as usize;
            if high > low {
                cuts.push(low + argmin(&sums[low..high]));
            }
        }
        cuts.push(end);
        segments.extend(cuts.windows(2).filter(|pair| pair[1] > pair[0]).map(|pair| (pair[0], pair[1])));
    }
    segments
}

/// The main column's ink inside `sub`, without the sliver of a neighbouring column.
///
/// Runs of inked columns closer than 0.30 of the pitch belong together, which keeps the two halves of a
/// warichū (whose gutter is narrower) and drops ink across a wide inter-column gap.
fn trim_edge_bleed(sub: Mask, pitch: f64) -> Run {
    let sums = sub.column_sums();
    let gap = (0.30 * pitch).max(10.0);
    let mut clusters: Vec<(Run, u32)> = Vec::new();
    for (start, end) in runs_of(&sums) {
        let ink: u32 = sums[start..end].iter().sum();
        match clusters.last_mut() {
            Some((run, mass)) if (start - run.1) as f64 <= gap => {
                run.1 = end;
                *mass += ink;
            }
            _ => clusters.push(((start, end), ink)),
        }
    }
    min_by_key(clusters, |cluster| -(cluster.1 as f64)).map_or((0, 0), |cluster| cluster.0)
}

/// Whether `band` has the curved arch of a vertical parenthesis: `︵` at the top or `︶` at the bottom.
fn is_paren_arch(band: Mask, top: bool) -> bool {
    if band.h < 4 || band.w < 12 {
        return false;
    }
    let covered = band.column_sums().iter().filter(|&&v| v > 0).count();
    if (covered as f64 / band.w as f64) < 0.75 {
        return false;
    }
    let third = (band.w / 3).max(1);
    let mean_y = |part: Mask| -> Option<f64> {
        let sums = part.row_sums();
        let total: u32 = sums.iter().sum();
        let moment: u32 = sums.iter().enumerate().map(|(y, &n)| y as u32 * n).sum();
        (total > 0).then(|| (moment as f32 / total as f32) as f64)
    };
    let left = mean_y(band.columns(0, third));
    let centre = mean_y(band.columns(third, band.w - third));
    let right = mean_y(band.columns(band.w - third, band.w));
    let (Some(left), Some(centre), Some(right)) = (left, centre, right) else {
        return false;
    };
    if top { left.min(right) - centre >= 1.2 } else { centre - left.max(right) >= 1.2 }
}

/// The columns a warichū's gutter may lie in, given the trimmed ink of a row.
fn gutter_zone((ix1, ix2): Run) -> Option<Run> {
    let ink = ix2 - ix1;
    let low = ix1 + at_least(4, 0.30 * ink as f64);
    let high = ix1 as i64 + (ink as i64 - 4).min(round_even(0.70 * ink as f64));
    (high > low as i64).then_some((low, high as usize))
}

/// Rows to peel off the top and bottom of a run where a vertical parenthesis bridges a warichū's gutter.
fn peel_paren_arc(sub: Mask, pitch: f64) -> (usize, usize) {
    let h = sub.h;
    if (h as f64) < 0.65 * pitch || (sub.w as f64) < 0.70 * pitch {
        return (0, 0);
    }
    let most = (h / 2).min(at_least(0, 0.42 * pitch));
    let (ix1, ix2) = trim_edge_bleed(sub, pitch);
    if ((ix2 - ix1) as f64) < 0.70 * pitch {
        return (0, 0);
    }
    let Some((low, high)) = gutter_zone((ix1, ix2)) else {
        return (0, 0);
    };
    let clear = |part: Mask| part.columns(low, high).column_sums().into_iter().min() == Some(0);
    if clear(sub) {
        return (0, 0);
    }
    let trimmed = sub.columns(ix1, ix2);
    let sums = trimmed.row_sums();
    let is_arc = |band: Mask, size: usize, top: bool| {
        (band.total() as f64 / (band.h * band.w) as f64) < 0.48
            && size as f64 <= 0.40 * pitch
            && is_paren_arch(band, top)
    };
    // Peel to the thinnest row just past the first clear gutter, so the whole arch goes.
    if let Some(first) = (4..=most).find(|&cut| clear(sub.rows(cut, h))) {
        let cut = first + argmin(&sums[first..=most.min(first + 14)]);
        if is_arc(trimmed.rows(0, cut), cut, true) {
            return (cut, 0);
        }
    }
    if let Some(first) = (4..=most).find(|&cut| clear(sub.rows(0, h - cut))) {
        let last = most.min(first + 14);
        let upward: Vec<u32> = sums[h - last..h - first + 1].iter().rev().copied().collect();
        let cut = first + if last > first { argmin(&upward) } else { 0 };
        if is_arc(trimmed.rows(h - cut, h), cut, false) {
            return (0, cut);
        }
    }
    (0, 0)
}

/// Whether a sub-column has a gap or a marked valley between two stacked glyphs.
fn has_split_evidence(sums: &[u32], segments: &[Run]) -> bool {
    segments.windows(2).any(|pair| {
        let ((a1, b1), (a2, b2)) = (pair[0], pair[1]);
        if a2 > b1 {
            return true;
        }
        let peak = |from: usize, to: usize| {
            sums[from.min(sums.len())..(to + 1).min(sums.len())].iter().copied().max().unwrap_or(0) as f64
        };
        let lower = peak(a1, b1).min(peak(a2, b2));
        lower > 0.0 && sums[b1.min(sums.len() - 1)] as f64 <= 0.60 * lower
    })
}

/// One row (or merged rows) of a warichū: its span, gutter and trimmed columns.
#[derive(Clone, Copy, Debug)]
struct Row {
    start: usize,
    end: usize,
    split: usize,
    columns: Run,
    /// Both halves hold stacked glyphs, which is a warichū beyond doubt.
    strong: bool,
}

/// The gutter of a double-column slice, from pixels alone.
fn find_warichu_row(sub: Mask, pitch: f64) -> Option<Row> {
    let height = sub.h as f64;
    if sub.h < 12 || sub.w < 24 {
        return None;
    }
    let (ix1, ix2) = trim_edge_bleed(sub, pitch);
    let ink = (ix2 - ix1) as f64;
    if ink < 0.70 * pitch || ink > 1.60 * pitch {
        return None;
    }
    let (low, high) = gutter_zone((ix1, ix2))?;
    let sums = sub.column_sums();
    let split = low + argmin(&sums[low..high]);
    // The gutter is clean, or carries one pixel of noise on a tall block.
    if sums[split] > (height >= 0.9 * pitch) as u32 {
        return None;
    }
    let (left, right) = (sub.columns(ix1, split), sub.columns(split + 1, ix2));
    let width = |half: Mask| half.inked_columns().map(|(a, b)| (b - a) as f64);
    let (left_w, right_w) = (width(left)?, width(right)?);
    if left_w < 0.22 * pitch || right_w < 0.22 * pitch || left_w.min(right_w) / left_w.max(right_w) < 0.42 {
        return None;
    }
    let row = |strong| Some(Row { start: 0, end: sub.h, split, columns: (ix1, ix2), strong });

    // Case A: at least two stacked half-size glyphs on both sides, which no single kanji such as 海 or 橋
    // shows. Up to 1.25 pitch a kanji could still pass, so there each side must show a gap or valley.
    if height >= 0.95 * pitch {
        let half = (0.52 * pitch).max(10.0);
        let stack = |side: Mask| {
            let sums = side.row_sums();
            let runs = merge_and_split(&runs_of(&sums), &sums, half, &Joining { split: 1.65, ..NORMAL });
            let sizes: Vec<f64> = runs.iter().map(|run| (run.1 - run.0) as f64).collect();
            let stacked = runs.len() >= 2 && (0.25 * pitch..=0.75 * pitch).contains(&median(&sizes));
            stacked && (height >= 1.25 * pitch || has_split_evidence(&sums, &runs))
        };
        if stack(left) && stack(right) {
            return row(true);
        }
    }

    // Case B: one short, wide row of two roughly square halves (加於, かな), too short for a kanji and too
    // tall for a radical such as 艹.
    let tall = |half: Mask| half.inked_rows().map_or(0.0, |(a, b)| (b - a) as f64);
    let (left_h, right_h) = (tall(left), tall(right));
    let square = |width: f64| (0.45..=1.85).contains(&(width / height.max(1.0)));
    if (0.36 * pitch..=0.68 * pitch).contains(&height)
        && left_h.min(right_h) >= 0.22 * pitch
        && left_h.max(right_h) >= 0.34 * pitch
        && ink >= 1.25 * height
        && square(left_w)
        && square(right_w)
    {
        return row(false);
    }
    None
}

#[derive(Debug)]
enum Block {
    Normal(Run),
    Warichu(Vec<Row>),
}

/// The runs of a vertical strip, told apart into normal runs and warichū blocks.
fn find_blocks(mask: Mask, runs: &[Run], pitch: f64) -> Vec<Block> {
    let mut found: Vec<(Run, Option<Row>)> = Vec::new();
    let place = |row: Row, start: usize| Row { start: start + row.start, end: start + row.end, ..row };
    for &(start, end) in runs {
        let sub = mask.rows(start, end);
        let mut row = find_warichu_row(sub, pitch);
        if row.is_none() {
            // A parenthesis (︵ or ︶) touching the text may bridge the gutter.
            let (top, bottom) = peel_paren_arc(sub, pitch);
            if top > 0 || bottom > 0 {
                let (from, to) = (start + top, end - bottom);
                if let Some(inner) = find_warichu_row(mask.rows(from, to), pitch) {
                    if top > 0 {
                        found.push(((start, from), None));
                    }
                    found.push(((from, to), Some(place(inner, from))));
                    if bottom > 0 {
                        found.push(((to, end), None));
                    }
                    continue;
                }
            }
        }
        row = row.map(|row| place(row, start));
        found.push(((start, end), row));
    }

    // Adjoining rows whose gutters line up make one block: a strong row, or at least two weak ones.
    let mut blocks = Vec::new();
    let mut index = 0;
    while index < found.len() {
        let (run, first) = found[index];
        if let Some(first) = first {
            let mut rows = vec![first];
            for next in found[index + 1..].iter().map_while(|(_, row)| *row) {
                let splits: Vec<f64> = rows.iter().map(|row| row.split as f64).collect();
                let gap = (next.start - rows[rows.len() - 1].end) as f64;
                if gap > 0.60 * pitch || (next.split as f64 - median(&splits)).abs() > 0.22 * pitch {
                    break;
                }
                rows.push(next);
            }
            let tall = (rows[rows.len() - 1].end - run.0) as f64 >= 0.95 * pitch;
            if tall && (rows.len() >= 2 || rows.iter().any(|row| row.strong)) {
                index += rows.len();
                blocks.push(Block::Warichu(rows));
                continue;
            }
        }
        blocks.push(Block::Normal(run));
        index += 1;
    }
    blocks
}

/// Where a strip lies on its page, and the page's size.
#[derive(Clone, Copy)]
struct Place {
    x: usize,
    y: usize,
    width: i64,
    height: i64,
    pad: i64,
}

impl Place {
    /// The padded box of ink spanning `columns` and `rows` of the strip; `None` when it is dust.
    fn character(&self, columns: Run, rows: Run) -> Option<Rect> {
        let x1 = ((self.x + columns.0) as i64 - self.pad).max(0);
        let y1 = ((self.y + rows.0) as i64 - self.pad).max(0);
        let x2 = ((self.x + columns.1) as i64 + self.pad).min(self.width);
        let y2 = ((self.y + rows.1) as i64 + self.pad).min(self.height);
        let (w, h) = (x2 - x1, y2 - y1);
        (w.max(h) >= 6 && w.min(h) >= 3).then(|| Rect::new(x1 as f64, y1 as f64, w as f64, h as f64))
    }
}

fn offset((from, to): Run, by: usize) -> Run {
    (from + by, to + by)
}

fn cut_subcolumn(sub: Mask, place: &Place, (dx, dy): (usize, usize), half_pitch: f64) -> Vec<Rect> {
    let sums = sub.row_sums();
    let joining = Joining { merge_span: 1.05, merge_gap: 0.32, split: 1.60 };
    merge_and_split(&runs_of(&sums), &sums, half_pitch, &joining)
        .into_iter()
        .filter_map(|(start, end)| {
            let patch = sub.rows(start, end);
            let (rows, columns) = (patch.inked_rows()?, patch.inked_columns()?);
            place.character(offset(columns, dx), offset(rows, dy + start))
        })
        .collect()
}

/// The characters of a warichū block: the right column top to bottom, then the left.
///
/// Each row keeps its own gutter; a median gutter can cross a glyph when rows skew.
fn cut_warichu(mask: Mask, rows: &[Row], place: &Place, pitch: f64) -> Vec<Rect> {
    let half_pitch = (0.55 * pitch).max(10.0);
    let side = |columns: fn(&Row) -> Run| {
        rows.iter().flat_map(move |row| {
            let (from, to) = columns(row);
            cut_subcolumn(
                mask.rows(row.start, row.end).columns(from, to),
                place,
                (from, row.start),
                half_pitch,
            )
        })
    };
    let right = side(|row| (row.split + 1, row.columns.1));
    right.chain(side(|row| (row.columns.0, row.split))).collect()
}

fn has_warichu(sub: Mask, pitch: f64) -> bool {
    if sub.w < 24 || pitch < 24.0 {
        return false;
    }
    let (mut inside, mut total) = (0, 0);
    for block in find_blocks(sub, &runs_of(&sub.row_sums()), pitch) {
        match block {
            Block::Normal(run) => total += run.1 - run.0,
            Block::Warichu(rows) => {
                let height = rows[rows.len() - 1].end - rows[0].start;
                inside += height;
                total += height;
            }
        }
    }
    total > 0 && inside as f64 >= 0.35 * total as f64
}

/// The two side-by-side characters of a wide segment, right half first, as column ranges.
fn split_wide_pair(sub: Mask) -> Option<[Run; 2]> {
    let (iy1, iy2) = sub.inked_rows()?;
    let (ix1, ix2) = sub.inked_columns()?;
    let (ink_h, ink_w) = (iy2 - iy1, ix2 - ix1);
    if ink_h < 14 || ink_w < 34 || (ink_w as f64) < 1.38 * ink_h as f64 {
        return None;
    }
    let patch = sub.rows(iy1, iy2).columns(ix1, ix2);
    let sums = patch.column_sums();
    let low = at_least(4, 0.25 * ink_w as f64);
    let high = (ink_w - 4).min(at_least(0, 0.75 * ink_w as f64));
    if high <= low {
        return None;
    }
    let split = low + argmin(&sums[low..high]);
    if sums[split] > (ink_h >= 24) as u32 {
        return None;
    }
    let (left, right) = (patch.columns(0, split), patch.columns(split + 1, ink_w));
    let (left_x, right_x) = (left.inked_columns()?, right.inked_columns()?);
    let (left_y, right_y) = (left.inked_rows()?, right.inked_rows()?);
    let size = |run: Run| run.1 - run.0;
    let (narrow, wide) = (size(left_x).min(size(right_x)), size(left_x).max(size(right_x)));
    if narrow < at_least(7, 0.28 * ink_h as f64)
        || size(left_y).min(size(right_y)) < at_least(8, 0.35 * ink_h as f64)
        || (narrow as f64 / wide as f64) < 0.25
        || (left.total().min(right.total()) as f64) < 0.12 * patch.total() as f64
    {
        return None;
    }
    Some([offset(right_x, ix1 + split + 1), offset(left_x, ix1)])
}

/// The `window`-wide columns with the most ink, widened to the thin columns beside them.
fn dominant_window(sums: &[u32], window: usize, margin: usize, least: usize) -> Run {
    let width = sums.len();
    let mut ink: u32 = sums[..window].iter().sum();
    let mut inks = vec![ink];
    for x in window..width {
        ink = ink + sums[x] - sums[x - window];
        inks.push(ink);
    }
    let most = inks.iter().copied().max().unwrap_or(0);
    if most == 0 {
        return (0, width);
    }
    let centre = 0.5 * (width - window) as f64;
    let fullest = inks.iter().enumerate().filter(|(_, ink)| **ink == most).map(|(x, _)| x);
    let best = min_by_key(fullest, |&x| (x as f64 - centre).abs()).unwrap_or(0);

    let from = best.saturating_sub(margin);
    let beside: Vec<u32> = sums[from..width.min(best + 4)].iter().rev().copied().collect();
    let left = from + beside.len() - 1 - argmin(&beside);
    let from = (best + window).saturating_sub(4);
    let right = from + argmin(&sums[from..width.min(best + window + margin)]) + 1;
    if (right as i64 - left as i64) < least as i64 { (0, width) } else { (left, width.min(right)) }
}

/// The columns to keep of a strip much wider than the pitch: its dominant character column.
///
/// A line box sometimes takes in ruby or a neighbouring column. A strip whose main ink is a warichū is
/// kept whole, because there the text counts two half-size glyphs a row and the pitch comes out small.
fn trim_wide_strip(mask: Mask, pitch: f64, characters: usize) -> Run {
    let width = mask.w;
    if width <= at_least(16, pitch * 1.65) {
        return (0, width);
    }
    let (left, right) = trim_edge_bleed(mask, pitch);
    let ink = right - left;
    if (24..=at_least(120, pitch * 4.5)).contains(&ink)
        && has_warichu(mask.columns(left, right), (ink as f64).min((pitch * 2.1).max(32.0)))
    {
        return (left, right);
    }
    let sums = mask.column_sums();
    let window = width.min(at_least(0, pitch * 1.15)).max(12);
    let margin = at_least(4, pitch * 0.25);
    let (left, right) = dominant_window(&sums, window, margin, at_least(8, pitch * 0.5));

    // About half the expected characters may mean a warichū beside a neighbour's bleed: look wider.
    if left > 0 || right < width {
        let runs = runs_of(&mask.columns(left, right).row_sums()).len();
        let wider = window.max(width.min(at_least(0, pitch * 2.3)));
        if runs >= 2 && runs as f64 <= 0.65 * characters as f64 && wider > window {
            let margin = margin.max(at_least(0, pitch * 0.35));
            let (left, right) = dominant_window(&sums, wider, margin, at_least(24, pitch * 1.2));
            if has_warichu(mask.columns(left, right), (right as f64) - (left as f64)) {
                return (left, right);
            }
        }
    }
    (left, right)
}

/// The number of characters in a line's text without its surrounding space.
fn text_length(line: &Line) -> usize {
    let space = |c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c);
    line.text.trim_matches(space).chars().count()
}

/// The character pitch along a line.
///
/// On a vertical line the text counts warichū half-glyphs as full cells, which can shrink the pitch below
/// the main column's, so the column's own width is the least it may be. After a wide strip was trimmed,
/// that width is the median over the strip's runs, which a skewed column does not inflate.
fn line_pitch(line: &Line, span: usize, mask: Mask, cross: f64, trimmed: bool) -> f64 {
    let characters = text_length(line);
    let estimate = if characters >= 2 { span as f64 / characters as f64 } else { cross };
    let bound = |pitch: f64| pitch.min(cross * 1.35).max(12.0);
    let pitch = bound(estimate);
    if !line.vertical {
        return pitch;
    }
    if trimmed && characters >= 8 {
        let widths: Vec<f64> = runs_of(&mask.row_sums())
            .into_iter()
            .filter_map(|(start, end)| mask.rows(start, end).inked_columns())
            .map(|(a, b)| (b - a) as f64)
            .collect();
        return if widths.len() >= 2 { bound(estimate.max(median(&widths))) } else { estimate.max(12.0) };
    }
    let (left, right) = trim_edge_bleed(mask, pitch);
    bound(estimate.max((right - left) as f64))
}

/// The line box padded by `pad` and cut to the image; `None` when it lies outside.
fn strip_bounds(gray: &Gray, rect: &Rect, pad: i64) -> Option<[usize; 4]> {
    let x1 = (round_even(rect.x) - pad).max(0);
    let y1 = (round_even(rect.y) - pad).max(0);
    let x2 = (round_even(rect.x2()) + pad).min(gray.width as i64);
    let y2 = (round_even(rect.y2()) + pad).min(gray.height as i64);
    (x2 > x1 && y2 > y1).then_some([x1, y1, x2, y2].map(|v| v as usize))
}

/// A strip as ink and paper: ink is 40 levels darker than the strip's bright side.
fn ink_of(strip: Gray) -> Gray {
    let paper = Histogram::of(strip.data.iter().copied()).percentile(85.0);
    let limit = (paper - 40.0).max(30.0);
    let mut ink = strip;
    ink.data.iter_mut().for_each(|value| *value = ((*value as f64) < limit) as u8);
    ink
}

/// A line's ink with everything the cut needs to know about it.
struct Strip {
    ink: Gray,
    columns: Run,
    place: Place,
    pitch: f64,
}

impl Strip {
    fn of(gray: &Gray, line: &Line, pad: i64) -> Option<Self> {
        let rect = line.rect.as_ref()?;
        let [x1, y1, x2, y2] = strip_bounds(gray, rect, pad)?;
        let ink = ink_of(gray.crop(x1, y1, x2, y2));
        let whole = Mask::whole(&ink);
        let mut columns = (0, whole.w);
        let characters = text_length(line);
        if line.vertical && characters >= 8 && whole.total() > 0 {
            columns = trim_wide_strip(whole, whole.h as f64 / characters as f64, characters);
        }
        let mask = whole.columns(columns.0, columns.1);
        if mask.total() == 0 {
            return None;
        }
        let trimmed = columns != (0, whole.w);
        let (span, cross) = match (line.vertical, trimmed) {
            (true, true) => (mask.h, mask.w as f64),
            (true, false) => (mask.h, rect.w),
            (false, _) => (mask.w, rect.h),
        };
        let pitch = line_pitch(line, span, mask, cross.max(1.0), trimmed);
        let (width, height) = (gray.width as i64, gray.height as i64);
        let place = Place { x: x1 + columns.0, y: y1, width, height, pad };
        Some(Self { ink, columns, place, pitch })
    }

    fn mask(&self) -> Mask<'_> {
        Mask::whole(&self.ink).columns(self.columns.0, self.columns.1)
    }
}

/// Every character of a line strip, in reading order.
///
/// Nothing is dropped for its area or shape; the only floor is a 3 px dust filter on the padded box, so
/// thin strokes and narrow kana survive.
pub fn cut_line_characters(gray: &Gray, line: &Line, pad: i64) -> Vec<Rect> {
    let Some(strip) = Strip::of(gray, line, pad) else {
        return Vec::new();
    };
    let (mask, place, pitch) = (strip.mask(), &strip.place, strip.pitch);
    if !line.vertical {
        let sums = mask.column_sums();
        return merge_and_split(&runs_of(&sums), &sums, pitch, &NORMAL)
            .into_iter()
            .filter_map(|(start, end)| {
                let sub = mask.columns(start, end);
                place.character(offset(sub.inked_columns()?, start), sub.inked_rows()?)
            })
            .collect();
    }
    // Warichū are found before runs merge, or their short rows would join into one wide box.
    let sums = mask.row_sums();
    let mut boxes = Vec::new();
    let mut waiting: Vec<Run> = Vec::new();
    for block in find_blocks(mask, &runs_of(&sums), pitch) {
        match block {
            Block::Normal(run) => waiting.push(run),
            Block::Warichu(rows) => {
                cut_normal(mask, &std::mem::take(&mut waiting), &sums, place, pitch, &mut boxes);
                boxes.extend(cut_warichu(mask, &rows, place, pitch));
            }
        }
    }
    cut_normal(mask, &waiting, &sums, place, pitch, &mut boxes);
    boxes
}

fn cut_normal(mask: Mask, runs: &[Run], sums: &[u32], place: &Place, pitch: f64, boxes: &mut Vec<Rect>) {
    for (start, end) in merge_and_split(runs, sums, pitch, &NORMAL) {
        let sub = mask.rows(start, end);
        let (Some(rows), Some(mut columns)) = (sub.inked_rows(), sub.inked_columns()) else {
            continue;
        };
        if (columns.1 - columns.0) as f64 > 1.35 * pitch {
            // Too wide for one character: keep the ink near the run closest to the strip's middle.
            let runs = runs_of(&sub.column_sums());
            let middle = |run: &Run| (run.0 + run.1 - 1) as f64 / 2.0;
            let centre = sub.w as f64 / 2.0;
            if let Some(anchor) = min_by_key(&runs, |run| (middle(run) - centre).abs()) {
                let near = |run: &&Run| (middle(run) - middle(anchor)).abs() <= 0.65 * pitch;
                let kept: Vec<&Run> = runs.iter().filter(near).collect();
                if let (Some(first), Some(last)) = (kept.first(), kept.last()) {
                    columns = (first.0, last.1);
                }
            }
        }
        let cropped = sub.columns(columns.0, columns.1);
        if let Some(pair) = split_wide_pair(cropped) {
            boxes.extend(pair.into_iter().filter_map(|half| {
                let rows = cropped.columns(half.0, half.1).inked_rows()?;
                place.character(offset(half, columns.0), offset(rows, start))
            }));
            continue;
        }
        boxes.extend(place.character(columns, offset(rows, start)));
    }
}

/// One detected double-column 割註 region and its characters in reading order.
#[derive(Clone, Debug, PartialEq)]
pub struct WarichuBlock {
    pub rect: Rect,
    pub characters: Vec<Rect>,
}

/// Every warichū block of a vertical line.
pub fn find_line_warichu_blocks(gray: &Gray, line: &Line, pad: i64) -> Vec<WarichuBlock> {
    let Some(strip) = line.vertical.then(|| Strip::of(gray, line, pad)).flatten() else {
        return Vec::new();
    };
    let mask = strip.mask();
    let mut found = Vec::new();
    for block in find_blocks(mask, &runs_of(&mask.row_sums()), strip.pitch) {
        let Block::Warichu(rows) = block else {
            continue;
        };
        let characters = cut_warichu(mask, &rows, &strip.place, strip.pitch);
        if characters.len() < 2 {
            continue;
        }
        let low = |side: fn(&Rect) -> f64| characters.iter().map(side).fold(f64::INFINITY, f64::min);
        let high = |side: fn(&Rect) -> f64| characters.iter().map(side).fold(f64::NEG_INFINITY, f64::max);
        let (x, y) = (low(|r| r.x), low(|r| r.y));
        let rect = Rect::new(x, y, high(Rect::x2) - x, high(Rect::y2) - y);
        found.push(WarichuBlock { rect, characters });
    }
    found
}

/// The ink box inside a padded character box.
fn unpadded(rect: &Rect, pad: i64) -> Rect {
    let pad = pad as f64;
    let (x1, y1) = (rect.x + pad, rect.y + pad);
    let (x2, y2) = ((rect.x2() - pad).max(x1 + 1.0), (rect.y2() - pad).max(y1 + 1.0));
    Rect::new(x1, y1, x2 - x1, y2 - y1)
}

/// Whether two boxes overlap by at least `iou`, or by `share` of the smaller.
fn collide(a: &Rect, b: &Rect, iou: f64, share: f64) -> bool {
    let shared = a.intersection(b);
    if shared <= 0.0 {
        return false;
    }
    let (area_a, area_b) = (a.area().max(1.0), b.area().max(1.0));
    shared / (area_a + area_b - shared).max(1.0) >= iou || shared / area_a.min(area_b) >= share
}

const SEAM_STEP: usize = 24;

/// A smooth vertical seam of least ink across a band, as a column for each row.
fn find_seam(band: Mask) -> Vec<i64> {
    let (w, h) = (band.w, band.h);
    if w <= 1 || h == 0 {
        return vec![0; h];
    }
    let steps = h.div_ceil(SEAM_STEP);
    let centre = 0.5 * (w - 1) as f32;
    let mut total: Vec<f32> = Vec::new();
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(steps);
    for step in 0..steps {
        let ink = band.rows(step * SEAM_STEP, (step + 1) * SEAM_STEP).column_sums();
        let cost = |x: usize| {
            let beside = ink[x.saturating_sub(1)] as f32 + ink[(x + 1).min(w - 1)] as f32;
            ink[x] as f32 + 0.35 * beside + 0.08 * (x as f32 - centre).abs()
        };
        if step == 0 {
            total = (0..w).map(cost).collect();
            back.push(vec![0; w]);
            continue;
        }
        let (next, from) = (0..w)
            .map(|x| {
                let low = x.saturating_sub(2);
                let reach: Vec<f64> = (low..w.min(x + 3))
                    .map(|near| total[near] as f64 + 0.6 * near.abs_diff(x) as f64)
                    .collect();
                let best = argmin(&reach);
                ((cost(x) as f64 + reach[best]) as f32, low + best)
            })
            .unzip();
        total = next;
        back.push(from);
    }
    let mut path = vec![0; steps];
    path[steps - 1] = argmin(&total);
    for step in (0..steps - 1).rev() {
        path[step] = back[step + 1][path[step + 1]];
    }
    (0..h).map(|y| path[y / SEAM_STEP] as i64).collect()
}

/// Which side of a seam does not belong to a line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// A seam a line is cut along: the page column for each row from `top`.
struct Clip {
    top: i64,
    side: Side,
    seam: std::rc::Rc<Vec<i64>>,
}

/// Parts vertical lines whose boxes overlap sideways along seams of least ink, so that each is cut
/// without its neighbour's bleed.
fn column_seams(gray: &Gray, lines: &[Line]) -> Vec<Vec<Clip>> {
    let (width, height) = (gray.width as i64, gray.height as i64);
    let mut clips: Vec<Vec<Clip>> = lines.iter().map(|_| Vec::new()).collect();
    let mut columns: Vec<(usize, Rect)> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.vertical)
        .filter_map(|(index, line)| Some((index, line.rect?)))
        .collect();
    let centre = |rect: &Rect| rect.x + rect.w / 2.0;
    columns.sort_by(|a, b| centre(&a.1).total_cmp(&centre(&b.1)));
    for (at, (i, a)) in columns.iter().enumerate() {
        for (j, b) in &columns[at + 1..] {
            // Far apart, or two detections of one column.
            if b.x > a.x2() + 4.0 || centre(b) - centre(a) < 12.0 {
                continue;
            }
            let shared = (a.x2().min(b.x2()) - a.x.max(b.x)).max(0.0);
            let union = (a.x2().max(b.x2()) - a.x.min(b.x)).max(1.0);
            if shared / union >= 0.75 {
                continue;
            }
            let y1 = round_even(a.y.max(b.y)).max(0);
            let y2 = round_even(a.y2().min(b.y2())).min(height);
            let x1 = round_even(a.x.min(b.x).max(centre(a) - 4.0)).max(0);
            let x2 = round_even(a.x2().max(b.x2()).min(centre(b) + 4.0)).min(width);
            if y2 - y1 < 30 || x2 - x1 < 6 {
                continue;
            }
            let ink = ink_of(gray.crop(x1 as usize, y1 as usize, x2 as usize, y2 as usize));
            let mut seam = find_seam(Mask::whole(&ink));
            seam.iter_mut().for_each(|x| *x += x1);

            // Two columns that start or end within a glyph's height are parted to the outer end.
            let top = if (a.y - b.y).abs() <= 32.0 { round_even(a.y.min(b.y)).max(0) } else { y1 };
            let bottom =
                if (a.y2() - b.y2()).abs() <= 32.0 { round_even(a.y2().max(b.y2())).min(height) } else { y2 };
            let (first, last) = (seam[0], seam[seam.len() - 1]);
            seam.splice(0..0, std::iter::repeat_n(first, (y1 - top).max(0) as usize));
            seam.extend(std::iter::repeat_n(last, (bottom - y2).max(0) as usize));
            let seam = std::rc::Rc::new(seam);
            clips[*i].push(Clip { top, side: Side::Right, seam: seam.clone() });
            clips[*j].push(Clip { top, side: Side::Left, seam });
        }
    }
    clips
}

/// A line's characters after its neighbours' ink beyond each seam is painted over with paper.
fn cut_clipped(gray: &Gray, line: &Line, rect: &Rect, clips: &[Clip], pad: i64) -> Vec<Rect> {
    let Some([x1, y1, x2, y2]) = strip_bounds(gray, rect, pad) else {
        return Vec::new();
    };
    let mut strip = gray.crop(x1, y1, x2, y2);
    let values: Vec<f64> = strip.data.iter().map(|&v| v as f64).collect();
    let paper = percentile_f64(&values, 85.0) as u8;
    for clip in clips {
        for (y, &seam) in (clip.top..).zip(clip.seam.iter()) {
            if y < y1 as i64 || y >= y2 as i64 {
                continue;
            }
            let row = strip.row_mut(y as usize - y1);
            let length = row.len() as i64;
            let at = seam - x1 as i64;
            match clip.side {
                Side::Right => row[at.clamp(0, length) as usize..].fill(paper),
                Side::Left => row[..(at + 1).clamp(0, length) as usize].fill(paper),
            }
        }
    }
    let (dx, dy) = (x1 as f64, y1 as f64);
    let local = Line { rect: Some(Rect::new(rect.x - dx, rect.y - dy, rect.w, rect.h)), ..line.clone() };
    cut_line_characters(&strip, &local, pad)
        .into_iter()
        .map(|found| Rect::new(found.x + dx, found.y + dy, found.w, found.h))
        .collect()
}

/// Every character of a page's line strips that overlaps neither another nor an `existing` box.
pub fn cut_typeset_page(image: &Rgb, lines: &[Line], existing: &[Rect]) -> Vec<Rect> {
    let gray = image.to_gray();
    let clips = column_seams(&gray, lines);
    let mut selected: Vec<(Rect, Rect)> = Vec::new();
    for (line, clips) in lines.iter().zip(&clips) {
        let found = match &line.rect {
            Some(rect) if !clips.is_empty() => cut_clipped(&gray, line, rect, clips, PAD),
            _ => cut_line_characters(&gray, line, PAD),
        };
        for rect in found {
            let inner = unpadded(&rect, PAD);
            if !existing.iter().any(|other| collide(&inner, other, 0.15, 0.35))
                && !selected.iter().any(|(_, other)| collide(&inner, other, 0.30, 0.50))
            {
                selected.push((rect, inner));
            }
        }
    }
    selected.into_iter().map(|(rect, _)| rect).collect()
}
