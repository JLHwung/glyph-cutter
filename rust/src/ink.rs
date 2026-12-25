//! The ink of a page and the frame a line's cells are laid out in.

use crate::cv;
use crate::num::{Histogram, argmin, madd_f64, mean, median};
use crate::raster::{Gray, Rgb};
use crate::schema::Rect;

/// A detection this many median heights tall is offered in two parts, and in three.
pub const TALL: (f64, f64) = (1.35, 2.3);
/// A gap between detections this share of a median height is searched for ink.
pub const GAP: f64 = 0.45;
const GAP_RATIO: f64 = 0.7;
const MERGE_RATIO: f64 = 1.6;

/// Which pixels of a page are ink (1): darker than the paper around them by a margin the page sets.
pub fn ink_map(image: &Rgb) -> Gray {
    let grey = image.to_gray();
    let (w, h) = (grey.width, grey.height);
    let scale = (w.min(h) / 400).max(1);
    let small = cv::resize_area(&grey, w / scale, h / scale);
    let side = small.width.min(small.height);
    let size = if side % 2 == 1 { side } else { side.saturating_sub(1) }.clamp(3, 31);
    let paper = cv::resize_linear(&cv::median_blur(&small, size), w, h);
    let mut darker = paper;
    for (slot, &value) in darker.data.iter_mut().zip(&grey.data) {
        let paper = *slot as f32;
        let share = ((paper - value as f32) / paper.max(1.0)).clamp(0.0, 1.0);
        *slot = (share * 255.0) as u8;
    }
    let histogram = Histogram::of(darker.data.iter().copied().filter(|&value| value > 12));
    let threshold = if histogram.count > 0 { cv::otsu(&histogram).max(51.0) } else { 51.0 } as u8;
    for value in &mut darker.data {
        *value = (*value > threshold) as u8;
    }
    darker
}

/// A half-open range of pixels along or across a line.
pub type Range = (i64, i64);

/// The geometry of one line: along it and across it, whichever way it runs.
pub struct Frame<'a> {
    pub vertical: bool,
    /// The page's ink with lines running down it: transposed for a horizontal line.
    pub ink: &'a Gray,
}

/// A page's ink for lines of both directions.
pub struct PageInk {
    down: Gray,
    across: std::cell::OnceCell<Gray>,
}

impl PageInk {
    pub fn new(ink: Gray) -> Self {
        Self { down: ink, across: std::cell::OnceCell::new() }
    }

    pub fn frame(&self, vertical: bool) -> Frame<'_> {
        let ink = if vertical { &self.down } else { self.across.get_or_init(|| self.down.transposed()) };
        Frame { vertical, ink }
    }
}

/// A rectangle of ink inside a frame.
#[derive(Clone, Copy)]
pub struct Patch<'a> {
    ink: &'a Gray,
    pub rows: (usize, usize),
    pub columns: (usize, usize),
}

impl<'a> Patch<'a> {
    pub fn height(&self) -> usize {
        self.rows.1 - self.rows.0
    }

    pub fn width(&self) -> usize {
        self.columns.1 - self.columns.0
    }

    pub fn is_empty(&self) -> bool {
        self.height() == 0 || self.width() == 0
    }

    pub fn lines(&self) -> impl DoubleEndedIterator<Item = &'a [u8]> + ExactSizeIterator + use<'a> {
        let (ink, columns) = (self.ink, self.columns);
        (self.rows.0..self.rows.1).map(move |y| &ink.row(y)[columns.0..columns.1])
    }

    /// The ink in each row.
    pub fn row_sums(&self) -> Vec<u32> {
        self.lines().map(|line| line.iter().map(|&v| v as u32).sum()).collect()
    }

    /// Whether each column holds ink.
    pub fn column_any(&self) -> Vec<u8> {
        let mut any = vec![0; self.width()];
        for line in self.lines() {
            any.iter_mut().zip(line).for_each(|(slot, &v)| *slot |= v);
        }
        any
    }

    /// The share of the patch that is ink.
    pub fn density(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.row_sums().iter().sum::<u32>() as f64 / (self.height() * self.width()) as f64
    }

    /// The share of rows holding ink.
    pub fn rows_inked(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.lines().filter(|line| line.iter().any(|&v| v > 0)).count() as f64 / self.height() as f64
    }

    /// The share of columns holding ink.
    pub fn columns_inked(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.column_any().iter().filter(|&&v| v > 0).count() as f64 / self.width() as f64
    }
}

impl<'a> Frame<'a> {
    pub fn of(&self, rect: &Rect) -> (Range, Range) {
        let down = (rect.y as i64, rect.y2() as i64);
        let across = (rect.x as i64, rect.x2() as i64);
        if self.vertical { (down, across) } else { (across, down) }
    }

    pub fn rect(&self, along: Range, across: Range) -> Rect {
        let ((y0, y1), (x0, x1)) = if self.vertical { (along, across) } else { (across, along) };
        Rect::new(x0 as f64, y0 as f64, (x1 - x0) as f64, (y1 - y0) as f64)
    }

    pub fn patch(&self, along: Range, across: Range) -> Patch<'a> {
        let clip = |(from, to): Range, length: usize| {
            let start = (from.max(0) as usize).min(length);
            (start, (to.clamp(0, length as i64) as usize).max(start))
        };
        Patch { ink: self.ink, rows: clip(along, self.ink.height), columns: clip(across, self.ink.width) }
    }

    /// The extent of the ink inside a rectangle, or `None` when it holds none.
    pub fn tight(&self, along: Range, across: Range) -> Option<(Range, Range)> {
        let patch = self.patch(along, across);
        let inked = |line: &[u8]| line.iter().any(|&v| v > 0);
        let first = patch.lines().position(inked)?;
        let last = patch.lines().rposition(inked)?;
        let columns = patch.column_any();
        let left = columns.iter().position(|&v| v > 0)?;
        let right = columns.iter().rposition(|&v| v > 0)?;
        let (top, side) = (along.0.max(0), across.0.max(0));
        Some(((top + first as i64, top + last as i64 + 1), (side + left as i64, side + right as i64 + 1)))
    }
}

/// Where to cut a profile into `parts`: the thinnest row near each even division, and its thickness as a
/// share of the mean.
pub fn valleys(profile: &[u32], parts: usize) -> Vec<(usize, f64)> {
    let height = profile.len();
    if height < 8 * parts {
        return Vec::new();
    }
    let at = |index: usize| profile.get(index).copied().unwrap_or(0) as f64;
    // `np.convolve(profile, [1/3, 1/3, 1/3], "same")`, whose ties the cut below depends on.
    const THIRD: f64 = 1.0 / 3.0;
    let smooth: Vec<f64> = (0..height)
        .map(|i| {
            let before = if i > 0 { at(i - 1) * THIRD } else { 0.0 };
            madd_f64(at(i + 1), THIRD, madd_f64(at(i), THIRD, before))
        })
        .collect();
    let average = crate::num::sum_f64(&smooth) / height as f64;
    let average = if average == 0.0 { 1.0 } else { average };
    (1..parts)
        .map(|division| {
            let start = (height as f64 * (division as f64 - 0.4) / parts as f64) as usize;
            let end = ((height as f64 * (division as f64 + 0.4) / parts as f64) as usize).max(start + 1);
            let row = start + argmin(&smooth[start..end.min(height)]);
            (row, smooth[row] / average)
        })
        .collect()
}

/// The box indices grouped into columns, right to left.
///
/// A column is a run of boxes whose centres follow one another by no more than `GAP_RATIO` of the page's
/// median character width; two runs merge when the white space between them is narrower than
/// `MERGE_RATIO` of that width, because a leaning line pauses without ending.
pub fn columns_of(rects: &[Rect]) -> Vec<Vec<usize>> {
    if rects.is_empty() {
        return Vec::new();
    }
    let width = median(&rects.iter().map(|rect| rect.w).collect::<Vec<_>>());
    let centre = |index: usize| rects[index].centre().0;
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&a, &b| centre(a).total_cmp(&centre(b)));
    let mut runs: Vec<Vec<usize>> = vec![vec![order[0]]];
    for pair in order.windows(2) {
        if centre(pair[1]) - centre(pair[0]) <= width * GAP_RATIO {
            runs.last_mut().expect("a first run").push(pair[1]);
        } else {
            runs.push(vec![pair[1]]);
        }
    }
    let middle = |run: &[usize]| mean(run.iter().map(|&index| centre(index)));
    let mut merged: Vec<Vec<usize>> = Vec::new();
    for run in runs {
        match merged.last_mut() {
            Some(last) if middle(&run) - middle(last) < width * MERGE_RATIO => last.extend(run),
            _ => merged.push(run),
        }
    }
    merged.reverse();
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_strokes_are_ink() {
        let mut page = Rgb::new(200, 200, [230, 225, 210]);
        for y in 80..120 {
            page.row_mut(y)[90 * 3..100 * 3].fill(20);
        }
        let ink = PageInk::new(ink_map(&page));
        let frame = ink.frame(true);
        assert_eq!(frame.tight((0, 200), (0, 200)), Some(((80, 120), (90, 100))));
        assert_eq!(ink.frame(false).tight((0, 200), (0, 200)), Some(((90, 100), (80, 120))));
        assert_eq!(frame.tight((0, 50), (0, 200)), None);
        assert_eq!(frame.patch((70, 130), (90, 100)).density(), 40.0 / 60.0);
    }

    #[test]
    fn valleys_find_the_thin_row() {
        let mut profile = vec![9u32; 40];
        profile[19..22].fill(0);
        assert_eq!(valleys(&profile, 2), vec![(20, 0.0)]);
        assert!(valleys(&profile[..15], 2).is_empty());
    }

    #[test]
    fn columns_run_right_to_left() {
        let rects = [10.0, 11.0, 100.0, 102.0].map(|x| Rect::new(x, 0.0, 20.0, 20.0));
        assert_eq!(columns_of(&rects), vec![vec![2, 3], vec![0, 1]]);
    }
}
