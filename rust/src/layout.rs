//! Page, book-border (*kyōkaku* 匡郭) and inner text-area layout analysis.
//!
//! Separates a scanned book image into three tiers before character cutting:
//!
//! 1. the physical page, apart from scanner beds, tables, colour bars, rulers and placards;
//! 2. the central gutter of a double-page spread, so that each leaf's border is found by itself;
//! 3. the inner text areas, strictly inside each leaf's woodblock frame.
//!
//! The thresholds are tuned on scans and are not explained one by one; `docs/how-it-works.md` in the
//! repository gives the reasoning, and `src/glyph_cutter/layout.py` is the reference implementation.

use crate::cv::{self, close, dilate, erode, open};
use crate::num::{Histogram, argmax, argmin, percentile_f32, round_even, std_f32};
use crate::raster::{Filter, Gray, Raster, Rgb};
use crate::schema::{Detection, PageLayout, Rect};

const WORK_MAX_SIDE: usize = 1000;
const SPREAD_ASPECT: f64 = 1.08;

/// How `analyze` treats the frame of the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// Detect the outside-book rim, gutter and borders.
    #[default]
    Auto,
    /// Take the whole image as the page, and still detect gutter and borders.
    FullFrame,
    /// A modern white page: take its photographic plates as inner areas.
    Plates,
}

fn round_usize(value: f64) -> usize {
    round_even(value).max(0) as usize
}

fn odd(value: f64) -> usize {
    round_usize(value) | 1
}

fn resize_for_layout(image: &Rgb) -> (Rgb, f64) {
    let longest = image.width.max(image.height);
    if longest <= WORK_MAX_SIDE {
        return (image.clone(), 1.0);
    }
    let scale = WORK_MAX_SIDE as f64 / longest as f64;
    let side = |length: usize| round_usize(length as f64 * scale).max(1);
    (cv::resize_area(image, side(image.width), side(image.height)), scale)
}

type Lab = [f32; 3];

fn lab_at(lab: &Raster<3>, index: usize) -> Lab {
    std::array::from_fn(|c| lab.data[index * 3 + c] as f32)
}

fn lab_median(pixels: &[Lab]) -> Lab {
    std::array::from_fn(|c| Histogram::of(pixels.iter().map(|p| p[c] as u8)).median() as f32)
}

fn lab_distance(a: Lab, b: Lab) -> f32 {
    let [l, m, n] = std::array::from_fn(|c| (a[c] - b[c]) * (a[c] - b[c]));
    (l + m + n).sqrt()
}

fn chroma_distance(a: Lab, b: Lab) -> f32 {
    (a[1] - b[1]).hypot(a[2] - b[2])
}

const NEUTRAL: Lab = [0.0, 128.0, 128.0];

/// The share of a mask's rectangle that is set, or `None` when the rectangle is empty.
fn share(mask: &Gray, (x0, x1): (usize, usize), (y0, y1): (usize, usize)) -> Option<f64> {
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let set: usize = (y0..y1).map(|y| mask.row(y)[x0..x1].iter().filter(|&&v| v > 0).count()).sum();
    Some(set as f64 / ((x1 - x0) * (y1 - y0)) as f64)
}

/// The share of rows set in each column of `[x0, x1)`, over rows `[y0, y1)`.
fn column_shares(mask: &Gray, (x0, x1): (usize, usize), (y0, y1): (usize, usize)) -> Vec<f64> {
    let mut counts = vec![0u32; x1 - x0];
    for y in y0..y1 {
        counts.iter_mut().zip(&mask.row(y)[x0..x1]).for_each(|(n, &v)| *n += (v > 0) as u32);
    }
    counts.into_iter().map(|n| n as f64 / (y1 - y0) as f64).collect()
}

/// The share of columns set in each row of `[y0, y1)`, over columns `[x0, x1)`.
fn row_shares(mask: &Gray, (x0, x1): (usize, usize), (y0, y1): (usize, usize)) -> Vec<f64> {
    (y0..y1)
        .map(|y| mask.row(y)[x0..x1].iter().filter(|&&v| v > 0).count() as f64 / (x1 - x0) as f64)
        .collect()
}

/// The physical paper leaf or spread, and whether detection abstained and gave the full frame.
///
/// It abstains when the outer rims already look like paper, or when their contrast is too weak to trust.
fn detect_page_box(rgb: &Rgb) -> (Rect, bool) {
    let (w, h) = (rgb.width, rgb.height);
    let abstain = (Rect::new(0.0, 0.0, w as f64, h as f64), true);
    let lab = cv::rgb_to_lab(rgb);

    // The four outer 3% rims, apart, so that uneven table lighting is seen.
    let (bw, bh) = ((w / 33).max(1), (h / 33).max(1));
    let strip = |(x0, x1): (usize, usize), (y0, y1): (usize, usize)| -> Vec<Lab> {
        (y0..y1).flat_map(|y| (x0..x1).map(move |x| y * w + x)).map(|at| lab_at(&lab, at)).collect()
    };
    let rims = [
        strip((0, w), (0, bh)),
        strip((0, w), (h - bh, h)),
        strip((0, bw), (0, h)),
        strip((w - bw, w), (0, h)),
    ];
    let border: Vec<Lab> = rims.concat();
    let bed = lab_median(&border);
    let rims: Vec<(Lab, f32)> = rims
        .iter()
        .map(|rim| (lab_median(rim), std_f32(&rim.iter().map(|p| p[0]).collect::<Vec<_>>())))
        .collect();

    // Four pure white rims are a modern printed page, not a white light table, whose light falls off.
    if rims.iter().all(|&(m, std)| m[0] >= 250.0 && chroma_distance(m, NEUTRAL) <= 4.0 && std <= 5.0) {
        return abstain;
    }

    // Paper colour from bright-to-mid interior pixels. A dark bed may itself fill much of the interior
    // round a narrow pamphlet, so there only the brightest quartile is sampled.
    let within = |length: usize| ((length as f64 * 0.15) as usize, (length as f64 * 0.85) as usize);
    let interior = strip(within(w), within(h));
    let lightness = Histogram::of(interior.iter().map(|p| p[0] as u8));
    let dark_bed = bed[0] < 110.0;
    let (low, high) = if dark_bed { (78.0, 98.0) } else { (45.0, 95.0) };
    let (low, high) = (lightness.percentile(low), lightness.percentile(high));
    let sample: Vec<Lab> =
        interior.iter().copied().filter(|p| (low..=high).contains(&(p[0] as f64))).collect();
    let paper = lab_median(if sample.len() < 80 { &interior } else { &sample });

    let mut rim_distance: Vec<f32> = border.iter().map(|&p| lab_distance(p, paper)).collect();
    let mut rim_light: Vec<f32> = border.iter().map(|p| p[0]).collect();
    if percentile_f32(&mut rim_distance, 70.0) < 14.0
        && paper[0] - percentile_f32(&mut rim_light, 30.0) < 18.0
    {
        return abstain;
    }

    // Only rims of one tone (no colour bar, no ink at the edge) stand for the background.
    let backgrounds: Vec<Lab> = rims
        .iter()
        .filter(|&&(m, std)| lab_distance(m, paper) > 12.0 && std < 24.0)
        .map(|&(m, _)| m)
        .collect();
    let neutral: Vec<Lab> =
        backgrounds.iter().copied().filter(|&m| chroma_distance(m, NEUTRAL) <= 6.0).collect();
    // Aged paper varies widely in brightness and still sits far above a dark bed.
    let (max_distance, max_chroma, max_shade, lead) =
        if dark_bed { (42.0, 26.0, 55.0, 1.05) } else { (28.0, 18.0, 32.0, 0.95) };
    let nearest =
        |rims: &[Lab], gap: &dyn Fn(Lab) -> f32| rims.iter().map(|&m| gap(m)).fold(f32::INFINITY, f32::min);
    let mut like_paper = Gray::new(w, h, [0]);
    let mut sure_paper = Gray::new(w, h, [0]);
    for at in 0..w * h {
        let p = lab_at(&lab, at);
        let distance = lab_distance(p, paper);
        let chroma = chroma_distance(p, paper);
        let mut like = distance < max_distance && chroma < max_chroma && paper[0] - p[0] < max_shade;
        if !backgrounds.is_empty() {
            let from_bed = nearest(&backgrounds, &|m| lab_distance(p, m));
            like &= distance < from_bed * lead;
            // On a neutral grey backdrop, warm paper clear of every neutral rim belongs to the book.
            if !dark_bed && neutral.len() >= 2 {
                like |= from_bed >= 13.0
                    && nearest(&neutral, &|m| chroma_distance(p, m)) >= 8.0
                    && chroma_distance(p, NEUTRAL) <= 26.0
                    && p[2] >= 134.0
                    && p[0] >= 80.0;
            }
            sure_paper.data[at] =
                (chroma <= 10.0 && (p[0] - paper[0]).abs() <= 22.0 && from_bed >= 10.0) as u8;
        }
        like_paper.data[at] = like as u8;
    }

    // Close over ink and narrow binding shadows, then open to drop thin bridges to rulers or labels.
    let short = w.min(h) as f64;
    let joined = odd(short * 0.025).max(5);
    let apart = odd(short * 0.012).max(3);
    let solid = open(&close(&like_paper, joined, joined), apart, apart);
    let (labels, parts) = cv::components(&solid);
    let floor = 0.06 * w as f64 * h as f64;
    let largest = parts.iter().map(|part| part.area).max().unwrap_or(0) as f64;
    if parts.is_empty() || largest < floor {
        return abstain;
    }

    // Keep every substantial part, so a narrow pamphlet and both leaves of a split spread survive.
    let least = floor.max(0.35 * largest);
    let keep: Vec<bool> = parts.iter().map(|part| part.area as f64 >= least).collect();
    let kept = || parts.iter().zip(&keep).filter(|(_, keep)| **keep).map(|(part, _)| part);
    let mask = Gray::from_vec(w, h, labels.iter().map(|&l| (l > 0 && keep[l as usize - 1]) as u8).collect());
    let mut x0 = kept().map(|part| part.left).min().unwrap_or(0);
    let mut y0 = kept().map(|part| part.top).min().unwrap_or(0);
    let mut x1 = kept().map(|part| part.right).max().unwrap_or(w);
    let mut y1 = kept().map(|part| part.bottom).max().unwrap_or(h);

    // Trim thin protrusions by how much of each row and column is paper.
    let full = |shares: Vec<f64>| -> Vec<usize> {
        shares.iter().enumerate().filter(|(_, v)| **v >= 0.45).map(|(index, _)| index).collect()
    };
    let columns = full(column_shares(&mask, (x0, x1), (y0, y1)));
    let rows = full(row_shares(&mask, (x0, x1), (y0, y1)));
    if columns.len() >= 10 && rows.len() >= 10 {
        (x0, x1) = (x0 + columns[0], x0 + columns[columns.len() - 1] + 1);
        (y0, y1) = (y0 + rows[0], y0 + rows[rows.len() - 1] + 1);
    }

    // A trimmed strip that is mostly paper of the interior's colour (a blank upper margin over a red
    // border, say) goes back to the page.
    if !backgrounds.is_empty() && !dark_bed {
        let paper_strip = |x, y| share(&sure_paper, x, y).is_some_and(|share| share >= 0.45);
        let (edge_x, edge_y) = ((w as f64 * 0.05) as usize, (h as f64 * 0.05) as usize);
        if y0 > edge_y && paper_strip((x0, x1), (0, y0)) {
            y0 = 0;
        }
        if h - y1 > edge_y && paper_strip((x0, x1), (y1, h)) {
            y1 = h;
        }
        if x0 > edge_x && paper_strip((0, x0), (y0, y1)) {
            x0 = 0;
        }
        if w - x1 > edge_x && paper_strip((x1, w), (y0, y1)) {
            x1 = w;
        }
    }
    (Rect::new(x0 as f64, y0 as f64, (x1 - x0) as f64, (y1 - y0) as f64), false)
}

/// The part of `gray` under `rect`, and the part's origin.
fn crop_rect(gray: &Gray, rect: &Rect) -> (Gray, i64, i64) {
    let [x, y, w, h] = [rect.x, rect.y, rect.w, rect.h].map(round_usize);
    let (x, y) = (x.min(gray.width), y.min(gray.height));
    (gray.crop(x, y, (x + w).min(gray.width), (y + h).min(gray.height)), x as i64, y as i64)
}

/// The central binding gutter of a landscape double-page spread.
fn detect_gutter(gray: &Gray, page: &Rect) -> Option<Rect> {
    if page.h <= 0.0 || page.w / page.h < SPREAD_ASPECT {
        return None;
    }
    let (crop, px, _) = crop_rect(gray, page);
    let (pw, ph) = (crop.width, crop.height);
    if pw == 0 || ph == 0 {
        return None;
    }
    let at = |share: f64, length: usize| (length as f64 * share) as usize;
    let (c0, c1) = (at(0.42, pw), at(0.58, pw));
    if c1 <= c0 + 4 {
        return None;
    }
    let (r0, r1) = (at(0.10, ph), at(0.90, ph));

    // A dark spine shadow or tilted spine line running top to bottom. A 3 px horizontal minimum keeps a
    // thin tilted line continuous without smearing strokes into a false gutter.
    let eroded = erode(&crop, 3, 1);
    let band_mean = |y0: usize, y1: usize| -> Vec<f32> {
        let mut sums = vec![0u32; c1 - c0];
        for y in y0..y1 {
            sums.iter_mut().zip(&eroded.row(y)[c0..c1]).for_each(|(sum, &v)| *sum += v as u32);
        }
        sums.into_iter().map(|sum| (sum as f64 / (y1 - y0) as f64) as f32).collect()
    };
    let middle = band_mean(r0, r1);
    let top = band_mean(0, r0.max(2).min(ph));
    let bottom = band_mean(r1.min(ph.saturating_sub(2)), ph);
    let paper = Histogram::of((r0..r1).flat_map(|y| crop.row(y).iter().copied())).percentile(75.0);
    let scores: Vec<f32> = (0..c1 - c0).map(|x| 0.5 * middle[x] + 0.25 * top[x] + 0.25 * bottom[x]).collect();
    let darkest = argmin(&scores);
    let low = middle[darkest] as f64;
    let low_p75 = {
        let mut column: Vec<f32> = (0..ph).map(|y| eroded.row(y)[c0 + darkest] as f32).collect();
        percentile_f32(&mut column, 75.0) as f64
    };
    let margins = (paper - top[darkest] as f64) + (paper - bottom[darkest] as f64);
    if paper - low_p75 >= 14.0 && paper - low >= 22.0 && margins >= 20.0 {
        let limit = (low + 0.45 * (paper - low)) as f32;
        let reach = at(0.04, pw);
        let mut left = darkest;
        while left > 0 && middle[left - 1] < limit && darkest - left < reach {
            left -= 1;
        }
        let mut right = darkest;
        while right + 1 < middle.len() && middle[right + 1] < limit && right - darkest < reach {
            right += 1;
        }
        let x = (px as usize + c0 + left) as f64;
        return Some(Rect::new(x, page.y, (right - left + 1).max(2) as f64, page.h));
    }

    // Otherwise two inner vertical borders either side of an ink-free fold.
    let ink = binarize_ink(&crop);
    let length = round_usize(ph as f64 * 0.14).max(25);
    let rules = dilate(&open(&dilate(&ink, 3, 3), 1, length), 5, 1);
    let profile = column_shares(&rules, (0, pw), (r0, r1));
    let (from, mid, to) = (at(0.40, pw), pw / 2, at(0.60, pw));
    let (left, right) = (&profile[from..mid], &profile[mid..to]);
    if left.is_empty() || right.is_empty() {
        return None;
    }
    let (peak_left, peak_right) = (argmax(left), argmax(right));
    if left[peak_left] < 0.45 || right[peak_right] < 0.45 {
        return None;
    }
    let (lx, rx) = (from + peak_left, mid + peak_right);
    let gap = rx - lx;
    // The fold must be blank paper or a thin crease, never a column of text.
    let sparse = gap > 12 && share(&ink, (lx + 6, rx - 6), (r0, r1)).is_some_and(|share| share < 0.12);
    if (at(0.02, pw).max(8)..=at(0.15, pw)).contains(&gap) && sparse {
        return Some(Rect::new(px as f64 + (lx + rx) as f64 / 2.0 - 2.0, page.y, 4.0, page.h));
    }
    None
}

/// Dark ink and rules as 255, resilient to uneven light.
fn binarize_ink(gray: &Gray) -> Gray {
    cv::adaptive_ink(gray, ((gray.width.min(gray.height) / 20) | 1).max(15), 12)
}

/// Which side of a border faces the text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Inner {
    /// A top or left border: the text lies at higher coordinates.
    High,
    /// A bottom or right border.
    Low,
}

/// The rule of a border inside `[from, to)` of a coverage profile, as `(outer edge, inner edge)`.
///
/// A double-line (*sōhen*) border is taken whole: a companion rule within `double_gap` on the inner side
/// moves the inner edge past it.
fn best_border_line(
    profile: &[f64],
    from: usize,
    to: usize,
    min_coverage: f64,
    inner: Inner,
    double_gap: usize,
    prefer_outer: bool,
) -> Option<(usize, usize)> {
    let to = to.min(profile.len());
    if to <= from {
        return None;
    }
    let segment = &profile[from..to];
    let highest = segment.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if highest < min_coverage {
        return None;
    }
    // Runs above 55% of the highest, apart by more than 2 px.
    let cutoff = min_coverage.max(highest * 0.55);
    let mut peaks: Vec<(usize, usize, f64)> = Vec::new();
    for (index, &value) in segment.iter().enumerate().filter(|(_, v)| **v >= cutoff) {
        let at = from + index;
        match peaks.last_mut() {
            Some((_, end, best)) if at <= *end + 2 => (*end, *best) = (at, best.max(value)),
            _ => peaks.push((at, at, value)),
        }
    }
    let anchor = match (prefer_outer, inner) {
        (true, Inner::High) => 0,
        (true, Inner::Low) => peaks.len() - 1,
        (false, _) => argmax(&peaks.iter().map(|peak| peak.2).collect::<Vec<_>>()),
    };
    let (start, end, _) = *peaks.get(anchor)?;
    Some(match inner {
        Inner::High => {
            let companions = peaks.iter().filter(|peak| peak.0 > end && peak.0 - end <= double_gap);
            (start, companions.map(|peak| peak.1).fold(end, usize::max))
        }
        Inner::Low => {
            let companions = peaks.iter().filter(|peak| peak.1 < start && start - peak.1 <= double_gap);
            (end, companions.map(|peak| peak.0).fold(start, usize::min))
        }
    })
}

/// The side of a leaf that a spread's spine is on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spine {
    None,
    Left,
    Right,
}

/// The inner text box of one leaf and the strips of its woodblock border; no strips means no border.
fn detect_leaf_border(gray: &Gray, leaf: &Rect, spine: Spine) -> (Rect, Vec<Rect>) {
    let (lw, lh) = (round_usize(leaf.w), round_usize(leaf.h));
    if lw < 40 || lh < 40 {
        return (*leaf, Vec::new());
    }
    let borderless = || {
        let (dx, dy) = ((lw as f64 * 0.01).max(2.0), (lh as f64 * 0.01).max(2.0));
        let inner =
            Rect::new(leaf.x + dx, leaf.y + dy, (leaf.w - 2.0 * dx).max(1.0), (leaf.h - 2.0 * dy).max(1.0));
        (inner, Vec::new())
    };
    let (crop, lx, ly) = crop_rect(gray, leaf);
    let ink = dilate(&binarize_ink(&crop), 3, 3);
    let of = |length: usize, share: f64| round_usize(length as f64 * share);

    // An opening 12% of the leaf long removes every character and keeps the frame's rules. Thickening
    // the rules lets a scan skewed by a degree or two still add up in the profiles.
    let rows = open(&ink, of(lw, 0.12).max(25), 1);
    let columns = dilate(&open(&ink, 1, of(lh, 0.12).max(25)), 5, 1);
    let (cw, ch) = (crop.width, crop.height);
    let across = row_shares(&dilate(&rows, 1, 5), (0, cw), (0, ch));

    // The outermost 1% is left out: a sharp page edge is not a frame.
    let (rim_x, rim_y) = (of(lw, 0.012).max(2), of(lh, 0.012).max(2));
    let (gap_x, gap_y) = (of(lw, 0.025).max(4), of(lh, 0.025).max(4));
    let top = best_border_line(&across, rim_y, of(lh, 0.30), 0.48, Inner::High, gap_y, false);
    let bottom = best_border_line(&across, of(lh, 0.70), lh - rim_y, 0.48, Inner::Low, gap_y, false);

    // The side borders are measured between the horizontal rules and sought near those rules' ends, so
    // neither the paper's edge nor a column divider (kaisen) is taken for the frame.
    let y0 = top.map_or(rim_y, |edge| edge.1);
    let y1 = bottom.map_or(lh - rim_y, |edge| edge.1);
    let span = if y1 > y0 + 40 { (y0, y1.min(ch)) } else { (0, ch) };
    let down = column_shares(&columns, (0, cw), span);
    let left_reach = if spine == Spine::Left { 0.12 } else { 0.25 };
    let right_reach = if spine == Spine::Right { 0.88 } else { 0.75 };
    let (mut left_from, left_to) = (rim_x, of(lw, left_reach));
    let (right_from, mut right_to) = (of(lw, right_reach), lw - rim_x);
    if top.is_some() || bottom.is_some() {
        let mut ruled = vec![false; cw];
        let mut mark = |from: usize, to: usize| {
            for y in from.saturating_sub(2)..(to + 3).min(ch) {
                ruled.iter_mut().zip(rows.row(y)).for_each(|(slot, &v)| *slot |= v > 0);
            }
        };
        if let Some((outer, inner)) = top {
            mark(outer, inner);
        }
        if let Some((outer, inner)) = bottom {
            mark(inner, outer);
        }
        let count = ruled.iter().filter(|&&v| v).count();
        let ends = ruled.iter().position(|&v| v).zip(ruled.iter().rposition(|&v| v));
        if let Some((first, last)) = ends.filter(|_| count >= (lw as f64 * 0.4) as usize) {
            let slack = of(lw, 0.04).max(12);
            left_from = rim_x.max(first.saturating_sub(slack));
            right_to = (lw - rim_x).min(last + slack);
        }
    }
    let left = best_border_line(&down, left_from, left_to, 0.45, Inner::High, gap_x, true);
    let right = best_border_line(&down, right_from, right_to, 0.45, Inner::Low, gap_x, true);
    if [top, bottom, left, right].iter().flatten().count() < 2 {
        return borderless();
    }

    // The inner box starts 2 px past the inner edge of each rule.
    let x = |at: i64| (lx + at) as f64;
    let y = |at: i64| (ly + at) as f64;
    let iy0 = y(top.map_or(rim_y as i64, |edge| edge.1 as i64 + 2));
    let iy1 = y(bottom.map_or((lh - rim_y) as i64, |edge| edge.1 as i64 - 2));
    let ix0 = x(left.map_or(rim_x as i64, |edge| edge.1 as i64 + 2));
    let ix1 = x(right.map_or((lw - rim_x) as i64, |edge| edge.1 as i64 - 2));
    if ix1 - ix0 < 0.35 * lw as f64 || iy1 - iy0 < 0.35 * lh as f64 {
        return borderless();
    }
    let thick = |low: usize, high: usize| (high as i64 - low as i64 + 1).max(2) as f64;
    let mut strips = Vec::new();
    if let Some((outer, inner)) = top {
        strips.push(Rect::new(ix0, y(outer as i64), ix1 - ix0, thick(outer, inner)));
    }
    if let Some((outer, inner)) = bottom {
        strips.push(Rect::new(ix0, y(inner as i64), ix1 - ix0, thick(inner, outer)));
    }
    if let Some((outer, inner)) = left {
        strips.push(Rect::new(x(outer as i64), iy0, thick(outer, inner), iy1 - iy0));
    }
    if let Some((outer, inner)) = right {
        strips.push(Rect::new(x(inner as i64), iy0, thick(inner, outer), iy1 - iy0));
    }
    (Rect::new(ix0, iy0, ix1 - ix0, iy1 - iy0), strips)
}

/// Photographic plates printed on a bright white modern page.
fn detect_plates(gray: &Gray) -> Vec<Rect> {
    let (w, h) = (gray.width, gray.height);
    let dark = Gray::from_vec(w, h, gray.data.iter().map(|&v| (v < 235) as u8).collect());
    let size = odd(w.min(h) as f64 * 0.02).max(5);
    let (_, parts) = cv::components(&close(&dark, size, size));
    let mut plates: Vec<Rect> = parts
        .iter()
        .filter(|part| part.area as f64 >= 0.08 * w as f64 * h as f64)
        .map(|part| {
            let (x, y) = (part.left as f64, part.top as f64);
            Rect::new(x, y, part.right as f64 - x, part.bottom as f64 - y)
        })
        .collect();
    plates.sort_by(|a, b| a.y.total_cmp(&b.y).then(b.centre().0.total_cmp(&a.centre().0)));
    plates
}

/// Splits a scanned book image into the outside, page, gutter, border and inner text areas.
pub fn analyze(image: &Rgb, profile: Profile) -> PageLayout {
    let (width, height) = (image.width, image.height);
    let frame = Rect::new(0.0, 0.0, width as f64, height as f64);
    let (small, scale) = resize_for_layout(image);
    let inverse = 1.0 / scale;
    let to_page = |rect: &Rect| {
        Rect::new(rect.x * inverse, rect.y * inverse, rect.w * inverse, rect.h * inverse)
            .clipped(width, height)
            .unwrap_or(frame)
    };
    let gray = cv::rgb_to_gray(&small);
    let small_frame = Rect::new(0.0, 0.0, small.width as f64, small.height as f64);
    if profile == Profile::Plates {
        let mut plates = detect_plates(&gray);
        if plates.is_empty() {
            plates.push(small_frame);
        }
        return PageLayout {
            page_size: (width, height),
            page_box: frame,
            inner_areas: plates.iter().map(to_page).collect(),
            border_boxes: Vec::new(),
            gutter_box: None,
            is_spread: false,
            has_border: false,
            page_abstained: true,
        };
    }
    let (page, page_abstained) =
        if profile == Profile::FullFrame { (small_frame, true) } else { detect_page_box(&small) };
    let gutter = detect_gutter(&gray, &page);
    let leaves = match &gutter {
        None => vec![(page, Spine::None)],
        Some(gutter) => {
            let left = Rect::new(page.x, page.y, (gutter.x - page.x).max(1.0), page.h);
            let right = Rect::new(gutter.x2(), page.y, (page.x2() - gutter.x2()).max(1.0), page.h);
            let mut leaves = vec![(left, Spine::Right), (right, Spine::Left)];
            leaves.retain(|(leaf, _)| leaf.w >= 40.0 && leaf.h >= 40.0);
            leaves
        }
    };
    let mut inner_areas = Vec::new();
    let mut border_boxes = Vec::new();
    for (leaf, spine) in &leaves {
        let (inner, strips) = detect_leaf_border(&gray, leaf, *spine);
        inner_areas.push(to_page(&inner));
        border_boxes.extend(strips.iter().map(to_page));
    }
    // Classical reading order: the rightmost leaf first.
    inner_areas.sort_by(|a, b| b.centre().0.total_cmp(&a.centre().0));
    PageLayout {
        page_size: (width, height),
        page_box: to_page(&page),
        inner_areas,
        has_border: !border_boxes.is_empty(),
        border_boxes,
        gutter_box: gutter.as_ref().map(to_page),
        is_spread: gutter.is_some(),
        page_abstained,
    }
}

/// The detections that lie at least `min_overlap` inside the layout's inner text areas.
pub fn filter_detections(detections: &[Detection], layout: &PageLayout, min_overlap: f64) -> Vec<Detection> {
    detections.iter().copied().filter(|found| layout.contains_box(&found.rect, min_overlap)).collect()
}

/// Draws the layout over a copy of the page at most `max_side` long: page (blue), gutter (purple),
/// borders (orange) and inner areas (green), with the outside dimmed.
pub fn draw_debug(image: &Rgb, layout: &PageLayout, max_side: usize) -> Rgb {
    let scale = (max_side as f64 / image.width.max(image.height) as f64).min(1.0);
    let mut canvas = if scale < 1.0 {
        let side = |length: usize| round_usize(length as f64 * scale);
        image.resize(side(image.width), side(image.height), Filter::Lanczos)
    } else {
        image.clone()
    };
    let corners = |rect: &Rect| [rect.x, rect.y, rect.x2(), rect.y2()].map(|v| v * scale);
    let (w, h) = (canvas.width as f64, canvas.height as f64);
    let [x0, y0, x1, y1] = corners(&layout.page_box);
    const SHADE: [u8; 4] = [20, 20, 30, 90];
    if y0 > 0.0 {
        fill(&mut canvas, [0.0, 0.0, w, y0], SHADE);
    }
    if y1 < h {
        fill(&mut canvas, [0.0, y1, w, h], SHADE);
    }
    if x0 > 0.0 {
        fill(&mut canvas, [0.0, y0, x0, y1], SHADE);
    }
    if x1 < w {
        fill(&mut canvas, [x1, y0, w, y1], SHADE);
    }
    outline(&mut canvas, corners(&layout.page_box), [30, 120, 255], 3);
    if let Some(gutter) = &layout.gutter_box {
        fill(&mut canvas, corners(gutter), [160, 40, 220, 70]);
        outline(&mut canvas, corners(gutter), [160, 40, 220], 2);
    }
    for border in &layout.border_boxes {
        fill(&mut canvas, corners(border), [255, 140, 0, 90]);
        outline(&mut canvas, corners(border), [255, 140, 0], 2);
    }
    for inner in &layout.inner_areas {
        outline(&mut canvas, corners(inner), [20, 200, 80], 3);
    }
    canvas
}

/// Blends a rectangle with inclusive corners, as Pillow's `ImageDraw` does in RGBA mode.
fn fill(canvas: &mut Rgb, corners: [f64; 4], [r, g, b, alpha]: [u8; 4]) {
    let [x0, y0, x1, y1] = corners.map(|v| v as i64);
    let (from, to) = (x0.max(0), (x1 + 1).min(canvas.width as i64));
    if to <= from {
        return;
    }
    for y in y0.max(0)..(y1 + 1).min(canvas.height as i64) {
        for pixel in canvas.row_mut(y as usize)[from as usize * 3..to as usize * 3].as_chunks_mut::<3>().0 {
            for (slot, ink) in pixel.iter_mut().zip([r, g, b]) {
                let mix = *slot as u32 * (255 - alpha as u32) + ink as u32 * alpha as u32 + 128;
                *slot = (((mix >> 8) + mix) >> 8) as u8;
            }
        }
    }
}

fn outline(canvas: &mut Rgb, corners: [f64; 4], [r, g, b]: [u8; 3], width: i64) {
    let [x0, y0, x1, y1] = corners.map(|v| v.trunc());
    for step in (0..width).map(|step| step as f64) {
        for line in [
            [x0, y0 + step, x1, y0 + step],
            [x0, y1 - step, x1, y1 - step],
            [x0 + step, y0, x0 + step, y1],
            [x1 - step, y0, x1 - step, y1],
        ] {
            fill(canvas, line, [r, g, b, 255]);
        }
    }
}
