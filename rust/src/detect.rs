//! Character boxes on a page image, from an RT-DETR ONNX export.
//!
//! A page is cut into 1024x1024 tiles with 128 px of overlap, padded with white at the right and bottom
//! edges. Detections are mapped to page coordinates, and what two tiles both report is removed by
//! score-ordered non-maximum suppression over the whole page. A kept box then has to hold ink, which
//! drops boxes on show-through, stains and bare paper.
//!
//! The model takes RGB scaled to [0, 1] and normalised with the ImageNet statistics. It returns either
//! `logits` and `pred_boxes` (centre form, relative to the tile), or one `dets` tensor of pixel
//! `x1, y1, x2, y2, score`.

use std::path::Path;

use anyhow::{Result, bail};

use crate::num::{Histogram, percentile_f64, round_even};
use crate::onnx::{Device, Model, Sessions, Tensor};
use crate::raster::{Filter, Gray, Rgb};
use crate::schema::{Detection, Rect};

pub const TILE: usize = 1024;
pub const OVERLAP: usize = 128;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

const MIN_SIZE: f64 = 2.0;
/// A clipped box this share inside a kept one is its duplicate.
const CONTAIN: f32 = 0.9;
/// The share of the page's typical ink a box must hold.
pub const INK: f64 = 0.4;
/// A box this share inside another is a part of it.
const PART: f64 = 0.7;
/// Boxes sharing this much stand for the same ink.
const MEETS: f64 = 0.3;
/// The character size the detector knows best, and the size under which a page is enlarged.
const KNOWN: f64 = 81.0;
const SMALL: f64 = 50.0;
const MOST: f64 = 2.0;
const LARGE: f64 = 118.0;
/// An enlarged box over this many separate boxes of the plain page is a block of text.
const BLOCK: usize = 3;
const MAX_PER_TILE: usize = 1500;
/// How many tiles are read side by side. The last bits of the model's output depend on how many threads a
/// session has, so each keeps ONNX Runtime's own number, as in the Python package. On the 10-core Mac
/// this was measured on that is 5, which leaves room for a second session; elsewhere it may be every core.
const SESSIONS: usize = if cfg!(target_os = "macos") { 2 } else { 1 };

/// A box as `x1, y1, x2, y2`.
pub type Corners = [f32; 4];

/// Origins along one axis of the tiles that cover `length` pixels.
pub fn tile_origins(length: usize) -> Vec<usize> {
    const STRIDE: usize = TILE - OVERLAP;
    if length <= TILE {
        return vec![0];
    }
    (0..(length - OVERLAP).div_ceil(STRIDE)).map(|index| index * STRIDE).collect()
}

/// One tile as a planar float32 image, padded with white outside the page.
pub fn tile_array(page: &Rgb, x: usize, y: usize) -> Vec<f32> {
    let table: [[f32; 256]; 3] = std::array::from_fn(|channel| {
        std::array::from_fn(|value| (value as f32 / 255.0 - MEAN[channel]) / STD[channel])
    });
    let mut out = vec![0f32; 3 * TILE * TILE];
    for (channel, plane) in out.as_chunks_mut::<{ TILE * TILE }>().0.iter_mut().enumerate() {
        plane.fill(table[channel][255]);
        let width = TILE.min(page.width.saturating_sub(x));
        for (row, line) in
            plane.as_chunks_mut::<TILE>().0.iter_mut().enumerate().take(page.height.saturating_sub(y))
        {
            let source = &page.row(y + row)[x * 3..(x + width) * 3];
            for (slot, pixel) in line.iter_mut().zip(source.as_chunks::<3>().0) {
                *slot = table[channel][pixel[channel] as usize];
            }
        }
    }
    out
}

/// How far the darkest pixels of a box fall below its paper, in grey levels.
fn box_ink(grey: &Gray, rect: &Rect) -> f64 {
    let clip = |from: f64, length: f64, limit: usize| {
        let (from, length) = (round_even(from), round_even(length));
        let clamp = |v: i64| v.clamp(0, limit as i64) as usize;
        (clamp(from), clamp(from + length))
    };
    let (x0, x1) = clip(rect.x, rect.w, grey.width);
    let (y0, y1) = clip(rect.y, rect.h, grey.height);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let histogram = Histogram::of((y0..y1).flat_map(|y| grey.row(y)[x0..x1].iter().copied()));
    (histogram.percentile(90.0) - histogram.percentile(0.5)).max(0.0)
}

/// Whether each box holds at least `share` of the page's typical ink.
///
/// Where the typical box holds none, the page is blank or uniform, and a box stands if it holds any.
pub fn inked(page: &Rgb, rects: &[Rect], share: f64) -> Vec<bool> {
    if rects.is_empty() || share <= 0.0 {
        return vec![true; rects.len()];
    }
    let grey = page.to_gray().median3();
    let values: Vec<f64> = rects.iter().map(|rect| box_ink(&grey, rect)).collect();
    let typical = percentile_f64(&values, 75.0);
    values.iter().map(|&value| if typical <= 0.0 { value > 0.0 } else { value >= share * typical }).collect()
}

fn area(a: &Corners) -> f32 {
    (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0)
}

fn intersection(a: &Corners, b: &Corners) -> f32 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}

/// A detection before duplicates are removed; `clipped` when a tile border inside the page cuts it.
#[derive(Clone, Copy, Debug)]
pub struct Raw {
    pub corners: Corners,
    pub score: f32,
    pub clipped: bool,
}

/// Greedy non-maximum suppression: whole boxes before clipped ones, highest score first.
///
/// A clipped box mostly inside a kept one is dropped too, whatever their overlap.
pub fn suppress(mut found: Vec<Raw>, threshold: f32) -> Vec<Raw> {
    found.sort_by(|a, b| a.clipped.cmp(&b.clipped).then(b.score.total_cmp(&a.score)));
    let mut kept: Vec<Raw> = Vec::new();
    for raw in found {
        let duplicate = kept.iter().any(|held| {
            let shared = intersection(&held.corners, &raw.corners);
            if shared <= 0.0 {
                return false;
            }
            let (a, b) = (area(&held.corners), area(&raw.corners));
            let union = a + b - shared;
            let iou = if union > 0.0 { shared / union } else { 0.0 };
            iou > threshold || (raw.clipped && shared > CONTAIN * a.min(b).max(1e-6))
        });
        if !duplicate {
            kept.push(raw);
        }
    }
    kept
}

/// How many times a page with these boxes is enlarged for the detector; 1 where it is not.
pub fn enlargement(rects: impl Iterator<Item = Rect>) -> f64 {
    let sides: Vec<f64> = rects.map(|rect| (rect.w * rect.h).sqrt()).collect();
    if sides.is_empty() {
        return 1.0;
    }
    let median = crate::num::median(&sides);
    if median >= SMALL {
        return 1.0;
    }
    MOST.min(KNOWN / median).min(LARGE / percentile_f64(&sides, 90.0)).max(1.0)
}

/// The share of `rect` that `other` covers.
fn covered(rect: &Rect, other: &Rect) -> f64 {
    rect.intersection(other) / (rect.w * rect.h)
}

/// How many of the boxes stand apart from one another.
fn count_apart(mut rects: Vec<Rect>) -> usize {
    rects.sort_by(|a, b| (b.w * b.h).total_cmp(&(a.w * a.h)));
    let mut kept: Vec<Rect> = Vec::new();
    for rect in rects {
        if kept.iter().all(|other| covered(&rect, other).max(covered(other, &rect)) < MEETS) {
            kept.push(rect);
        }
    }
    kept.len()
}

/// Corners as a whole-pixel box inside the page, or `None` when it is under 2 px a side.
fn to_rect([x1, y1, x2, y2]: [f64; 4], page: &Rgb) -> Option<Rect> {
    let (left, top) = (x1.max(0.0), y1.max(0.0));
    let (right, bottom) = (x2.min(page.width as f64), y2.min(page.height as f64));
    if right - left < MIN_SIZE || bottom - top < MIN_SIZE {
        return None;
    }
    let [x, y, right, bottom] = [left, top, right, bottom].map(round_even);
    Some(Rect::new(x as f64, y as f64, (right - x).max(1) as f64, (bottom - y).max(1) as f64))
}

/// Joins a page's own boxes with those found on it enlarged.
///
/// An enlarged box stands unless it covers a block of the page's own boxes or is a part of a larger one;
/// a box of the page's own stands where no enlarged box took its ink.
fn joined(own: &[Detection], found: Vec<Detection>) -> Vec<Detection> {
    let bigger = |a: &Rect, b: &Rect| a.w * a.h > b.w * b.h;
    let found: Vec<Detection> = found
        .into_iter()
        .filter(|new| {
            let parts = own.iter().map(|other| other.rect).filter(|other| covered(other, &new.rect) >= PART);
            count_apart(parts.collect()) < BLOCK
        })
        .collect();
    let part_of = |rect: &Rect, others: &[Detection]| {
        others.iter().any(|other| bigger(&other.rect, rect) && covered(rect, &other.rect) >= PART)
    };
    let mut whole: Vec<Detection> = found.iter().filter(|new| !part_of(&new.rect, &found)).copied().collect();
    let stands: Vec<Detection> = own
        .iter()
        .filter(|held| {
            let taken: f64 = whole.iter().map(|new| held.rect.intersection(&new.rect)).sum();
            taken < MEETS * held.rect.w * held.rect.h
        })
        .copied()
        .collect();
    whole.retain(|new| !part_of(&new.rect, &stands));
    whole.extend(stands);
    whole
}

fn by_score(found: &mut [Detection]) {
    found.sort_by(|a, b| {
        let place = |found: &Detection| [found.rect.y, found.rect.x, found.rect.h, found.rect.w];
        b.score.total_cmp(&a.score).then_with(|| {
            let sides = place(a).into_iter().zip(place(b));
            sides
                .map(|(a, b)| a.total_cmp(&b))
                .find(|order| order.is_ne())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
}

/// What finds characters on a page.
pub trait FindBoxes {
    /// Every character box of the page, highest score first.
    fn boxes(&mut self, page: &Rgb) -> Result<Vec<Detection>>;

    /// The page's boxes, found enlarged when its writing is smaller than the detector knows.
    fn boxes_sized(&mut self, page: &Rgb) -> Result<Vec<Detection>> {
        let own = self.boxes(page)?;
        let scale = enlargement(own.iter().map(|found| found.rect));
        if scale == 1.0 {
            return Ok(own);
        }
        let side = |length: usize| round_even(length as f64 * scale) as usize;
        let enlarged = page.resize(side(page.width), side(page.height), Filter::Lanczos);
        let found = self
            .boxes(&enlarged)?
            .into_iter()
            .filter_map(|found| {
                let Rect { x, y, .. } = found.rect;
                let corners = [x, y, found.rect.x2(), found.rect.y2()].map(|v| v / scale);
                Some(Detection { rect: to_rect(corners, page)?, ..found })
            })
            .collect();
        let mut kept = joined(&own, found);
        by_score(&mut kept);
        Ok(kept)
    }
}

/// A detector over an exported ONNX model.
pub struct Detector {
    models: Sessions,
    /// The lowest score a detection keeps.
    score: f32,
    /// The IoU above which a lower-scoring duplicate is dropped.
    nms: f32,
}

impl Detector {
    pub fn load(path: &Path, score: f64, nms: f64, device: Device) -> Result<Self> {
        for (name, value) in [("score", score), ("nms", nms)] {
            if !(0.0..=1.0).contains(&value) {
                bail!("{name} must lie in [0, 1], got {value}");
            }
        }
        Ok(Self {
            models: Sessions::load(path, device, SESSIONS, None, [1, 3, TILE, TILE])?,
            score: score as f32,
            nms: nms as f32,
        })
    }

    pub fn providers(&self) -> &[&'static str] {
        &self.models.first().providers
    }

    fn detect_tile(
        model: &mut Model,
        least: f32,
        page: &Rgb,
        (x, y): (usize, usize),
    ) -> Result<Vec<(Corners, f32)>> {
        let outputs = model.run([1, 3, TILE, TILE], &tile_array(page, x, y))?;
        let mut found = decode(&outputs)?;
        found.retain(|(_, score)| *score >= least);
        if found.len() > MAX_PER_TILE {
            found.sort_by(|a, b| b.1.total_cmp(&a.1));
            found.truncate(MAX_PER_TILE);
        }
        for (corners, _) in &mut found {
            corners.iter_mut().for_each(|v| *v = v.clamp(0.0, TILE as f32));
        }
        Ok(found)
    }
}

/// Boxes on a tile and their scores.
fn decode(outputs: &[Tensor]) -> Result<Vec<(Corners, f32)>> {
    let named = |part: &str| outputs.iter().find(|output| output.name.contains(part));
    let pair = named("logit").zip(named("box")).or(match outputs {
        [logits, boxes] if named("det").is_none() => Some((logits, boxes)),
        _ => None,
    });
    if let Some((logits, boxes)) = pair {
        let classes = if logits.shape.len() > 2 { logits.shape[2].max(1) } else { 1 };
        let size = TILE as f32;
        return Ok(logits
            .data
            .chunks_exact(classes)
            .zip(boxes.data.as_chunks::<4>().0)
            .map(|(logits, b)| {
                let score = logits.iter().map(|&v| sigmoid(v)).fold(f32::NEG_INFINITY, f32::max);
                let corners = [
                    (b[0] - b[2] / 2.0) * size,
                    (b[1] - b[3] / 2.0) * size,
                    (b[0] + b[2] / 2.0) * size,
                    (b[1] + b[3] / 2.0) * size,
                ];
                (corners, score)
            })
            .collect());
    }
    let single = (outputs.len() == 1).then(|| &outputs[0]);
    match named("det").or(single).map(|dets| (dets, dets.shape.last().copied())) {
        Some((dets, Some(width @ (5 | 6)))) => {
            Ok(dets.data.chunks_exact(width).map(|d| ([d[0], d[1], d[2], d[3]], d[4])).collect())
        }
        _ => {
            let names: Vec<&str> = outputs.iter().map(|output| output.name.as_str()).collect();
            bail!("cannot tell the output layout of {names:?}")
        }
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

impl FindBoxes for Detector {
    fn boxes(&mut self, page: &Rgb) -> Result<Vec<Detection>> {
        const EDGE: f32 = 0.5;
        const FAR: f32 = TILE as f32 - EDGE;
        let mut raw: Vec<Raw> = Vec::new();
        let columns = tile_origins(page.width);
        let tiles: Vec<(usize, usize)> = tile_origins(page.height)
            .into_iter()
            .flat_map(|y| columns.iter().map(move |&x| (x, y)))
            .collect();
        let least = self.score;
        let found =
            self.models.share(tiles.len(), |model, at| Self::detect_tile(model, least, page, tiles[at]))?;
        for (&(x, y), found) in tiles.iter().zip(found) {
            for (corners, score) in found {
                let [x1, y1, x2, y2] = corners;
                let clipped = (x > 0 && x1 <= EDGE)
                    || (y > 0 && y1 <= EDGE)
                    || (x + TILE < page.width && x2 >= FAR)
                    || (y + TILE < page.height && y2 >= FAR);
                let (dx, dy) = (x as f32, y as f32);
                let (w, h) = (page.width as f32, page.height as f32);
                let corners = [
                    (x1 + dx).clamp(0.0, w),
                    (y1 + dy).clamp(0.0, h),
                    (x2 + dx).clamp(0.0, w),
                    (y2 + dy).clamp(0.0, h),
                ];
                raw.push(Raw { corners, score, clipped });
            }
        }
        let mut found: Vec<Detection> = suppress(raw, self.nms)
            .into_iter()
            .filter_map(|raw| {
                let rect = to_rect(raw.corners.map(f64::from), page)?;
                Some(Detection { rect, score: raw.score as f64 })
            })
            .collect();
        let rects: Vec<Rect> = found.iter().map(|found| found.rect).collect();
        let mut stands = inked(page, &rects, INK).into_iter();
        found.retain(|_| stands.next().unwrap_or(false));
        by_score(&mut found);
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(corners: Corners, score: f32, clipped: bool) -> Raw {
        Raw { corners, score, clipped }
    }

    #[test]
    fn tiles_cover_a_page() {
        assert_eq!(tile_origins(500), [0]);
        assert_eq!(tile_origins(1024), [0]);
        assert_eq!(tile_origins(1025), [0, 896]);
        assert_eq!(tile_origins(2816), [0, 896, 1792]);
    }

    #[test]
    fn a_tile_past_the_page_is_white() {
        let page = Rgb::new(3, 2, [0, 0, 0]);
        let tile = tile_array(&page, 0, 0);
        assert_eq!(tile[0], (0.0 - MEAN[0]) / STD[0]);
        assert_eq!(tile[3], (1.0 - MEAN[0]) / STD[0]);
        assert_eq!(tile[2 * TILE * TILE + 2 * TILE], (1.0 - MEAN[2]) / STD[2]);
    }

    #[test]
    fn a_whole_box_beats_a_clipped_one() {
        let kept = suppress(
            vec![
                raw([0.0, 0.0, 10.0, 4.0], 0.9, true),
                raw([0.0, 0.0, 10.0, 10.0], 0.5, false),
                raw([50.0, 0.0, 60.0, 10.0], 0.4, false),
            ],
            0.5,
        );
        assert_eq!(kept.iter().map(|raw| raw.score).collect::<Vec<_>>(), [0.5, 0.4]);
    }

    #[test]
    fn boxes_on_bare_paper_are_dropped() {
        let mut page = Rgb::new(200, 100, [240, 240, 240]);
        for y in 20..60 {
            page.row_mut(y)[20 * 3..30 * 3].fill(10);
        }
        let rects = [Rect::new(10.0, 10.0, 40.0, 60.0), Rect::new(120.0, 10.0, 40.0, 60.0)];
        assert_eq!(inked(&page, &rects, INK), [true, false]);
        assert_eq!(inked(&Rgb::new(200, 100, [240; 3]), &rects, INK), [false, false]);
    }

    #[test]
    fn small_writing_is_enlarged() {
        let boxes = |side: f64| std::iter::repeat_n(Rect::new(0.0, 0.0, side, side), 5);
        assert_eq!(enlargement(boxes(60.0)), 1.0);
        assert_eq!(enlargement(boxes(45.0)), 81.0 / 45.0);
        assert_eq!(enlargement(boxes(20.0)), 2.0);
        assert_eq!(enlargement(std::iter::empty()), 1.0);
    }

    #[test]
    fn output_layouts_are_told_apart() {
        let tensor = |name: &str, shape: &[usize], data: &[f32]| Tensor {
            name: name.into(),
            shape: shape.into(),
            data: data.into(),
        };
        let pair =
            [tensor("logits", &[1, 1, 1], &[0.0]), tensor("pred_boxes", &[1, 1, 4], &[0.5, 0.5, 0.25, 0.5])];
        assert_eq!(decode(&pair).unwrap(), [([384.0, 256.0, 640.0, 768.0], 0.5)]);
        let dets = [tensor("dets", &[1, 1, 6], &[1.0, 2.0, 3.0, 4.0, 0.5, 0.0])];
        assert_eq!(decode(&dets).unwrap(), [([1.0, 2.0, 3.0, 4.0], 0.5)]);
        assert!(decode(&[tensor("x", &[1, 3], &[0.0; 3])]).is_err());
    }
}
