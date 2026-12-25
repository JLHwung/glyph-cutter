//! A single-class stride-4 headword detector for dictionary pages.
//!
//! Built for book-specific models such as `couvreur_headword_v3.onnx`, which find the large Hanzi
//! headwords (字頭) of a mixed-script page and leave Latin text, inline Hanzi, section letters and
//! illustrations alone.

use std::path::Path;

use anyhow::{Result, bail};

use crate::cv;
use crate::num::round_even;
use crate::onnx::{Device, Model, Tensor};
use crate::raster::Rgb;
use crate::schema::{Detection, Rect};

const STRIDE: f32 = 4.0;
const TARGET_WIDTH: usize = 1024;
const PITCH: f32 = 36.0;

/// The order headwords are numbered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The three columns of a dictionary page left to right, each top to bottom.
    ThreeColumn,
    Ltr,
    Rtl,
    None,
}

/// Boxes in page pixels from the model's `[logit, dx, dy, w, h]` maps, highest score first.
pub fn decode(
    output: &Tensor,
    (page_width, page_height): (usize, usize),
    scale: f64,
    min_score: f64,
    nms: f64,
) -> Result<Vec<Detection>> {
    let shape = if output.shape.len() == 4 { &output.shape[1..] } else { &output.shape[..] };
    let &[5, height, width] = shape else {
        bail!("expected 5 output channels [logit, dx, dy, w, h], got {:?}", output.shape);
    };
    let plane = height * width;
    let scale = scale as f32;
    let mut found: Vec<([f32; 4], f32)> = Vec::new();
    for at in 0..plane {
        let [logit, dx, dy, w, h] = std::array::from_fn(|channel| output.data[channel * plane + at]);
        let score = 1.0 / (1.0 + (-(logit - 3.0).clamp(-40.0, 40.0)).exp());
        if score < min_score as f32 {
            continue;
        }
        let x = ((at % width) as f32 + 0.5 + dx) * STRIDE;
        let y = ((at / width) as f32 + 0.5 + dy) * STRIDE;
        let (half_w, half_h) = (w * (PITCH / 2.0), h * (PITCH / 2.0));
        let on_page = |v: f32, limit: usize| (v / scale).clamp(0.0, limit as f32);
        let corners = [
            on_page(x - half_w, page_width),
            on_page(y - half_h, page_height),
            on_page(x + half_w, page_width),
            on_page(y + half_h, page_height),
        ];
        found.push((corners, score));
    }
    found.sort_by(|a, b| a.1.total_cmp(&b.1));
    found.reverse();
    let area = |c: &[f32; 4]| (c[2] - c[0]).max(0.0) * (c[3] - c[1]).max(0.0);
    let mut kept: Vec<([f32; 4], f32)> = Vec::new();
    for (corners, score) in found {
        let overlaps = kept.iter().any(|(held, _)| {
            let w = (held[2].min(corners[2]) - held[0].max(corners[0])).max(0.0);
            let h = (held[3].min(corners[3]) - held[1].max(corners[1])).max(0.0);
            let shared = w * h;
            shared / (area(held) + area(&corners) - shared).max(1e-6) > nms as f32
        });
        if !overlaps {
            kept.push((corners, score));
        }
    }
    Ok(kept
        .into_iter()
        .filter_map(|([x0, y0, x1, y1], score)| {
            let (x0, y0) = (x0.floor() as f64, y0.floor() as f64);
            let (x1, y1) = (x1.ceil() as f64, y1.ceil() as f64);
            let rect = Rect::new(x0, y0, x1 - x0, y1 - y0);
            (x1 > x0 && y1 > y0).then_some(Detection { rect, score: score as f64 })
        })
        .collect())
}

/// Detections in the reading order of a three-column dictionary page.
pub fn order_three_column(detections: Vec<Detection>, page_width: usize) -> Vec<Detection> {
    let page = page_width as f64;
    let mut columns: [Vec<Detection>; 3] = Default::default();
    for found in detections {
        let centre = found.rect.x + 0.5 * found.rect.w;
        let column = if centre < 0.375 * page {
            0
        } else if centre < 0.665 * page {
            1
        } else {
            2
        };
        columns[column].push(found);
    }
    let slack = 0.020 * page;
    let mut ordered: Vec<Detection> = Vec::new();
    for mut column in columns {
        column.sort_by(|a, b| a.rect.y.total_cmp(&b.rect.y).then(a.rect.x.total_cmp(&b.rect.x)));
        // Headwords level with a row's first read left to right.
        let mut row = 0;
        for index in 1..=column.len() {
            if index == column.len() || (column[index].rect.y - column[row].rect.y).abs() > slack {
                column[row..index].sort_by(|a, b| a.rect.x.total_cmp(&b.rect.x));
                row = index;
            }
        }
        ordered.extend(column);
    }
    ordered
}

/// A headword detector over an exported ONNX model.
pub struct HeadwordDetector {
    model: Model,
    score: f64,
    nms: f64,
}

impl HeadwordDetector {
    pub fn load(path: &Path, score: f64, nms: f64, device: Device) -> Result<Self> {
        Ok(Self { model: Model::load(path, device, None, [1, 3, TARGET_WIDTH, TARGET_WIDTH])?, score, nms })
    }

    /// The headwords of a page, in `order`.
    pub fn detect(&mut self, page: &Rgb, order: Order) -> Result<Vec<Detection>> {
        let scale = TARGET_WIDTH as f64 / page.width as f64;
        let height = round_even(page.height as f64 * scale) as usize;
        let small = if scale < 1.0 {
            cv::resize_area(page, TARGET_WIDTH, height)
        } else {
            cv::resize_cubic(page, TARGET_WIDTH, height)
        };
        let input: Vec<f32> = (0..3)
            .flat_map(|channel| small.data.iter().skip(channel).step_by(3).map(|&v| v as f32 / 255.0))
            .collect();
        let outputs = self.model.run([1, 3, height, TARGET_WIDTH], &input)?;
        let [output] = &outputs[..] else {
            bail!("{}: expected one output, got {}", self.model.path.display(), outputs.len());
        };
        let mut found = decode(output, (page.width, page.height), scale, self.score, self.nms)?;
        let width = page.width as f64;
        let level = |value: f64, share: f64| round_even(value / (share * width).max(1.0));
        match order {
            Order::ThreeColumn => return Ok(order_three_column(found, page.width)),
            Order::Ltr => found.sort_by(|a, b| {
                let row = |found: &Detection| level(found.rect.y, 0.02);
                row(a).cmp(&row(b)).then(a.rect.x.total_cmp(&b.rect.x))
            }),
            Order::Rtl => found.sort_by(|a, b| {
                let column = |found: &Detection| level(found.rect.x, 0.04);
                column(b).cmp(&column(a)).then(a.rect.y.total_cmp(&b.rect.y))
            }),
            Order::None => {}
        }
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_and_suppresses() {
        let (height, width) = (4, 4);
        let mut data = vec![0.0; 5 * 16];
        data[..16].fill(-20.0);
        for (at, logit) in [(5, 9.0), (6, 8.0)] {
            data[at] = logit;
            data[3 * 16 + at] = 1.0;
            data[4 * 16 + at] = 0.5;
        }
        let output = Tensor { name: "pred".into(), shape: vec![1, 5, height, width], data };
        let found = decode(&output, (100, 100), 1.0, 0.45, 0.35).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rect, Rect::new(0.0, 0.0, 24.0, 15.0));
        assert_eq!(decode(&output, (100, 100), 1.0, 0.45, 1.0).unwrap().len(), 2);
    }

    #[test]
    fn three_columns_read_left_to_right() {
        let at = |x: f64, y: f64| Detection { rect: Rect::new(x, y, 40.0, 40.0), score: 0.9 };
        let page = vec![at(800.0, 10.0), at(400.0, 10.0), at(100.0, 105.0), at(20.0, 110.0), at(20.0, 10.0)];
        let places: Vec<_> =
            order_three_column(page, 1000).iter().map(|found| (found.rect.x, found.rect.y)).collect();
        assert_eq!(places, [(20.0, 10.0), (20.0, 110.0), (100.0, 105.0), (400.0, 10.0), (800.0, 10.0)]);
    }
}
