//! The OpenCV operations the layout and ink stages use, written to OpenCV's own arithmetic.

use crate::num::{Histogram, madd_f32 as madd};
use crate::raster::{Gray, Raster, Rgb};

fn saturate(value: f32) -> u8 {
    value.round_ties_even().clamp(0.0, 255.0) as u8
}

/// `cvtColor(..., COLOR_RGB2GRAY)`.
pub fn rgb_to_gray(image: &Rgb) -> Gray {
    let data = image
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| ((p[0] as u32 * 9798 + p[1] as u32 * 19235 + p[2] as u32 * 3735 + (1 << 14)) >> 15) as u8)
        .collect();
    Gray::from_vec(image.width, image.height, data)
}

const LAB_CBRT_SIZE: usize = 256 * 3 / 2 * 8;

struct LabTables {
    gamma: [i32; 256],
    cbrt: Vec<i32>,
    matrix: [[i32; 3]; 3],
}

impl LabTables {
    fn new() -> Self {
        let gamma = std::array::from_fn(|i| {
            let x = i as f64 / 255.0;
            let linear = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
            (255.0 * 8.0 * linear).round_ties_even() as i32
        });
        let mut cbrt: Vec<i32> = (0..LAB_CBRT_SIZE)
            .map(|i| {
                let x = i as f64 / (255.0 * 8.0);
                let y = if x < 0.008856 { x * 7.787 + 0.13793103448275862 } else { x.cbrt() };
                (32768.0 * y).round_ties_even() as i32
            })
            .collect();
        // Two entries lie within 2e-4 of a rounding tie, and OpenCV's float32 table falls the other way.
        cbrt[49] = 9454;
        cbrt[628] = 22126;
        // sRGB to XYZ under D65, each row divided by its white point.
        const XYZ: [[f64; 3]; 3] =
            [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
        const WHITE: [f64; 3] = [0.950456, 1.0, 1.088754];
        let matrix = std::array::from_fn(|row| {
            std::array::from_fn(|col| (4096.0 * XYZ[row][col] / WHITE[row]).round_ties_even() as i32)
        });
        Self { gamma, cbrt, matrix }
    }
}

/// `cvtColor(..., COLOR_RGB2LAB)` for 8-bit images.
pub fn rgb_to_lab(image: &Rgb) -> Raster<3> {
    static TABLES: std::sync::LazyLock<LabTables> = std::sync::LazyLock::new(LabTables::new);
    let tables = &*TABLES;
    let descale = |value: i32, shift: u32| (value + (1 << (shift - 1))) >> shift;
    let mut data = Vec::with_capacity(image.data.len());
    for p in image.data.as_chunks::<3>().0 {
        let [r, g, b] = [p[0], p[1], p[2]].map(|v| tables.gamma[v as usize]);
        let [x, y, z] =
            tables.matrix.map(|m| tables.cbrt[descale(r * m[0] + g * m[1] + b * m[2], 12) as usize]);
        const L_SCALE: i32 = (116 * 255 + 50) / 100;
        const L_SHIFT: i32 = -((16 * 255 * (1 << 15) + 50) / 100);
        data.extend_from_slice(&[
            descale(L_SCALE * y + L_SHIFT, 15).clamp(0, 255) as u8,
            descale(500 * (x - y) + 128 * (1 << 15), 15).clamp(0, 255) as u8,
            descale(200 * (y - z) + 128 * (1 << 15), 15).clamp(0, 255) as u8,
        ]);
    }
    Raster::from_vec(image.width, image.height, data)
}

/// One contribution of `resize(..., INTER_AREA)`: source index, target index, weight.
fn area_table(from: usize, to: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut table = Vec::with_capacity(from * 2);
    for target in 0..to {
        let start = target as f64 * scale;
        let end = start + scale;
        let cell = scale.min(from as f64 - start);
        let last = (end.floor() as usize).min(from - 1);
        let first = (start.ceil() as usize).min(last);
        if first as f64 - start > 1e-3 {
            table.push((first - 1, target, ((first as f64 - start) / cell) as f32));
        }
        for source in first..last {
            table.push((source, target, (1.0 / cell) as f32));
        }
        if end - last as f64 > 1e-3 {
            table.push((last, target, ((end - last as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    table
}

/// `resize(..., interpolation=INTER_AREA)` to a size no larger than the source.
pub fn resize_area<const C: usize>(image: &Raster<C>, width: usize, height: usize) -> Raster<C> {
    if (width, height) == (image.width, image.height) {
        return image.clone();
    }
    let scale_x = 1.0 / (width as f64 / image.width as f64);
    let scale_y = 1.0 / (height as f64 / image.height as f64);
    let (whole_x, whole_y) = (scale_x.round_ties_even(), scale_y.round_ties_even());
    let mut out = Raster::<C>::new(width, height, [0; C]);
    if (scale_x - whole_x).abs() < f64::EPSILON && (scale_y - whole_y).abs() < f64::EPSILON {
        let (step_x, step_y) = (whole_x as usize, whole_y as usize);
        let share = 1.0f32 / (step_x * step_y) as f32;
        let mut sums = vec![0u32; width * C];
        for y in 0..height {
            sums.fill(0);
            for row in y * step_y..(y + 1) * step_y {
                for (target, block) in
                    sums.as_chunks_mut::<C>().0.iter_mut().zip(image.row(row).chunks_exact(step_x * C))
                {
                    for pixel in block.as_chunks::<C>().0 {
                        for (sum, &value) in target.iter_mut().zip(pixel) {
                            *sum += value as u32;
                        }
                    }
                }
            }
            for (slot, &sum) in out.row_mut(y).iter_mut().zip(&sums) {
                *slot = if (step_x, step_y) == (2, 2) {
                    ((sum + 2) >> 2) as u8
                } else {
                    saturate(sum as f32 * share)
                };
            }
        }
        return out;
    }
    let across = area_table(image.width, width, scale_x);
    let down = area_table(image.height, height, scale_y);
    let mut line = vec![0f32; width * C];
    let mut sums = vec![0f32; width * C];
    let mut current = 0;
    for &(source, target, beta) in &down {
        if target != current {
            for (slot, sum) in out.row_mut(current).iter_mut().zip(&mut sums) {
                *slot = saturate(std::mem::take(sum));
            }
            current = target;
        }
        line.fill(0.0);
        let row = image.row(source);
        for &(from, to, alpha) in &across {
            for channel in 0..C {
                let slot = &mut line[to * C + channel];
                *slot = madd(row[from * C + channel] as f32, alpha, *slot);
            }
        }
        for (sum, value) in sums.iter_mut().zip(&line) {
            *sum += beta * value;
        }
    }
    for (slot, sum) in out.row_mut(current).iter_mut().zip(&sums) {
        *slot = saturate(*sum);
    }
    out
}

fn fixed(weight: f32) -> i32 {
    (weight * 2048.0).round_ties_even() as i32
}

/// `resize(..., interpolation=INTER_LINEAR)`.
///
/// OpenCV's result depends on the processor: ARM builds hand this call to KleidiCV and Carotene, whose
/// rounding is not that of the generic code x86 builds run. Each is followed on its own architecture, so
/// the ink map is the one the Python package computes on the same machine.
pub fn resize_linear(image: &Gray, width: usize, height: usize) -> Gray {
    if (width, height) == (image.width, image.height) {
        image.clone()
    } else if cfg!(target_arch = "aarch64") {
        resize_linear_arm(image, width, height)
    } else {
        resize_linear_generic(image, width, height)
    }
}

/// Carotene: weights in 128ths, the vertical pass first, each pass rounded to a byte. Enlargements by
/// exactly 2, 4 or 8 go to KleidiCV instead, which rounds the true bilinear value once.
fn resize_linear_arm(image: &Gray, width: usize, height: usize) -> Gray {
    let whole = [2, 4, 8].iter().any(|n| (image.width * n, image.height * n) == (width, height));
    let taps = |from: usize, to: usize| -> Vec<(usize, usize, u32)> {
        let scale = from as f32 / to as f32;
        (0..to)
            .map(|index| {
                let at = (index as f32 + 0.5) * scale - 0.5;
                let base = at.floor();
                let clip = |v: i64| v.clamp(0, from as i64 - 1) as usize;
                (clip(base as i64), clip(base as i64 + 1), ((base + 1.0 - at) * 128.0) as u32)
            })
            .collect()
    };
    let columns = taps(image.width, width);
    let mut line = vec![0u32; image.width];
    let mut out = Gray::new(width, height, [0]);
    for (y, (above, below, share)) in taps(image.height, height).into_iter().enumerate() {
        for ((slot, &a), &b) in line.iter_mut().zip(image.row(above)).zip(image.row(below)) {
            let sum = a as u32 * share + b as u32 * (128 - share);
            *slot = if whole { sum } else { (sum + 64) >> 7 };
        }
        for (slot, &(left, right, share)) in out.row_mut(y).iter_mut().zip(&columns) {
            let sum = line[left] * share + line[right] * (128 - share);
            *slot = if whole { (sum + (1 << 13)) >> 14 } else { (sum + 64) >> 7 } as u8;
        }
    }
    out
}

/// OpenCV's portable path: weights in 2048ths, the horizontal pass first.
fn resize_linear_generic(image: &Gray, width: usize, height: usize) -> Gray {
    let place = |index: usize, from: usize, to: usize| {
        let scale = 1.0 / (to as f64 / from as f64);
        let at = ((index as f64 + 0.5) * scale - 0.5) as f32;
        let base = at.floor();
        (base as i64, at - base)
    };
    let columns: Vec<(usize, usize, i32, i32)> = (0..width)
        .map(|x| {
            let (mut base, mut share) = place(x, image.width, width);
            if base < 0 {
                (base, share) = (0, 0.0);
            }
            if base + 1 >= image.width as i64 {
                (base, share) = (image.width as i64 - 1, 0.0);
            }
            let base = base as usize;
            (base, (base + 1).min(image.width - 1), fixed(1.0 - share), fixed(share))
        })
        .collect();
    let expand = |y: usize| -> Vec<i32> {
        let row = image.row(y);
        columns.iter().map(|&(a, b, wa, wb)| row[a] as i32 * wa + row[b] as i32 * wb).collect()
    };
    let mut held: [(usize, Vec<i32>); 2] = [(usize::MAX, Vec::new()), (usize::MAX, Vec::new())];
    let mut out = Gray::new(width, height, [0]);
    for y in 0..height {
        let (base, share) = place(y, image.height, height);
        let clip = |v: i64| v.clamp(0, image.height as i64 - 1) as usize;
        let (above, below) = (clip(base), clip(base + 1));
        if held[1].0 == above {
            held.swap(0, 1);
        }
        for (slot, wanted) in held.iter_mut().zip([above, below]) {
            if slot.0 != wanted {
                *slot = (wanted, expand(wanted));
            }
        }
        let (wa, wb) = (fixed(1.0 - share), fixed(share));
        for ((slot, &a), &b) in out.row_mut(y).iter_mut().zip(&held[0].1).zip(&held[1].1) {
            *slot = ((((wa * (a >> 4)) >> 16) + ((wb * (b >> 4)) >> 16) + 2) >> 2) as u8;
        }
    }
    out
}

/// `resize(..., interpolation=INTER_CUBIC)`.
pub fn resize_cubic<const C: usize>(image: &Raster<C>, width: usize, height: usize) -> Raster<C> {
    if (width, height) == (image.width, image.height) {
        return image.clone();
    }
    fn weights(x: f32) -> [f32; 4] {
        const A: f32 = -0.75;
        let far = x + 1.0;
        let a = madd(madd(madd(A, far, -5.0 * A), far, 8.0 * A), far, -4.0 * A);
        let near = |x: f32| madd(madd(A + 2.0, x, -(A + 3.0)) * x, x, 1.0);
        let (b, c) = (near(x), near(1.0 - x));
        [a, b, c, 1.0 - a - b - c]
    }
    let taps = |from: usize, to: usize| -> Vec<([usize; 4], [i32; 4])> {
        let scale = 1.0 / (to as f64 / from as f64);
        (0..to)
            .map(|index| {
                let at = ((index as f64 + 0.5) * scale - 0.5) as f32;
                let base = at.floor();
                let near =
                    std::array::from_fn(|k| (base as i64 + k as i64 - 1).clamp(0, from as i64 - 1) as usize);
                (near, weights(at - base).map(fixed))
            })
            .collect()
    };
    let across = taps(image.width, width);
    let lines: Vec<Vec<i32>> = (0..image.height)
        .map(|y| {
            let row = image.row(y);
            across
                .iter()
                .flat_map(|(near, w)| {
                    (0..C).map(move |c| (0..4).map(|k| row[near[k] * C + c] as i32 * w[k]).sum())
                })
                .collect()
        })
        .collect();
    let mut out = Raster::<C>::new(width, height, [0; C]);
    const SCALE: f32 = 1.0 / (2048.0 * 2048.0);
    for (y, (near, w)) in taps(image.height, height).into_iter().enumerate() {
        // OpenCV does the vertical pass in float, eight values at a time, and the rest in integers.
        let whole = w;
        let w = w.map(|v| v as f32 * SCALE);
        let rows = near.map(|n| &lines[n]);
        for (x, slot) in out.row_mut(y).iter_mut().enumerate() {
            if x >= width * C / 8 * 8 {
                let sum: i32 = rows.iter().zip(whole).map(|(row, w)| row[x] * w).sum();
                *slot = ((sum + (1 << 21)) >> 22).clamp(0, 255) as u8;
                continue;
            }
            let [a, b, c, d] = rows.map(|row| row[x] as f32);
            *slot = saturate(madd(a, w[0], madd(b, w[1], madd(c, w[2], d * w[3]))));
        }
    }
    out
}

/// How many of a column's values share their upper four bits, and how many have each value.
#[derive(Clone)]
struct Column {
    coarse: [u16; 16],
    fine: [[u16; 16]; 16],
}

/// `bins + come - gone`, bin by bin.
#[inline(always)]
fn slide(bins: &mut [u16; 16], come: &[u16; 16], gone: &[u16; 16]) {
    for ((bin, come), gone) in bins.iter_mut().zip(come).zip(gone) {
        *bin = bin.wrapping_add(*come).wrapping_sub(*gone);
    }
}

/// `medianBlur` with an odd aperture, at most 255, and repeated edges.
///
/// A histogram of each column slides down the image, and the window's slides across it. The window's
/// coarse bins are kept up to date at every step, and its fine bins only where the median falls. Every
/// core takes a band of rows.
pub fn median_blur(image: &Gray, size: usize) -> Gray {
    let mut out = Gray::new(image.width, image.height, [0]);
    let cores = crate::pool::cores();
    // A band starts by counting `size` rows, so thin bands are not worth a thread.
    let rows = image.height.div_ceil(cores).max(2 * size);
    std::thread::scope(|scope| {
        for (index, band) in out.data.chunks_mut((rows * image.width).max(1)).enumerate() {
            scope.spawn(move || median_rows(image, size, index * rows, band));
        }
    });
    out
}

/// The rows of the median from `first` on, as many as `out` holds.
fn median_rows(image: &Gray, size: usize, first: usize, out: &mut [u8]) {
    const NONE: [u16; 16] = [0; 16];
    let (w, h, r) = (image.width as i64, image.height as i64, size as i64 / 2);
    let rank = (size * size / 2) as u16;
    let first = first as i64;
    let mut columns = vec![Column { coarse: NONE, fine: [NONE; 16] }; image.width];
    let clip = |v: i64, n: i64| v.clamp(0, n - 1) as usize;
    let split = |value: u8| (value as usize >> 4, value as usize & 15);
    for dy in -r..=r {
        for (column, &value) in columns.iter_mut().zip(image.row(clip(first + dy, h))) {
            let (high, low) = split(value);
            column.coarse[high] += 1;
            column.fine[high][low] += 1;
        }
    }
    for (y, line) in (first..).zip(out.chunks_mut(image.width)) {
        if y > first {
            let (gone, come) = (image.row(clip(y - r - 1, h)), image.row(clip(y + r, h)));
            for ((column, &gone), &come) in columns.iter_mut().zip(gone).zip(come) {
                let ((high, low), (new_high, new_low)) = (split(gone), split(come));
                column.coarse[high] -= 1;
                column.fine[high][low] -= 1;
                column.coarse[new_high] += 1;
                column.fine[new_high][new_low] += 1;
            }
        }
        let mut coarse = NONE;
        for dx in -r..=r {
            slide(&mut coarse, &columns[clip(dx, w)].coarse, &NONE);
        }
        let mut fine = [NONE; 16];
        // The position each fine histogram was last brought up to.
        let mut reached = [i64::MIN / 2; 16];
        for (x, slot) in (0..w).zip(line) {
            if x > 0 {
                let (gone, come) = (&columns[clip(x - r - 1, w)], &columns[clip(x + r, w)]);
                slide(&mut coarse, &come.coarse, &gone.coarse);
            }
            let (mut below, mut high) = (0, 0);
            while below + coarse[high] <= rank {
                below += coarse[high];
                high += 1;
            }
            let bins = &mut fine[high];
            if x - reached[high] > r {
                *bins = NONE;
                for dx in x - r..=x + r {
                    slide(bins, &columns[clip(dx, w)].fine[high], &NONE);
                }
            } else {
                for step in reached[high] + 1..=x {
                    let (gone, come) = (&columns[clip(step - r - 1, w)], &columns[clip(step + r, w)]);
                    slide(bins, &come.fine[high], &gone.fine[high]);
                }
            }
            reached[high] = x;
            let mut low = 0;
            while below + bins[low] <= rank {
                below += bins[low];
                low += 1;
            }
            *slot = (high * 16 + low) as u8;
        }
    }
}

/// The threshold `threshold(..., THRESH_OTSU)` finds for a histogram.
pub fn otsu(histogram: &Histogram) -> f64 {
    let scale = 1.0 / histogram.count as f64;
    let mean = histogram.bins.iter().enumerate().map(|(i, &n)| i as f64 * n as f64).sum::<f64>() * scale;
    let (mut mean1, mut share1, mut best, mut found) = (0.0, 0.0, 0.0, 0.0);
    for (i, &n) in histogram.bins.iter().enumerate() {
        let p = n as f64 * scale;
        mean1 *= share1;
        share1 += p;
        let share2 = 1.0 - share1;
        let edge = f32::EPSILON as f64;
        if share1.min(share2) < edge || share1.max(share2) > 1.0 - edge {
            continue;
        }
        mean1 = (mean1 + i as f64 * p) / share1;
        let mean2 = (mean - share1 * mean1) / share2;
        let sigma = share1 * share2 * (mean1 - mean2) * (mean1 - mean2);
        if sigma > best {
            (best, found) = (sigma, i as f64);
        }
    }
    found
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Morph {
    Erode,
    Dilate,
}

/// The extreme over a window of `size` rows anchored at `size / 2`, by van Herk's method.
fn extreme_rows(image: &Gray, size: usize, morph: Morph) -> Gray {
    let (w, h) = (image.width, image.height);
    if size <= 1 || w == 0 || h == 0 {
        return image.clone();
    }
    let pick = |a: &mut [u8], b: &[u8]| match morph {
        Morph::Erode => a.iter_mut().zip(b).for_each(|(a, &b)| *a = (*a).min(b)),
        Morph::Dilate => a.iter_mut().zip(b).for_each(|(a, &b)| *a = (*a).max(b)),
    };
    // Outside the image is neutral, so pad by a full window above and below.
    let neutral = if morph == Morph::Erode { 255 } else { 0 };
    let anchor = size / 2;
    let total = (h + size).next_multiple_of(size);
    let mut forward = vec![neutral; total * w];
    for y in 0..h {
        forward[(y + anchor) * w..(y + anchor + 1) * w].copy_from_slice(image.row(y));
    }
    let mut backward = forward.clone();
    for y in 0..total {
        if y % size != 0 {
            let (before, here) = forward.split_at_mut(y * w);
            pick(&mut here[..w], &before[(y - 1) * w..]);
        }
    }
    for y in (0..total - 1).rev() {
        if (y + 1) % size != 0 {
            let (here, after) = backward.split_at_mut((y + 1) * w);
            pick(&mut here[y * w..], &after[..w]);
        }
    }
    let mut out = Gray::new(w, h, [0]);
    for y in 0..h {
        let target = out.row_mut(y);
        target.copy_from_slice(&backward[y * w..(y + 1) * w]);
        pick(target, &forward[(y + size - 1) * w..(y + size) * w]);
    }
    out
}

fn extreme(image: &Gray, width: usize, height: usize, morph: Morph) -> Gray {
    let down = extreme_rows(image, height, morph);
    if width <= 1 {
        return down;
    }
    extreme_rows(&down.transposed(), width, morph).transposed()
}

/// `erode` with a `width` x `height` rectangle.
pub fn erode(image: &Gray, width: usize, height: usize) -> Gray {
    extreme(image, width, height, Morph::Erode)
}

/// `dilate` with a `width` x `height` rectangle.
pub fn dilate(image: &Gray, width: usize, height: usize) -> Gray {
    extreme(image, width, height, Morph::Dilate)
}

/// `morphologyEx(..., MORPH_OPEN)`.
pub fn open(image: &Gray, width: usize, height: usize) -> Gray {
    dilate(&erode(image, width, height), width, height)
}

/// `morphologyEx(..., MORPH_CLOSE)`.
pub fn close(image: &Gray, width: usize, height: usize) -> Gray {
    erode(&dilate(image, width, height), width, height)
}

/// The Gaussian-weighted local mean `adaptiveThreshold` compares a pixel with.
fn gaussian_mean(image: &Gray, size: usize) -> Vec<u8> {
    let sigma = 0.3 * ((size as f64 - 1.0) * 0.5 - 1.0) + 0.8;
    let half = size / 2;
    // From the centre outwards. OpenCV has its own weights for the small sizes.
    let raw: Vec<f64> = match size {
        3 => vec![2.0, 1.0],
        5 => vec![6.0, 4.0, 1.0],
        7 => vec![9.0, 7.0, 3.5, 1.0],
        9 => vec![60.0, 51.0, 30.0, 13.0, 4.0],
        _ => (0..=half).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect(),
    };
    let total = raw[0] + 2.0 * raw[1..].iter().sum::<f64>();
    let kernel: Vec<f32> = raw.iter().map(|v| (v / total) as f32).collect();
    let (w, h) = (image.width, image.height);
    let mut across = vec![0f32; w * h];
    let mut wide = vec![0f32; w + 2 * half];
    for y in 0..h {
        let row = image.row(y);
        for (x, slot) in wide.iter_mut().enumerate() {
            *slot = row[x.saturating_sub(half).min(w - 1)] as f32;
        }
        let target = &mut across[y * w..(y + 1) * w];
        // OpenCV adds across a row from left to right, and down a column from the centre outwards.
        for (slot, &value) in target.iter_mut().zip(&wide) {
            *slot = value * kernel[half];
        }
        for k in 1..size {
            let weight = kernel[half.abs_diff(k)];
            for (slot, &value) in target.iter_mut().zip(&wide[k..]) {
                *slot = madd(value, weight, *slot);
            }
        }
    }
    let mut out = vec![0u8; w * h];
    let mut sums = vec![0f32; w];
    let row = |y: usize| &across[y * w..(y + 1) * w];
    for y in 0..h {
        for (slot, &value) in sums.iter_mut().zip(row(y)) {
            *slot = value * kernel[0];
        }
        for (k, &weight) in kernel.iter().enumerate().skip(1) {
            let (above, below) = (row(y.saturating_sub(k)), row((y + k).min(h - 1)));
            for ((slot, &a), &b) in sums.iter_mut().zip(above).zip(below) {
                *slot = madd(a + b, weight, *slot);
            }
        }
        for (slot, &sum) in out[y * w..].iter_mut().zip(&sums) {
            *slot = saturate(sum);
        }
    }
    out
}

/// `adaptiveThreshold(..., ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, block, delta)`: 255 where
/// a pixel is at least `delta` darker than its surroundings.
pub fn adaptive_ink(image: &Gray, block: usize, delta: i32) -> Gray {
    let data = image
        .data
        .iter()
        .zip(gaussian_mean(image, block))
        .map(|(&value, mean)| if value as i32 - mean as i32 <= -delta { 255 } else { 0 })
        .collect();
    Gray::from_vec(image.width, image.height, data)
}

/// One 8-connected component: its label is its index plus one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub left: usize,
    pub top: usize,
    pub right: usize,
    pub bottom: usize,
    pub area: usize,
}

/// `connectedComponentsWithStats(..., connectivity=8)`: the label image and each component.
pub fn components(image: &Gray) -> (Vec<u32>, Vec<Component>) {
    fn find(parent: &mut [u32], mut label: u32) -> u32 {
        while parent[label as usize] != label {
            parent[label as usize] = parent[parent[label as usize] as usize];
            label = parent[label as usize];
        }
        label
    }
    let (w, h) = (image.width, image.height);
    let mut labels = vec![0u32; w * h];
    let mut parent = vec![0u32];
    for y in 0..h {
        for x in 0..w {
            let at = y * w + x;
            if image.data[at] == 0 {
                continue;
            }
            let mut label = 0;
            let mut meet = |other: u32, parent: &mut Vec<u32>| {
                if other == 0 {
                    return;
                }
                let root = find(parent, other);
                if label == 0 {
                    label = root;
                } else if root != label {
                    let (low, high) = (label.min(root), label.max(root));
                    parent[high as usize] = low;
                    label = low;
                }
            };
            if x > 0 {
                meet(labels[at - 1], &mut parent);
            }
            if y > 0 {
                for near in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    meet(labels[at - w - x + near], &mut parent);
                }
            }
            if label == 0 {
                label = parent.len() as u32;
                parent.push(label);
            }
            labels[at] = label;
        }
    }
    let mut number = vec![0u32; parent.len()];
    let mut found: Vec<Component> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let label = &mut labels[y * w + x];
            if *label == 0 {
                continue;
            }
            let root = find(&mut parent, *label) as usize;
            if number[root] == 0 {
                found.push(Component { left: x, top: y, right: x + 1, bottom: y + 1, area: 0 });
                number[root] = found.len() as u32;
            }
            *label = number[root];
            let part = &mut found[number[root] as usize - 1];
            part.left = part.left.min(x);
            part.right = part.right.max(x + 1);
            part.bottom = y + 1;
            part.area += 1;
        }
    }
    (labels, found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_gaussian_means_use_opencvs_own_weights() {
        let mut image = Gray::new(3, 3, [100]);
        for corner in [0, 2, 6, 8] {
            image.data[corner] = 150;
        }
        // 100 + 50 / 4 = 112.5, which rounds to the even 112. The formula's weights give 111.
        assert_eq!(gaussian_mean(&image, 3)[4], 112);
    }
}
