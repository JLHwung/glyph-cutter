//! Eight-bit images and the Pillow operations the cutter uses, bit for bit.

/// An interleaved 8-bit image of `C` channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Raster<const C: usize> {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

pub type Gray = Raster<1>;
pub type Rgb = Raster<3>;

impl<const C: usize> Raster<C> {
    pub fn new(width: usize, height: usize, colour: [u8; C]) -> Self {
        Self { width, height, data: colour.repeat(width * height) }
    }

    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * C, "raster data does not fit {width}x{height}x{C}");
        Self { width, height, data }
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.width * C..(y + 1) * self.width * C]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.data[y * self.width * C..(y + 1) * self.width * C]
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; C] {
        let at = (y * self.width + x) * C;
        self.data[at..at + C].try_into().expect("a pixel holds C bytes")
    }

    /// The part `[x0, x1) x [y0, y1)`, which must lie inside the image.
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let mut data = Vec::with_capacity((x1 - x0) * (y1 - y0) * C);
        for y in y0..y1 {
            data.extend_from_slice(&self.row(y)[x0 * C..x1 * C]);
        }
        Self { width: x1 - x0, height: y1 - y0, data }
    }

    /// Pillow's `Image.crop`: parts outside the image are zero.
    pub fn crop_padded(&self, x0: i64, y0: i64, x1: i64, y1: i64) -> Self {
        let mut out = Self::new((x1 - x0).max(0) as usize, (y1 - y0).max(0) as usize, [0; C]);
        out.paste_from(self, x0, y0);
        out
    }

    /// Copies the overlap of `source` when this image's origin sits at `(left, top)` of it.
    pub fn paste_from(&mut self, source: &Self, left: i64, top: i64) {
        let x0 = left.max(0);
        let x1 = (left + self.width as i64).min(source.width as i64);
        let y0 = top.max(0);
        let y1 = (top + self.height as i64).min(source.height as i64);
        if x1 <= x0 {
            return;
        }
        for y in y0..y1 {
            let from = &source.row(y as usize)[x0 as usize * C..x1 as usize * C];
            let at = (x0 - left) as usize * C;
            self.row_mut((y - top) as usize)[at..at + from.len()].copy_from_slice(from);
        }
    }

    /// Pillow's `Image.resize` over the whole image.
    pub fn resize(&self, width: usize, height: usize, filter: Filter) -> Self {
        if (width, height) == (self.width, self.height) {
            return self.clone();
        }
        let across = (width != self.width).then(|| Kernel::new(self.width, width, filter));
        let down = (height != self.height).then(|| Kernel::new(self.height, height, filter));
        // Only the rows the vertical pass reads are resampled, as Pillow does.
        let (first, last) = down.as_ref().map_or((0, self.height), Kernel::extent);
        let pass = across.map(|kernel| {
            let mut out = Self::new(width, last - first, [0; C]);
            for y in first..last {
                let source = self.row(y);
                for (x, target) in out.row_mut(y - first).as_chunks_mut::<C>().0.iter_mut().enumerate() {
                    let (start, weights) = kernel.at(x);
                    let mut sums = [1i32 << (PRECISION - 1); C];
                    for (pixel, &weight) in source[start * C..].as_chunks::<C>().0.iter().zip(weights) {
                        for (sum, &value) in sums.iter_mut().zip(pixel) {
                            *sum += value as i32 * weight;
                        }
                    }
                    for (slot, sum) in target.iter_mut().zip(sums) {
                        *slot = (sum >> PRECISION).clamp(0, 255) as u8;
                    }
                }
            }
            out
        });
        let Some(kernel) = down else {
            return pass.expect("one axis changes size");
        };
        let (source, offset) = match &pass {
            Some(image) => (image, first),
            None => (self, 0),
        };
        let mut out = Self::new(width, height, [0; C]);
        let mut sums = vec![0i32; width * C];
        for y in 0..height {
            let (start, weights) = kernel.at(y);
            sums.fill(1 << (PRECISION - 1));
            for (step, &weight) in weights.iter().enumerate() {
                for (sum, &value) in sums.iter_mut().zip(source.row(start + step - offset)) {
                    *sum += value as i32 * weight;
                }
            }
            for (slot, sum) in out.row_mut(y).iter_mut().zip(&sums) {
                *slot = (sum >> PRECISION).clamp(0, 255) as u8;
            }
        }
        out
    }
}

impl Rgb {
    /// Pillow's `convert("L")`.
    pub fn to_gray(&self) -> Gray {
        let data = self
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8)
            .collect();
        Gray { width: self.width, height: self.height, data }
    }
}

impl Gray {
    /// Pillow's `MedianFilter(3)`, with edge pixels repeated outside the image.
    pub fn median3(&self) -> Gray {
        let (w, h) = (self.width, self.height);
        let mut out = Gray::new(w, h, [0]);
        if w == 0 || h == 0 {
            return out;
        }
        let pad = |y: usize| {
            let row = self.row(y);
            let mut wide = Vec::with_capacity(w + 2);
            wide.push(row[0]);
            wide.extend_from_slice(row);
            wide.push(row[w - 1]);
            wide
        };
        let mut rows = [pad(0), pad(0), pad(1.min(h - 1))];
        let (mut low, mut mid, mut high) = (vec![0u8; w + 2], vec![0u8; w + 2], vec![0u8; w + 2]);
        for y in 0..h {
            if y > 0 {
                rows.rotate_left(1);
                rows[2] = pad((y + 1).min(h - 1));
            }
            let [a, b, c] = &rows;
            // Sort each column of three, then take the median of (max of lows, median of mids, min of highs).
            for x in 0..w + 2 {
                let (p, q) = (a[x].min(b[x]), a[x].max(b[x]));
                let (m, n) = (q.min(c[x]), q.max(c[x]));
                low[x] = p.min(m);
                mid[x] = p.max(m);
                high[x] = n;
            }
            let target = out.row_mut(y);
            for x in 0..w {
                let lows = low[x].max(low[x + 1]).max(low[x + 2]);
                let highs = high[x].min(high[x + 1]).min(high[x + 2]);
                let mids = median_of(mid[x], mid[x + 1], mid[x + 2]);
                target[x] = median_of(lows, mids, highs);
            }
        }
        out
    }

    pub fn transposed(&self) -> Gray {
        let mut out = Gray::new(self.height, self.width, [0]);
        const BLOCK: usize = 32;
        for y0 in (0..self.height).step_by(BLOCK) {
            for x0 in (0..self.width).step_by(BLOCK) {
                for y in y0..(y0 + BLOCK).min(self.height) {
                    for x in x0..(x0 + BLOCK).min(self.width) {
                        out.data[x * self.height + y] = self.data[y * self.width + x];
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn median_of(a: u8, b: u8, c: u8) -> u8 {
    a.min(b).max(a.max(b).min(c))
}

/// Pillow's resampling filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                return 1.0;
            }
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
        match self {
            Filter::Bilinear => (1.0 - x.abs()).max(0.0),
            Filter::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

const PRECISION: u32 = 32 - 8 - 2;

/// The fixed-point weights of one resampling axis.
struct Kernel {
    size: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

impl Kernel {
    fn new(from: usize, to: usize, filter: Filter) -> Self {
        let scale = from as f64 / to as f64;
        let stretch = scale.max(1.0);
        let support = filter.support() * stretch;
        let size = support.ceil() as usize * 2 + 1;
        let inverse = 1.0 / stretch;
        let mut bounds = Vec::with_capacity(to);
        let mut weights = vec![0i32; to * size];
        let mut raw = Vec::with_capacity(size);
        for index in 0..to {
            let centre = (index as f64 + 0.5) * scale;
            let start = ((centre - support + 0.5) as i64).max(0) as usize;
            let end = ((centre + support + 0.5) as i64).min(from as i64) as usize;
            raw.clear();
            raw.extend((start..end).map(|x| filter.weight((x as f64 - centre + 0.5) * inverse)));
            let total: f64 = raw.iter().sum();
            for (slot, &value) in weights[index * size..].iter_mut().zip(&raw) {
                let value = if total != 0.0 { value / total } else { value };
                let fixed = value * (1i64 << PRECISION) as f64;
                *slot = (if value < 0.0 { fixed - 0.5 } else { fixed + 0.5 }) as i32;
            }
            bounds.push((start, end - start));
        }
        Self { size, bounds, weights }
    }

    fn at(&self, index: usize) -> (usize, &[i32]) {
        let (start, count) = self.bounds[index];
        (start, &self.weights[index * self.size..index * self.size + count])
    }

    fn extent(&self) -> (usize, usize) {
        let (last, count) = self.bounds[self.bounds.len() - 1];
        (self.bounds[0].0, last + count)
    }
}
