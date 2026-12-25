//! Numeric helpers that reproduce the Python, `statistics` and NumPy rules the thresholds were tuned on.

/// Python's `round(x)`: halves go to the even neighbour.
pub fn round_even(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Python's `round(x, digits)`: correctly rounded in decimal.
pub fn round_digits(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// `statistics.median`. Panics on an empty slice, as Python raises.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    if sorted.len() % 2 == 1 { sorted[half] } else { (sorted[half - 1] + sorted[half]) / 2.0 }
}

/// A compensated mean, standing in for `statistics.mean` and `fmean`.
pub fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut lost, mut count) = (0.0f64, 0.0f64, 0usize);
    for value in values {
        let next = sum + value;
        lost += if sum.abs() >= value.abs() { (sum - next) + value } else { (value - next) + sum };
        sum = next;
        count += 1;
    }
    (sum + lost) / count as f64
}

/// `a * b + c`, fused where the reference OpenCV and NumPy builds fuse it: on ARM, and on x86 only when
/// the target has FMA3.
#[inline(always)]
pub fn madd_f32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

/// As [`madd_f32`], for float64.
#[inline(always)]
pub fn madd_f64(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

macro_rules! pairwise {
    ($name:ident, $float:ty) => {
        /// NumPy's pairwise summation.
        pub fn $name(values: &[$float]) -> $float {
            let n = values.len();
            if n < 8 {
                return values.iter().fold(0.0, |sum, value| sum + value);
            }
            if n <= 128 {
                let mut r = [0.0; 8];
                r.copy_from_slice(&values[..8]);
                let whole = n - n % 8;
                for chunk in values[8..whole].chunks_exact(8) {
                    for (slot, value) in r.iter_mut().zip(chunk) {
                        *slot += value;
                    }
                }
                let sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                return values[whole..].iter().fold(sum, |sum, value| sum + value);
            }
            let half = n / 2;
            let half = half - half % 8;
            $name(&values[..half]) + $name(&values[half..])
        }
    };
}
pairwise!(sum_f32, f32);
pairwise!(sum_f64, f64);

/// `np.std` of a float32 array.
pub fn std_f32(values: &[f32]) -> f32 {
    let n = values.len() as f32;
    let mean = sum_f32(values) / n;
    let squares: Vec<f32> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
    (sum_f32(&squares) / n).sqrt()
}

/// `np.std` of a float64 array.
pub fn std_f64(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = sum_f64(values) / n;
    let squares: Vec<f64> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
    (sum_f64(&squares) / n).sqrt()
}

/// The two order statistics a linear percentile lies between, and its position between them.
fn quantile_position(count: usize, percent: f64) -> (usize, usize, f64) {
    let position = (count - 1) as f64 * (percent / 100.0);
    let below = position.floor() as usize;
    (below, (below + 1).min(count - 1), position - position.floor())
}

fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    let step = b - a;
    if t >= 0.5 { b - step * (1.0 - t) } else { a + step * t }
}

/// `np.percentile(values, percent)` over a float32 array and one percentage: float32 arithmetic.
pub fn percentile_f32(values: &mut [f32], percent: f64) -> f32 {
    let (low, high, t) = quantile_position(values.len(), percent);
    let (_, &mut a, rest) = values.select_nth_unstable_by(low, f32::total_cmp);
    let b = if high > low { rest.iter().copied().fold(f32::INFINITY, f32::min) } else { a };
    let step = b - a;
    if t >= 0.5 { b - step * (1.0 - t) as f32 } else { a + step * t as f32 }
}

/// `np.percentile(values, percent)` over a float64 array.
pub fn percentile_f64(values: &[f64], percent: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (low, high, t) = quantile_position(sorted.len(), percent);
    lerp_f64(sorted[low], sorted[high], t)
}

/// A histogram of bytes, from which exact order statistics are read.
#[derive(Clone)]
pub struct Histogram {
    pub bins: [u32; 256],
    pub count: usize,
}

impl Default for Histogram {
    fn default() -> Self {
        Self { bins: [0; 256], count: 0 }
    }
}

impl Histogram {
    pub fn of(values: impl IntoIterator<Item = u8>) -> Self {
        let mut histogram = Self::default();
        for value in values {
            histogram.add(value);
        }
        histogram
    }

    #[inline]
    pub fn add(&mut self, value: u8) {
        self.bins[value as usize] += 1;
        self.count += 1;
    }

    /// The value at `rank` of the sorted bytes.
    pub fn at(&self, rank: usize) -> u8 {
        let mut seen = 0usize;
        for (value, &bin) in self.bins.iter().enumerate() {
            seen += bin as usize;
            if seen > rank {
                return value as u8;
            }
        }
        255
    }

    /// `np.percentile` with float64 interpolation.
    pub fn percentile(&self, percent: f64) -> f64 {
        let (low, high, t) = quantile_position(self.count, percent);
        lerp_f64(self.at(low) as f64, self.at(high) as f64, t)
    }

    /// `np.median`.
    pub fn median(&self) -> f64 {
        let half = self.count / 2;
        if self.count % 2 == 1 {
            self.at(half) as f64
        } else {
            (self.at(half - 1) as f64 + self.at(half) as f64) / 2.0
        }
    }
}

/// The first index of the smallest value, as `np.argmin`.
pub fn argmin<T: PartialOrd + Copy>(values: &[T]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value < values[best] {
            best = index;
        }
    }
    best
}

/// The first index of the largest value, as `np.argmax`.
pub fn argmax<T: PartialOrd + Copy>(values: &[T]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

/// The first item with the smallest key, as Python's `min(items, key=...)`.
pub fn min_by_key<T>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> f64) -> Option<T> {
    let mut best: Option<(f64, T)> = None;
    for item in items {
        let value = key(&item);
        if best.as_ref().is_none_or(|(held, _)| value < *held) {
            best = Some((value, item));
        }
    }
    best.map(|(_, item)| item)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_matches_python() {
        assert_eq!([0.5, 1.5, 2.5, -0.5, -1.5].map(round_even), [0, 2, 2, 0, -2]);
        assert_eq!(round_digits(2.675, 2), 2.67);
        assert_eq!(round_digits(0.1234565, 6), 0.123456);
    }

    #[test]
    fn percentiles_match_numpy() {
        let histogram = Histogram::of([10, 20, 30, 40, 50]);
        assert_eq!(histogram.percentile(85.0), 44.0);
        assert_eq!(histogram.median(), 30.0);
        assert_eq!(Histogram::of([1, 2]).median(), 1.5);
        assert_eq!(percentile_f32(&mut [5.0, 1.0, 3.0, 2.0, 4.0], 75.0), 4.0);
        assert_eq!(percentile_f64(&[1.0, 2.0], 75.0), 1.75);
    }

    #[test]
    fn ties_take_the_first_index() {
        assert_eq!(argmin(&[3, 1, 1]), 1);
        assert_eq!(argmax(&[3, 5, 5]), 1);
        assert_eq!(min_by_key([(1, 2.0), (2, 2.0)], |p| p.1), Some((1, 2.0)));
    }
}
