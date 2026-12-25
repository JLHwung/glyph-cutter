//! Source-class probabilities from an ONNX character classifier.
//!
//! One crop is one written character. It is converted to grey, padded to a square with white, resized to
//! the side the model takes, and normalised with the ImageNet statistics averaged over the channels.

use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::onnx::{Device, Model, Sessions};
use crate::pool::cores;
use crate::raster::{Filter, Gray, Rgb};

const SIZE: usize = 96;
const MEAN: f32 = 0.449;
const STD: f32 = 0.226;
/// Crops given to one run of a model whose batch size is free, by one session and by each of several. The
/// first is the Python package's number, which decides when a crop is left by itself.
const CHUNK: usize = 32;
const SHARED_CHUNK: usize = 8;
/// Crops in every run on a GPU, which prepares itself anew for each batch size it meets.
const GPU_CHUNK: usize = 64;
/// The most sessions that read crops side by side. Each takes about 130 MB.
const SESSIONS: usize = 4;

/// What gives crops their class probabilities.
pub trait Classify {
    fn classes(&self) -> &[String];
    /// One row of class probabilities for each crop.
    ///
    /// A row does not depend on the other crops, so a caller may ask for some now and others later.
    fn probabilities(&mut self, crops: &[Rgb]) -> Result<Vec<Vec<f64>>>;

    /// The row of a crop the Python package gives the model by itself, which changes its last bits.
    fn probabilities_alone(&mut self, crop: &Rgb) -> Result<Vec<f64>> {
        Ok(self.probabilities(std::slice::from_ref(crop))?.remove(0))
    }

    /// Whether the Python package would give the model the last of `count` crops by itself.
    fn last_is_alone(&self, _count: usize) -> bool {
        false
    }
}

/// The class order of a `classes.json`, which is a list or an object with a `classes` key.
pub fn read_classes(path: &Path) -> Result<Vec<String>> {
    let name = path.display();
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {name}"))?;
    let document: Value = serde_json::from_str(&text).with_context(|| format!("{name}"))?;
    let list = document.get("classes").unwrap_or(&document).as_array();
    let classes: Option<Vec<String>> =
        list.and_then(|list| list.iter().map(|class| class.as_str().map(str::to_owned)).collect());
    let Some(classes) = classes.filter(|classes| !classes.is_empty()) else {
        bail!("{name}: expected a list of class names, or an object with a 'classes' list");
    };
    if classes.iter().collect::<std::collections::HashSet<_>>().len() != classes.len() {
        bail!("{name}: the class list repeats a name");
    }
    Ok(classes)
}

/// A crop as the grey `size` x `size` square the model takes.
pub fn preprocess(crop: &Rgb, size: usize) -> Gray {
    let side = crop.width.max(crop.height);
    let mut canvas = Gray::new(side, side, [255]);
    let centred = |length: usize| -(((side - length) / 2) as i64);
    canvas.paste_from(&crop.to_gray(), centred(crop.width), centred(crop.height));
    canvas.resize(size, size, Filter::Bilinear)
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let highest = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let raised: Vec<f64> = logits.iter().map(|&v| (v as f64 - highest).exp()).collect();
    let total = crate::num::sum_f64(&raised);
    raised.into_iter().map(|v| v / total).collect()
}

/// Divides `count` crops into even runs of at most `most`, enough to give every session as many. A run holds
/// at least two crops, unless there is only one.
fn split(count: usize, most: usize, sessions: usize) -> Vec<Range<usize>> {
    let runs = count.div_ceil(most).next_multiple_of(sessions).min(count / 2).max(count.min(1));
    (0..runs).map(|at| count * at / runs..count * (at + 1) / runs).collect()
}

/// A classifier over an exported ONNX model and its class list.
pub struct Classifier {
    models: Sessions,
    classes: Vec<String>,
    size: usize,
    batch: usize,
    /// The model takes any number of crops at once.
    free: bool,
}

impl Classifier {
    /// Loads a model whose `classes.json` lies beside it or in the directory above.
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let near = path.ancestors().skip(1).take(2).map(|folder| folder.join("classes.json"));
        let Some(list) = near.into_iter().find(|list| list.is_file()) else {
            bail!("no classes.json beside {} or its parent", path.display());
        };
        let classes = read_classes(&list)?;
        // One session makes poor use of many cores, and the model's output is the same however they are
        // divided.
        let sessions = (cores() / 2).clamp(1, SESSIONS);
        let models = Sessions::load(
            path,
            device,
            sessions,
            Some((cores() / sessions).max(1)),
            [GPU_CHUNK, 3, SIZE, SIZE],
        )?;
        let model = models.first();
        let side = |index: usize| model.input_shape.get(index).copied().flatten().filter(|&side| side > 0);
        let size = side(2).filter(|_| model.input_shape.len() == 4).unwrap_or(SIZE);
        let free = side(0).is_none();
        let batch = side(0).unwrap_or(match models.count() {
            _ if model.on_gpu() => GPU_CHUNK,
            1 => CHUNK,
            _ => SHARED_CHUNK,
        });
        Ok(Self { models, classes, size, batch, free })
    }

    pub fn providers(&self) -> &[&'static str] {
        &self.models.first().providers
    }
}

impl Classify for Classifier {
    fn classes(&self) -> &[String] {
        &self.classes
    }

    fn probabilities(&mut self, crops: &[Rgb]) -> Result<Vec<Vec<f64>>> {
        if self.free && crops.len() == 1 {
            // Beside another crop, a crop's row is what it is in any larger batch.
            let mut rows = self.read(&[&crops[0], &crops[0]])?;
            rows.truncate(1);
            return Ok(rows);
        }
        self.read(&crops.iter().collect::<Vec<_>>())
    }

    fn probabilities_alone(&mut self, crop: &Rgb) -> Result<Vec<f64>> {
        Ok(self.read(&[crop])?.remove(0))
    }

    fn last_is_alone(&self, count: usize) -> bool {
        self.free && count % CHUNK == 1
    }
}

impl Classifier {
    fn read(&mut self, crops: &[&Rgb]) -> Result<Vec<Vec<f64>>> {
        if let Some(crop) = crops.iter().find(|crop| crop.width < 1 || crop.height < 1) {
            bail!("crop must have a positive size, got {}x{}", crop.width, crop.height);
        }
        // One crop is read by itself: padding it would make it part of a larger batch.
        if self.free && crops.len() > 1 && self.models.first().on_gpu() {
            return self.read_on_gpu(crops);
        }
        let Self { models, classes, size, batch, free } = self;
        let (classes, size) = (classes.len(), *size);
        let chunks: Vec<&[&Rgb]> = if *free {
            split(crops.len(), *batch, models.count()).into_iter().map(|range| &crops[range]).collect()
        } else {
            crops.chunks(*batch).collect()
        };
        let rows = models.share(chunks.len(), |model, at| {
            let chunk = chunks[at];
            let plane = size * size;
            let mut input = vec![0.0; chunk.len() * 3 * plane];
            for (crop, planes) in chunk.iter().zip(input.chunks_exact_mut(3 * plane)) {
                normalise(crop, size, planes);
            }
            rows_of(model, chunk.len(), chunk.len(), size, classes, &input)
        })?;
        Ok(rows.into_iter().flatten().collect())
    }

    /// As `read`, in batches of one size. Every core prepares crops while the GPU reads those before them.
    fn read_on_gpu(&mut self, crops: &[&Rgb]) -> Result<Vec<Vec<f64>>> {
        let Self { models, classes, size, batch, .. } = self;
        let (classes, size, batch) = (classes.len(), *size, *batch);
        let model = models.first_mut();
        std::thread::scope(|scope| {
            let (sender, ready) = std::sync::mpsc::sync_channel(2);
            scope.spawn(move || {
                let planes = 3 * size * size;
                for chunk in crops.chunks(batch) {
                    let mut input = vec![0.0; batch * planes];
                    let share = chunk.len().div_ceil(cores());
                    std::thread::scope(|scope| {
                        for (crops, input) in chunk.chunks(share).zip(input.chunks_mut(share * planes)) {
                            scope.spawn(move || {
                                for (crop, planes) in crops.iter().zip(input.chunks_exact_mut(planes)) {
                                    normalise(crop, size, planes);
                                }
                            });
                        }
                    });
                    // The reader stops listening when a run fails.
                    if sender.send((chunk.len(), input)).is_err() {
                        return;
                    }
                }
            });
            let mut rows = Vec::with_capacity(crops.len());
            for (count, input) in ready {
                rows.extend(rows_of(model, count, batch, size, classes, &input)?);
            }
            Ok(rows)
        })
    }
}

/// Writes a crop as the three equal planes the model takes.
fn normalise(crop: &Rgb, size: usize, planes: &mut [f32]) {
    let grey = preprocess(crop, size);
    let (first, others) = planes.split_at_mut(size * size);
    for (slot, &value) in first.iter_mut().zip(&grey.data) {
        *slot = (value as f32 / 255.0 - MEAN) / STD;
    }
    others.chunks_exact_mut(size * size).for_each(|plane| plane.copy_from_slice(first));
}

/// The probabilities of the first `count` crops of a batch.
fn rows_of(
    model: &mut Model,
    count: usize,
    batch: usize,
    size: usize,
    classes: usize,
    input: &[f32],
) -> Result<Vec<Vec<f64>>> {
    let outputs = model.run([batch, 3, size, size], input)?;
    let probs = outputs.iter().find(|output| output.name == "probs");
    let logits = outputs.iter().find(|output| output.name.contains("logit"));
    let Some(values) = probs.or(logits).or(outputs.first()) else {
        bail!("{}: the model returns nothing", model.path.display());
    };
    let width = values.data.len() / batch;
    if width != classes {
        bail!("{}: the model returns {width} classes and classes.json names {classes}", model.path.display());
    }
    let rows = values.data.chunks_exact(width).take(count).map(|row| match probs {
        Some(_) => row.iter().map(|&v| v as f64).collect(),
        None => softmax(row),
    });
    Ok(rows.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crop_is_centred_on_white() {
        let grey = preprocess(&Rgb::new(10, 40, [0, 0, 0]), 40);
        assert_eq!(grey.pixel(0, 20), [255]);
        assert_eq!(grey.pixel(20, 20), [0]);
        assert_eq!(grey.pixel(14, 0), [255]);
        assert_eq!(grey.pixel(15, 0), [0]);
    }

    #[test]
    fn softmax_sums_to_one() {
        let values = softmax(&[1.0, 2.0, 1000.0]);
        assert_eq!(values.iter().sum::<f64>(), 1.0);
        assert_eq!(values[2], 1.0);
    }

    #[test]
    fn no_crop_is_left_by_itself() {
        for (most, sessions) in [(8, 4), (8, 2), (32, 1)] {
            assert!(split(0, most, sessions).is_empty());
            assert_eq!(split(1, most, sessions), vec![Range { start: 0, end: 1 }]);
            for count in 2..200 {
                let runs = split(count, most, sessions);
                assert!(runs.iter().all(|run| (2..=most).contains(&run.len())), "{count}: {runs:?}");
                assert_eq!(runs.into_iter().flatten().collect::<Vec<_>>(), (0..count).collect::<Vec<_>>());
            }
        }
    }
}
