//! ONNX Runtime sessions.

use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::{TensorRef, ValueType};

use crate::pool::share;

/// Where a model runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// CUDA when this build and the machine have it, or the CPU.
    #[default]
    Auto,
    Cpu,
    /// As `Auto`: without CUDA the CPU is used, and the run says so.
    Cuda,
}

/// A float32 tensor.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A loaded model with one image input.
pub struct Model {
    pub path: PathBuf,
    session: Session,
    /// The input's shape; a dimension that may vary is `None`.
    pub input_shape: Vec<Option<usize>>,
    pub providers: Vec<&'static str>,
}

fn environment() -> Result<&'static Environment> {
    static ENVIRONMENT: std::sync::OnceLock<Result<Environment, String>> = std::sync::OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| ort::init().with_name("glyph-cutter").build().map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow!("starting ONNX Runtime: {error}"))
}

impl Model {
    /// Loads a model onto `threads` threads, or as many as ONNX Runtime chooses.
    pub fn load(path: &Path, device: Device, threads: Option<usize>) -> Result<Self> {
        let mut providers = vec!["CPUExecutionProvider"];
        let builder = Session::builder(environment()?)?;
        let builder = builder
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|error| anyhow!("{error}"))?;
        // Without this, ort runs every model on CoreML on a Mac.
        let mut builder =
            builder.with_auto_device(AutoDevicePolicy::PreferCPU).map_err(|error| anyhow!("{error}"))?;
        if let Some(threads) = threads {
            builder = builder.with_intra_threads(threads).map_err(|error| anyhow!("{error}"))?;
        }
        if on_gpu(device) && cuda(&mut builder) {
            providers.insert(0, "CUDAExecutionProvider");
        }
        let session =
            builder.commit_from_file(path).with_context(|| format!("loading {}", path.display()))?;
        let input = session.inputs().first().ok_or_else(|| anyhow!("{}: no input", path.display()))?;
        let input_shape = match input.dtype() {
            ValueType::Tensor { shape, .. } => shape.iter().map(|&side| usize::try_from(side).ok()).collect(),
            _ => Vec::new(),
        };
        Ok(Self { path: path.to_owned(), session, input_shape, providers })
    }

    /// Every output of the model for one input batch.
    pub fn run(&mut self, shape: [usize; 4], data: &[f32]) -> Result<Vec<Tensor>> {
        let input = TensorRef::from_array_view((shape, data))?;
        let outputs = self
            .session
            .run(ort::inputs![input])
            .with_context(|| format!("running {}", self.path.display()))?;
        outputs
            .iter()
            .map(|(name, value)| {
                let (shape, data) = value.try_extract_tensor::<f32>()?;
                let shape = shape.iter().map(|&side| side as usize).collect();
                Ok(Tensor { name: name.to_lowercase(), shape, data: data.to_vec() })
            })
            .collect()
    }
}

/// One model loaded several times, so that several batches run at once. `ort` holds that a session is not
/// safe to share between threads.
pub struct Sessions {
    models: Vec<Model>,
    /// The sessions after the first, while they load.
    others: Option<JoinHandle<Result<Vec<Model>>>>,
    count: usize,
}

impl Sessions {
    /// Loads a model `count` times with `threads` threads each, or once where it runs on a GPU.
    ///
    /// Only the first session is waited for. ONNX Runtime loads one at a time, and the others have the
    /// time the first page takes to be read and searched.
    pub fn load(path: &Path, device: Device, count: usize, threads: Option<usize>) -> Result<Self> {
        let (count, threads) = if on_gpu(device) { (1, None) } else { (count, threads) };
        let models = vec![Model::load(path, device, threads)?];
        let others = (count > 1).then(|| {
            let path = path.to_owned();
            std::thread::spawn(move || (1..count).map(|_| Model::load(&path, device, threads)).collect())
        });
        Ok(Self { models, others, count })
    }

    pub fn first(&self) -> &Model {
        &self.models[0]
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// The results of `work` for `0..count`, in order, each worked out with a session of its own.
    pub fn share<T: Send>(
        &mut self,
        count: usize,
        work: impl Fn(&mut Model, usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        if count > 1
            && let Some(others) = self.others.take()
        {
            let others = others.join().map_err(|_| anyhow!("loading a model failed"))?;
            self.models.extend(others?);
        }
        share(&mut self.models, count, work).into_iter().collect()
    }
}

impl Drop for Sessions {
    /// Waits for sessions still loading: the program must not end under ONNX Runtime.
    fn drop(&mut self) {
        if let Some(others) = self.others.take() {
            others.join().ok();
        }
    }
}

/// Whether models may run on a GPU here.
#[cfg(feature = "cuda")]
fn on_gpu(device: Device) -> bool {
    use ort::ep::{CUDA, ExecutionProvider};
    device != Device::Cpu && CUDA::is_available().unwrap_or(false)
}

#[cfg(not(feature = "cuda"))]
fn on_gpu(_device: Device) -> bool {
    false
}

#[cfg(feature = "cuda")]
fn cuda(builder: &mut ort::session::builder::SessionBuilder) -> bool {
    use ort::ep::{CUDA, ExecutionProvider};
    CUDA::default().build().error_on_failure().register(builder).is_ok()
}

#[cfg(not(feature = "cuda"))]
fn cuda(_builder: &mut ort::session::builder::SessionBuilder) -> bool {
    false
}
