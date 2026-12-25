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
    /// Loads a model, on the GPU where `device` allows it and a trial run succeeds there.
    ///
    /// On the CPU it has `threads` threads, or as many as ONNX Runtime chooses. `trial` is an input shape,
    /// which gives way to the sides the model fixes. ONNX Runtime finds out that cuDNN is missing, or the GPU's memory taken, only when
    /// it first runs a model; the shape that will be used most also prepares the GPU for it.
    pub fn load(path: &Path, device: Device, threads: Option<usize>, trial: [usize; 4]) -> Result<Self> {
        if on_gpu(device) {
            let tried = Self::open(path, true, None).and_then(|mut model| {
                let mut trial = trial;
                for (side, fixed) in trial.iter_mut().zip(&model.input_shape) {
                    *side = fixed.unwrap_or(*side);
                }
                model.run(trial, &vec![0.0; trial.iter().product()])?;
                Ok(model)
            });
            match tried {
                Ok(model) => return Ok(model),
                Err(error) => eprintln!("CUDA cannot run {}, using the CPU: {error:#}", path.display()),
            }
        }
        Self::open(path, false, threads)
    }

    fn open(path: &Path, gpu: bool, threads: Option<usize>) -> Result<Self> {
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
        if gpu {
            cuda(&mut builder)?;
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

    pub fn on_gpu(&self) -> bool {
        self.providers[0] == "CUDAExecutionProvider"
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
    pub fn load(
        path: &Path,
        device: Device,
        count: usize,
        threads: Option<usize>,
        trial: [usize; 4],
    ) -> Result<Self> {
        let first = Model::load(path, device, threads, trial)?;
        let count = if first.on_gpu() { 1 } else { count };
        let models = vec![first];
        let others = (count > 1).then(|| {
            let path = path.to_owned();
            std::thread::spawn(move || (1..count).map(|_| Model::open(&path, false, threads)).collect())
        });
        Ok(Self { models, others, count })
    }

    pub fn first(&self) -> &Model {
        &self.models[0]
    }

    pub fn first_mut(&mut self) -> &mut Model {
        &mut self.models[0]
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
fn cuda(builder: &mut ort::session::builder::SessionBuilder) -> Result<()> {
    use ort::ep::{CUDA, ExecutionProvider, cuda::ConvAlgorithmSearch};
    // ONNX Runtime's own choice times every algorithm for each new input shape, which takes seconds.
    let provider = CUDA::default().with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic);
    provider.register(builder).map_err(|error| anyhow!("{error}"))
}

#[cfg(not(feature = "cuda"))]
fn cuda(_builder: &mut ort::session::builder::SessionBuilder) -> Result<()> {
    Err(anyhow!("this build has no CUDA support"))
}
