//! Shared by the native tests, which compare stages with fp32 PyTorch activations dumped by
//! `tinfer-native-reference`. They need a CUDA GPU, so they run only when asked for:
//! `TINFER_NATIVE_WEIGHTS=… TINFER_NATIVE_REFERENCE=… cargo test --features cuda -- --ignored`.

use std::path::PathBuf;

use safetensors::SafeTensors;

use super::Network;
use super::TEXT;
use crate::gpu::{RowPool, Rows};
use crate::gpu::ops::{Activation, cast};
use crate::gpu::{Context, DType, Gpu, Tensor};

pub struct Reference {
    bytes: Vec<u8>,
}

impl Reference {
    pub fn load() -> Self {
        let path = PathBuf::from(std::env::var("TINFER_NATIVE_REFERENCE").expect("TINFER_NATIVE_REFERENCE names the reference dump"));
        Self { bytes: std::fs::read(path).expect("read reference dump") }
    }

    /// A tensor as f32 values, with its shape.
    pub fn get(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let file = SafeTensors::deserialize(&self.bytes).expect("parse reference dump");
        let view = file.tensor(name).unwrap_or_else(|_| panic!("reference lacks {name}"));
        let values = match view.dtype() {
            safetensors::Dtype::F32 => view.data().chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect(),
            safetensors::Dtype::BOOL => view.data().iter().map(|byte| f32::from(*byte)).collect(),
            safetensors::Dtype::I64 => {
                view.data().chunks_exact(8).map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()) as f32).collect()
            }
            other => panic!("{name} has type {other:?}"),
        };
        (values, view.shape().to_vec())
    }

    /// A `[B, C, T]` tensor transposed to `[B, T, C]`.
    pub fn channels_last(&self, name: &str) -> Vec<f32> {
        let (values, shape) = self.get(name);
        let (channels, rows) = (shape[1], shape[2]);
        (0..shape[0])
            .flat_map(|item| (0..rows).flat_map(move |row| (0..channels).map(move |channel| (item, row, channel))))
            .map(|(item, row, channel)| values[(item * channels + channel) * rows + row])
            .collect()
    }

    pub fn seed(&self, prefix: &str) -> u64 {
        let file = SafeTensors::deserialize(&self.bytes).expect("parse reference dump");
        let view = file.tensor(&format!("{prefix}.in.seed")).expect("reference seed");
        i64::from_le_bytes(view.data()[..8].try_into().unwrap()) as u64
    }
}

/// Relative L2 error of `actual` against `expected`.
fn error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "compared lengths differ");
    let difference = actual.iter().zip(expected).map(|(a, e)| (a - e) * (a - e)).sum::<f32>();
    let norm = expected.iter().map(|e| e * e).sum::<f32>();
    (difference / norm.max(f32::MIN_POSITIVE)).sqrt()
}

pub fn check(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    let error = error(actual, expected);
    let (worst, difference) = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs())
        .enumerate()
        .fold((0, 0.0f32), |best, item| if item.1 > best.1 { item } else { best });
    eprintln!("{name}: relative error {error:.2e}, worst at {worst}: {} vs {} (|Δ| {difference:.3e})", actual[worst], expected[worst]);
    assert!(error < tolerance, "{name} differs from the reference by {error:.2e}");
}

pub fn upload(gpu: &mut Gpu, batch: usize, rows: usize, cols: usize, data: &[f32], dtype: DType) -> Tensor {
    let tensor = gpu.alloc(DType::F32, batch, rows, cols, 0);
    gpu.upload(&tensor, data).unwrap();
    if dtype == DType::F32 {
        return tensor;
    }
    let operand = gpu.alloc(DType::F16, batch, rows, cols, 0);
    cast(gpu, &tensor, &operand, Activation::NONE).unwrap();
    operand
}

pub fn setup() -> (Reference, Network, Gpu) {
    let reference = Reference::load();
    let context = Context::primary(0).unwrap();
    let weights = PathBuf::from(std::env::var("TINFER_NATIVE_WEIGHTS").expect("TINFER_NATIVE_WEIGHTS names weights.safetensors"));
    let network = Network::load(context, &weights).unwrap();
    (reference, network, Gpu::new(context).unwrap())
}

/// Puts each frame of `[frames, 640]` duration and `[frames, 512]` text features in a pool row
/// of its own, and returns the rows with each frame's row index, as a window names them.
pub fn store_frames(pool: &RowPool, encoding: &[f32], text: &[f32]) -> (Rows, Vec<i32>) {
    let frames = text.len() / TEXT;
    assert!(pool.capacity(frames, 1) >= 1, "the pool holds the frames");
    let rows = pool.allocate(frames);
    let values = text.chunks(TEXT).zip(encoding.chunks(encoding.len() / frames)).flat_map(|(text, encoding)| text.iter().chain(encoding)).copied();
    pool.upload(&rows, &values.collect::<Vec<_>>()).unwrap();
    let indexes = (rows.start..rows.start + frames).map(|row| row as i32).collect();
    (rows, indexes)
}
