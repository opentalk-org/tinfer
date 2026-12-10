use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use cudarc::driver::result;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use super::memory::{Buffer, DType, Tensor};
use super::{Context, driver};
use crate::{Error, Result};

const ALIGNMENT: usize = 256;

/// A model's weights in one device allocation, looked up by their exported names.
pub struct Weights {
    _buffer: Buffer,
    tensors: HashMap<String, (Tensor, Vec<usize>)>,
}

fn invalid(message: String) -> Error {
    Error::Validation(format!("native weights: {message}"))
}

impl Weights {
    /// Lays every tensor out at an aligned offset in host memory and uploads it in one copy.
    pub fn load(context: Context, path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|error| invalid(format!("{}: {error}", path.display())))?;
        // SAFETY: the export is not modified while the model loads.
        let map = unsafe { Mmap::map(&file) }.map_err(|error| invalid(error.to_string()))?;
        let file = SafeTensors::deserialize(&map).map_err(|error| invalid(error.to_string()))?;
        let mut entries = file.tensors();
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        let mut offsets = Vec::with_capacity(entries.len());
        let mut size = 0;
        for (_, view) in &entries {
            offsets.push(size);
            size = (size + view.data().len()).next_multiple_of(ALIGNMENT);
        }
        let mut host = vec![0_u8; size];
        for ((_, view), offset) in entries.iter().zip(&offsets) {
            host[*offset..*offset + view.data().len()].copy_from_slice(view.data());
        }
        let buffer = Buffer::new(context, size)?;
        driver(unsafe { result::memcpy_htod_sync(buffer.ptr, &host) })?;
        // A pageable copy can return before its DMA lands, and the runtime's non-blocking
        // streams do not wait on the legacy stream it was issued on.
        driver(result::ctx::synchronize())?;
        let mut tensors = HashMap::with_capacity(entries.len());
        for ((name, view), offset) in entries.into_iter().zip(offsets) {
            let dtype = match view.dtype() {
                Dtype::F16 => DType::F16,
                Dtype::BF16 => DType::BF16,
                Dtype::F32 => DType::F32,
                Dtype::I8 => DType::I8,
                other => return Err(invalid(format!("{name} has unsupported type {other:?}"))),
            };
            let shape = view.shape().to_vec();
            let cols = *shape.last().unwrap_or(&1);
            let tensor =
                Tensor { ptr: buffer.ptr + offset as u64, dtype, batch: 1, rows: shape.iter().product::<usize>() / cols, cols, halo: 0 };
            tensors.insert(name, (tensor, shape));
        }
        Ok(Self { _buffer: buffer, tensors })
    }

    /// Device memory the weights take.
    pub fn bytes(&self) -> usize {
        self._buffer.bytes
    }

    fn entry(&self, name: &str, dtype: DType, dimensions: usize) -> Result<&(Tensor, Vec<usize>)> {
        let entry = self.tensors.get(name).ok_or_else(|| invalid(format!("{name} is missing")))?;
        if entry.0.dtype != dtype || entry.1.len() != dimensions {
            return Err(invalid(format!("{name} is {:?} {:?}, expected {dtype:?} with {dimensions} dimensions", entry.0.dtype, entry.1)));
        }
        Ok(entry)
    }

    /// A `[rows, cols]` matrix: a linear, LSTM or embedding weight.
    pub fn matrix(&self, name: &str) -> Result<Tensor> {
        Ok(self.entry(name, DType::F16, 2)?.0)
    }

    /// A `[rows, cols]` bf16 matrix.
    pub fn wide_matrix(&self, name: &str) -> Result<Tensor> {
        Ok(self.entry(name, DType::BF16, 2)?.0)
    }

    /// A `[rows, cols]` matrix of 8-bit weights; their scales are a vector of their own.
    pub fn byte_matrix(&self, name: &str) -> Result<Tensor> {
        Ok(self.entry(name, DType::I8, 2)?.0)
    }

    /// A `[rows, cols]` fp32 matrix, for products whose results need fp32's resolution.
    pub fn full_matrix(&self, name: &str) -> Result<Tensor> {
        Ok(self.entry(name, DType::F32, 2)?.0)
    }

    /// A convolution weight exported per tap, `[K, Cout, Cin]`: one matrix per batch item.
    pub fn taps(&self, name: &str) -> Result<Tensor> {
        let (tensor, shape) = self.entry(name, DType::F16, 3)?;
        Ok(Tensor { batch: shape[0], rows: shape[1], cols: shape[2], ..*tensor })
    }

    /// A transposed convolution weight `[Cin, Cout, K]` as the matrix `[Cin, Cout * K]`, with `K`.
    pub fn transposed_taps(&self, name: &str) -> Result<(Tensor, usize)> {
        let (tensor, shape) = self.entry(name, DType::F16, 3)?;
        Ok((Tensor { rows: shape[0], cols: shape[1] * shape[2], ..*tensor }, shape[2]))
    }

    /// An fp32 parameter of any shape, flattened: biases, norm scales, Snake alphas.
    pub fn vector(&self, name: &str) -> Result<Tensor> {
        let entry = self.tensors.get(name).ok_or_else(|| invalid(format!("{name} is missing")))?;
        if entry.0.dtype != DType::F32 {
            return Err(invalid(format!("{name} is {:?}, expected F32", entry.0.dtype)));
        }
        Ok(Tensor { rows: 1, cols: entry.1.iter().product(), ..entry.0 })
    }

    /// A one-element fp32 parameter read back to the host: a model constant such as a scale.
    pub fn scalar(&self, name: &str) -> Result<f32> {
        let tensor = self.vector(name)?;
        if tensor.cols != 1 {
            return Err(invalid(format!("{name} has {} elements, expected one", tensor.cols)));
        }
        let mut value = [0.0f32];
        driver(unsafe { result::memcpy_dtoh_sync(&mut value, tensor.ptr) })?;
        Ok(value[0])
    }
}
