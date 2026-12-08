use cudarc::driver::{result, sys};

use super::{Context, driver};
use crate::Result;

/// Arena allocations are aligned for vectorized loads and cuBLASLt operands.
const ALIGNMENT: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DType {
    F16,
    /// bfloat16: fp32's range at half the size, as large language models store their weights.
    BF16,
    F32,
    /// Weights quantized to 8 bits, scaled by a vector stored beside them.
    I8,
    I32,
    U64,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::BF16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::U64 => 8,
        }
    }
}

/// An owned device allocation, freed on drop in its own context, on whichever thread drops it.
pub struct Buffer {
    pub ptr: sys::CUdeviceptr,
    pub bytes: usize,
    context: Context,
}

impl Buffer {
    pub fn new(context: Context, bytes: usize) -> Result<Self> {
        context.bind()?;
        let ptr = driver(unsafe { result::malloc_sync(bytes.max(1)) })?;
        Ok(Self { ptr, bytes, context })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        unsafe { result::free_sync(self.ptr) }.expect("free device memory");
    }
}

/// A batch of row-major matrices in device memory: item `b`, row `r`, column `c` lives at
/// element `(b * (rows + 2 * halo) + halo + r) * cols + c`. Activations are `[time, channels]`
/// per item; the zeroed halo rows are a convolution's padding, so a tap is a pointer offset.
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub ptr: sys::CUdeviceptr,
    pub dtype: DType,
    pub batch: usize,
    pub rows: usize,
    pub cols: usize,
    pub halo: usize,
}

impl Tensor {
    pub fn padded_rows(&self) -> usize {
        self.rows + 2 * self.halo
    }

    /// Elements from one item to the next.
    pub fn item_stride(&self) -> usize {
        self.padded_rows() * self.cols
    }

    pub fn elements(&self) -> usize {
        self.batch * self.item_stride()
    }

    pub fn bytes(&self) -> usize {
        self.elements() * self.dtype.size()
    }

    /// Address of row `row` of item 0; `row` may reach into the halo, down to `-halo`.
    pub fn row(&self, row: isize) -> sys::CUdeviceptr {
        let offset = (self.halo as isize + row) * self.cols as isize * self.dtype.size() as isize;
        self.ptr.wrapping_add_signed(offset as i64)
    }

    /// The same storage seen as one item: valid only without halo, where items are contiguous.
    pub fn flat(&self) -> Self {
        assert_eq!(self.halo, 0, "only unpadded tensors flatten");
        Self { batch: 1, rows: self.batch * self.rows, ..*self }
    }
}

/// A stack allocator over one reservation. Layers allocate their outputs and temporaries,
/// then release back to a mark, so peak memory is the deepest point of one forward pass.
/// In planning mode it only measures that peak.
pub struct Arena {
    buffer: Option<Buffer>,
    top: usize,
    peak: usize,
}

#[derive(Clone, Copy)]
pub struct Mark(usize);

impl Arena {
    pub fn planning() -> Self {
        Self { buffer: None, top: 0, peak: 0 }
    }

    pub fn reserve(context: Context, bytes: usize) -> Result<Self> {
        Ok(Self { buffer: Some(Buffer::new(context, bytes)?), top: 0, peak: 0 })
    }

    pub fn is_planning(&self) -> bool {
        self.buffer.is_none()
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    /// Bytes reserved; zero while planning.
    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.buffer.as_ref().map_or(0, |buffer| buffer.bytes)
    }

    pub fn alloc(&mut self, dtype: DType, batch: usize, rows: usize, cols: usize, halo: usize) -> Tensor {
        let base = self.buffer.as_ref().map_or(0, |buffer| buffer.ptr);
        let mut tensor = Tensor { ptr: 0, dtype, batch, rows, cols, halo };
        let start = self.top.next_multiple_of(ALIGNMENT);
        self.top = start + tensor.bytes();
        self.peak = self.peak.max(self.top);
        if let Some(buffer) = &self.buffer {
            assert!(self.top <= buffer.bytes, "arena exhausted: {} of {} bytes", self.top, buffer.bytes);
        }
        tensor.ptr = base + start as u64;
        tensor
    }

    pub fn mark(&self) -> Mark {
        Mark(self.top)
    }

    pub fn release(&mut self, mark: Mark) {
        assert!(mark.0 <= self.top, "arena released above its top");
        self.top = mark.0;
    }
}
