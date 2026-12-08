//! Layers as functions over `Gpu`: matrix products through cuBLASLt and the kernels in
//! `kernels/cuda/`, whose parameter structs are mirrored here with the identical C layout.

mod conv;
mod conv_mma;
mod elementwise;
mod linear;
mod lstm;
mod norm;
mod rows;
mod tokens;

pub use conv::{Conv, DepthwiseUpsample, TapTransposedConv};
pub use conv_mma::{ConvInput, ConvOutput, STATISTICS_ROWS, TransposedConv};
pub use elementwise::{axpby, cast, copy_columns, residual};
pub use linear::{Linear, StackedLinear};
pub use lstm::{Lstm, MAX_ITEMS};
pub use norm::{AdaIn, Statistics, statistics};
pub use rows::{gather_rows, scatter_rows};
pub use tokens::{LayerNorm, Lengths, add_row, attention, embedding, mean_rows, sigmoid_sum};

use super::Tensor;

const BLOCK: u32 = 256;

/// The kernels' `View`: a tensor without its type, which each kernel fixes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    ptr: u64,
    batch: i32,
    rows: i32,
    cols: i32,
    halo: i32,
}

impl From<&Tensor> for View {
    fn from(tensor: &Tensor) -> Self {
        Self { ptr: tensor.ptr, batch: tensor.batch as i32, rows: tensor.rows as i32, cols: tensor.cols as i32, halo: tensor.halo as i32 }
    }
}

impl View {
    /// An absent optional operand.
    pub const NONE: Self = Self { ptr: 0, batch: 0, rows: 0, cols: 0, halo: 0 };
}

/// An activation applied by the kernel that writes a value.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Activation {
    kind: i32,
    slope: f32,
    alpha: u64,
}

impl Activation {
    pub const NONE: Self = Self { kind: 0, slope: 0.0, alpha: 0 };

    pub fn leaky(slope: f32) -> Self {
        Self { kind: 1, slope, alpha: 0 }
    }

    /// GELU with the exact erf form.
    pub const GELU: Self = Self { kind: 3, slope: 0.0, alpha: 0 };
    /// GELU with the tanh approximation, `gelu_new` in Hugging Face models.
    pub const GELU_TANH: Self = Self { kind: 4, slope: 0.0, alpha: 0 };

    /// Snake, `x + sin²(αx) / α`, with one α per channel.
    pub fn snake(alpha: &Tensor) -> Self {
        Self { kind: 2, slope: 0.0, alpha: alpha.ptr }
    }
}

/// Blocks for one thread per element.
pub fn blocks(elements: usize) -> [u32; 3] {
    [elements.div_ceil(BLOCK as usize) as u32, 1, 1]
}

pub fn is_half(tensor: &Tensor) -> i32 {
    i32::from(tensor.dtype == super::DType::F16)
}
