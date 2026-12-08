//! A minimal CUDA runtime for native model implementations: one context and stream, weights
//! and a stack arena in device memory, the kernels compiled from `kernels/cuda/`, and cuBLASLt for
//! matrix products. Layers are plain functions over `Gpu`; a dry run sizes the arena.

mod blas;
mod device;
mod graph;
mod host;
mod kernels;
mod memory;
pub mod ops;
mod profile;
mod rows;
mod weights;

pub use blas::{Operand, Product};
pub use device::{Context, Gpu};
pub use graph::Graph;
pub use host::{Event, Pinned};
pub use memory::{Buffer, DType, Tensor};
#[cfg(test)]
pub use rows::RowRanges;
pub use rows::{RowPool, RowTable, Rows};
pub use weights::Weights;

use crate::{Error, Result};

fn driver<T>(value: std::result::Result<T, cudarc::driver::DriverError>) -> Result<T> {
    value.map_err(|error| Error::Inference(format!("CUDA: {error:?}")))
}
