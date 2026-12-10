//! The codec language model on the native CUDA runtime: a transformer over rows of delayed
//! codec codes, with its keys and values in a paged pool, and the codec's decoder.

mod adapt;
mod adapters;
mod body;
mod cache;
mod codec;
mod ops;
mod pointer;
mod state;
mod steps;
mod w8;

#[cfg(test)]
mod adapt_tests;
#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests;

use std::path::Path;

use crate::Result;
use crate::gpu::{Context, Tensor, Weights};

pub use adapt::{MATRICES, positions};
pub use adapters::{Adapters, check};
pub use body::{ROW_STEP, RowInput, forward};
pub use cache::{PAGE, Pool, TABLE_PAGES};
pub use codec::{Codec, HOP};
pub use w8::W8_TILE;
pub use pointer::{POINTER, PointerHead};
pub use state::{FillRow, Slot, State};
pub use steps::{FILL_BUCKETS, Steps};

pub const LAYERS: usize = 36;
pub const HIDDEN: usize = 2560;
pub const QUERY_HEADS: usize = 32;
pub const KEY_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const CODEBOOKS: usize = 8;
/// Codes of one codebook: 1024 audio codes, then the delay pattern's begin and end codes.
pub const CODEBOOK_SIZE: usize = 1026;
pub const BEGIN_CODE: i32 = 1024;
pub const END_CODE: i32 = 1025;

/// A matrix of 8-bit weights `[in, out]` with the fp32 scale of each output.
pub struct Quantized {
    pub weight: Tensor,
    pub scale: Tensor,
}

impl Quantized {
    fn load(weights: &Weights, name: &str) -> Result<Self> {
        let quantized = Self { weight: weights.byte_matrix(name)?, scale: weights.vector(&format!("{name}.scale"))? };
        assert_eq!(quantized.weight.cols, quantized.scale.cols, "{name} has a scale per output");
        Ok(quantized)
    }
}

pub struct Layer {
    /// The query, key and value projections stacked, `[32 + 8 + 8 heads × 128, 2560]`.
    pub projection: Quantized,
    pub output: Quantized,
    /// The MLP's gate and up projections stacked.
    pub wide: Quantized,
    pub down: Quantized,
    pub input_scale: Tensor,
    pub mlp_scale: Tensor,
    pub query_scale: Tensor,
    pub key_scale: Tensor,
}

pub struct Network {
    pub text: Tensor,
    pub audio: Tensor,
    /// The audio embedding in fp32, as the output head.
    pub head: Tensor,
    pub scale: Tensor,
    pub layers: Vec<Layer>,
    /// The rotary embedding's 64 angular frequencies.
    pub frequencies: Tensor,
    pub codec: Codec,
    // Dropped last: every tensor above points into it.
    _weights: Weights,
}

impl Network {
    /// The inputs and outputs of a layer's four matrices, in the order an adapter adds to them.
    pub fn shapes(&self) -> [(usize, usize); MATRICES] {
        let layer = &self.layers[0];
        [&layer.projection, &layer.output, &layer.wide, &layer.down].map(|matrix| (matrix.weight.rows, matrix.weight.cols))
    }

    pub fn load(context: Context, path: &Path) -> Result<Self> {
        let weights = Weights::load(context, path)?;
        let layers = (0..LAYERS)
            .map(|index| {
                let name = |part: &str| format!("layers.{index}.{part}");
                Ok(Layer {
                    projection: Quantized::load(&weights, &name("qkv"))?,
                    output: Quantized::load(&weights, &name("o"))?,
                    wide: Quantized::load(&weights, &name("gu"))?,
                    down: Quantized::load(&weights, &name("down"))?,
                    input_scale: weights.vector(&name("ln1"))?,
                    mlp_scale: weights.vector(&name("ln2"))?,
                    query_scale: weights.vector(&name("qn"))?,
                    key_scale: weights.vector(&name("kn"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            text: weights.wide_matrix("text_embedding")?,
            audio: weights.wide_matrix("audio_embedding")?,
            head: weights.full_matrix("audio_head")?,
            scale: weights.vector("norm")?,
            layers,
            frequencies: weights.vector("rotary_frequencies")?,
            codec: Codec::load(&weights)?,
            _weights: weights,
        })
    }
}
