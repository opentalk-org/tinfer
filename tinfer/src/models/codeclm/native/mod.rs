//! The codec language model on the native CUDA runtime: a transformer over rows of delayed
//! codec codes, with its keys and values in a paged pool, and the codec's decoder.

mod body;
mod cache;
mod codec;
mod ops;

#[cfg(test)]
mod tests;

use std::path::Path;

use crate::Result;
use crate::gpu::{Context, Tensor, Weights};

pub use body::{RowInput, forward};
pub use cache::{PAGE, Pool, TABLE_PAGES};
pub use codec::{Codec, HOP};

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

pub struct Layer {
    /// The query, key and value projections stacked, `[32 + 8 + 8 heads × 128, 2560]`.
    pub projection: Tensor,
    pub output: Tensor,
    /// The MLP's gate and up projections stacked.
    pub wide: Tensor,
    pub down: Tensor,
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
    pub fn load(context: Context, path: &Path) -> Result<Self> {
        let weights = Weights::load(context, path)?;
        let layers = (0..LAYERS)
            .map(|index| {
                let name = |part: &str| format!("layers.{index}.{part}");
                Ok(Layer {
                    projection: weights.wide_matrix(&name("qkv"))?,
                    output: weights.wide_matrix(&name("o"))?,
                    wide: weights.wide_matrix(&name("gu"))?,
                    down: weights.wide_matrix(&name("down"))?,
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
