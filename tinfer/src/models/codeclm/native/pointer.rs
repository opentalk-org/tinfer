//! The word pointer head on the device: from every row's hidden state after the middle
//! layer, a generated row's query and a text row's key. A step computes them beside its
//! rows, so the host reads 256 numbers a row and compares a few, whatever the load.

use std::path::Path;

use super::HIDDEN;
use super::ops::linear;
use crate::gpu::ops::blocks;
use crate::gpu::{Context, DType, Gpu, Tensor, Weights};
use crate::{Error, Result};

/// Numbers in a query or a key.
pub const POINTER: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    input: u64,
    weight: u64,
    bias: u64,
    output: u64,
    rows: i32,
    width: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GeluParams {
    values: u64,
    count: i32,
}

/// A weight with its bias: a norm's scale and shift, or a linear layer's matrix and bias.
struct Affine {
    weight: Tensor,
    bias: Tensor,
}

pub struct PointerHead {
    audio_norm: Affine,
    key_norm: Affine,
    query: [Affine; 2],
    key: Affine,
    // Dropped last: every tensor above points into it.
    _weights: Weights,
}

fn part(tensor: &Tensor, first: usize, rows: usize) -> Tensor {
    Tensor { ptr: tensor.row(first as isize), rows, ..*tensor }
}

fn layer_norm(gpu: &mut Gpu, input: &Tensor, norm: &Affine, output: &Tensor) -> Result<()> {
    let params =
        LayerNormParams { input: input.ptr, weight: norm.weight.ptr, bias: norm.bias.ptr, output: output.ptr, rows: input.rows as i32, width: input.cols as i32 };
    gpu.launch("codeclm_layer_norm", [input.rows as u32, 1, 1], 256, params)
}

impl PointerHead {
    /// The head beside the weights, when the export has one.
    pub fn load(context: Context, path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let weights = Weights::load(context, path)?;
        let norm = |name: &str| Ok::<_, Error>(Affine { weight: weights.vector(&format!("{name}.weight"))?, bias: weights.vector(&format!("{name}.bias"))? });
        let layer = |name: &str| Ok::<_, Error>(Affine { weight: weights.full_matrix(&format!("{name}.weight"))?, bias: weights.vector(&format!("{name}.bias"))? });
        let head = Self { audio_norm: norm("audio_norm")?, key_norm: norm("key_norm")?, query: [layer("query.0")?, layer("query.2")?], key: layer("key")?, _weights: weights };
        let fits = head.audio_norm.weight.cols == HIDDEN
            && head.key_norm.weight.cols == HIDDEN
            && (head.query[0].weight.cols, head.query[1].weight.cols) == (HIDDEN, head.query[0].weight.rows)
            && (head.query[1].weight.rows, head.key.weight.rows, head.key.weight.cols) == (POINTER, POINTER, HIDDEN);
        if !fits {
            return Err(Error::Validation(format!("alignment head {}: its sizes do not fit the model", path.display())));
        }
        Ok(Some(head))
    }

    /// The queries of the first `slots` rows of `middle` and the keys of the rows after
    /// them, fp32 `[rows, 256]`.
    pub fn run(&self, gpu: &mut Gpu, middle: &Tensor, slots: usize) -> Result<Tensor> {
        let rows = middle.rows;
        let normed = gpu.alloc(DType::F32, 1, rows, HIDDEN, 0);
        let pointed = gpu.alloc(DType::F32, 1, rows, POINTER, 0);
        layer_norm(gpu, &part(middle, 0, slots), &self.audio_norm, &part(&normed, 0, slots))?;
        let inner = gpu.alloc(DType::F32, 1, slots, self.query[0].weight.rows, 0);
        linear(gpu, &self.query[0].weight, &part(&normed, 0, slots), &inner, false, Some(&self.query[0].bias))?;
        gpu.launch("codeclm_gelu", blocks(inner.elements()), 256, GeluParams { values: inner.ptr, count: inner.elements() as i32 })?;
        linear(gpu, &self.query[1].weight, &inner, &part(&pointed, 0, slots), false, Some(&self.query[1].bias))?;
        if rows > slots {
            layer_norm(gpu, &part(middle, slots, rows - slots), &self.key_norm, &part(&normed, slots, rows - slots))?;
            linear(gpu, &self.key.weight, &part(&normed, slots, rows - slots), &part(&pointed, slots, rows - slots), false, Some(&self.key.bias))?;
        }
        Ok(pointed)
    }
}
