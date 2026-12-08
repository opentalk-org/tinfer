use super::super::{DType, Gpu, Tensor, Weights};
use super::{Activation, Linear, View, blocks, is_half};
use crate::Result;

/// Each item's count of real tokens, int32 `[B]` on the device; rows past it are padding.
#[derive(Clone, Copy)]
pub struct Lengths(pub u64);

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbeddingParams {
    tokens: u64,
    table: u64,
    position: u64,
    offset: u64,
    output: View,
    output_half: i32,
    lengths: u64,
}

/// Rows of the fp16 `table`: by token id (int32 `[B, T]`) or, without `tokens`, by position;
/// plus a positional row and a constant row when given. Padding and halo rows are zero.
pub fn embedding(
    gpu: &mut Gpu,
    tokens: Option<u64>,
    table: &Tensor,
    position: Option<&Tensor>,
    offset: Option<u64>,
    output: &Tensor,
    lengths: Lengths,
) -> Result<()> {
    assert_eq!(table.cols, output.cols, "embedding width differs from its table");
    let params = EmbeddingParams {
        tokens: tokens.unwrap_or(0),
        table: table.ptr,
        position: position.map_or(0, |position| position.ptr),
        offset: offset.unwrap_or(0),
        output: View::from(output),
        output_half: is_half(output),
        lengths: lengths.0,
    };
    gpu.launch("embedding", blocks(output.elements()), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerNormParams {
    input: View,
    output: View,
    output_half: i32,
    gamma: u64,
    beta: u64,
    style: u64,
    activation: Activation,
    eps: f32,
    lengths: u64,
}

enum Affine {
    Learned { gamma: Tensor, beta: Tensor },
    Style(Linear),
}

/// Layer norm over channels with a learned affine, or AdaLayerNorm: the affine projected from
/// a style vector as `(1 + gamma) x + beta`.
pub struct LayerNorm {
    affine: Affine,
    eps: f32,
}

impl LayerNorm {
    pub fn learned(weights: &Weights, gamma: &str, beta: &str, eps: f32) -> Result<Self> {
        Ok(Self { affine: Affine::Learned { gamma: weights.vector(gamma)?, beta: weights.vector(beta)? }, eps })
    }

    pub fn styled(weights: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self { affine: Affine::Style(Linear::load(weights, &format!("{prefix}.fc"), true)?), eps: 1e-5 })
    }

    /// `input` fp32 `[B, T, C]`; `output` of either type with its halo zeroed, as are rows
    /// past `lengths`. A style norm takes `style` fp16 `[B, 1, S]`.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        input: &Tensor,
        style: Option<&Tensor>,
        output: &Tensor,
        activation: Activation,
        lengths: Lengths,
    ) -> Result<()> {
        assert_eq!((input.dtype, input.rows, input.cols), (DType::F32, output.rows, output.cols), "layer norm shapes");
        let mark = gpu.mark();
        let (gamma, beta, projection) = match &self.affine {
            Affine::Learned { gamma, beta } => (gamma.ptr, beta.ptr, 0),
            Affine::Style(fc) => {
                let style = style.expect("an AdaLayerNorm needs a style");
                let projection = gpu.alloc(DType::F32, input.batch, 1, fc.outputs(), 0);
                fc.run(gpu, style, projection.ptr, fc.outputs())?;
                (0, 0, projection.ptr)
            }
        };
        let params = LayerNormParams {
            input: View::from(input),
            output: View::from(output),
            output_half: is_half(output),
            gamma,
            beta,
            style: projection,
            activation,
            eps: self.eps,
            lengths: lengths.0,
        };
        gpu.launch("layer_norm", [output.padded_rows() as u32, input.batch as u32, 1], 256, params)?;
        gpu.release(mark);
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttentionParams {
    q: View,
    k: View,
    v: View,
    q_col: i32,
    k_col: i32,
    v_col: i32,
    output: View,
    heads: i32,
    scale: f32,
    lengths: u64,
}

const HEAD_DIM: usize = 64;
const QUERIES_PER_BLOCK: usize = 64;

/// Softmax attention with 64-wide heads over each item's real tokens. Queries, keys and values
/// are fp32 column ranges `(tensor, first column)`; `output` is fp16 `[B, T, heads * 64]`.
pub fn attention(
    gpu: &mut Gpu,
    q: (&Tensor, usize),
    k: (&Tensor, usize),
    v: (&Tensor, usize),
    output: &Tensor,
    lengths: Lengths,
) -> Result<()> {
    let heads = output.cols / HEAD_DIM;
    assert_eq!(output.dtype, DType::F16, "attention writes fp16");
    let params = AttentionParams {
        q: View::from(q.0),
        k: View::from(k.0),
        v: View::from(v.0),
        q_col: q.1 as i32,
        k_col: k.1 as i32,
        v_col: v.1 as i32,
        output: View::from(output),
        heads: heads as i32,
        scale: (HEAD_DIM as f32).powf(-0.5),
        lengths: lengths.0,
    };
    gpu.launch("attention", [output.rows.div_ceil(QUERIES_PER_BLOCK) as u32, heads as u32, output.batch as u32], 128, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MeanRowsParams {
    input: View,
    output: View,
    output_half: i32,
    lengths: u64,
}

/// The mean of each item's real rows, fp32 `[B, T, C]` into `[B, 1, C]`.
pub fn mean_rows(gpu: &mut Gpu, input: &Tensor, output: &Tensor, lengths: Lengths) -> Result<()> {
    let params = MeanRowsParams { input: View::from(input), output: View::from(output), output_half: is_half(output), lengths: lengths.0 };
    gpu.launch("mean_rows", blocks(input.batch * input.cols), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddRowParams {
    x: View,
    row: View,
    column: i32,
    lengths: u64,
}

/// Adds each item's row `[B, 1, C]` to every real row of fp32 `x`, from column `column`.
pub fn add_row(gpu: &mut Gpu, x: &Tensor, row: &Tensor, column: usize, lengths: Lengths) -> Result<()> {
    assert!(column + row.cols <= x.cols, "added row exceeds the tensor");
    let params = AddRowParams { x: View::from(x), row: View::from(row), column: column as i32, lengths: lengths.0 };
    gpu.launch("add_row", blocks(x.batch * x.rows * row.cols), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SigmoidSumParams {
    input: View,
    output: u64,
}

/// Per row of fp32 `[B, T, C]`, the sum of the sigmoids of its columns, into fp32 `[B, T]`.
pub fn sigmoid_sum(gpu: &mut Gpu, input: &Tensor, output: &Tensor) -> Result<()> {
    assert_eq!((output.batch, output.rows * output.cols), (input.batch, input.rows), "sigmoid sum output");
    let params = SigmoidSumParams { input: View::from(input), output: output.ptr };
    gpu.launch("sigmoid_sum", blocks(input.batch * input.rows), 256, params)
}
