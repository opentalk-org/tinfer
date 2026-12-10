//! The kernels of `kernels/cuda/codeclm.cu`, their parameter structs mirrored with the
//! identical C layout, and the matrix products between them.

use crate::Result;
use crate::gpu::ops::blocks;
use crate::gpu::{DType, Gpu, Operand, Product, Tensor};

use super::{HEAD_DIM, KEY_HEADS, QUERY_HEADS, Quantized};

/// Per-row int32 arrays naming what each row of a pass reads and where it writes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowIndex {
    pub prefix_table: u64,
    pub prefix_length: u64,
    pub own_table: u64,
    pub position: u64,
    pub rotary: u64,
    pub rows: i32,
}

/// One layer's keys and values and the page tables that list them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cache {
    pub keys: u64,
    pub values: u64,
    pub tables: u64,
    pub table_pages: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    tokens: u64,
    text: u64,
    codes: u64,
    table: u64,
    output: u64,
    rows: i32,
    width: i32,
    codebooks: i32,
    codebook_size: i32,
    table_bf16: i32,
}

/// Where a row's input comes from: per row a text token, or negative for the row's codes.
pub struct Text<'a> {
    pub tokens: &'a Tensor,
    pub embedding: &'a Tensor,
}

/// Each row of fp32 `output`: its token's row of the text embedding, or the sum of its codes'
/// rows of `table`, which holds `codebook_size` rows per codebook, one codebook after another.
pub fn embed(gpu: &mut Gpu, text: Option<Text>, codes: &Tensor, table: &Tensor, codebook_size: usize, output: &Tensor) -> Result<()> {
    assert_eq!((codes.dtype, output.dtype, table.cols), (DType::I32, DType::F32, output.cols), "embedding operands");
    let params = EmbedParams {
        tokens: text.as_ref().map_or(0, |text| text.tokens.ptr),
        text: text.as_ref().map_or(0, |text| text.embedding.ptr),
        codes: codes.ptr,
        table: table.ptr,
        output: output.ptr,
        rows: (output.batch * output.rows) as i32,
        width: output.cols as i32,
        codebooks: codes.cols as i32,
        codebook_size: codebook_size as i32,
        table_bf16: i32::from(table.dtype == DType::BF16),
    };
    gpu.launch("codeclm_embed", blocks(output.elements()), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    input: u64,
    scale: u64,
    output: u64,
    parts: u64,
    shares: i32,
    rows: i32,
    width: i32,
    output_bf16: i32,
}

/// RMS norm of fp32 rows, scaled per column, into a bf16 operand or fp32. With `parts`, the
/// parts of a product `quantized_parts` left are added to the rows first, and stay added.
pub fn norm(gpu: &mut Gpu, input: &Tensor, scale: &Tensor, output: &Tensor, parts: Option<&Tensor>) -> Result<()> {
    assert_eq!((input.dtype, input.cols, scale.cols), (DType::F32, output.cols, output.cols), "norm operands");
    let params = NormParams {
        input: input.ptr,
        scale: scale.ptr,
        output: output.ptr,
        parts: parts.map_or(0, |parts| parts.ptr),
        shares: W8_SHARES as i32,
        rows: input.rows as i32,
        width: input.cols as i32,
        output_bf16: i32::from(output.dtype == DType::BF16),
    };
    gpu.launch("codeclm_norm", [input.rows as u32, 1, 1], 256, params)
}

/// Adds the parts of a product `quantized_parts` left to the rows they are owed.
pub fn fold(gpu: &mut Gpu, rows: &Tensor, parts: &Tensor) -> Result<()> {
    let params = NormParams {
        input: rows.ptr,
        scale: 0,
        output: 0,
        parts: parts.ptr,
        shares: W8_SHARES as i32,
        rows: rows.rows as i32,
        width: rows.cols as i32,
        output_bf16: 0,
    };
    gpu.launch("codeclm_norm", [rows.rows as u32, 1, 1], 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ProjectParams {
    input: u64,
    queries: u64,
    index: RowIndex,
    cache: Cache,
    query_scale: u64,
    key_scale: u64,
    frequencies: u64,
}

/// The per-head norm scales of a layer's queries and keys, and the rotary frequencies.
pub struct Rotation<'a> {
    pub query_scale: &'a Tensor,
    pub key_scale: &'a Tensor,
    pub frequencies: u64,
}

/// Splits each row's stacked projection into normed, rotated queries and writes its key and
/// value into the row's own position of the cache.
pub fn project(gpu: &mut Gpu, input: &Tensor, queries: &Tensor, index: RowIndex, cache: Cache, rotation: Rotation) -> Result<()> {
    assert_eq!(input.cols, (QUERY_HEADS + 2 * KEY_HEADS) * HEAD_DIM, "stacked projection width");
    let params = ProjectParams {
        input: input.ptr,
        queries: queries.ptr,
        index,
        cache,
        query_scale: rotation.query_scale.ptr,
        key_scale: rotation.key_scale.ptr,
        frequencies: rotation.frequencies,
    };
    gpu.launch("codeclm_project", [(QUERY_HEADS + 2 * KEY_HEADS) as u32, index.rows as u32, 1], (HEAD_DIM / 2) as u32, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttendParams {
    queries: u64,
    index: RowIndex,
    cache: Cache,
    output: u64,
    scale: f32,
}

/// Each row's attention over its prefix and its own positions, into bf16 `[rows, 32 * 128]`.
pub fn attend(gpu: &mut Gpu, queries: &Tensor, index: RowIndex, cache: Cache, output: &Tensor) -> Result<()> {
    assert_eq!((output.dtype, output.cols), (DType::BF16, QUERY_HEADS * HEAD_DIM), "attention output");
    let params = AttendParams { queries: queries.ptr, index, cache, output: output.ptr, scale: (HEAD_DIM as f32).sqrt().recip() };
    gpu.launch("codeclm_attend", [KEY_HEADS as u32, index.rows as u32, 1], 128, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GateParams {
    input: u64,
    output: u64,
    rows: i32,
    width: i32,
}

/// `silu(gate) * up` over fp32 rows of `[gate, up]` halves, into a bf16 operand.
pub fn gate(gpu: &mut Gpu, input: &Tensor, output: &Tensor) -> Result<()> {
    assert_eq!((input.cols, output.dtype), (2 * output.cols, DType::BF16), "gate operands");
    let params = GateParams { input: input.ptr, output: output.ptr, rows: output.rows as i32, width: output.cols as i32 };
    gpu.launch("codeclm_gate", blocks(output.elements()), 256, params)
}

/// `output = input · weightᵀ` over rows, added to `output` when `accumulate`, plus `bias`
/// per output: `weight` `[out, in]`, `input` `[rows, in]` of the weight's type, `output`
/// fp32 `[rows, out]`.
pub fn linear(gpu: &mut Gpu, weight: &Tensor, input: &Tensor, output: &Tensor, accumulate: bool, bias: Option<&Tensor>) -> Result<()> {
    assert_eq!((input.dtype, input.cols, output.cols), (weight.dtype, weight.cols, weight.rows), "linear operands");
    gpu.product(&Product {
        m: weight.rows,
        n: input.rows,
        k: weight.cols,
        batch: 1,
        a: Operand { ptr: weight.ptr, dtype: weight.dtype, ld: weight.cols, stride: 0, transposed: true },
        b: Operand { ptr: input.ptr, dtype: input.dtype, ld: input.cols, stride: 0, transposed: false },
        d: Operand { ptr: output.ptr, dtype: DType::F32, ld: output.cols, stride: 0, transposed: false },
        accumulate,
        bias: bias.map(|bias| bias.ptr),
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct W8Params {
    x: u64,
    w: u64,
    scale: u64,
    y: u64,
    rows: i32,
    start: i32,
    end: i32,
    outputs: i32,
    inputs: i32,
    split: i32,
}

/// Inputs a block of the 8-bit product stages at a time.
const W8_CHUNK: usize = 64;
/// Shares the inputs of a product with few outputs are cut into: few outputs make few
/// blocks, and a block per share keeps the whole device reading weights.
pub const W8_SHARES: usize = 8;
/// Rows of the product's largest tile. Rows past a whole number of them cost a further read
/// of the weights, which is most of what a tile costs.
pub const W8_TILE: usize = 128;
/// Rows a block can take, largest first.
const W8_TILES: [usize; 4] = [W8_TILE, 64, 32, 16];
/// Rows from which a step spends its time multiplying rather than reading weights.
const W8_MANY: usize = 96;
/// Blocks a product of many rows starts at least, more than the device has
/// multiprocessors: with fewer, some of them run nothing while the others multiply.
const W8_FILL: usize = 200;
/// Outputs past which a block takes 128 of them instead of 64.
const W8_WIDE: usize = 8192;

/// `output = input · weight` over 8-bit weights: `input` bf16 `[rows, in]`, `output` fp32
/// `[rows, out]`.
pub fn quantized(gpu: &mut Gpu, weight: &Quantized, input: &Tensor, output: &Tensor) -> Result<()> {
    assert_eq!(output.rows, input.rows, "a product's output has its input's rows");
    product(gpu, weight, input, output, 1)
}

/// The same product as `W8_SHARES` parts that sum to it, `parts` fp32 `[shares × rows, out]`,
/// for `norm` or `fold` to add to the rows it belongs to: a sum of parts added in a fixed
/// order is the same on every run.
pub fn quantized_parts(gpu: &mut Gpu, weight: &Quantized, input: &Tensor, parts: &Tensor) -> Result<()> {
    assert_eq!(parts.rows, W8_SHARES * input.rows, "a product's parts hold every share of every row");
    product(gpu, weight, input, parts, W8_SHARES)
}

fn product(gpu: &mut Gpu, weight: &Quantized, input: &Tensor, output: &Tensor, split: usize) -> Result<()> {
    let (inputs, outputs) = (weight.weight.rows, weight.weight.cols);
    assert_eq!((input.dtype, input.cols, output.dtype, output.cols), (DType::BF16, inputs, DType::F32, outputs), "quantized product operands");
    let wide = split > 1 || outputs > W8_WIDE;
    let block = if wide { 128 } else { 64 };
    assert!(outputs % block == 0 && inputs % (split * W8_CHUNK) == 0, "a {inputs} by {outputs} product does not tile");
    // A block takes a tile of rows, and each tile reads the weights again. A step of a few
    // rows spends its time reading them, so its rows go in the largest tiles. A step of many
    // spends it multiplying, and a product of few outputs in tiles of many rows would start
    // fewer blocks than the device runs at once: its rows go in the largest tiles that still
    // fill it. What is left over goes in the smallest tile that holds it.
    let of_tile = outputs / block * split;
    let filling = W8_TILES.into_iter().find(|tile| input.rows >= W8_MANY && of_tile * (input.rows / tile) >= W8_FILL).unwrap_or(W8_TILE);
    let whole = input.rows / filling * filling;
    for (start, end) in [(0, whole), (whole, input.rows)] {
        if start == end {
            continue;
        }
        let tile = if end == whole { filling } else { W8_TILES.into_iter().rev().find(|tile| *tile >= end - start).unwrap() };
        let name: &'static str = match (tile, wide) {
            (16, false) => "codeclm_w8_16_64",
            (32, false) => "codeclm_w8_32_64",
            (64, false) => "codeclm_w8_64_64",
            (128, false) => "codeclm_w8_128_64",
            (16, true) => "codeclm_w8_16_128",
            (32, true) => "codeclm_w8_32_128",
            (64, true) => "codeclm_w8_64_128",
            (128, true) => "codeclm_w8_128_128",
            _ => unreachable!("no kernel takes tiles of {tile} rows"),
        };
        let params = W8Params {
            x: input.ptr,
            w: weight.weight.ptr,
            scale: weight.scale.ptr,
            y: output.ptr,
            rows: input.rows as i32,
            start: start as i32,
            end: end as i32,
            outputs: outputs as i32,
            inputs: inputs as i32,
            split: split as i32,
        };
        let grid = [(outputs / block) as u32, split as u32, (end - start).div_ceil(tile) as u32];
        gpu.launch_as(name, || format!("w8 {inputs}x{}x{outputs}", end - start), grid, 256, params)?;
    }
    Ok(())
}
