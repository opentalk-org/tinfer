//! The kernels of `kernels/cuda/codeclm.cu`, their parameter structs mirrored with the
//! identical C layout, and the matrix products between them.

use crate::Result;
use crate::gpu::ops::blocks;
use crate::gpu::{DType, Gpu, Operand, Product, Tensor};

use super::{HEAD_DIM, KEY_HEADS, QUERY_HEADS};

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
    meet: u64,
    added: Added,
    rows: i32,
    width: i32,
    output_bf16: i32,
}

/// What adapters add to the output of a product, for the kernel that reads the output:
/// fp32 `[rows, outputs]`, written only for the rows that have an adapter, and int32 per
/// row, its adapter or negative. All zero in a pass without adapters.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Added {
    pub delta: u64,
    pub adapters: u64,
}

/// Values of a row the norm kernel takes at most.
const NORM_WIDTH: usize = 4096;
/// Blocks the norm kernel starts for a row, the threads of each, and the rows past which it
/// starts half as many: with few rows the blocks spread a row over the device, with many
/// the device is busy anyway and all of them must fit on it at once.
const NORM_BLOCKS: u32 = 8;
const NORM_THREADS: u32 = 128;
const NORM_MANY: usize = 128;
/// int32 values of a row's meeting: where the blocks of a row leave their sums for each other.
const MEETING: usize = 16;

/// Where the blocks of each of `rows` rows meet in `norm`. The kernel leaves it zeroed.
pub fn meeting(gpu: &mut Gpu, rows: usize) -> Result<Tensor> {
    let meet = gpu.alloc(DType::I32, 1, rows, MEETING, 0);
    gpu.zero(&meet)?;
    Ok(meet)
}

/// RMS norm of fp32 rows, scaled per column, into a bf16 operand or fp32. With `parts`, the
/// parts of a product `quantized_parts` left are added to the rows first, and stay added,
/// with what adapters add to that product. `meet` is the rows' `meeting`.
pub fn norm(gpu: &mut Gpu, input: &Tensor, scale: &Tensor, output: &Tensor, parts: Option<(&Tensor, Added)>, meet: &Tensor) -> Result<()> {
    assert_eq!((input.dtype, input.cols, scale.cols), (DType::F32, output.cols, output.cols), "norm operands");
    assert!(input.cols <= NORM_WIDTH, "a row of {} values is wider than the norm takes", input.cols);
    assert_eq!((meet.rows, meet.cols), (input.rows, MEETING), "a meeting for every row");
    let params = NormParams {
        input: input.ptr,
        scale: scale.ptr,
        output: output.ptr,
        parts: parts.map_or(0, |(parts, _)| parts.ptr),
        meet: meet.ptr,
        added: parts.map_or(Added::default(), |(_, added)| added),
        rows: input.rows as i32,
        width: input.cols as i32,
        output_bf16: i32::from(output.dtype == DType::BF16),
    };
    let blocks = if input.rows > NORM_MANY { NORM_BLOCKS / 2 } else { NORM_BLOCKS };
    gpu.launch_resident("codeclm_norm", [blocks, input.rows as u32, 1], NORM_THREADS, params)
}

/// Adds the parts of a product `quantized_parts` left to the rows they are owed, with what
/// adapters add to that product.
pub fn fold(gpu: &mut Gpu, rows: &Tensor, parts: &Tensor, added: Added) -> Result<()> {
    assert!(rows.cols <= NORM_WIDTH, "a row of {} values is wider than the norm takes", rows.cols);
    let params = NormParams {
        input: rows.ptr,
        scale: 0,
        output: 0,
        parts: parts.ptr,
        meet: 0,
        added,
        rows: rows.rows as i32,
        width: rows.cols as i32,
        output_bf16: 0,
    };
    gpu.launch("codeclm_norm", [NORM_BLOCKS, rows.rows as u32, 1], NORM_THREADS, params)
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
    added: Added,
}

/// The per-head norm scales of a layer's queries and keys, and the rotary frequencies.
pub struct Rotation<'a> {
    pub query_scale: &'a Tensor,
    pub key_scale: &'a Tensor,
    pub frequencies: u64,
}

/// Splits each row's stacked projection into normed, rotated queries and writes its key and
/// value into the row's own position of the cache. `added` is what adapters add to the
/// projection.
pub fn project(gpu: &mut Gpu, input: &Tensor, queries: &Tensor, index: RowIndex, cache: Cache, rotation: Rotation, added: Added) -> Result<()> {
    assert_eq!(input.cols, (QUERY_HEADS + 2 * KEY_HEADS) * HEAD_DIM, "stacked projection width");
    let params = ProjectParams {
        input: input.ptr,
        queries: queries.ptr,
        index,
        cache,
        query_scale: rotation.query_scale.ptr,
        key_scale: rotation.key_scale.ptr,
        frequencies: rotation.frequencies,
        added,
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
    added: Added,
    rows: i32,
    width: i32,
}

/// `silu(gate) * up` over fp32 rows of `[gate, up]` halves, with what adapters add to them,
/// into a bf16 operand.
pub fn gate(gpu: &mut Gpu, input: &Tensor, output: &Tensor, added: Added) -> Result<()> {
    assert_eq!((input.cols, output.dtype), (2 * output.cols, DType::BF16), "gate operands");
    let params = GateParams { input: input.ptr, output: output.ptr, added, rows: output.rows as i32, width: output.cols as i32 };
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
