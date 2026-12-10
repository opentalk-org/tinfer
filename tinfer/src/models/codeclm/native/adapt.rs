//! The kernels of `kernels/cuda/codeclm/codeclm_adapt.cu`: what an adapter adds to a matrix
//! product, for the rows of a pass that have one.

use crate::Result;
use crate::gpu::{DType, Gpu, Tensor};

/// Inputs of a share: each block of the low-rank product takes one, and leaves a part.
const ADAPT_SHARE: usize = 256;
/// Positions a block takes: rows of one adapter read its weights together a tile at a time.
/// A rank is a multiple of it too, so the kernels read whole 16-byte pieces.
pub const ADAPT_TILE: usize = 16;
/// Outputs a block takes.
const ADAPT_OUTPUTS: usize = 64;
/// Tiles a pass lists beyond those its rows fill. Streams of different adapters would
/// share a tile, and wait for each other in it; a block of a tile without rows ends at once.
const SPARE_TILES: usize = 31;
/// Matrices of a layer an adapter adds to: the projection, the output, the wide and the down.
pub const MATRICES: usize = 4;

/// One matrix of one adapter as the kernels read it: `a` int8 `[in, rank]` and `b` int8
/// `[rank, out]`, each with the fp32 scale of each output.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Entry {
    pub a: u64,
    pub a_scale: u64,
    pub b: u64,
    pub b_scale: u64,
}

/// Which rows of a pass have an adapter, and where the adapters are.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Adapting {
    /// int32 per position: the row there. Rows of one adapter are next to each other.
    pub order: u64,
    /// int32 per position: the row's adapter, negative past the last row.
    pub slots: u64,
    /// `Entry` per adapter and matrix.
    pub table: u64,
    /// int32 per adapter.
    pub ranks: u64,
    /// The largest rank an adapter may have.
    pub rank: i32,
    pub matrices: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaptParams {
    x: u64,
    y: u64,
    parts: u64,
    low: u64,
    adapting: Adapting,
    positions: i32,
    inputs: i32,
    outputs: i32,
    matrix: i32,
}

/// The adapters of a pass with the scratch their products share.
pub struct Adapted {
    adapting: Adapting,
    /// fp32 `[shares × positions, rank]`: the low-rank product, a part per share of the inputs.
    parts: Tensor,
    /// fp16 `[positions, rank]`: the parts summed.
    low: Tensor,
    positions: usize,
}

impl Adapted {
    /// For a pass that lists `positions` positions, over matrices of at most `inputs` inputs.
    pub fn new(gpu: &mut Gpu, adapting: Adapting, positions: usize, inputs: usize) -> Self {
        let rank = adapting.rank as usize;
        Self {
            adapting,
            parts: gpu.alloc(DType::F32, 1, inputs / ADAPT_SHARE * positions, rank, 0),
            low: gpu.alloc(DType::F16, 1, positions, rank, 0),
            positions,
        }
    }
}

/// Positions a pass of `rows` rows lists at most: the tiles its rows fill and the spare ones.
pub fn positions(rows: usize) -> usize {
    (rows.div_ceil(ADAPT_TILE) + SPARE_TILES) * ADAPT_TILE
}

/// Positions a pass of `rows` rows lists when `order`, as `group` made it, fits in the tiles
/// its rows fill: the kernels start a block for every tile, and one adapter for all the rows,
/// the usual step, should not pay for the spare ones.
pub fn listed(order: &[i32], rows: usize) -> usize {
    let used = order.iter().rposition(|row| *row >= 0).map_or(0, |last| last / ADAPT_TILE + 1);
    let tight = rows.div_ceil(ADAPT_TILE);
    if used <= tight { tight * ADAPT_TILE } else { positions(rows) }
}

/// The rows that have an adapter, those of one adapter next to each other, and the adapter at
/// each position, negative where there is no row; `adapters` names each row's, negative for
/// none. Both are `positions` long, and a pass may list only the first `listed` of them. A tile whose rows share an adapter reads it once, and one
/// of several adapters reads them one after another. So every adapter's whole tiles come
/// first, and what is left of each gets a tile of its own while there are tiles for all.
pub fn group(adapters: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let listed = positions(adapters.len());
    let mut sorted = (0..adapters.len() as i32).filter(|row| adapters[*row as usize] >= 0).collect::<Vec<_>>();
    sorted.sort_by_key(|row| adapters[*row as usize]);
    let (mut order, mut rests) = (Vec::with_capacity(listed), Vec::new());
    for run in sorted.chunk_by(|first, second| adapters[*first as usize] == adapters[*second as usize]) {
        let (whole, rest) = run.split_at(run.len() / ADAPT_TILE * ADAPT_TILE);
        order.extend(whole);
        rests.extend((!rest.is_empty()).then_some(rest));
    }
    let apart = order.len() / ADAPT_TILE + rests.len() <= listed / ADAPT_TILE;
    for rest in rests {
        order.extend(rest);
        if apart {
            order.resize(order.len().next_multiple_of(ADAPT_TILE), -1);
        }
    }
    order.resize(listed, -1);
    let slots = order.iter().map(|row| if *row < 0 { -1 } else { adapters[*row as usize] }).collect();
    (order, slots)
}

/// Adds to `output`, fp32 `[rows, out]`, what the adapters of matrix `matrix` make of
/// `input`, bf16 `[rows, in]`, after the matrix itself wrote its product there.
pub fn adapt(gpu: &mut Gpu, adapted: Option<&Adapted>, matrix: usize, input: &Tensor, output: &Tensor) -> Result<()> {
    let Some(adapted) = adapted else { return Ok(()) };
    assert_eq!((input.dtype, output.dtype), (DType::BF16, DType::F32), "adapted product operands");
    let (shares, rank) = (input.cols / ADAPT_SHARE, adapted.adapting.rank as usize);
    assert!(input.cols % ADAPT_SHARE == 0 && output.cols % ADAPT_OUTPUTS == 0, "a {} by {} product does not tile", input.cols, output.cols);
    assert!(shares * adapted.positions <= adapted.parts.rows, "the parts hold fewer than {} inputs", input.cols);
    let params = AdaptParams {
        x: input.ptr,
        y: output.ptr,
        parts: adapted.parts.ptr,
        low: adapted.low.ptr,
        adapting: adapted.adapting,
        positions: adapted.positions as i32,
        inputs: input.cols as i32,
        outputs: output.cols as i32,
        matrix: matrix as i32,
    };
    let tiles = (adapted.positions / ADAPT_TILE) as u32;
    let down = [rank.div_ceil(ADAPT_OUTPUTS) as u32, shares as u32, tiles];
    gpu.launch_as("codeclm_adapt_down", || format!("adapt down {}", input.cols), down, 256, params)?;
    gpu.launch_as("codeclm_adapt_sum", || format!("adapt sum {}", input.cols), [(adapted.positions * rank).div_ceil(256) as u32, 1, 1], 256, params)?;
    gpu.launch_as("codeclm_adapt_up", || format!("adapt up {}", output.cols), [(output.cols / ADAPT_OUTPUTS) as u32, 1, tiles], 256, params)
}
