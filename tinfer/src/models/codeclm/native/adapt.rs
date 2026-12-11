//! The kernels of `kernels/cuda/codeclm/codeclm_adapt.cu`: what an adapter adds to a matrix
//! product, for the rows of a pass that have one.

use crate::Result;
use crate::gpu::{DType, Gpu, Tensor};

use super::ops::Added;

/// Inputs of a share: each block of the low-rank product takes one, and leaves a part.
const ADAPT_SHARE: usize = 256;
/// Positions a block takes: rows of one adapter read its weights together a tile at a time.
/// A rank is a multiple of it too, so the kernels read whole 16-byte pieces.
pub const ADAPT_TILE: usize = 16;
/// Outputs a block takes.
const ADAPT_OUTPUTS: usize = 64;
/// Tiles a pass lists beyond those its rows fill. Streams of different adapters would
/// share a tile, and wait for each other in it.
const SPARE_TILES: usize = 31;
/// Tiles a pass starts blocks for at least. The tiles beyond those it starts blocks for are
/// taken by the same blocks, one after another: few steps use them, and blocks for all of
/// them would crowd the device at every step.
const LANES: usize = 4;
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
    /// int32 per row: its adapter, negative for none.
    pub rows: u64,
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
    added: u64,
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
    /// fp32 `[rows, outputs]`: what the adapters add to the product last queued, written for
    /// the rows that have one.
    pub(super) delta: Tensor,
    positions: usize,
    /// Tiles the kernels start blocks for.
    lanes: usize,
}

impl Adapted {
    /// For a pass of `rows` rows that lists `positions` positions, over matrices of at most
    /// `inputs` inputs and `outputs` outputs.
    pub fn new(gpu: &mut Gpu, adapting: Adapting, positions: usize, rows: usize, inputs: usize, outputs: usize) -> Self {
        let rank = adapting.rank as usize;
        Self {
            adapting,
            parts: gpu.alloc(DType::F32, 1, inputs / ADAPT_SHARE * positions, rank, 0),
            low: gpu.alloc(DType::F16, 1, positions, rank, 0),
            delta: gpu.alloc(DType::F32, 1, rows, outputs, 0),
            positions,
            lanes: rows.div_ceil(ADAPT_TILE).max(LANES),
        }
    }

    /// What the kernel that reads a product is to add to it.
    pub fn added(&self) -> Added {
        Added { delta: self.delta.ptr, adapters: self.adapting.rows }
    }
}

/// Positions a pass of `rows` rows lists at most: the tiles its rows fill and the spare ones.
pub fn positions(rows: usize) -> usize {
    (rows.div_ceil(ADAPT_TILE) + SPARE_TILES) * ADAPT_TILE
}

/// The rows that have an adapter, those of one adapter next to each other, and the adapter at
/// each position's adapter, negative where there is no row; `adapters` names each row's,
/// negative for none. Both are `positions` long, the tiles in use first. A tile whose rows
/// share an adapter reads it once, and one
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

/// Queues `product`, a matrix product from `input`, bf16 `[rows, in]`, of `outputs` outputs,
/// and what the adapters of matrix `matrix` make of `input`, which the kernel that reads the
/// product adds to it. The adapters only read `input`, so their kernels are queued beside
/// the matrix's own, and a step waits for none of their launches.
pub fn adapted(gpu: &mut Gpu, adapted: Option<&Adapted>, matrix: usize, input: &Tensor, outputs: usize, product: impl FnOnce(&mut Gpu) -> Result<()>) -> Result<()> {
    let Some(adapted) = adapted else { return product(gpu) };
    assert_eq!(input.dtype, DType::BF16, "adapted product operand");
    let (shares, rank) = (input.cols / ADAPT_SHARE, adapted.adapting.rank as usize);
    assert!(input.cols % ADAPT_SHARE == 0 && outputs % ADAPT_OUTPUTS == 0, "a {} by {outputs} product does not tile", input.cols);
    assert!(shares * adapted.positions <= adapted.parts.rows, "the parts hold fewer than {} inputs", input.cols);
    assert!(outputs <= adapted.delta.cols, "the scratch holds fewer than {outputs} outputs");
    let params = AdaptParams {
        x: input.ptr,
        added: adapted.delta.ptr,
        parts: adapted.parts.ptr,
        low: adapted.low.ptr,
        adapting: adapted.adapting,
        positions: adapted.positions as i32,
        inputs: input.cols as i32,
        outputs: outputs as i32,
        matrix: matrix as i32,
    };
    let lanes = adapted.lanes as u32;
    let down = [rank.div_ceil(ADAPT_OUTPUTS) as u32, shares as u32, lanes];
    let sum = [(adapted.positions * rank).div_ceil(256) as u32, 1, 1];
    gpu.beside(|gpu| {
        gpu.launch_as("codeclm_adapt_down", || format!("adapt down {}", input.cols), down, 256, params)?;
        gpu.launch_as("codeclm_adapt_sum", || format!("adapt sum {}", input.cols), sum, 256, params)?;
        gpu.launch_as("codeclm_adapt_up", || format!("adapt up {outputs}"), [(outputs / ADAPT_OUTPUTS) as u32, 1, lanes], 256, params)
    })?;
    product(gpu)?;
    gpu.rejoin()
}
