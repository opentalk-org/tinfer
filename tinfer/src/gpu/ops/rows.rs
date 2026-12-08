//! Moving rows between activations and a `RowPool`, by index, on the device.

use super::View;
use crate::Result;
use crate::gpu::{Gpu, RowTable, Tensor};

#[repr(C)]
#[derive(Clone, Copy)]
struct ScatterRowsParams {
    source: View,
    lengths: u64,
    targets: u64,
    pool: RowTable,
    column: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherRowsParams {
    rows: u64,
    pool: RowTable,
    column: i32,
    cols: i32,
    output: u64,
}

/// Writes each item's first `lengths[item]` rows of `source` (fp32, no halo) to pool rows from
/// `targets[item]` on, at column `column`; `lengths` and `targets` are int32 `[B]`.
pub fn scatter_rows(gpu: &mut Gpu, source: &Tensor, lengths: u64, targets: u64, pool: RowTable, column: usize) -> Result<()> {
    assert_eq!(source.halo, 0, "scattered rows are contiguous");
    let params = ScatterRowsParams { source: source.into(), lengths, targets, pool, column: column as i32 };
    gpu.launch("scatter_rows", [source.rows as u32, source.batch as u32, 1], 128, params)
}

/// Fills `output` (fp32 `[..., cols]`, no halo) row by row from the pool rows that `rows`
/// (int32, one per output row) names, at column `column`; a negative index gives zeros.
pub fn gather_rows(gpu: &mut Gpu, rows: &Tensor, pool: RowTable, column: usize, output: &Tensor) -> Result<()> {
    assert!(output.halo == 0 && rows.elements() == output.batch * output.rows, "one index per contiguous output row");
    let params = GatherRowsParams { rows: rows.ptr, pool, column: column as i32, cols: output.cols as i32, output: output.ptr };
    gpu.launch("gather_rows", [rows.elements() as u32, 1, 1], 128, params)
}
