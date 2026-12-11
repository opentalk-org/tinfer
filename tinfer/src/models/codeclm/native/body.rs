//! One pass of the transformer over a batch of rows. Each row is one position of a stream or
//! a voice: it writes its key and value into the pool at its position, then attends to its
//! prefix and to its own positions up to itself. Rows of one stream may share a pass; they see
//! each other because every row's key and value are written before any row attends.

use crate::Result;
use crate::gpu::ops::axpby;
use crate::gpu::{DType, Gpu, Tensor};

use super::adapt::{Adapted, Adapting, MATRICES, adapted, group, positions};
use super::adapters::Adapters;
use super::ops::{Added, Rotation, RowIndex, Text, attend, embed, fold, gate, linear, meeting, norm, project};
use super::w8::{W8_SHARES, quantized, quantized_parts};
use super::{CODEBOOK_SIZE, CODEBOOKS, HEAD_DIM, HIDDEN, Network, Pool, QUERY_HEADS};

/// Rows of a pass are padded to a multiple of this, so few distinct products are planned.
pub const ROW_STEP: usize = 8;
/// The layer whose output the alignment head reads.
pub const MIDDLE: usize = 18;

#[derive(Clone, Copy, Debug)]
pub struct RowInput {
    /// A text token, or negative for a row of codes.
    pub token: i32,
    pub codes: [i32; CODEBOOKS],
    /// The table and length of the prefix the row reads before its own positions.
    pub prefix_table: i32,
    pub prefix_length: i32,
    pub own_table: i32,
    /// The row's position in its own table.
    pub position: i32,
}

pub struct Outputs {
    /// `[read, 8 × 1026]`: for the first `read` rows, the logits of the row each predicts.
    pub logits: Vec<f32>,
    /// `[rows, 2560]`: every row's hidden state after the middle layer; empty unless asked for.
    pub middle: Vec<f32>,
}

fn index_tensor(gpu: &mut Gpu, values: Vec<i32>, cols: usize) -> Result<Tensor> {
    let tensor = gpu.alloc(DType::I32, 1, values.len() / cols, cols, 0);
    gpu.upload(&tensor, &values)?;
    Ok(tensor)
}

/// The int32 arrays a pass reads its rows from, on the device.
pub struct Rows<'a> {
    /// A text token per row, or negative for a row of codes.
    pub tokens: &'a Tensor,
    pub codes: &'a Tensor,
    pub index: RowIndex,
}

/// Embeds the rows and runs them through every layer: the fp32 hidden state before the final
/// norm, and the one after the middle layer. With `adapting`, the rows it lists get what
/// their adapters add to each matrix.
pub fn layers(gpu: &mut Gpu, network: &Network, pool: &Pool, rows: &Rows, adapting: Option<(Adapting, usize)>) -> Result<(Tensor, Tensor)> {
    let (index, count) = (rows.index, rows.index.rows as usize);
    assert_eq!(count % ROW_STEP, 0, "rows of a pass come in steps of {ROW_STEP}");
    let hidden = gpu.alloc(DType::F32, 1, count, HIDDEN, 0);
    embed(gpu, Some(Text { tokens: rows.tokens, embedding: &network.text }), rows.codes, &network.audio, CODEBOOK_SIZE, &hidden)?;
    let normed = gpu.alloc(DType::BF16, 1, count, HIDDEN, 0);
    let projection = gpu.alloc(DType::F32, 1, count, network.layers[0].projection.weight.cols, 0);
    let queries = gpu.alloc(DType::F32, 1, count, QUERY_HEADS * HEAD_DIM, 0);
    let attended = gpu.alloc(DType::BF16, 1, count, QUERY_HEADS * HEAD_DIM, 0);
    let wide = gpu.alloc(DType::F32, 1, count, network.layers[0].wide.weight.cols, 0);
    let gated = gpu.alloc(DType::BF16, 1, count, network.layers[0].wide.weight.cols / 2, 0);
    let kept = gpu.alloc(DType::F32, 1, count, HIDDEN, 0);
    // What a product adds to the hidden state arrives as parts, which the next norm adds.
    let parts = gpu.alloc(DType::F32, 1, W8_SHARES * count, HIDDEN, 0);
    let scratch = adapting.map(|(adapting, positions)| Adapted::new(gpu, adapting, positions, count, attended.cols.max(gated.cols), projection.cols.max(wide.cols)));
    let scratch = scratch.as_ref();
    let added = scratch.map_or(Added::default(), Adapted::added);
    let meet = meeting(gpu, count)?;
    let mut owed = false;
    for (number, layer) in network.layers.iter().enumerate() {
        let cache = pool.layer(number);
        norm(gpu, &hidden, &layer.input_scale, &normed, owed.then_some((&parts, added)), &meet)?;
        adapted(gpu, scratch, number * MATRICES, &normed, projection.cols, |gpu| quantized(gpu, &layer.projection, &normed, &projection))?;
        let rotation = Rotation { query_scale: &layer.query_scale, key_scale: &layer.key_scale, frequencies: network.frequencies.ptr };
        project(gpu, &projection, &queries, index, cache, rotation, added)?;
        attend(gpu, &queries, index, cache, &attended)?;
        adapted(gpu, scratch, number * MATRICES + 1, &attended, HIDDEN, |gpu| quantized_parts(gpu, &layer.output, &attended, &parts))?;
        norm(gpu, &hidden, &layer.mlp_scale, &normed, Some((&parts, added)), &meet)?;
        adapted(gpu, scratch, number * MATRICES + 2, &normed, wide.cols, |gpu| quantized(gpu, &layer.wide, &normed, &wide))?;
        gate(gpu, &wide, &gated, added)?;
        adapted(gpu, scratch, number * MATRICES + 3, &gated, HIDDEN, |gpu| quantized_parts(gpu, &layer.down, &gated, &parts))?;
        owed = number + 1 != MIDDLE;
        if number + 1 == MIDDLE {
            fold(gpu, &hidden, &parts, added)?;
            axpby(gpu, 1.0, &hidden, 0.0, &hidden, &kept)?;
        }
    }
    fold(gpu, &hidden, &parts, added)?;
    Ok((hidden, kept))
}

/// The logits of the row each hidden state predicts, fp32 `[rows, 8 × 1026]`.
pub fn logits(gpu: &mut Gpu, network: &Network, hidden: &Tensor) -> Result<Tensor> {
    let last = gpu.alloc(DType::F32, 1, hidden.rows, HIDDEN, 0);
    let meet = meeting(gpu, hidden.rows)?;
    norm(gpu, hidden, &network.scale, &last, None, &meet)?;
    let logits = gpu.alloc(DType::F32, 1, hidden.rows, network.head.rows, 0);
    linear(gpu, &network.head, &last, &logits, false, None)?;
    Ok(logits)
}

/// Runs `rows`, given by the host, through every layer and reads back the first `read` rows'
/// logits, and every row's middle hidden state when `middle`. Rows are independent of their
/// order, so the rows to read go first. With `adapters`, each row runs with the adapter
/// named for it, negative for none.
pub fn forward(gpu: &mut Gpu, network: &Network, pool: &Pool, rows: &[RowInput], read: usize, middle: bool, adapters: Option<(&Adapters, &[i32])>) -> Result<Outputs> {
    let mark = gpu.mark();
    let count = rows.len().next_multiple_of(ROW_STEP);
    let trash = pool.trash() as i32;
    let pad = RowInput { token: -1, codes: [0; CODEBOOKS], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0 };
    let padded = rows.iter().chain(std::iter::repeat_n(&pad, count - rows.len()));
    let column = |pick: fn(&RowInput) -> i32| padded.clone().map(pick).collect::<Vec<_>>();
    let tokens = index_tensor(gpu, column(|row| row.token), 1)?;
    let codes = index_tensor(gpu, padded.clone().flat_map(|row| row.codes).collect(), CODEBOOKS)?;
    let index = RowIndex {
        prefix_table: index_tensor(gpu, column(|row| row.prefix_table), 1)?.ptr,
        prefix_length: index_tensor(gpu, column(|row| row.prefix_length), 1)?.ptr,
        own_table: index_tensor(gpu, column(|row| row.own_table), 1)?.ptr,
        position: index_tensor(gpu, column(|row| row.position), 1)?.ptr,
        rotary: index_tensor(gpu, column(|row| row.prefix_length + row.position), 1)?.ptr,
        rows: count as i32,
    };
    let adapting = match adapters {
        Some((adapters, of_rows)) => {
            assert_eq!(of_rows.len(), rows.len(), "an adapter or none for every row");
            let of_rows = of_rows.iter().copied().chain(std::iter::repeat_n(-1, count - rows.len())).collect::<Vec<_>>();
            let (order, slots) = group(&of_rows);
            Some((adapters.adapting(index_tensor(gpu, order, 1)?.ptr, index_tensor(gpu, slots, 1)?.ptr, index_tensor(gpu, of_rows, 1)?.ptr), positions(count)))
        }
        None => None,
    };
    let (hidden, kept) = layers(gpu, network, pool, &Rows { tokens: &tokens, codes: &codes, index }, adapting)?;
    let logits = logits(gpu, network, &hidden)?;
    // A planning pass only measures the arena; there is nothing to read back.
    let mut outputs = Outputs { logits: Vec::new(), middle: Vec::new() };
    if !gpu.is_planning() {
        if read > 0 {
            outputs.logits = gpu.download(&Tensor { rows: read, ..logits })?;
        }
        if middle {
            outputs.middle = gpu.download(&Tensor { rows: rows.len(), ..kept })?;
        }
        gpu.synchronize()?;
    }
    gpu.release(mark);
    Ok(outputs)
}
