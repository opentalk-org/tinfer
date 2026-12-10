//! The kernels of `kernels/cuda/codeclm/codeclm_w8.cu`: a matrix product over 8-bit weights.

use crate::Result;
use crate::gpu::{DType, Gpu, Tensor};

use super::Quantized;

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
        // In the smallest tile a product of many outputs reads its weights a little faster
        // from twice the blocks of half the width; split into shares it has them already.
        let wide = wide && (split > 1 || tile > W8_TILES[W8_TILES.len() - 1]);
        let block = if wide { 128 } else { 64 };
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
