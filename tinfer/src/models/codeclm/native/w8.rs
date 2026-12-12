//! The kernels of `kernels/cuda/codeclm/codeclm_w8.cu`: a matrix product over 8-bit weights.

use crate::Result;
use crate::gpu::{DType, Gpu, Tensor};

use super::{HEAD_DIM, KEY_HEADS, QUERY_HEADS, Quantized};

#[repr(C)]
#[derive(Clone, Copy)]
struct W8Params {
    x: u64,
    w: u64,
    scale: u64,
    y: u64,
    rows: i32,
    outputs: i32,
    inputs: i32,
    split: i32,
}

/// Inputs a block of the 8-bit product stages at a time.
const W8_CHUNK: usize = 64;
/// Shares the inputs of a product with few outputs are cut into: few outputs make few
/// blocks, and a block per share keeps the whole device reading weights.
pub const W8_SHARES: usize = 8;
/// The QKV projection has 48 blocks at 128 outputs per block. Three row tiles give it
/// comparable parallelism to the other matrices, which start 152 or 160 blocks per tile.
const PROJECTION: usize = (QUERY_HEADS + 2 * KEY_HEADS) * HEAD_DIM;

/// `output = input · weight` over 8-bit weights: `input` fp16 `[rows, in]`, `output` fp32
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
    assert_eq!(
        (input.dtype, input.cols, output.dtype, output.cols),
        (DType::F16, inputs, DType::F32, outputs),
        "quantized product operands"
    );
    let rows = input.rows;
    let (tile, block) = match rows {
        1..=16 if split > 1 => (16, 128),
        1..=16 => (16, 64),
        17..=32 => (32, 64),
        // Five tiles cover the projection without rounding up to 192 rows.
        145..=160 if outputs == PROJECTION => (32, 64),
        // Balance the rows across the whole grid. A second launch for a short tail
        // would fetch every weight again and leave much of the GPU idle.
        33..=240 => {
            // Between 128 and 144 rows, three 48-row tiles avoid rounding up to 160 rows.
            let tiles = if outputs == PROJECTION || (129..=144).contains(&rows) { 3 } else { rows.div_ceil(80) };
            (rows.div_ceil(tiles).next_multiple_of(16), 128)
        }
        _ if outputs == PROJECTION => (64, 64),
        _ => (64, 128),
    };
    assert!(outputs % block == 0 && inputs % (split * W8_CHUNK) == 0, "a {inputs} by {outputs} product does not tile");
    let chunks = inputs / (split * W8_CHUNK);
    let name = match (tile, block) {
        (16, 64) if chunks == 40 => "codeclm_w8_16_64_k40",
        (32, 64) if chunks == 40 => "codeclm_w8_32_64_k40",
        (16, 128) if chunks == 8 => "codeclm_w8_16_128_k8",
        (32, 64) if chunks == 8 => "codeclm_w8_32_64_k8",
        (16, 128) if chunks == 19 => "codeclm_w8_16_128_k19",
        (32, 64) if chunks == 19 => "codeclm_w8_32_64_k19",
        (16, 64) => "codeclm_w8_16_64",
        (32, 64) => "codeclm_w8_32_64",
        (64, 64) => "codeclm_w8_64_64",
        (16, 128) if chunks == 40 => "codeclm_w8_async_16",
        (32, 128) if chunks == 40 => "codeclm_w8_async_32",
        (16, 128) => "codeclm_w8_16_128",
        (32, 128) => "codeclm_w8_32_128",
        (48, 128) if rows > 80 => "codeclm_w8_async_48",
        (64, 128) if rows > 80 => "codeclm_w8_async_64",
        (80, 128) => "codeclm_w8_async_80",
        (48, 128) => "codeclm_w8_48_128",
        (64, 128) => "codeclm_w8_64_128",
        _ => unreachable!("no kernel takes a {tile} by {block} tile"),
    };
    let params = W8Params {
        x: input.ptr,
        w: weight.weight.ptr,
        scale: weight.scale.ptr,
        y: output.ptr,
        rows: rows as i32,
        outputs: outputs as i32,
        inputs: inputs as i32,
        split: split as i32,
    };
    let grid = [(outputs / block) as u32, split as u32, rows.div_ceil(tile) as u32];
    gpu.launch_as(name, || format!("w8 {inputs}x{rows}x{outputs}"), grid, 256, params)
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};

    use super::{Quantized, W8_SHARES, product};
    use crate::gpu::{Context, DType, Gpu};
    use crate::models::codeclm::native::{HIDDEN, ops::norm};

    #[test]
    fn product_operands_keep_both_roundings() {
        let mut gpu = Gpu::new(Context::primary(0).unwrap()).unwrap();
        gpu.reserve_for(|gpu| {
            for dtype in [DType::F32, DType::F32, DType::F32, DType::F16] {
                gpu.alloc(dtype, 1, 1, HIDDEN, 0);
            }
            Ok(())
        })
        .unwrap();
        let input = gpu.alloc(DType::F32, 1, 1, HIDDEN, 0);
        let scale = gpu.alloc(DType::F32, 1, 1, HIDDEN, 0);
        let exact = gpu.alloc(DType::F32, 1, 1, HIDDEN, 0);
        let operand = gpu.alloc(DType::F16, 1, 1, HIDDEN, 0);
        let x = (0..HIDDEN).map(|i| (i as f32 - 1200.0) / 719.0).collect::<Vec<_>>();
        let factors = (0..HIDDEN).map(|i| 2.0_f32.powi(i as i32 % 42 - 25)).collect::<Vec<_>>();
        gpu.upload(&input, &x).unwrap();
        gpu.upload(&scale, &factors).unwrap();
        norm(&mut gpu, &input, &scale, &exact, None).unwrap();
        norm(&mut gpu, &input, &scale, &operand, None).unwrap();
        let values = gpu.download::<f32>(&exact).unwrap();
        let expected = values.iter().map(|&x| f16::from_f32(bf16::from_f32(x).to_f32()).to_bits()).collect::<Vec<_>>();
        assert_eq!(gpu.download::<u16>(&operand).unwrap(), expected);
    }

    #[test]
    fn signed_weights_survive_every_byte_position_and_tile_boundary() {
        const INPUTS: usize = 512;
        const ROWS: usize = 257;
        let mut gpu = Gpu::new(Context::primary(0).unwrap()).unwrap();
        for (outputs, split) in [(6144, 1), (19456, 1), (2560, W8_SHARES)] {
            gpu.reserve_for(|gpu| {
                gpu.alloc(DType::I8, 1, INPUTS, outputs, 0);
                gpu.alloc(DType::F32, 1, 1, outputs, 0);
                gpu.alloc(DType::F16, 1, ROWS, INPUTS, 0);
                gpu.alloc(DType::F32, 1, ROWS * split, outputs, 0);
                Ok(())
            })
            .unwrap();
            let weight = gpu.alloc(DType::I8, 1, INPUTS, outputs, 0);
            let scale = gpu.alloc(DType::F32, 1, 1, outputs, 0);
            let bytes = (0..INPUTS * outputs).map(|i| (i / outputs + 31 * i) as i8).collect::<Vec<_>>();
            gpu.upload(&weight, &bytes).unwrap();
            gpu.upload(&scale, &vec![0.25f32; outputs]).unwrap();
            let matrix = Quantized { weight, scale };
            let share = INPUTS / split;
            for rows in [1, 8, 24, 48, 64, 80, 96, 104, 128, 137, 176, 208, 224, 249, ROWS] {
                let mark = gpu.mark();
                let input = gpu.alloc(DType::F16, 1, rows, INPUTS, 0);
                let output = gpu.alloc(DType::F32, 1, rows * split, outputs, 0);
                // One nonzero per share isolates the byte conversion from accumulation rounding.
                let mut x = vec![0u16; rows * INPUTS];
                for (i, section) in x.chunks_exact_mut(share).enumerate() {
                    section[(i / split) % share] = 0x3c00;
                }
                gpu.upload(&input, &x).unwrap();
                product(&mut gpu, &matrix, &input, &output, split).unwrap();
                let result = gpu.download::<f32>(&output).unwrap();
                for (i, row) in result.chunks_exact(outputs).enumerate() {
                    let k = i / rows * share + i % rows % share;
                    let expected = &bytes[k * outputs..][..outputs];
                    assert!(row.iter().zip(expected).all(|(&y, &w)| y == f32::from(w) * 0.25), "row {i} of {rows}, width {outputs}");
                }
                gpu.release(mark);
            }
        }
    }
}
