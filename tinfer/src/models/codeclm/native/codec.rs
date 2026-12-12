//! The codec's decoder: eight codes a frame to 960 samples, through a stack of transposed
//! convolutions and Snake residual units. Windows of frames decode side by side as a batch.

use crate::Result;
use crate::gpu::ops::{Conv, TapTransposedConv};
use crate::gpu::{DType, Gpu, Tensor, Weights};

use super::CODEBOOKS;
use super::ops::embed;

/// Samples a frame decodes to.
pub const HOP: usize = 960;
/// Audio codes of one codebook, without the delay pattern's two.
const CODES: usize = 1024;
const STRIDES: [usize; 5] = [8, 5, 4, 2, 3];
const DILATIONS: [usize; 3] = [1, 3, 9];
/// Taps of the wide convolutions; the padding that keeps their length is half of it.
const TAPS: usize = 7;
/// Above this number of input elements the separate tap GEMMs fill the GPU and beat the combined kernel.
const MAX_PANEL_SIZE: usize = 1 << 20;

#[repr(C)]
#[derive(Clone, Copy)]
struct Raise {
    input: u64,
    weights: u64,
    bias: u64,
    output: u64,
    rows: i32,
    channels: i32,
    stride: i32,
    padding: i32,
}

/// The native upsamplers have two taps per phase and halve the channel count.
fn raise(gpu: &mut Gpu, up: &TapTransposedConv, input: &Tensor, output: &Tensor) -> Result<()> {
    let channels = output.cols;
    // On a single longer window cuBLAS can split the 1024-channel dot
    // product across blocks. Preserve its order of partial sums.
    let split = input.batch == 1 && input.cols == 1024 && input.rows > 16;
    let panel = input.batch * input.rows * input.cols;
    if split || panel > MAX_PANEL_SIZE || input.cols != 2 * channels || !channels.is_multiple_of(32) || up.weight.batch != 2 * up.stride {
        return up.run(gpu, input, output);
    }
    assert_eq!((input.halo, output.halo, output.rows), (1, 0, input.rows * up.stride), "codec upsampling");
    let params = Raise {
        input: input.ptr,
        weights: up.weight.ptr,
        bias: up.bias.ptr,
        output: output.ptr,
        rows: input.rows as i32,
        channels: channels as i32,
        stride: up.stride as i32,
        padding: up.padding as i32,
    };
    let grid = [input.rows.div_ceil(32) as u32, input.batch as u32, (channels / 32 * up.stride) as u32];
    gpu.launch("codeclm_raise", grid, 128, params)
}

struct Unit {
    first_alpha: Tensor,
    first: Conv,
    second_alpha: Tensor,
    second: Conv,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Filter {
    input: u64,
    weights: u64,
    bias: u64,
    alpha: u64,
    output: u64,
    rows: i32,
    dilation: i32,
}

fn launch_filter(gpu: &mut Gpu, name: &'static str, conv: &Conv, input: &Tensor, output: &Tensor, alpha: Option<&Tensor>) -> Result<()> {
    let params = Filter {
        input: input.ptr,
        weights: conv.weight.ptr,
        bias: conv.bias.expect("residual filters have biases").ptr,
        alpha: alpha.map_or(0, |alpha| alpha.ptr),
        output: output.ptr,
        rows: input.rows as i32,
        dilation: conv.dilation as i32,
    };
    let grid = [input.rows.div_ceil(64) as u32, input.batch as u32, (input.cols / 32) as u32];
    gpu.launch(name, grid, 256, params)
}

/// Streaming windows give each filter a whole number of 16-row tensor-core fragments.
/// Standalone decoding also accepts frame counts that leave a partial fragment.
fn filter(gpu: &mut Gpu, conv: &Conv, input: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let name = match (input.cols, input.rows % 16) {
        (32, 0) => "codeclm_filter_32",
        (64, 0) => "codeclm_filter_64",
        (128, 0) => "codeclm_filter_128",
        (256, 0) => "codeclm_filter_256",
        (512, 0) => "codeclm_filter_512",
        _ => {
            let branch = gpu.alloc(DType::F32, input.batch, input.rows, input.cols, 0);
            conv.run(gpu, input, &branch, false)?;
            return operand(gpu, &branch, Some(alpha), 0);
        }
    };
    assert_eq!((conv.weight.batch, conv.weight.rows, conv.weight.cols), (TAPS, input.cols, input.cols), "residual filter");
    let output = gpu.alloc(DType::F16, input.batch, input.rows, input.cols, 0);
    launch_filter(gpu, name, conv, input, &output, Some(alpha))?;
    Ok(output)
}

/// Add the pointwise product to the skip path before its bias, in one store.
fn pointwise(gpu: &mut Gpu, conv: &Conv, input: &Tensor, output: &Tensor) -> Result<()> {
    let name = match (input.cols, input.rows % 16) {
        (32, 0) => "codeclm_pointwise_32",
        (64, 0) => "codeclm_pointwise_64",
        (128, 0) => "codeclm_pointwise_128",
        (256, 0) => "codeclm_pointwise_256",
        (512, 0) => "codeclm_pointwise_512",
        _ => return conv.run(gpu, input, output, true),
    };
    assert_eq!((conv.weight.batch, conv.weight.rows, conv.weight.cols), (1, input.cols, input.cols), "pointwise filter");
    launch_filter(gpu, name, conv, input, output, None)
}

struct Block {
    alpha: Tensor,
    up: TapTransposedConv,
    stride: usize,
    units: Vec<Unit>,
}

pub struct Codec {
    /// What each code of each codebook adds to the decoder's input, fp32 `[8 × 1024, 256]`.
    codes: Tensor,
    input: Conv,
    blocks: Vec<Block>,
    alpha: Tensor,
    output: Conv,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CodecOperand {
    input: u64,
    output: u64,
    alpha: u64,
    width: u32,
    elements: u32,
    halo: u32,
}

/// Codec windows have contiguous fp32 inputs and a zero halo only on the fp16 output.
fn operand(gpu: &mut Gpu, value: &Tensor, alpha: Option<&Tensor>, halo: usize) -> Result<Tensor> {
    assert_eq!((value.dtype, value.halo), (DType::F32, 0), "codec input");
    let operand = gpu.alloc(DType::F16, value.batch, value.rows, value.cols, halo);
    let params = CodecOperand {
        input: value.ptr,
        output: operand.ptr,
        alpha: alpha.map_or(0, |alpha| alpha.ptr),
        width: value.cols as u32,
        elements: value.item_stride() as u32,
        halo: (halo * value.cols) as u32,
    };
    let grid = [operand.item_stride().div_ceil(256) as u32, value.batch as u32, 1];
    gpu.launch("codeclm_operand", grid, 256, params)?;
    Ok(operand)
}

impl Codec {
    pub fn load(weights: &Weights) -> Result<Self> {
        let blocks = STRIDES
            .iter()
            .enumerate()
            .map(|(index, stride)| {
                let prefix = format!("codec.block.{index}");
                let units = DILATIONS
                    .iter()
                    .enumerate()
                    .map(|(unit, dilation)| {
                        let name = format!("{prefix}.res_unit{}", unit + 1);
                        Ok(Unit {
                            first_alpha: weights.vector(&format!("{name}.snake1.alpha"))?,
                            first: Conv::load(weights, &format!("{name}.conv1"), true, *dilation, 1, TAPS / 2 * dilation)?,
                            second_alpha: weights.vector(&format!("{name}.snake2.alpha"))?,
                            second: Conv::load(weights, &format!("{name}.conv2"), true, 1, 1, 0)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Block {
                    alpha: weights.vector(&format!("{prefix}.snake1.alpha"))?,
                    up: TapTransposedConv::load(weights, &format!("{prefix}.conv_t1"), *stride, stride / 2)?,
                    stride: *stride,
                    units,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            codes: weights.full_matrix("codec.codes")?,
            input: Conv::load(weights, "codec.conv1", true, 1, 1, TAPS / 2)?,
            blocks,
            alpha: weights.vector("codec.snake1.alpha")?,
            output: Conv::load(weights, "codec.conv2", true, 1, 1, TAPS / 2)?,
        })
    }

    /// Decodes `windows` windows of `frames` frames each, `codes` `[windows × frames × 8]` in
    /// 0..1024, to `[windows × frames × 960]` samples. A window is decoded on its own, with
    /// silence assumed around it.
    pub fn decode(&self, gpu: &mut Gpu, codes: &[i32], windows: usize, frames: usize) -> Result<Vec<f32>> {
        assert_eq!(codes.len(), windows * frames * CODEBOOKS, "codec window codes");
        let mark = gpu.mark();
        let indices = gpu.alloc(DType::I32, 1, windows * frames, CODEBOOKS, 0);
        gpu.upload(&indices, codes)?;
        let audio = self.decode_on_device(gpu, &indices, windows, frames)?;
        let samples = if gpu.is_planning() { Vec::new() } else { gpu.download(&audio)? };
        gpu.release(mark);
        Ok(samples)
    }

    /// `decode` of codes already on the device, int32 `[windows × frames, 8]`; the samples
    /// stay there, fp32 `[windows, frames × 960, 1]`, in the arena.
    pub fn decode_on_device(&self, gpu: &mut Gpu, indices: &Tensor, windows: usize, frames: usize) -> Result<Tensor> {
        let latent = gpu.alloc(DType::F32, windows, frames, self.codes.cols, 0);
        embed(gpu, None, indices, &self.codes, CODES, &latent)?;
        let padded = operand(gpu, &latent, None, self.input.padding)?;
        let mut value = gpu.alloc(DType::F32, windows, frames, self.input.outputs(), 0);
        self.input.run(gpu, &padded, &value, false)?;
        for block in &self.blocks {
            let active = operand(gpu, &value, Some(&block.alpha), 1)?;
            let raised = gpu.alloc(DType::F32, windows, value.rows * block.stride, block.up.outputs(), 0);
            raise(gpu, &block.up, &active, &raised)?;
            for unit in &block.units {
                let active = operand(gpu, &raised, Some(&unit.first_alpha), unit.first.padding)?;
                let active = filter(gpu, &unit.first, &active, &unit.second_alpha)?;
                pointwise(gpu, &unit.second, &active, &raised)?;
            }
            value = raised;
        }
        let active = operand(gpu, &value, Some(&self.alpha), self.output.padding)?;
        let audio = gpu.alloc(DType::F32, windows, value.rows, 1, 0);
        self.output.run(gpu, &active, &audio, false)?;
        Ok(audio)
    }
}

#[cfg(test)]
mod tests;
