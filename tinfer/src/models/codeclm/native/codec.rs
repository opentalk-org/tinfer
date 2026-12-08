//! The codec's decoder: eight codes a frame to 960 samples, through a stack of transposed
//! convolutions and Snake residual units. Windows of frames decode side by side as a batch.

use crate::Result;
use crate::gpu::ops::{Activation, Conv, TapTransposedConv, cast};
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

struct Unit {
    first_alpha: Tensor,
    first: Conv,
    second_alpha: Tensor,
    second: Conv,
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

/// `value` through Snake into an fp16 operand with a zero halo for the convolution after it.
fn operand(gpu: &mut Gpu, value: &Tensor, activation: Activation, halo: usize) -> Result<Tensor> {
    let operand = gpu.alloc(DType::F16, value.batch, value.rows, value.cols, halo);
    cast(gpu, value, &operand, activation)?;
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
        let padded = operand(gpu, &latent, Activation::NONE, self.input.padding)?;
        let mut value = gpu.alloc(DType::F32, windows, frames, self.input.outputs(), 0);
        self.input.run(gpu, &padded, &value, false)?;
        for block in &self.blocks {
            let active = operand(gpu, &value, Activation::snake(&block.alpha), 1)?;
            let raised = gpu.alloc(DType::F32, windows, value.rows * block.stride, block.up.outputs(), 0);
            block.up.run(gpu, &active, &raised)?;
            for unit in &block.units {
                let active = operand(gpu, &raised, Activation::snake(&unit.first_alpha), unit.first.padding)?;
                let branch = gpu.alloc(DType::F32, windows, raised.rows, raised.cols, 0);
                unit.first.run(gpu, &active, &branch, false)?;
                let active = operand(gpu, &branch, Activation::snake(&unit.second_alpha), 0)?;
                unit.second.run(gpu, &active, &raised, true)?;
            }
            value = raised;
        }
        let active = operand(gpu, &value, Activation::snake(&self.alpha), self.output.padding)?;
        let audio = gpu.alloc(DType::F32, windows, value.rows, 1, 0);
        self.output.run(gpu, &active, &audio, false)?;
        Ok(audio)
    }
}
