use super::blocks::ResidualBlock;
use crate::Result;
use crate::gpu::ops::{Activation, Conv, cast, copy_columns};
use crate::gpu::{DType, Gpu, Tensor, Weights};

/// The decoder before the generator: F0 and energy brought back to the frame rate by strided
/// convolutions, concatenated with the text features, an encoding block, and four decoding
/// blocks that each see the features again, the last doubling the rate.
pub struct Backbone {
    f0_conv: Conv,
    energy_conv: Conv,
    asr_res: Conv,
    encode: ResidualBlock,
    decode: [ResidualBlock; 4],
}

impl Backbone {
    pub fn load(weights: &Weights) -> Result<Self> {
        let block = |index: usize| ResidualBlock::load(weights, &format!("decoder.decode.{index}"), index == 3);
        Ok(Self {
            f0_conv: Conv::load(weights, "decoder.F0_conv", true, 1, 2, 1)?,
            energy_conv: Conv::load(weights, "decoder.N_conv", true, 1, 2, 1)?,
            asr_res: Conv::load(weights, "decoder.asr_res.0", true, 1, 1, 0)?,
            encode: ResidualBlock::load(weights, "decoder.encode", false)?,
            decode: [block(0)?, block(1)?, block(2)?, block(3)?],
        })
    }

    /// One curve at twice the frame rate, fp32 `[B, 2T, 1]`, to fp32 `[B, T, 1]`.
    fn downsample(gpu: &mut Gpu, conv: &Conv, curve: &Tensor, output: &Tensor) -> Result<()> {
        let operand = gpu.alloc(DType::F16, curve.batch, curve.rows, 1, 1);
        cast(gpu, curve, &operand, Activation::NONE)?;
        conv.run(gpu, &operand, output, false)
    }

    /// `asr` fp32 `[B, T, 512]`, `f0`/`energy` fp32 `[B, 2T, 1]`, `reference` fp16 `[B, 1, 128]`;
    /// `output` fp32 `[B, 2T, 512]`.
    pub fn run(&self, gpu: &mut Gpu, asr: &Tensor, f0: &Tensor, energy: &Tensor, reference: &Tensor, output: &Tensor) -> Result<()> {
        let (batch, rows) = (asr.batch, asr.rows);
        let mark = gpu.mark();
        let curves = [gpu.alloc(DType::F32, batch, rows, 1, 0), gpu.alloc(DType::F32, batch, rows, 1, 0)];
        Self::downsample(gpu, &self.f0_conv, f0, &curves[0])?;
        Self::downsample(gpu, &self.energy_conv, energy, &curves[1])?;
        let features = gpu.alloc(DType::F32, batch, rows, asr.cols + 2, 0);
        copy_columns(gpu, asr, &features, 0)?;
        copy_columns(gpu, &curves[0], &features, asr.cols)?;
        copy_columns(gpu, &curves[1], &features, asr.cols + 1)?;
        let operand = gpu.alloc(DType::F16, batch, rows, asr.cols, 0);
        cast(gpu, asr, &operand, Activation::NONE)?;
        let residual = gpu.alloc(DType::F32, batch, rows, self.asr_res.outputs(), 0);
        self.asr_res.run(gpu, &operand, &residual, false)?;
        let mut value = gpu.alloc(DType::F32, batch, rows, self.encode.outputs(), 0);
        self.encode.run(gpu, &features, reference, &value)?;
        let joined = gpu.alloc(DType::F32, batch, rows, value.cols + residual.cols + 2, 0);
        for (index, block) in self.decode.iter().enumerate() {
            copy_columns(gpu, &value, &joined, 0)?;
            copy_columns(gpu, &residual, &joined, value.cols)?;
            copy_columns(gpu, &curves[0], &joined, value.cols + residual.cols)?;
            copy_columns(gpu, &curves[1], &joined, value.cols + residual.cols + 1)?;
            value = if index == self.decode.len() - 1 { *output } else { gpu.alloc(DType::F32, batch, rows, block.outputs(), 0) };
            block.run(gpu, &joined, reference, &value)?;
        }
        gpu.release(mark);
        Ok(())
    }
}
