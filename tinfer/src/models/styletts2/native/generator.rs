use super::blocks::SnakeBlock;
use crate::Result;
use crate::gpu::ops::{Activation, Conv, ConvInput, ConvOutput, StackedLinear, Statistics, TransposedConv, cast, statistics};
use crate::gpu::{Context, DType, Gpu, Tensor, Weights};

const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
/// Chunk rows of the statistics taken by a standalone pass rather than a convolution epilogue.
const STATISTICS_ROWS: usize = 128;

struct Stage {
    noise_conv: Conv,
    noise_block: SnakeBlock,
    up: TransposedConv,
    blocks: [SnakeBlock; 3],
}

impl Stage {
    /// The Snake blocks in the order they run.
    fn snake_blocks(&self) -> impl Iterator<Item = &SnakeBlock> {
        std::iter::once(&self.noise_block).chain(&self.blocks)
    }
}

/// The iSTFTNet generator: two upsampling stages, each adding the convolved harmonic source and
/// averaging three Snake residual blocks, then a convolution to an STFT spectrum.
pub struct Generator {
    stages: [Stage; 2],
    post: Conv,
    /// Every Snake block norm's style projection, in run order, as one product per window.
    projections: StackedLinear,
}

impl Generator {
    pub fn load(context: Context, weights: &Weights) -> Result<Self> {
        let prefix = "decoder.generator";
        let stage = |index: usize,
                     stride: usize,
                     padding: usize,
                     noise_stride: usize,
                     noise_padding: usize,
                     noise_kernel: usize|
         -> Result<Stage> {
            let block = |offset: usize| {
                SnakeBlock::load(weights, &format!("{prefix}.resblocks.{}", index * 3 + offset), KERNELS[offset], DILATIONS)
            };
            Ok(Stage {
                noise_conv: Conv::load(weights, &format!("{prefix}.noise_convs.{index}"), true, 1, noise_stride, noise_padding)?,
                noise_block: SnakeBlock::load(weights, &format!("{prefix}.noise_res.{index}"), noise_kernel, DILATIONS)?,
                up: TransposedConv::load(weights, &format!("{prefix}.ups.{index}"), stride, padding)?,
                blocks: [block(0)?, block(1)?, block(2)?],
            })
        };
        let stages = [stage(0, 10, 5, 6, 3, 7)?, stage(1, 6, 3, 1, 0, 11)?];
        let norms =
            stages.iter().flat_map(Stage::snake_blocks).flat_map(SnakeBlock::norms).map(|norm| norm.projection()).collect::<Vec<_>>();
        let projections = StackedLinear::new(context, &norms)?;
        Ok(Self { stages, post: Conv::load(weights, &format!("{prefix}.conv_post"), true, 1, 1, 3)?, projections })
    }

    /// The halo the harmonic operand needs: the widest padding of the convolutions reading it.
    pub fn harmonic_halo(&self) -> usize {
        self.stages.iter().map(|stage| stage.noise_conv.padding).max().expect("two stages")
    }

    /// `value` fp32 `[B, T, 512]` at twice the frame rate, `harmonic` fp16 from `Source`,
    /// `reference` fp16 `[B, 1, 128]`; `spectrum` fp32 `[B, frames, 22]`.
    pub fn run(&self, gpu: &mut Gpu, value: &Tensor, harmonic: &Tensor, reference: &Tensor, spectrum: &Tensor) -> Result<()> {
        let mark = gpu.mark();
        let projections = gpu.alloc(DType::F32, value.batch, 1, self.projections.outputs(), 0);
        self.projections.run(gpu, reference, &projections)?;
        let mut column = 0;
        let mut value = *value;
        for (index, stage) in self.stages.iter().enumerate() {
            let reflect = index == self.stages.len() - 1;
            let rows = stage.up.output_rows(value.rows) + usize::from(reflect);
            let source = gpu.alloc(DType::F32, value.batch, rows, stage.noise_conv.outputs(), 0);
            stage.noise_conv.run(gpu, harmonic, &source, false)?;
            let source_statistics = Statistics::alloc(gpu, value.batch, rows, source.cols, STATISTICS_ROWS);
            statistics(gpu, &source, &source_statistics)?;
            stage.noise_block.run(gpu, &source, &source_statistics, &projections, column, &source, ConvOutput::new(&source, None))?;
            column += stage.noise_block.projected();
            // The upsampled signal plus the source, in place of the source.
            let input = ConvInput { tensor: &value, coefficients: None, activation: Activation::leaky(0.1) };
            stage.up.run(gpu, input, ConvOutput { addend: Some(&source), ..ConvOutput::new(&source, None) }, reflect)?;
            let upsampled = source;
            let upsampled_statistics = Statistics::alloc(gpu, value.batch, rows, upsampled.cols, STATISTICS_ROWS);
            statistics(gpu, &upsampled, &upsampled_statistics)?;
            // The three blocks' running states and their average stay fp16, like the activations
            // between their convolutions: they are read and written once per convolution.
            let sum = gpu.alloc(DType::F16, value.batch, rows, upsampled.cols, 0);
            let branch = gpu.alloc(DType::F16, value.batch, rows, upsampled.cols, 0);
            for (offset, block) in stage.blocks.iter().enumerate() {
                let scale = if offset == stage.blocks.len() - 1 { 1.0 / stage.blocks.len() as f32 } else { 1.0 };
                let output = ConvOutput { tensor: &sum, addend: None, accumulate: offset > 0, scale, statistics: None };
                block.run(gpu, &upsampled, &upsampled_statistics, &projections, column, &branch, output)?;
                column += block.projected();
            }
            value = sum;
        }
        let operand = gpu.alloc(DType::F16, value.batch, value.rows, value.cols, self.post.padding);
        cast(gpu, &value, &operand, Activation::leaky(0.01))?;
        self.post.run(gpu, &operand, spectrum, false)?;
        gpu.release(mark);
        Ok(())
    }
}
