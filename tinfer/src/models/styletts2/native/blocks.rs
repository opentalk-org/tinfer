use std::f32::consts::FRAC_1_SQRT_2;

use crate::Result;
use crate::gpu::ops::{Activation, AdaIn, Conv, ConvInput, ConvOutput, DepthwiseUpsample, STATISTICS_ROWS, Statistics, cast, residual};
use crate::gpu::{DType, Gpu, Tensor, Weights};

/// AdainResBlk1d: two AdaIN, leaky ReLU (0.2) and 3-tap convolution stages, an optional
/// depthwise 2× upsampling in the residual path with nearest repetition in the shortcut, a
/// learned 1×1 shortcut when the widths differ, and the sum scaled by 1/√2.
pub struct ResidualBlock {
    norm1: AdaIn,
    norm2: AdaIn,
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
    upsample: Option<DepthwiseUpsample>,
}

impl ResidualBlock {
    pub fn load(weights: &Weights, prefix: &str, upsample: bool) -> Result<Self> {
        let conv1 = Conv::load(weights, &format!("{prefix}.conv1"), true, 1, 1, 1)?;
        let norm1 = AdaIn::load(weights, &format!("{prefix}.norm1"))?;
        let shortcut = if norm1.channels() == conv1.outputs() {
            None
        } else {
            Some(Conv::load(weights, &format!("{prefix}.conv1x1"), false, 1, 1, 0)?)
        };
        Ok(Self {
            norm1,
            norm2: AdaIn::load(weights, &format!("{prefix}.norm2"))?,
            conv1,
            conv2: Conv::load(weights, &format!("{prefix}.conv2"), true, 1, 1, 1)?,
            shortcut,
            upsample: if upsample { Some(DepthwiseUpsample::load(weights, &format!("{prefix}.pool"))?) } else { None },
        })
    }

    pub fn outputs(&self) -> usize {
        self.conv2.outputs()
    }

    pub fn output_rows(&self, rows: usize) -> usize {
        if self.upsample.is_some() { 2 * rows } else { rows }
    }

    /// `input` fp32 `[B, T, Cin]`, `style` fp16 `[B, 1, S]`, `output` fp32 `[B, T', Cout]`.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, style: &Tensor, output: &Tensor) -> Result<()> {
        let (batch, rows) = (input.batch, self.output_rows(input.rows));
        let mark = gpu.mark();
        let normalized = gpu.alloc(DType::F16, batch, rows, input.cols, 1);
        match &self.upsample {
            Some(upsample) => {
                let activated = gpu.alloc(DType::F32, batch, input.rows, input.cols, 0);
                self.norm1.run(gpu, input, style, &activated, Activation::leaky(0.2))?;
                upsample.run(gpu, &activated, &normalized)?;
            }
            None => self.norm1.run(gpu, input, style, &normalized, Activation::leaky(0.2))?,
        }
        let hidden = gpu.alloc(DType::F32, batch, rows, self.conv1.outputs(), 0);
        self.conv1.run(gpu, &normalized, &hidden, false)?;
        let normalized = gpu.alloc(DType::F16, batch, rows, hidden.cols, 1);
        self.norm2.run(gpu, &hidden, style, &normalized, Activation::leaky(0.2))?;
        let path = gpu.alloc(DType::F32, batch, rows, self.outputs(), 0);
        self.conv2.run(gpu, &normalized, &path, false)?;
        let upsampled = self.upsample.is_some();
        match &self.shortcut {
            Some(shortcut) => {
                let operand = gpu.alloc(DType::F16, batch, input.rows, input.cols, 0);
                cast(gpu, input, &operand, Activation::NONE)?;
                let projected = gpu.alloc(DType::F32, batch, input.rows, self.outputs(), 0);
                shortcut.run(gpu, &operand, &projected, false)?;
                residual(gpu, &path, &projected, output, upsampled, FRAC_1_SQRT_2)?;
            }
            None => residual(gpu, &path, input, output, upsampled, FRAC_1_SQRT_2)?,
        }
        gpu.release(mark);
        Ok(())
    }
}

struct SnakeStage {
    norm1: AdaIn,
    alpha1: Tensor,
    conv1: Conv,
    norm2: AdaIn,
    alpha2: Tensor,
    conv2: Conv,
}

/// AdaINResBlock1 of the iSTFTNet generator: three stages of AdaIN, Snake, dilated convolution,
/// AdaIN, Snake, convolution, each added back into the input.
pub struct SnakeBlock {
    stages: Vec<SnakeStage>,
}

impl SnakeBlock {
    pub fn load(weights: &Weights, prefix: &str, kernel: usize, dilations: [usize; 3]) -> Result<Self> {
        let stages = dilations
            .iter()
            .enumerate()
            .map(|(index, dilation)| {
                Ok(SnakeStage {
                    norm1: AdaIn::load(weights, &format!("{prefix}.adain1.{index}"))?,
                    alpha1: weights.vector(&format!("{prefix}.alpha1.{index}"))?,
                    conv1: Conv::load(weights, &format!("{prefix}.convs1.{index}"), true, *dilation, 1, dilation * (kernel - 1) / 2)?,
                    norm2: AdaIn::load(weights, &format!("{prefix}.adain2.{index}"))?,
                    alpha2: weights.vector(&format!("{prefix}.alpha2.{index}"))?,
                    conv2: Conv::load(weights, &format!("{prefix}.convs2.{index}"), true, 1, 1, (kernel - 1) / 2)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { stages })
    }

    /// The norms in the order `run` applies them, for stacking their style projections.
    pub fn norms(&self) -> impl Iterator<Item = &AdaIn> {
        self.stages.iter().flat_map(|stage| [&stage.norm1, &stage.norm2])
    }

    /// Columns of its norms' style projections.
    pub fn projected(&self) -> usize {
        self.norms().map(|norm| 2 * norm.channels()).sum()
    }

    /// Runs on `input` `[B, T, C]` with `input_statistics` of it; `projections` holds the
    /// norms' style projections in `norms()` order from column `column`. `value` holds the
    /// stages' running result (it may be `input`), and the last stage's goes to `output`. Each
    /// norm runs as coefficients the next convolution applies on load, from statistics the
    /// previous convolution wrote; intermediate activations are fp16.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        input: &Tensor,
        input_statistics: &Statistics,
        projections: &Tensor,
        column: usize,
        value: &Tensor,
        output: ConvOutput,
    ) -> Result<()> {
        let mark = gpu.mark();
        let (batch, rows, channels) = (input.batch, input.rows, input.cols);
        let value_statistics = Statistics::alloc(gpu, batch, rows, channels, STATISTICS_ROWS);
        let hidden_statistics = Statistics::alloc(gpu, batch, rows, channels, STATISTICS_ROWS);
        let coefficients = gpu.alloc(DType::F32, batch, 1, 2 * channels, 0);
        let hidden = gpu.alloc(DType::F16, batch, rows, channels, 0);
        let mut output = Some(output);
        let mut column = column;
        for (index, stage) in self.stages.iter().enumerate() {
            let (source, statistics) = if index == 0 { (input, input_statistics) } else { (value, &value_statistics) };
            stage.norm1.coefficients(gpu, statistics, projections, column, &coefficients)?;
            column += 2 * channels;
            let conv_input = ConvInput { tensor: source, coefficients: Some(&coefficients), activation: Activation::snake(&stage.alpha1) };
            stage.conv1.fused(gpu, conv_input, ConvOutput::new(&hidden, Some(&hidden_statistics)))?;
            stage.norm2.coefficients(gpu, &hidden_statistics, projections, column, &coefficients)?;
            column += 2 * channels;
            let conv_input = ConvInput { tensor: &hidden, coefficients: Some(&coefficients), activation: Activation::snake(&stage.alpha2) };
            let result = match index == self.stages.len() - 1 {
                true => ConvOutput { addend: Some(source), ..output.take().expect("one last stage") },
                false => ConvOutput { addend: Some(source), ..ConvOutput::new(value, Some(&value_statistics)) },
            };
            stage.conv2.fused(gpu, conv_input, result)?;
        }
        gpu.release(mark);
        Ok(())
    }
}
