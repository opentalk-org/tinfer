use crate::Result;
use crate::gpu::ops::{Activation, LayerNorm, Lengths, Linear, Lstm, add_row, cast, copy_columns, sigmoid_sum};
use crate::gpu::{DType, Gpu, Tensor, Weights};

const WIDTH: usize = 512;
const STYLE: usize = 128;

/// The prosody predictor's token half: three LSTM and AdaLayerNorm layers over the BERT
/// features with the style appended to every token, then an LSTM and a projection whose
/// summed sigmoids are each token's duration in frames.
pub struct Duration {
    layers: Vec<(Lstm, LayerNorm)>,
    lstm: Lstm,
    projection: Linear,
}

impl Duration {
    pub fn load(weights: &Weights) -> Result<Self> {
        let layers = (0..3)
            .map(|index| {
                let prefix = "predictor.text_encoder.lstms";
                Ok((
                    Lstm::load(weights, &format!("{prefix}.{}", 2 * index))?,
                    LayerNorm::styled(weights, &format!("{prefix}.{}", 2 * index + 1))?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            lstm: Lstm::load(weights, "predictor.lstm")?,
            projection: Linear::load(weights, "predictor.duration_proj.linear_layer", true)?,
        })
    }

    /// Writes `features` (`[B, T, 512]`) and the style (`[B, 1, 128]`) side by side into the
    /// zeroed `output` `[B, T, 640]`, padding rows left at zero.
    fn append_style(gpu: &mut Gpu, features: &Tensor, style: &Tensor, output: &Tensor, lengths: Lengths) -> Result<()> {
        gpu.zero(output)?;
        copy_columns(gpu, features, output, 0)?;
        add_row(gpu, output, style, WIDTH, lengths)
    }

    /// `bert` fp32 `[B, T, 512]` (the projected BERT features), `style` fp32 `[B, 1, 128]`;
    /// `encoded` fp32 `[B, T, 640]` and `durations` fp32 `[B, T]`.
    pub fn run(&self, gpu: &mut Gpu, bert: &Tensor, style: &Tensor, lengths: Lengths, encoded: &Tensor, durations: &Tensor) -> Result<()> {
        let (batch, rows) = (bert.batch, bert.rows);
        let mark = gpu.mark();
        let style_operand = gpu.alloc(DType::F16, batch, 1, STYLE, 0);
        cast(gpu, style, &style_operand, Activation::NONE)?;
        // Padding rows of the first input are never read: the LSTMs stop at each item's length.
        Self::append_style(gpu, bert, style, encoded, lengths)?;
        for (lstm, norm) in &self.layers {
            let layer = gpu.mark();
            let operand = gpu.alloc(DType::F16, batch, rows, WIDTH + STYLE, 0);
            cast(gpu, encoded, &operand, Activation::NONE)?;
            let hidden = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
            lstm.run(gpu, &operand, &hidden, Some(lengths.0))?;
            let normalized = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
            norm.run(gpu, &hidden, Some(&style_operand), &normalized, Activation::NONE, lengths)?;
            Self::append_style(gpu, &normalized, style, encoded, lengths)?;
            gpu.release(layer);
        }
        let operand = gpu.alloc(DType::F16, batch, rows, WIDTH + STYLE, 0);
        cast(gpu, encoded, &operand, Activation::NONE)?;
        let hidden = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
        self.lstm.run(gpu, &operand, &hidden, Some(lengths.0))?;
        let hidden_operand = gpu.alloc(DType::F16, batch, rows, WIDTH, 0);
        cast(gpu, &hidden, &hidden_operand, Activation::NONE)?;
        let logits = gpu.alloc(DType::F32, batch, rows, self.projection.outputs(), 0);
        self.projection.run(gpu, &hidden_operand, logits.ptr, logits.cols)?;
        sigmoid_sum(gpu, &logits, durations)?;
        gpu.release(mark);
        Ok(())
    }
}
