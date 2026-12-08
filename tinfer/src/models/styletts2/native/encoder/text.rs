use crate::Result;
use crate::gpu::ops::{Activation, Conv, LayerNorm, Lengths, Lstm, embedding};
use crate::gpu::{DType, Gpu, Tensor, Weights};

const WIDTH: usize = 512;

/// The acoustic text encoder: token embeddings, three 5-tap convolutions each with a channel
/// layer norm and leaky ReLU (0.2), and a bidirectional LSTM, padding kept at zero throughout.
pub struct TextEncoder {
    table: Tensor,
    layers: Vec<(Conv, LayerNorm)>,
    lstm: Lstm,
}

impl TextEncoder {
    pub fn load(weights: &Weights) -> Result<Self> {
        let layers = (0..3)
            .map(|index| {
                let prefix = format!("text_encoder.cnn.{index}");
                Ok((
                    Conv::load(weights, &format!("{prefix}.0"), true, 1, 1, 2)?,
                    LayerNorm::learned(weights, &format!("{prefix}.1.gamma"), &format!("{prefix}.1.beta"), 1e-5)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self { table: weights.matrix("text_encoder.embedding.weight")?, layers, lstm: Lstm::load(weights, "text_encoder.lstm")? })
    }

    /// `tokens` int32 `[B, T]`; `output` fp32 `[B, T, 512]`.
    pub fn run(&self, gpu: &mut Gpu, tokens: u64, lengths: Lengths, output: &Tensor) -> Result<()> {
        let (batch, rows) = (output.batch, output.rows);
        let mark = gpu.mark();
        let mut value = gpu.alloc(DType::F16, batch, rows, WIDTH, 2);
        embedding(gpu, Some(tokens), &self.table, None, None, &value, lengths)?;
        for (index, (conv, norm)) in self.layers.iter().enumerate() {
            let hidden = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
            conv.run(gpu, &value, &hidden, false)?;
            let halo = if index + 1 == self.layers.len() { 0 } else { 2 };
            value = gpu.alloc(DType::F16, batch, rows, WIDTH, halo);
            norm.run(gpu, &hidden, None, &value, Activation::leaky(0.2), lengths)?;
        }
        self.lstm.run(gpu, &value, output, Some(lengths.0))?;
        gpu.release(mark);
        Ok(())
    }
}
