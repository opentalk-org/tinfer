//! The token half of StyleTTS2: text and BERT features, the diffused style, and durations.

mod albert;
mod diffusion;
mod duration;
mod io;
mod runner;
mod text;
mod transformer;

#[cfg(test)]
mod tests;

use albert::Albert;
use diffusion::{Conditioning, Diffusion};
use duration::Duration;
use io::Io;
pub use runner::EncoderRunner;
use text::TextEncoder;

use super::{ENCODING, TEXT};
use crate::Result;
use crate::gpu::ops::{Activation, Lengths, Linear, cast, scatter_rows};
use crate::gpu::{DType, Gpu, RowTable, Weights};

const STYLE: usize = 256;

/// The style controls that vary by item, `[B]` each unless noted.
pub struct StyleControls<'a> {
    /// Classifier-free guidance scale.
    pub scale: &'a [f32],
    /// Weight of the sampled style against the reference: acoustic half, prosodic half.
    pub alpha: &'a [f32],
    pub beta: &'a [f32],
    /// Whether to sample a style at all, rather than use the reference.
    pub use_diffusion: &'a [i32],
    /// Whether `previous` (`[B, 256]`) holds the last sentence's style, mixed in by `interpolation`.
    pub has_previous: &'a [i32],
    pub previous: &'a [f32],
    pub interpolation: &'a [f32],
}

/// One utterance per item, host data, token rows padded to the longest.
pub struct EncoderInput<'a> {
    pub batch: usize,
    /// int32 `[B, T]` token ids and `[B]` real lengths.
    pub tokens: &'a [i32],
    pub lengths: &'a [i32],
    /// `[B]`: the row pool row each item's first token is written to.
    pub targets: &'a [i32],
    /// `[B, 256]`: the voice's reference style.
    pub reference: &'a [f32],
    /// `[B, 256]` starting noise and `[B, steps, 256]` ancestral noise, `steps = sigmas - 1`.
    pub noise: &'a [f32],
    pub step_noise: &'a [f32],
    pub sigmas: &'a [f32],
    pub controls: StyleControls<'a>,
}

/// What the host needs back; the per-token features stay in the row pool.
pub struct EncoderOutput {
    /// Per item, frames per token before rounding and speed, one per real token.
    pub durations: Vec<Vec<f32>>,
    /// `[B, 128]` prosodic style and `[B, 128]` acoustic reference.
    pub style: Vec<f32>,
    pub reference: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StyleBlendParams {
    candidate: u64,
    reference: u64,
    previous: u64,
    use_diffusion: u64,
    has_previous: u64,
    interpolation: u64,
    alpha: u64,
    beta: u64,
    acoustic: u64,
    prosodic: u64,
}

pub struct Encoder {
    text: TextEncoder,
    albert: Albert,
    bert_encoder: Linear,
    diffusion: Diffusion,
    duration: Duration,
}

impl Encoder {
    pub fn load(weights: &Weights) -> Result<Self> {
        Ok(Self {
            text: TextEncoder::load(weights)?,
            albert: Albert::load(weights)?,
            bert_encoder: Linear::load(weights, "bert_encoder", true)?,
            diffusion: Diffusion::load(weights)?,
            duration: Duration::load(weights)?,
        })
    }

    /// The token half for `io`'s items, with launches only, so it can be captured as a graph.
    fn compute(&self, gpu: &mut Gpu, io: &Io, sigmas: &[f32], pool: RowTable) -> Result<()> {
        let (batch, rows) = (io.tokens.batch, io.tokens.rows);
        let steps = sigmas.len() - 1;
        assert_eq!(io.step_noise.len(), steps, "one ancestral noise per diffusion step");
        let mark = gpu.mark();
        let lengths = Lengths(io.lengths.ptr);
        let text = gpu.alloc(DType::F32, batch, rows, TEXT, 0);
        self.text.run(gpu, io.tokens.ptr, lengths, &text)?;
        let bert = gpu.alloc(DType::F32, batch, rows, 768, 0);
        self.albert.run(gpu, io.tokens.ptr, lengths, &bert)?;
        let operand = gpu.alloc(DType::F16, batch, rows, 768, 0);
        cast(gpu, &bert, &operand, Activation::NONE)?;
        let projected = gpu.alloc(DType::F32, batch, rows, self.bert_encoder.outputs(), 0);
        self.bert_encoder.run(gpu, &operand, projected.ptr, projected.cols)?;
        let sampled = (0..steps).map(|_| gpu.alloc(DType::F32, batch, 1, STYLE, 0)).collect::<Vec<_>>();
        let condition = Conditioning { bert: &bert, reference: &io.reference, scale: &io.scale, lengths };
        self.diffusion.sample(gpu, &io.noise, &io.step_noise, sigmas, &condition, &sampled)?;
        let params = StyleBlendParams {
            candidate: sampled[steps - 1].ptr,
            reference: io.reference.ptr,
            previous: io.previous.ptr,
            use_diffusion: io.use_diffusion.ptr,
            has_previous: io.has_previous.ptr,
            interpolation: io.interpolation.ptr,
            alpha: io.alpha.ptr,
            beta: io.beta.ptr,
            acoustic: io.acoustic.ptr,
            prosodic: io.style.ptr,
        };
        gpu.launch("style_blend", [batch as u32, 1, 1], STYLE as u32, params)?;
        let encoded = gpu.alloc(DType::F32, batch, rows, ENCODING, 0);
        self.duration.run(gpu, &projected, &io.style, lengths, &encoded, &io.durations)?;
        scatter_rows(gpu, &text, io.lengths.ptr, io.targets.ptr, pool, 0)?;
        scatter_rows(gpu, &encoded, io.lengths.ptr, io.targets.ptr, pool, TEXT)?;
        gpu.release(mark);
        Ok(())
    }
}
