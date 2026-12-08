//! StyleTTS2 on the native CUDA runtime.

mod backbone;
#[cfg(test)]
mod bench;
mod blocks;
mod encoder;
mod generator;
mod prosody;
mod source;
mod window;

#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;

use std::path::Path;

use backbone::Backbone;
pub use encoder::{Encoder, EncoderInput, EncoderRunner, StyleControls};
use generator::Generator;
use prosody::Prosody;
use source::Source;
pub use window::{Decoder, WindowInput};

use crate::Result;
use crate::gpu::ops::{Activation, cast};
use crate::gpu::{Context, DType, Gpu, Tensor, Weights};

/// Per-token features the encoder leaves in the row pool for the decoder: text-encoder
/// features, then duration-encoder features.
pub const TEXT: usize = 512;
pub const ENCODING: usize = 640;
pub const FEATURES: usize = TEXT + ENCODING;

/// Frames in a decoder window: context before, the frames it renders, and context after.
pub const WINDOW_FRAMES: usize = 176;
pub const WINDOW_PRE: usize = 32;
pub const WINDOW_CORE: usize = 128;
pub const SAMPLES_PER_FRAME: usize = 600;

pub struct Network {
    /// Owns the device memory every layer's tensors point into.
    _weights: Weights,
    pub(super) encoder: Encoder,
    prosody: Prosody,
    backbone: Backbone,
    generator: Generator,
    source: Source,
}

impl Network {
    pub fn load(context: Context, path: &Path) -> Result<Self> {
        let weights = Weights::load(context, path)?;
        Ok(Self {
            encoder: Encoder::load(&weights)?,
            prosody: Prosody::load(&weights)?,
            backbone: Backbone::load(&weights)?,
            generator: Generator::load(context, &weights)?,
            source: Source::load(&weights)?,
            _weights: weights,
        })
    }

    /// Renders one decoder window per item from `io`'s inputs into its outputs, with launches
    /// only, so it can be captured as a graph.
    fn compute(&self, gpu: &mut Gpu, io: &window::Buffers) -> Result<()> {
        let batch = io.encoding.batch;
        let mark = gpu.mark();
        let half = |gpu: &mut Gpu, tensor: &Tensor| -> Result<Tensor> {
            let operand = gpu.alloc(DType::F16, tensor.batch, tensor.rows, tensor.cols, 0);
            cast(gpu, tensor, &operand, Activation::NONE)?;
            Ok(operand)
        };
        let encoding = half(gpu, &io.encoding)?;
        let style = half(gpu, &io.style)?;
        let reference = half(gpu, &io.reference)?;
        let curves = 2 * WINDOW_FRAMES;
        let f0 = gpu.alloc(DType::F32, batch, curves, 1, 0);
        let energy = gpu.alloc(DType::F32, batch, curves, 1, 0);
        self.prosody.run(gpu, &encoding, &style, &f0, &energy)?;
        self.source.scale_pitch(gpu, &f0, &io.pitch)?;
        let harmonic = gpu.alloc(DType::F16, batch, Source::frames(curves), 22, self.generator.harmonic_halo());
        self.source.harmonic(gpu, &f0, &io.phase, &io.cores, &io.seeds, &io.next, &harmonic)?;
        let decoded = gpu.alloc(DType::F32, batch, curves, 512, 0);
        self.backbone.run(gpu, &io.asr, &f0, &energy, &reference, &decoded)?;
        let spectrum = gpu.alloc(DType::F32, batch, Source::frames(curves), 22, 0);
        self.generator.run(gpu, &decoded, &harmonic, &reference, &spectrum)?;
        self.source.inverse(gpu, &spectrum, &io.cores, &io.audio)?;
        gpu.release(mark);
        Ok(())
    }
}
