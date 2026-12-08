use crate::Result;
use crate::gpu::ops::{View, blocks};
use crate::gpu::{DType, Gpu, Tensor, Weights};

/// Audio samples per F0 frame; F0 runs at twice the 25 ms frame rate.
pub const SAMPLES_PER_CURVE: usize = 300;
const FFT_HOP: usize = 5;

#[repr(C)]
#[derive(Clone, Copy)]
struct HarmonicPhasesParams {
    f0: View,
    start: u64,
    cores: u64,
    phases: u64,
    next: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScaleF0Params {
    f0: View,
    factors: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HarmonicSourceParams {
    f0: View,
    phases: u64,
    seeds: u64,
    weight: u64,
    bias: u64,
    source: u64,
    samples: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StftParams {
    source: u64,
    window: u64,
    output: View,
    samples: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IstftParams {
    spectrum: View,
    window: u64,
    cores: u64,
    audio: u64,
    frame_samples: i32,
    count: i32,
}

/// The generator's excitation, a harmonic-plus-noise source from F0, and its STFT, plus the
/// inverse STFT that turns the generator's output into audio.
pub struct Source {
    weight: Tensor,
    bias: Tensor,
    window: Tensor,
}

impl Source {
    pub fn load(weights: &Weights) -> Result<Self> {
        Ok(Self {
            weight: weights.matrix("decoder.generator.m_source.l_linear.weight")?,
            bias: weights.vector("decoder.generator.m_source.l_linear.bias")?,
            window: weights.vector("decoder.generator.stft.window")?,
        })
    }

    /// STFT frames of a window's source: one per hop, plus one.
    pub fn frames(curve_rows: usize) -> usize {
        curve_rows * SAMPLES_PER_CURVE / FFT_HOP + 1
    }

    /// Multiplies each item's F0 curve, fp32 `[B, R, 1]`, by its factor in `factors` fp32 `[B, 1, 1]`.
    pub fn scale_pitch(&self, gpu: &mut Gpu, f0: &Tensor, factors: &Tensor) -> Result<()> {
        let params = ScaleF0Params { f0: View::from(f0), factors: factors.ptr };
        gpu.launch("scale_f0", blocks(f0.batch * f0.rows), 256, params)
    }

    /// `f0` fp32 `[B, R, 1]`; `start` and `next` fp32 `[B, 1, 9]` phases before and after the
    /// core, whose first frame and frame count `cores` i32 `[B, 1, 2]` holds; `seeds` u64 `[B]`
    /// of the window's first sample; `harmonic` fp16
    /// `[B, frames(R), 22]` with a halo for the convolution reading it.
    pub fn harmonic(
        &self,
        gpu: &mut Gpu,
        f0: &Tensor,
        start: &Tensor,
        cores: &Tensor,
        seeds: &Tensor,
        next: &Tensor,
        harmonic: &Tensor,
    ) -> Result<()> {
        let (batch, samples) = (f0.batch, f0.rows * SAMPLES_PER_CURVE);
        assert_eq!(harmonic.rows, Self::frames(f0.rows), "harmonic frames");
        let mark = gpu.mark();
        let phases = gpu.alloc(DType::F32, batch, f0.rows, 9, 0);
        let params = HarmonicPhasesParams {
            f0: View::from(f0),
            start: start.ptr,
            cores: cores.ptr,
            phases: phases.ptr,
            next: next.ptr,
        };
        gpu.launch("harmonic_phases", [batch as u32, 1, 1], 32, params)?;
        let source = gpu.alloc(DType::F32, batch, 1, samples, 0);
        let params = HarmonicSourceParams {
            f0: View::from(f0),
            phases: phases.ptr,
            seeds: seeds.ptr,
            weight: self.weight.ptr,
            bias: self.bias.ptr,
            source: source.ptr,
            samples: samples as i32,
        };
        gpu.launch("harmonic_source", blocks(batch * samples), 256, params)?;
        let params = StftParams { source: source.ptr, window: self.window.ptr, output: View::from(harmonic), samples: samples as i32 };
        gpu.launch("stft20", blocks(batch * harmonic.padded_rows()), 256, params)?;
        gpu.release(mark);
        Ok(())
    }

    /// `spectrum` fp32 `[B, F, 22]` (log-magnitudes, then phases before their sine) to the
    /// centred inverse's `audio.cols` samples from the first of each item's core, whose first
    /// frame `cores` i32 `[B, 1, 2]` holds, into fp32 `audio` `[B, 1, n]`.
    pub fn inverse(&self, gpu: &mut Gpu, spectrum: &Tensor, cores: &Tensor, audio: &Tensor) -> Result<()> {
        let params = IstftParams {
            spectrum: View::from(spectrum),
            window: self.window.ptr,
            cores: cores.ptr,
            audio: audio.ptr,
            frame_samples: (2 * SAMPLES_PER_CURVE) as i32,
            count: audio.cols as i32,
        };
        gpu.launch("istft20", blocks(audio.batch * audio.cols), 256, params)
    }
}
