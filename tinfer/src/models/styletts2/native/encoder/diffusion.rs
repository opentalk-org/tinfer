use super::transformer::StyleTransformer;
use crate::Result;
use crate::gpu::ops::{Activation, Lengths, Linear, View, axpby, blocks, cast, embedding};
use crate::gpu::{DType, Gpu, Tensor, Weights};

const STYLE: usize = 256;
const MAPPING: usize = 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct TimeMappingParams {
    time: f32,
    frequencies: u64,
    weight: u64,
    bias: u64,
    output: View,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenoiseParams {
    conditional: u64,
    unconditional: u64,
    value: u64,
    scale: u64,
    skip: f32,
    out: f32,
    output: u64,
    batch: i32,
    width: i32,
}

/// The sampled style vector's inputs that vary by item, on the device.
pub struct Conditioning<'a> {
    /// fp32 `[B, T, 768]`: the BERT features the style is sampled for.
    pub bert: &'a Tensor,
    /// fp32 `[B, 1, 256]`: the voice's reference style.
    pub reference: &'a Tensor,
    /// fp32 `[B]`: classifier-free guidance scales.
    pub scale: &'a Tensor,
    pub lengths: Lengths,
}

/// Style diffusion: a K-diffusion denoiser around `StyleTransformer` with classifier-free
/// guidance against positional embeddings, sampled with the ADPM2 ancestral sampler.
pub struct Diffusion {
    network: StyleTransformer,
    frequencies: Tensor,
    time: (Tensor, Tensor),
    features: Linear,
    mapping: [Linear; 2],
    fixed: Tensor,
    sigma_data: f32,
}

impl Diffusion {
    pub fn load(weights: &Weights) -> Result<Self> {
        let net = "diffusion.diffusion.net";
        Ok(Self {
            network: StyleTransformer::load(weights)?,
            frequencies: weights.vector(&format!("{net}.to_time.0.0.weights"))?,
            time: (weights.matrix(&format!("{net}.to_time.0.1.weight"))?, weights.vector(&format!("{net}.to_time.0.1.bias"))?),
            features: Linear::load(weights, &format!("{net}.to_features.0"), true)?,
            mapping: [
                Linear::load(weights, &format!("{net}.to_mapping.0"), true)?,
                Linear::load(weights, &format!("{net}.to_mapping.2"), true)?,
            ],
            fixed: weights.matrix(&format!("{net}.fixed_embedding.embedding.weight"))?,
            sigma_data: weights.scalar("diffusion.sigma_data")?,
        })
    }

    /// The per-item mapping the network adds before each block: GELU MLP over the time
    /// embedding plus the projected reference.
    fn mapping(&self, gpu: &mut Gpu, time: f32, reference: &Tensor, output: &Tensor) -> Result<()> {
        let batch = reference.batch;
        let mark = gpu.mark();
        let params = TimeMappingParams {
            time,
            frequencies: self.frequencies.ptr,
            weight: self.time.0.ptr,
            bias: self.time.1.ptr,
            output: View::from(output),
        };
        gpu.launch("time_mapping", blocks(batch * MAPPING), 256, params)?;
        let projected = gpu.alloc(DType::F32, batch, 1, MAPPING, 0);
        self.features.run(gpu, reference, projected.ptr, MAPPING)?;
        cast(gpu, &projected, &projected, Activation::GELU)?;
        axpby(gpu, 1.0, output, 1.0, &projected, &projected)?;
        let operand = gpu.alloc(DType::F16, batch, 1, MAPPING, 0);
        cast(gpu, &projected, &operand, Activation::NONE)?;
        self.mapping[0].run(gpu, &operand, projected.ptr, MAPPING)?;
        cast(gpu, &projected, &operand, Activation::GELU)?;
        self.mapping[1].run(gpu, &operand, output.ptr, MAPPING)?;
        cast(gpu, output, output, Activation::GELU)?;
        gpu.release(mark);
        Ok(())
    }

    /// The guided denoised estimate of `value` `[B, 1, 256]` at noise level `sigma`.
    fn denoise(
        &self,
        gpu: &mut Gpu,
        value: &Tensor,
        sigma: f32,
        condition: &Conditioning,
        reference: &Tensor,
        fixed: &Tensor,
        output: &Tensor,
    ) -> Result<()> {
        let batch = value.batch;
        let data = self.sigma_data;
        let total = sigma * sigma + data * data;
        let (skip, out, input) = (data * data / total, sigma * data / total.sqrt(), 1.0 / total.sqrt());
        let mark = gpu.mark();
        let mapping = gpu.alloc(DType::F32, batch, 1, MAPPING, 0);
        self.mapping(gpu, sigma.ln() * 0.25, reference, &mapping)?;
        let noisy = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        axpby(gpu, input, value, 0.0, value, &noisy)?;
        let conditional = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        self.network.run(gpu, &noisy, condition.bert, &mapping, reference, condition.lengths, &conditional)?;
        let unconditional = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        self.network.run(gpu, &noisy, fixed, &mapping, reference, condition.lengths, &unconditional)?;
        let params = DenoiseParams {
            conditional: conditional.ptr,
            unconditional: unconditional.ptr,
            value: value.ptr,
            scale: condition.scale.ptr,
            skip,
            out,
            output: output.ptr,
            batch: batch as i32,
            width: STYLE as i32,
        };
        gpu.launch("denoise", blocks(batch * STYLE), 256, params)?;
        gpu.release(mark);
        Ok(())
    }

    /// Samples from `noise` `[B, 1, 256]` down the noise levels `sigmas`, one ADPM2 step per
    /// consecutive pair with `step_noise[i]` as its ancestral noise, writing each step's
    /// result to `steps[i]`; the last is the sampled style.
    pub fn sample(
        &self,
        gpu: &mut Gpu,
        noise: &Tensor,
        step_noise: &[Tensor],
        sigmas: &[f32],
        condition: &Conditioning,
        steps: &[Tensor],
    ) -> Result<()> {
        assert!(step_noise.len() == sigmas.len() - 1 && steps.len() == sigmas.len() - 1, "one noise and one output per step");
        let (batch, rows) = (noise.batch, condition.bert.rows);
        let mark = gpu.mark();
        let reference = gpu.alloc(DType::F16, batch, 1, STYLE, 0);
        cast(gpu, condition.reference, &reference, Activation::NONE)?;
        let fixed = gpu.alloc(DType::F32, batch, rows, self.fixed.cols, 0);
        embedding(gpu, None, &self.fixed, None, None, &fixed, condition.lengths)?;
        let denoised = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        let middle = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        let mut value = gpu.alloc(DType::F32, batch, 1, STYLE, 0);
        axpby(gpu, sigmas[0], noise, 0.0, noise, &value)?;
        for (index, pair) in sigmas.windows(2).enumerate() {
            let (sigma, next) = (pair[0], pair[1]);
            let up = (next * next * (sigma * sigma - next * next) / (sigma * sigma)).sqrt();
            let down = (next * next - up * up).sqrt();
            let midpoint = (sigma + down) / 2.0;
            self.denoise(gpu, &value, sigma, condition, &reference, &fixed, &denoised)?;
            let ratio = (midpoint - sigma) / sigma;
            axpby(gpu, 1.0 + ratio, &value, -ratio, &denoised, &middle)?;
            self.denoise(gpu, &middle, midpoint, condition, &reference, &fixed, &denoised)?;
            let ratio = (down - sigma) / midpoint;
            let step = steps[index];
            axpby(gpu, ratio, &middle, -ratio, &denoised, &step)?;
            axpby(gpu, 1.0, &step, 1.0, &value, &step)?;
            axpby(gpu, 1.0, &step, up, &step_noise[index], &step)?;
            value = step;
        }
        gpu.release(mark);
        Ok(())
    }
}
