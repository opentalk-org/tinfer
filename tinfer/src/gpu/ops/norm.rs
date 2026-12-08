use super::super::{DType, Gpu, Tensor, Weights};
use super::{Activation, Linear, View, blocks, is_half};
use crate::Result;

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaInParams {
    input: View,
    output: View,
    output_half: i32,
    style: u64,
    activation: Activation,
    eps: f32,
    partials: u64,
    chunks: i32,
    chunk_rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaInStatsParams {
    input: View,
    input_half: i32,
    partials: u64,
    chunks: i32,
    chunk_rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaInCoefficientsParams {
    partials: u64,
    chunks: i32,
    chunk_rows: i32,
    rows: i32,
    channels: i32,
    batch: i32,
    style: u64,
    style_stride: i32,
    eps: f32,
    coefficients: u64,
}

/// Rows each block of a standalone norm reduces or normalizes, so long inputs spread over the
/// device.
const CHUNK_ROWS: usize = 128;

/// Per-chunk means and squared deviations of a `[B, T, C]` activation: `partials` is fp32
/// `[B, chunks, 2 * C]` over chunks of `chunk_rows`, written by `statistics` or by a fused
/// convolution's epilogue, whose row tile sets the chunk.
#[derive(Clone, Copy)]
pub struct Statistics {
    pub partials: Tensor,
    pub rows: usize,
    pub chunk_rows: usize,
}

impl Statistics {
    pub fn alloc(gpu: &mut Gpu, batch: usize, rows: usize, channels: usize, chunk_rows: usize) -> Self {
        Self { partials: gpu.alloc(DType::F32, batch, rows.div_ceil(chunk_rows), 2 * channels, 0), rows, chunk_rows }
    }
}

/// Fills `statistics` from `input`.
pub fn statistics(gpu: &mut Gpu, input: &Tensor, statistics: &Statistics) -> Result<()> {
    let chunks = statistics.partials.rows;
    assert_eq!((statistics.rows, statistics.partials.cols), (input.rows, 2 * input.cols), "statistics shape");
    let grid = [input.cols.div_ceil(32) as u32, chunks as u32, input.batch as u32];
    let params = AdaInStatsParams {
        input: View::from(input),
        input_half: is_half(input),
        partials: statistics.partials.ptr,
        chunks: chunks as i32,
        chunk_rows: statistics.chunk_rows as i32,
    };
    gpu.launch("adain_stats", grid, 256, params)
}

/// AdaIN1d: instance norm over time, scaled by `1 + gamma` and shifted by `beta`, both projected
/// from the style vector, then an activation, all in one kernel after the projection.
pub struct AdaIn {
    fc: Linear,
}

impl AdaIn {
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self { fc: Linear::load(weights, &format!("{prefix}.fc"), true)? })
    }

    pub fn channels(&self) -> usize {
        self.fc.outputs() / 2
    }

    /// `input` fp32 `[B, T, C]`, `style` fp16 `[B, 1, S]`; `output` `[B, T, C]` of either type,
    /// its halo zeroed.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, style: &Tensor, output: &Tensor, activation: Activation) -> Result<()> {
        assert_eq!((input.dtype, input.cols), (DType::F32, self.channels()), "AdaIN input");
        assert_eq!((output.rows, output.cols), (input.rows, input.cols), "AdaIN output shape");
        let mark = gpu.mark();
        let projection = gpu.alloc(DType::F32, input.batch, 1, self.fc.outputs(), 0);
        self.fc.run(gpu, style, projection.ptr, self.fc.outputs())?;
        let stats = Statistics::alloc(gpu, input.batch, input.rows, input.cols, CHUNK_ROWS);
        statistics(gpu, input, &stats)?;
        let chunks = stats.partials.rows;
        let grid = [self.channels().div_ceil(32) as u32, chunks as u32, input.batch as u32];
        let params = AdaInParams {
            input: View::from(input),
            output: View::from(output),
            output_half: is_half(output),
            style: projection.ptr,
            activation,
            eps: 1e-5,
            partials: stats.partials.ptr,
            chunks: chunks as i32,
            chunk_rows: CHUNK_ROWS as i32,
        };
        gpu.launch("adain", grid, 256, params)?;
        gpu.release(mark);
        Ok(())
    }

    /// The style projection, for stacking with others into one product.
    pub fn projection(&self) -> &Linear {
        &self.fc
    }

    /// The norm as a per-channel affine for a fused convolution to apply on load: `output` fp32
    /// `[B, 1, 2 * C]`, the scales then the shifts. `projections` fp32 `[B, 1, P]` holds this
    /// norm's style projection at column `column`, computed for many norms at once.
    pub fn coefficients(&self, gpu: &mut Gpu, statistics: &Statistics, projections: &Tensor, column: usize, output: &Tensor) -> Result<()> {
        let channels = self.channels();
        assert_eq!(
            (statistics.partials.cols, output.cols, output.dtype),
            (2 * channels, 2 * channels, DType::F32),
            "AdaIN coefficients shape"
        );
        assert!(projections.dtype == DType::F32 && column + 2 * channels <= projections.cols, "AdaIN projection slice");
        let params = AdaInCoefficientsParams {
            partials: statistics.partials.ptr,
            chunks: statistics.partials.rows as i32,
            chunk_rows: statistics.chunk_rows as i32,
            rows: statistics.rows as i32,
            channels: channels as i32,
            batch: output.batch as i32,
            style: projections.ptr + (column * 4) as u64,
            style_stride: projections.cols as i32,
            eps: 1e-5,
            coefficients: output.ptr,
        };
        gpu.launch("adain_coefficients", blocks(32 * output.batch * channels), 256, params)
    }
}
