use super::super::{Gpu, Tensor, Weights};
use super::norm::Statistics;
use super::{Activation, Conv, View, is_half};
use crate::Result;

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvParams {
    input: View,
    input_half: i32,
    coefficients: u64,
    activation: Activation,
    weight: u64,
    bias: u64,
    output: View,
    output_half: i32,
    addend: View,
    addend_half: i32,
    accumulate: i32,
    scale: f32,
    partials: u64,
    taps: i32,
    dilation: i32,
    padding: i32,
    positions: i32,
    phases: i32,
    output_padding: i32,
    reflect_left: i32,
}

/// Output channels of one block of `conv_mma`.
const TILE_CHANNELS: usize = 128;
const INPUT_CHUNK: usize = 32;
/// Rows past the tile the taps may reach, staged with it in shared memory.
const REACH: usize = 64;
/// Chunk rows of the statistics a fused convolution writes: its store's pass.
pub const STATISTICS_ROWS: usize = 64;

/// The row tile for `outputs` channels over `positions` rows of `items` (items × phases): the
/// one with the fewest waves of blocks (two resident per multiprocessor) times the rows each
/// block stages, its tile plus the taps' reach.
fn tile_rows(gpu: &Gpu, outputs: usize, positions: usize, items: usize) -> usize {
    let cost = |tile: usize| {
        (positions.div_ceil(tile) * outputs.div_ceil(TILE_CHANNELS) * items).div_ceil(2 * gpu.multiprocessors) * (tile + REACH)
    };
    if cost(64) < cost(128) { 64 } else { 128 }
}

/// What a fused convolution reads: `tensor` `[B, T, Cin]` of either type, mapped per channel by
/// `coefficients` (fp32 `[B, 1, 2 * Cin]`, scales then shifts) and then `activation`.
pub struct ConvInput<'a> {
    pub tensor: &'a Tensor,
    pub coefficients: Option<&'a Tensor>,
    pub activation: Activation,
}

/// Where a fused convolution's result goes: `tensor` receives `scale * (conv + addend)`, plus
/// its previous value when `accumulate`; `statistics` of the unscaled sum are written for the
/// next norm when given, over chunks of `STATISTICS_ROWS`.
pub struct ConvOutput<'a> {
    pub tensor: &'a Tensor,
    pub addend: Option<&'a Tensor>,
    pub accumulate: bool,
    pub scale: f32,
    pub statistics: Option<&'a Statistics>,
}

impl<'a> ConvOutput<'a> {
    /// The plain convolution into `tensor`, with its statistics when given.
    pub fn new(tensor: &'a Tensor, statistics: Option<&'a Statistics>) -> Self {
        Self { tensor, addend: None, accumulate: false, scale: 1.0, statistics }
    }
}

/// How the positions a launch runs over map to taps and output rows.
struct Geometry {
    taps: usize,
    dilation: usize,
    padding: usize,
    positions: usize,
    phases: usize,
    output_padding: usize,
    reflect_left: bool,
}

fn launch(gpu: &mut Gpu, weight: &Tensor, bias: Option<&Tensor>, input: ConvInput, result: ConvOutput, geometry: Geometry) -> Result<()> {
    let ConvOutput { tensor: output, addend, accumulate, scale, statistics } = result;
    let (outputs, inputs) = (weight.rows, weight.cols);
    let source = input.tensor;
    let transposed = geometry.phases > 1;
    assert!(
        geometry.dilation * (geometry.taps - 1) <= REACH,
        "fused convolution reaches {} rows past its tile",
        geometry.dilation * (geometry.taps - 1)
    );
    assert!(outputs % TILE_CHANNELS == 0 && inputs % INPUT_CHUNK == 0, "fused convolution of {inputs} -> {outputs} channels");
    assert_eq!((source.cols, output.cols, output.batch), (inputs, outputs, source.batch), "fused convolution shapes");
    let tile = tile_rows(gpu, outputs, geometry.positions, source.batch * geometry.phases);
    if let Some(statistics) = statistics {
        assert!(!accumulate && !transposed, "statistics of a plain convolution's own result");
        assert_eq!(
            (statistics.rows, statistics.partials.cols, statistics.chunk_rows),
            (output.rows, 2 * outputs, STATISTICS_ROWS),
            "fused convolution statistics"
        );
    }
    if let Some(addend) = addend {
        assert_eq!((addend.rows, addend.cols), (output.rows, outputs), "fused convolution addend");
    }
    let params = ConvParams {
        input: View::from(source),
        input_half: is_half(source),
        coefficients: input.coefficients.map_or(0, |coefficients| coefficients.ptr),
        activation: input.activation,
        weight: weight.ptr,
        bias: bias.map_or(0, |bias| bias.ptr),
        output: View::from(output),
        output_half: is_half(output),
        addend: addend.map_or(View::NONE, View::from),
        addend_half: addend.map_or(0, is_half),
        accumulate: i32::from(accumulate),
        scale,
        partials: statistics.map_or(0, |statistics| statistics.partials.ptr),
        taps: geometry.taps as i32,
        dilation: geometry.dilation as i32,
        padding: geometry.padding as i32,
        positions: geometry.positions as i32,
        phases: geometry.phases as i32,
        output_padding: geometry.output_padding as i32,
        reflect_left: i32::from(geometry.reflect_left),
    };
    let grid = [geometry.positions.div_ceil(tile) as u32, (outputs / TILE_CHANNELS) as u32, (source.batch * geometry.phases) as u32];
    let kernel = match (transposed, tile) {
        (false, 64) => "conv_mma_64",
        (false, _) => "conv_mma_128",
        (true, 64) => "conv_transposed_64",
        (true, _) => "conv_transposed_128",
    };
    let label =
        || format!("{kernel} {inputs}->{outputs} k{} x{} rows {}", geometry.taps, geometry.phases, geometry.positions * source.batch);
    gpu.launch_as(kernel, label, grid, 128, params)
}

impl Conv {
    /// The convolution as one tensor-core kernel: the input's norm and activation applied while
    /// loading it, and the residual sum, scaling and next norm's statistics in its epilogue.
    /// `addend` may be the output itself. Stride 1 with "same" padding only.
    pub fn fused(&self, gpu: &mut Gpu, input: ConvInput, result: ConvOutput) -> Result<()> {
        let taps = self.weight.batch;
        assert!(self.stride == 1 && 2 * self.padding == self.dilation * (taps - 1), "fused convolution needs stride 1 and same padding");
        assert_eq!(result.tensor.rows, input.tensor.rows, "fused convolution output rows");
        let positions = result.tensor.rows;
        let geometry =
            Geometry { taps, dilation: self.dilation, padding: self.padding, positions, phases: 1, output_padding: 0, reflect_left: false };
        launch(gpu, &self.weight, self.bias.as_ref(), input, result, geometry)
    }
}

/// ConvTranspose1d whose kernel is a multiple of its stride, as `stride` output phases each a
/// `kernel / stride`-tap convolution over the input, on the fused convolution kernel.
pub struct TransposedConv {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    padding: usize,
}

impl TransposedConv {
    pub fn load(weights: &Weights, prefix: &str, stride: usize, padding: usize) -> Result<Self> {
        let weight = weights.taps(&format!("{prefix}.weight"))?;
        assert_eq!(weight.batch % stride, 0, "{prefix}: kernel {} is not a multiple of stride {stride}", weight.batch);
        Ok(Self { weight, bias: weights.vector(&format!("{prefix}.bias"))?, stride, padding })
    }

    pub fn output_rows(&self, rows: usize) -> usize {
        (rows - 1) * self.stride + self.weight.batch - 2 * self.padding
    }

    /// `output` has `output_rows(T)` rows, plus one when `reflect_left` puts time 1 in front.
    pub fn run(&self, gpu: &mut Gpu, input: ConvInput, result: ConvOutput, reflect_left: bool) -> Result<()> {
        assert_eq!(
            result.tensor.rows,
            self.output_rows(input.tensor.rows) + usize::from(reflect_left),
            "transposed convolution output rows"
        );
        let taps = self.weight.batch / self.stride;
        let geometry = Geometry {
            taps,
            dilation: 1,
            padding: taps - 1,
            positions: input.tensor.rows + taps - 1,
            phases: self.stride,
            output_padding: self.padding,
            reflect_left,
        };
        launch(gpu, &self.weight, Some(&self.bias), input, result, geometry)
    }
}
