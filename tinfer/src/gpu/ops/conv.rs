use super::super::{DType, Gpu, Operand, Product, Tensor, Weights};
use super::{View, blocks, is_half};
use crate::Result;

/// Conv1d as one matrix product per tap: tap `k` reads the input rows shifted by
/// `k * dilation - padding`, which the input's zero halo makes a pointer offset, and strides by
/// setting the operand's leading dimension to `stride` rows.
pub struct Conv {
    pub(super) weight: Tensor,
    pub(super) bias: Option<Tensor>,
    pub dilation: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv {
    pub fn load(weights: &Weights, prefix: &str, bias: bool, dilation: usize, stride: usize, padding: usize) -> Result<Self> {
        let weight = weights.taps(&format!("{prefix}.weight"))?;
        let bias = if bias { Some(weights.vector(&format!("{prefix}.bias"))?) } else { None };
        Ok(Self { weight, bias, dilation, stride, padding })
    }

    pub fn outputs(&self) -> usize {
        self.weight.rows
    }

    pub fn output_rows(&self, rows: usize) -> usize {
        (rows + 2 * self.padding - self.dilation * (self.weight.batch - 1) - 1) / self.stride + 1
    }

    /// `input` fp16 `[B, T, Cin]` with a halo of at least `padding`; `output` fp32
    /// `[B, output_rows(T), Cout]`, overwritten, or added to when `accumulate`.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, output: &Tensor, accumulate: bool) -> Result<()> {
        assert_eq!(input.dtype, DType::F16, "convolution input must be fp16");
        assert_eq!(output.dtype, DType::F32, "convolution output must be fp32");
        assert!(input.halo >= self.padding, "convolution input halo {} is under its padding {}", input.halo, self.padding);
        assert_eq!(input.cols, self.weight.cols, "convolution input channels differ from its weight");
        assert_eq!((output.cols, output.rows), (self.outputs(), self.output_rows(input.rows)), "convolution output shape");
        let (outputs, inputs) = (self.weight.rows, self.weight.cols);
        for tap in 0..self.weight.batch {
            let shift = (tap * self.dilation) as isize - self.padding as isize;
            gpu.product(&Product {
                m: outputs,
                n: output.rows,
                k: inputs,
                batch: input.batch,
                a: Operand {
                    ptr: self.weight.ptr + (tap * outputs * inputs * 2) as u64,
                    dtype: DType::F16,
                    ld: inputs,
                    stride: 0,
                    transposed: true,
                },
                b: Operand {
                    ptr: input.row(shift),
                    dtype: DType::F16,
                    ld: self.stride * inputs,
                    stride: input.item_stride(),
                    transposed: false,
                },
                d: Operand { ptr: output.row(0), dtype: DType::F32, ld: outputs, stride: output.item_stride(), transposed: false },
                accumulate: accumulate || tap > 0,
                bias: if tap == 0 { self.bias.map(|bias| bias.ptr) } else { None },
            })?;
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DepthwiseUpsampleParams {
    input: View,
    output: View,
    output_half: i32,
    weight: u64,
    bias: u64,
}

/// The depthwise ConvTranspose1d(3, stride 2, padding 1, output_padding 1) of an upsampling
/// residual block: fp32 `[B, T, C]` into `[B, 2T, C]` with the output's halo zeroed.
pub struct DepthwiseUpsample {
    weight: Tensor,
    bias: Tensor,
}

impl DepthwiseUpsample {
    pub fn load(weights: &Weights, prefix: &str) -> Result<Self> {
        let (weight, _) = weights.transposed_taps(&format!("{prefix}.weight"))?;
        Ok(Self { weight, bias: weights.vector(&format!("{prefix}.bias"))? })
    }

    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, output: &Tensor) -> Result<()> {
        assert_eq!((input.dtype, output.rows), (DType::F32, 2 * input.rows), "depthwise upsample shapes");
        let params = DepthwiseUpsampleParams {
            input: View::from(input),
            output: View::from(output),
            output_half: is_half(output),
            weight: self.weight.ptr,
            bias: self.bias.ptr,
        };
        gpu.launch("depthwise_upsample", blocks(output.elements()), 256, params)
    }
}
