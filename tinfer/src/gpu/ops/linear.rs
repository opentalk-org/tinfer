use cudarc::driver::result;

use super::super::memory::Buffer;
use super::super::{Context, DType, Gpu, Operand, Product, Tensor, Weights, driver};
use crate::Result;

/// `y = x Wᵀ + b` over rows: weight `[out, in]` fp16, bias fp32, fp16 input, fp32 output.
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn load(weights: &Weights, prefix: &str, bias: bool) -> Result<Self> {
        let weight = weights.matrix(&format!("{prefix}.weight"))?;
        let bias = if bias { Some(weights.vector(&format!("{prefix}.bias"))?) } else { None };
        Ok(Self { weight, bias })
    }

    pub fn outputs(&self) -> usize {
        self.weight.rows
    }

    pub fn inputs(&self) -> usize {
        self.weight.cols
    }

    /// `input` `[rows, in]` fp16 and `output` `[rows, out]` fp32, both without halo, as one
    /// product over all items; `output` may be a column range of a wider tensor via `ld`.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, output: u64, ld: usize) -> Result<()> {
        assert_eq!(input.dtype, DType::F16, "linear input must be fp16");
        assert_eq!(input.cols, self.weight.cols, "linear input width differs from its weight");
        let input = input.flat();
        gpu.product(&Product {
            m: self.weight.rows,
            n: input.rows,
            k: self.weight.cols,
            batch: 1,
            a: Operand { ptr: self.weight.ptr, dtype: DType::F16, ld: self.weight.cols, stride: 0, transposed: true },
            b: Operand { ptr: input.ptr, dtype: DType::F16, ld: input.cols, stride: 0, transposed: false },
            d: Operand { ptr: output, dtype: DType::F32, ld, stride: 0, transposed: false },
            accumulate: false,
            bias: self.bias.map(|bias| bias.ptr),
        })
    }
}

/// `Linear`s over the same input stacked into one, so a single product computes all of their
/// outputs side by side, in order; owns the stacked copy of their parameters.
pub struct StackedLinear {
    _buffer: Buffer,
    linear: Linear,
}

impl StackedLinear {
    pub fn new(context: Context, parts: &[&Linear]) -> Result<Self> {
        let inputs = parts[0].inputs();
        let outputs = parts.iter().map(|part| part.outputs()).sum::<usize>();
        assert!(
            parts.iter().all(|part| part.inputs() == inputs && part.bias.is_some()),
            "stacked linears share their input and have biases"
        );
        let weight_bytes = outputs * inputs * 2;
        let buffer = Buffer::new(context, weight_bytes + outputs * 4)?;
        let (mut weight_at, mut bias_at) = (buffer.ptr, buffer.ptr + weight_bytes as u64);
        for part in parts {
            let bias = part.bias.expect("checked above");
            driver(unsafe { result::memcpy_dtod_sync(weight_at, part.weight.ptr, part.weight.bytes()) })?;
            driver(unsafe { result::memcpy_dtod_sync(bias_at, bias.ptr, bias.bytes()) })?;
            weight_at += part.weight.bytes() as u64;
            bias_at += bias.bytes() as u64;
        }
        let weight = Tensor { ptr: buffer.ptr, dtype: DType::F16, batch: 1, rows: outputs, cols: inputs, halo: 0 };
        let bias = Tensor { ptr: buffer.ptr + weight_bytes as u64, dtype: DType::F32, batch: 1, rows: 1, cols: outputs, halo: 0 };
        Ok(Self { _buffer: buffer, linear: Linear { weight, bias: Some(bias) } })
    }

    pub fn outputs(&self) -> usize {
        self.linear.outputs()
    }

    /// `input` fp16 `[B, 1, in]`; `output` fp32 `[B, 1, outputs()]`.
    pub fn run(&self, gpu: &mut Gpu, input: &Tensor, output: &Tensor) -> Result<()> {
        assert_eq!((output.dtype, output.cols), (DType::F32, self.outputs()), "stacked linear output");
        self.linear.run(gpu, input, output.ptr, output.cols)
    }
}
