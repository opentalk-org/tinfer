use super::super::{Gpu, Tensor};
use super::{Activation, View, blocks, is_half};
use crate::Result;

#[repr(C)]
#[derive(Clone, Copy)]
struct CastParams {
    input: View,
    input_half: i32,
    output: View,
    output_half: i32,
    activation: Activation,
}

/// Applies `activation` to fp32 `input` and writes `output`, typically an fp16 operand with a
/// zero halo for the convolution that follows.
pub fn cast(gpu: &mut Gpu, input: &Tensor, output: &Tensor, activation: Activation) -> Result<()> {
    assert_eq!((input.batch, input.rows, input.cols), (output.batch, output.rows, output.cols), "cast shapes differ");
    let params = CastParams {
        input: View::from(input),
        input_half: is_half(input),
        output: View::from(output),
        output_half: is_half(output),
        activation,
    };
    gpu.launch("cast", blocks(output.elements()), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResidualParams {
    residual: View,
    shortcut: View,
    output: View,
    upsample: i32,
    scale: f32,
}

/// `(residual + shortcut) * scale`, the shortcut at half the rate when `upsample`.
pub fn residual(gpu: &mut Gpu, residual: &Tensor, shortcut: &Tensor, output: &Tensor, upsample: bool, scale: f32) -> Result<()> {
    let factor = if upsample { 2 } else { 1 };
    assert_eq!(shortcut.rows * factor, residual.rows, "residual shortcut rate");
    let params = ResidualParams {
        residual: View::from(residual),
        shortcut: View::from(shortcut),
        output: View::from(output),
        upsample: i32::from(upsample),
        scale,
    };
    gpu.launch("residual", blocks(output.elements()), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyColumnsParams {
    input: View,
    output: View,
    column: i32,
}

/// Writes fp32 `input` into `output`'s columns from `column`: channel concatenation.
pub fn copy_columns(gpu: &mut Gpu, input: &Tensor, output: &Tensor, column: usize) -> Result<()> {
    assert!(column + input.cols <= output.cols && input.rows == output.rows, "copied columns exceed the output");
    let params = CopyColumnsParams { input: View::from(input), output: View::from(output), column: column as i32 };
    gpu.launch("copy_columns", blocks(input.elements()), 256, params)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxpbyParams {
    x: View,
    y: View,
    output: View,
    a: f32,
    b: f32,
}

/// `output = a * x + b * y` over equally shaped fp32 tensors; `y` is unread when `b` is 0.
pub fn axpby(gpu: &mut Gpu, a: f32, x: &Tensor, b: f32, y: &Tensor, output: &Tensor) -> Result<()> {
    assert_eq!((x.rows, x.cols), (output.rows, output.cols), "axpby shapes differ");
    let params = AxpbyParams { x: View::from(x), y: View::from(y), output: View::from(output), a, b };
    gpu.launch("axpby", blocks(output.elements()), 256, params)
}
