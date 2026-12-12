use half::f16;

use super::{DILATIONS, STRIDES, TAPS, filter, operand, pointwise, raise};
use crate::Result;
use crate::gpu::ops::{Activation, Conv, TapTransposedConv, cast};
use crate::gpu::{Context, DType, Gpu, Tensor};

/// Compare the actual operands of both convolutions. A discrepancy in one
/// residual block can be hidden by rounding in a later block.
fn compare(gpu: &mut Gpu, channels: usize, dilation: usize) -> Result<()> {
    // The last 64-row tile contains one complete 16-row fragment.
    let rows = 336;
    let padding = dilation * (TAPS / 2);
    let x = gpu.alloc(DType::F32, 2, rows, channels, 0);
    let alpha = gpu.alloc(DType::F32, 1, 1, channels, 0);
    let bias = gpu.alloc(DType::F32, 1, 1, channels, 0);
    let weight = gpu.alloc(DType::F16, TAPS, channels, channels, 0);
    let values = (0..x.elements()).map(|i| ((i * 197 % 1031) as f32 - 501.0) / 123.0).collect::<Vec<_>>();
    let w = (0..weight.elements()).map(|i| f16::from_f32(((i * 47 % 2011) as f32 - 1000.0) / 10233.0)).collect::<Vec<_>>();
    gpu.upload(&x, &values)?;
    gpu.upload(&alpha, &(0..channels).map(|i| (i + 1) as f32 / 37.0).collect::<Vec<_>>())?;
    gpu.upload(&bias, &values[..channels])?;
    gpu.upload(&weight, &w)?;
    let conv = Conv { weight, bias: Some(bias), dilation, stride: 1, padding };
    let reference = gpu.alloc(DType::F16, 2, rows, channels, padding);
    let expected = gpu.alloc(DType::F32, 2, rows, channels, 0);
    cast(gpu, &x, &reference, Activation::snake(&alpha))?;
    conv.run(gpu, &reference, &expected, false)?;
    let active = operand(gpu, &x, Some(&alpha), padding)?;
    let rounded = gpu.alloc(DType::F16, 2, rows, channels, 0);
    cast(gpu, &expected, &rounded, Activation::snake(&alpha))?;
    let actual = filter(gpu, &conv, &active, &alpha)?;
    let skip = gpu.alloc(DType::F32, 2, rows, channels, 0);
    gpu.upload(&skip, &values)?;
    let second = Conv { weight: Tensor { batch: 1, ..weight }, bias: Some(bias), dilation: 1, stride: 1, padding: 0 };
    second.run(gpu, &rounded, &x, true)?;
    pointwise(gpu, &second, &actual, &skip)?;
    if !gpu.is_planning() {
        assert!(
            gpu.download::<u16>(&reference)? == gpu.download::<u16>(&active)?,
            "Snake or padding at {channels} channels, dilation {dilation}"
        );
        assert!(
            gpu.download::<u16>(&rounded)? == gpu.download::<u16>(&actual)?,
            "Snake after tap sums at {channels} channels, dilation {dilation}"
        );
        assert!(
            gpu.download::<u32>(&x)? == gpu.download::<u32>(&skip)?,
            "pointwise skip and bias at {channels} channels, dilation {dilation}"
        );
    }
    Ok(())
}

#[test]
fn residual_filters_match_separate_convolution_taps() {
    let mut gpu = Gpu::new(Context::primary(0).unwrap()).unwrap();
    for channels in [32, 64, 128, 256, 512] {
        for dilation in DILATIONS {
            gpu.reserve_for(|gpu| compare(gpu, channels, dilation)).unwrap();
            compare(&mut gpu, channels, dilation).unwrap();
        }
    }
}

/// A phase can read the zero halo at either end. A single window can also
/// trigger a different reduction order. Compare before any further rounding.
fn compare_upsampling(gpu: &mut Gpu, channels: usize, stride: usize, windows: usize) -> Result<()> {
    let rows = 24;
    let input = gpu.alloc(DType::F16, windows, rows, 2 * channels, 1);
    let output = gpu.alloc(DType::F32, windows, rows * stride, channels, 0);
    let reference = gpu.alloc(DType::F32, windows, rows * stride, channels, 0);
    let bias = gpu.alloc(DType::F32, 1, 1, channels, 0);
    let weight = gpu.alloc(DType::F16, 2 * stride, channels, 2 * channels, 0);
    let up = TapTransposedConv { weight, bias, stride, padding: stride / 2 };
    if !gpu.is_planning() {
        let w = (0..weight.elements()).map(|i| f16::from_f32(((i * 13 % 2003) as f32 - 769.0) / 15913.0)).collect::<Vec<_>>();
        let mut x = vec![f16::ZERO; input.elements()];
        for (window, item) in x.chunks_exact_mut(input.item_stride()).enumerate() {
            for (i, sample) in item[2 * channels..(rows + 1) * 2 * channels].iter_mut().enumerate() {
                *sample = f16::from_f32((((window + i * 211) % 1031) as f32 - 501.0) / 123.0);
            }
        }
        gpu.upload(&input, &x)?;
        gpu.upload(&bias, &(0..channels).map(|i| (i + 1) as f32 / 367.0).collect::<Vec<_>>())?;
        gpu.upload(&weight, &w)?;
    }
    up.run(gpu, &input, &reference)?;
    raise(gpu, &up, &input, &output)?;
    if !gpu.is_planning() {
        assert!(
            gpu.download::<u32>(&output)? == gpu.download::<u32>(&reference)?,
            "transposed convolution at {channels} channels, stride {stride}, {windows} windows"
        );
    }
    Ok(())
}

#[test]
fn upsampling_matches_individual_taps() {
    let mut gpu = Gpu::new(Context::primary(0).unwrap()).unwrap();
    for (channels, stride) in [512, 256, 128, 64, 32].into_iter().zip(STRIDES) {
        for windows in [1, 2] {
            gpu.reserve_for(|gpu| compare_upsampling(gpu, channels, stride, windows)).unwrap();
            compare_upsampling(&mut gpu, channels, stride, windows).unwrap();
        }
    }
}
