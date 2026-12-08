use super::blocks::ResidualBlock;
use crate::Result;
use crate::gpu::ops::{Activation, Conv, Lstm, cast};
use crate::gpu::{DType, Gpu, Tensor, Weights};

/// The F0 and energy (N) curves of a window: a shared bidirectional LSTM over the token
/// encodings, then per curve three residual blocks (the second doubling the rate) and a 1×1
/// projection to one channel.
pub struct Prosody {
    shared: Lstm,
    paths: [([ResidualBlock; 3], Conv); 2],
}

impl Prosody {
    pub fn load(weights: &Weights) -> Result<Self> {
        let path = |name: &str| -> Result<([ResidualBlock; 3], Conv)> {
            let block = |index: usize| ResidualBlock::load(weights, &format!("predictor.{name}.{index}"), index == 1);
            Ok(([block(0)?, block(1)?, block(2)?], Conv::load(weights, &format!("predictor.{name}_proj"), true, 1, 1, 0)?))
        };
        Ok(Self { shared: Lstm::load(weights, "predictor.shared")?, paths: [path("F0")?, path("N")?] })
    }

    /// `encoding` fp16 `[B, T, 640]`, `style` fp16 `[B, 1, 128]`; `f0` and `energy` fp32 `[B, 2T, 1]`.
    pub fn run(&self, gpu: &mut Gpu, encoding: &Tensor, style: &Tensor, f0: &Tensor, energy: &Tensor) -> Result<()> {
        let mark = gpu.mark();
        let shared = gpu.alloc(DType::F32, encoding.batch, encoding.rows, 512, 0);
        self.shared.run(gpu, encoding, &shared, None)?;
        for ((blocks, projection), output) in self.paths.iter().zip([f0, energy]) {
            let inner = gpu.mark();
            let mut value = shared;
            for block in blocks {
                let next = gpu.alloc(DType::F32, value.batch, block.output_rows(value.rows), block.outputs(), 0);
                block.run(gpu, &value, style, &next)?;
                value = next;
            }
            let operand = gpu.alloc(DType::F16, value.batch, value.rows, value.cols, 0);
            cast(gpu, &value, &operand, Activation::NONE)?;
            projection.run(gpu, &operand, output, false)?;
            gpu.release(inner);
        }
        gpu.release(mark);
        Ok(())
    }
}
