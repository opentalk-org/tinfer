use crate::Result;
use crate::gpu::ops::{Activation, Conv, LayerNorm, Lengths, Linear, add_row, attention, axpby, cast, copy_columns, mean_rows};
use crate::gpu::{DType, Gpu, Tensor, Weights};

const WIDTH: usize = 1024;
const INNER: usize = 512;

struct Block {
    norm: LayerNorm,
    norm_context: LayerNorm,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    feed_forward: [Linear; 2],
}

/// The diffusion's denoising network, StyleTransformer1d: the noisy style next to each token's
/// embedding, three blocks of style-normed self-attention and a GELU feed-forward, each after
/// adding the time-and-reference mapping, then the mean over tokens projected back to the style.
pub struct StyleTransformer {
    blocks: Vec<Block>,
    to_out: Conv,
}

impl StyleTransformer {
    pub fn load(weights: &Weights) -> Result<Self> {
        let net = "diffusion.diffusion.net";
        let blocks = (0..3)
            .map(|index| {
                let block = format!("{net}.blocks.{index}");
                Ok(Block {
                    norm: LayerNorm::styled(weights, &format!("{block}.attention.norm"))?,
                    norm_context: LayerNorm::styled(weights, &format!("{block}.attention.norm_context"))?,
                    to_q: Linear::load(weights, &format!("{block}.attention.to_q"), false)?,
                    to_kv: Linear::load(weights, &format!("{block}.attention.to_kv"), false)?,
                    to_out: Linear::load(weights, &format!("{block}.attention.attention.to_out"), true)?,
                    feed_forward: [
                        Linear::load(weights, &format!("{block}.feed_forward.0"), true)?,
                        Linear::load(weights, &format!("{block}.feed_forward.2"), true)?,
                    ],
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { blocks, to_out: Conv::load(weights, &format!("{net}.to_out.1"), true, 1, 1, 0)? })
    }

    /// `noisy` fp32 `[B, 1, 256]`, the scaled input; `embedding` fp32 `[B, T, 768]`; `mapping`
    /// fp32 `[B, 1, 1024]`; `reference` fp16 `[B, 1, 256]`; `output` fp32 `[B, 1, 256]`.
    pub fn run(
        &self,
        gpu: &mut Gpu,
        noisy: &Tensor,
        embedding: &Tensor,
        mapping: &Tensor,
        reference: &Tensor,
        lengths: Lengths,
        output: &Tensor,
    ) -> Result<()> {
        let (batch, rows) = (embedding.batch, embedding.rows);
        let mark = gpu.mark();
        let x = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
        gpu.zero(&x)?;
        add_row(gpu, &x, noisy, 0, lengths)?;
        copy_columns(gpu, embedding, &x, noisy.cols)?;
        for block in &self.blocks {
            let layer = gpu.mark();
            add_row(gpu, &x, mapping, 0, lengths)?;
            let normalized = gpu.alloc(DType::F16, batch, rows, WIDTH, 0);
            block.norm.run(gpu, &x, Some(reference), &normalized, Activation::NONE, lengths)?;
            let queries = gpu.alloc(DType::F32, batch, rows, INNER, 0);
            block.to_q.run(gpu, &normalized, queries.ptr, INNER)?;
            block.norm_context.run(gpu, &x, Some(reference), &normalized, Activation::NONE, lengths)?;
            let pairs = gpu.alloc(DType::F32, batch, rows, 2 * INNER, 0);
            block.to_kv.run(gpu, &normalized, pairs.ptr, 2 * INNER)?;
            let context = gpu.alloc(DType::F16, batch, rows, INNER, 0);
            attention(gpu, (&queries, 0), (&pairs, 0), (&pairs, INNER), &context, lengths)?;
            let attended = gpu.alloc(DType::F32, batch, rows, WIDTH, 0);
            block.to_out.run(gpu, &context, attended.ptr, WIDTH)?;
            axpby(gpu, 1.0, &attended, 1.0, &x, &x)?;
            let operand = gpu.alloc(DType::F16, batch, rows, WIDTH, 0);
            cast(gpu, &x, &operand, Activation::NONE)?;
            let inner = gpu.alloc(DType::F32, batch, rows, block.feed_forward[0].outputs(), 0);
            block.feed_forward[0].run(gpu, &operand, inner.ptr, inner.cols)?;
            let activated = gpu.alloc(DType::F16, batch, rows, inner.cols, 0);
            cast(gpu, &inner, &activated, Activation::GELU)?;
            block.feed_forward[1].run(gpu, &activated, attended.ptr, WIDTH)?;
            axpby(gpu, 1.0, &attended, 1.0, &x, &x)?;
            gpu.release(layer);
        }
        let mean = gpu.alloc(DType::F16, batch, 1, WIDTH, 0);
        mean_rows(gpu, &x, &mean, lengths)?;
        self.to_out.run(gpu, &mean, output, false)?;
        gpu.release(mark);
        Ok(())
    }
}
