use crate::Result;
use crate::gpu::ops::{Activation, LayerNorm, Lengths, Linear, attention, axpby, cast, embedding};
use crate::gpu::{DType, Gpu, Tensor, Weights};

const HIDDEN: usize = 768;
const LAYERS: usize = 12;

/// PL-BERT: ALBERT with 128-wide embeddings projected to 768 and one transformer layer applied
/// twelve times; post-norm attention and a `gelu_new` feed-forward.
pub struct Albert {
    words: Tensor,
    positions: Tensor,
    token_type: Tensor,
    embedding_norm: LayerNorm,
    mapping: Linear,
    query: Linear,
    key: Linear,
    value: Linear,
    dense: Linear,
    attention_norm: LayerNorm,
    ffn: Linear,
    ffn_output: Linear,
    output_norm: LayerNorm,
}

impl Albert {
    pub fn load(weights: &Weights) -> Result<Self> {
        let layer = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let linear = |name: &str| Linear::load(weights, &format!("{layer}.{name}"), true);
        let norm = |name: &str| LayerNorm::learned(weights, &format!("{name}.weight"), &format!("{name}.bias"), 1e-12);
        Ok(Self {
            words: weights.matrix("bert.embeddings.word_embeddings.weight")?,
            positions: weights.matrix("bert.embeddings.position_embeddings.weight")?,
            token_type: weights.matrix("bert.embeddings.token_type_embeddings.weight")?,
            embedding_norm: norm("bert.embeddings.LayerNorm")?,
            mapping: Linear::load(weights, "bert.encoder.embedding_hidden_mapping_in", true)?,
            query: linear("attention.query")?,
            key: linear("attention.key")?,
            value: linear("attention.value")?,
            dense: linear("attention.dense")?,
            attention_norm: norm(&format!("{layer}.attention.LayerNorm"))?,
            ffn: linear("ffn")?,
            ffn_output: linear("ffn_output")?,
            output_norm: norm(&format!("{layer}.full_layer_layer_norm"))?,
        })
    }

    /// `tokens` int32 `[B, T]`; `output` fp32 `[B, T, 768]`, the last hidden state.
    pub fn run(&self, gpu: &mut Gpu, tokens: u64, lengths: Lengths, output: &Tensor) -> Result<()> {
        let (batch, rows) = (output.batch, output.rows);
        let mark = gpu.mark();
        let summed = gpu.alloc(DType::F32, batch, rows, self.words.cols, 0);
        embedding(gpu, Some(tokens), &self.words, Some(&self.positions), Some(self.token_type.ptr), &summed, lengths)?;
        let normalized = gpu.alloc(DType::F16, batch, rows, self.words.cols, 0);
        self.embedding_norm.run(gpu, &summed, None, &normalized, Activation::NONE, lengths)?;
        self.mapping.run(gpu, &normalized, output.ptr, HIDDEN)?;
        for _ in 0..LAYERS {
            let layer = gpu.mark();
            let input = gpu.alloc(DType::F16, batch, rows, HIDDEN, 0);
            cast(gpu, output, &input, Activation::NONE)?;
            let projections = [
                gpu.alloc(DType::F32, batch, rows, HIDDEN, 0),
                gpu.alloc(DType::F32, batch, rows, HIDDEN, 0),
                gpu.alloc(DType::F32, batch, rows, HIDDEN, 0),
            ];
            for (linear, projection) in [&self.query, &self.key, &self.value].into_iter().zip(&projections) {
                linear.run(gpu, &input, projection.ptr, HIDDEN)?;
            }
            let context = gpu.alloc(DType::F16, batch, rows, HIDDEN, 0);
            attention(gpu, (&projections[0], 0), (&projections[1], 0), (&projections[2], 0), &context, lengths)?;
            let attended = gpu.alloc(DType::F32, batch, rows, HIDDEN, 0);
            self.dense.run(gpu, &context, attended.ptr, HIDDEN)?;
            axpby(gpu, 1.0, &attended, 1.0, output, &attended)?;
            let residual = gpu.alloc(DType::F32, batch, rows, HIDDEN, 0);
            self.attention_norm.run(gpu, &attended, None, &residual, Activation::NONE, lengths)?;
            let operand = gpu.alloc(DType::F16, batch, rows, HIDDEN, 0);
            cast(gpu, &residual, &operand, Activation::NONE)?;
            let inner = gpu.alloc(DType::F32, batch, rows, self.ffn.outputs(), 0);
            self.ffn.run(gpu, &operand, inner.ptr, inner.cols)?;
            let activated = gpu.alloc(DType::F16, batch, rows, inner.cols, 0);
            cast(gpu, &inner, &activated, Activation::GELU_TANH)?;
            let fed = gpu.alloc(DType::F32, batch, rows, HIDDEN, 0);
            self.ffn_output.run(gpu, &activated, fed.ptr, HIDDEN)?;
            axpby(gpu, 1.0, &fed, 1.0, &residual, &fed)?;
            self.output_norm.run(gpu, &fed, None, output, Activation::NONE, lengths)?;
            gpu.release(layer);
        }
        gpu.release(mark);
        Ok(())
    }
}
