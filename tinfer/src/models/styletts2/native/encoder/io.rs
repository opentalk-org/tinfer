//! One encoder call's inputs and outputs, packed back to back in two fixed device regions, so
//! a call is one upload and one download, at addresses a graph can bake in.

use super::{EncoderInput, EncoderOutput, STYLE};
use crate::gpu::{DType, Tensor};

/// Words from one packed tensor to the next: 256 bytes, the arena's alignment.
const ALIGN: usize = 64;
/// Token rows round up to a multiple of this, so one graph serves every length below it.
pub(super) const ROW_STEP: usize = 32;

/// What a captured graph depends on: the batch, the padded token rows, and the noise levels,
/// which the diffusion bakes into its launches.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct Shape {
    batch: usize,
    rows: usize,
    sigmas: Vec<u32>,
}

impl Shape {
    pub fn new(batch: usize, rows: usize, sigmas: &[f32]) -> Self {
        assert!(rows.is_multiple_of(ROW_STEP), "encoder rows come in steps of {ROW_STEP}");
        Self { batch, rows, sigmas: sigmas.iter().map(|sigma| sigma.to_bits()).collect() }
    }

    pub fn of(input: &EncoderInput) -> Self {
        let width = input.tokens.len() / input.batch;
        Self {
            batch: input.batch,
            rows: width.next_multiple_of(ROW_STEP),
            sigmas: input.sigmas.iter().map(|sigma| sigma.to_bits()).collect(),
        }
    }
}

/// Every tensor an encoder call reads or writes. Inputs are 4-byte values, packed as words.
pub(super) struct Io {
    pub tokens: Tensor,
    pub lengths: Tensor,
    /// int32 `[B]`: the row pool row each item's first token is written to.
    pub targets: Tensor,
    pub reference: Tensor,
    pub noise: Tensor,
    pub step_noise: Vec<Tensor>,
    pub scale: Tensor,
    pub alpha: Tensor,
    pub beta: Tensor,
    pub interpolation: Tensor,
    pub previous: Tensor,
    pub use_diffusion: Tensor,
    pub has_previous: Tensor,
    /// Outputs: `[B, T]` frames per token, `[B, 128]` prosodic style and acoustic reference.
    pub durations: Tensor,
    pub style: Tensor,
    pub acoustic: Tensor,
    inputs: Region,
    outputs: Region,
}

/// Tensors laid out one after another from `base`, `words` long so far.
struct Region {
    base: u64,
    words: usize,
}

impl Region {
    fn take(&mut self, dtype: DType, batch: usize, rows: usize, cols: usize) -> Tensor {
        let start = self.words.next_multiple_of(ALIGN);
        self.words = start + batch * rows * cols;
        Tensor { ptr: self.base + (start * 4) as u64, dtype, batch, rows, cols, halo: 0 }
    }

    /// Where `tensor` starts, in words from `base`.
    fn offset(&self, tensor: &Tensor) -> usize {
        (tensor.ptr - self.base) as usize / 4
    }
}

impl Io {
    pub fn new(shape: &Shape, inputs: u64, outputs: u64) -> Self {
        let (batch, rows, steps) = (shape.batch, shape.rows, shape.sigmas.len() - 1);
        let mut inputs = Region { base: inputs, words: 0 };
        let mut outputs = Region { base: outputs, words: 0 };
        let mut floats = |cols: usize| inputs.take(DType::F32, batch, 1, cols);
        let (reference, noise) = (floats(STYLE), floats(STYLE));
        let step_noise = (0..steps).map(|_| floats(STYLE)).collect();
        let (scale, alpha, beta, interpolation, previous) = (floats(1), floats(1), floats(1), floats(1), floats(STYLE));
        Self {
            tokens: inputs.take(DType::I32, batch, rows, 1),
            lengths: inputs.take(DType::I32, batch, 1, 1),
            targets: inputs.take(DType::I32, batch, 1, 1),
            reference,
            noise,
            step_noise,
            scale,
            alpha,
            beta,
            interpolation,
            previous,
            use_diffusion: inputs.take(DType::I32, batch, 1, 1),
            has_previous: inputs.take(DType::I32, batch, 1, 1),
            durations: outputs.take(DType::F32, batch, rows, 1),
            style: outputs.take(DType::F32, batch, 1, STYLE / 2),
            acoustic: outputs.take(DType::F32, batch, 1, STYLE / 2),
            inputs,
            outputs,
        }
    }

    pub fn input_words(&self) -> usize {
        self.inputs.words
    }

    pub fn output_words(&self) -> usize {
        self.outputs.words
    }

    /// The host side of the input region: `input` placed where its tensors are.
    pub fn pack(&self, input: &EncoderInput) -> Vec<u32> {
        let mut words = vec![0u32; self.inputs.words];
        let mut put = |tensor: &Tensor, values: Vec<u32>| {
            assert_eq!(values.len(), tensor.elements(), "encoder input sized unlike its tensor");
            let start = self.inputs.offset(tensor);
            words[start..start + values.len()].copy_from_slice(&values);
        };
        let floats = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let ints = |values: &[i32]| values.iter().map(|value| *value as u32).collect::<Vec<_>>();
        let (batch, width, rows) = (input.batch, input.tokens.len() / input.batch, self.tokens.rows);
        let tokens = input.tokens.chunks(width).flat_map(|item| ints(item).into_iter().chain(std::iter::repeat_n(0, rows - width)));
        put(&self.tokens, tokens.collect());
        put(&self.lengths, ints(input.lengths));
        put(&self.targets, ints(input.targets));
        put(&self.reference, floats(input.reference));
        put(&self.noise, floats(input.noise));
        let steps = self.step_noise.len();
        for (step, tensor) in self.step_noise.iter().enumerate() {
            let values =
                (0..batch).flat_map(|item| &input.step_noise[(item * steps + step) * STYLE..][..STYLE]).copied().collect::<Vec<_>>();
            put(tensor, floats(&values));
        }
        let controls = &input.controls;
        put(&self.scale, floats(controls.scale));
        put(&self.alpha, floats(controls.alpha));
        put(&self.beta, floats(controls.beta));
        put(&self.interpolation, floats(controls.interpolation));
        put(&self.previous, floats(controls.previous));
        put(&self.use_diffusion, ints(controls.use_diffusion));
        put(&self.has_previous, ints(controls.has_previous));
        words
    }

    /// Splits the downloaded output region, each item's durations cut to its tokens.
    pub fn unpack(&self, words: &[f32], lengths: &[i32]) -> EncoderOutput {
        let slice = |tensor: &Tensor| &words[self.outputs.offset(tensor)..][..tensor.elements()];
        let durations = slice(&self.durations);
        let rows = self.durations.rows;
        EncoderOutput {
            durations: lengths.iter().enumerate().map(|(item, length)| durations[item * rows..][..*length as usize].to_vec()).collect(),
            style: slice(&self.style).to_vec(),
            reference: slice(&self.acoustic).to_vec(),
        }
    }
}
