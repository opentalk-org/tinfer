//! The encoder as CUDA graphs: each call shape is captured once, ahead or on its first use, and
//! replayed after, so a call costs one upload, one graph launch and one download rather than hundreds of
//! kernel launches from the host.

use std::collections::HashMap;

use super::io::{Io, ROW_STEP, Shape};
use super::{Encoder, EncoderInput, EncoderOutput};
use crate::Result;
use crate::gpu::{Context, DType, Gpu, Graph, RowTable, Tensor};

pub struct EncoderRunner {
    gpu: Gpu,
    /// The fixed input and output regions every call packs into.
    inputs: Tensor,
    outputs: Tensor,
    pool: RowTable,
    graphs: HashMap<Shape, Graph>,
}

/// The two regions, sized for `io`'s shape.
fn regions(gpu: &mut Gpu, io: &Io) -> (Tensor, Tensor) {
    (gpu.alloc(DType::I32, 1, 1, io.input_words(), 0), gpu.alloc(DType::F32, 1, 1, io.output_words(), 0))
}

/// The leading `words` of a region.
fn prefix(region: Tensor, words: usize) -> Tensor {
    assert!(words <= region.cols, "an encoder call is larger than the largest it was sized for");
    Tensor { cols: words, ..region }
}

impl EncoderRunner {
    /// Sizes the arena for `largest`, the biggest call it will take.
    pub fn new(encoder: &Encoder, context: Context, pool: RowTable, largest: &EncoderInput) -> Result<Self> {
        let shape = Shape::of(largest);
        let sizes = Io::new(&shape, 0, 0);
        let mut gpu = Gpu::new(context)?;
        gpu.reserve_for(|gpu| {
            let (inputs, outputs) = regions(gpu, &sizes);
            encoder.compute(gpu, &Io::new(&shape, inputs.ptr, outputs.ptr), largest.sigmas, pool)
        })?;
        let (inputs, outputs) = regions(&mut gpu, &sizes);
        Ok(Self { gpu, inputs, outputs, pool, graphs: HashMap::new() })
    }

    /// Bytes of activation memory held.
    #[cfg(test)]
    pub fn reserved(&self) -> usize {
        self.gpu.reserved()
    }

    /// Writes each item's per-token features to the row pool from `input.targets` on, and returns
    /// the rest.
    pub fn run(&mut self, encoder: &Encoder, input: &EncoderInput) -> Result<EncoderOutput> {
        let shape = Shape::of(input);
        let io = Io::new(&shape, self.inputs.ptr, self.outputs.ptr);
        let words = io.pack(input);
        self.gpu.upload(&prefix(self.inputs, words.len()), &words)?;
        self.capture(encoder, &shape, input.sigmas)?;
        self.gpu.replay(&self.graphs[&shape])?;
        let words = self.gpu.download::<f32>(&prefix(self.outputs, io.output_words()))?;
        Ok(io.unpack(&words, input.lengths))
    }

    /// Captures every shape of up to `batch` items and `rows` tokens with these `sigmas`, so the
    /// calls of a clean start replay graphs rather than capture them.
    pub fn capture_ahead(&mut self, encoder: &Encoder, batch: usize, rows: usize, sigmas: &[f32]) -> Result<()> {
        for items in 1..=batch {
            for width in (ROW_STEP..=rows.next_multiple_of(ROW_STEP)).step_by(ROW_STEP) {
                self.capture(encoder, &Shape::new(items, width, sigmas), sigmas)?;
            }
        }
        Ok(())
    }

    fn capture(&mut self, encoder: &Encoder, shape: &Shape, sigmas: &[f32]) -> Result<()> {
        if !self.graphs.contains_key(shape) {
            let (io, pool) = (Io::new(shape, self.inputs.ptr, self.outputs.ptr), self.pool);
            let graph = self.gpu.capture(|gpu| encoder.compute(gpu, &io, sigmas, pool))?;
            self.graphs.insert(shape.clone(), graph);
        }
        Ok(())
    }

    /// One eager call with every launch timed, since a graph's launches are not.
    #[cfg(test)]
    pub fn profile(&mut self, encoder: &Encoder, input: &EncoderInput) -> Result<Vec<(String, f32, usize)>> {
        let io = Io::new(&Shape::of(input), self.inputs.ptr, self.outputs.ptr);
        let words = io.pack(input);
        self.gpu.upload(&prefix(self.inputs, words.len()), &words)?;
        self.gpu.start_profile();
        encoder.compute(&mut self.gpu, &io, input.sigmas, self.pool)?;
        self.gpu.finish_profile()
    }
}
