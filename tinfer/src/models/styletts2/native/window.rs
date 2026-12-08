use super::{ENCODING, Network, SAMPLES_PER_FRAME, TEXT, WINDOW_CORE, WINDOW_FRAMES};
use crate::Result;
use crate::gpu::ops::gather_rows;
use crate::gpu::{Context, DType, Gpu, Graph, RowTable, Tensor};

/// One decoder window per item, host data in `[B, T, C]` order.
pub struct WindowInput<'a> {
    pub batch: usize,
    /// `[B, 176]`: the row pool row of each frame.
    pub rows: &'a [i32],
    /// `[B, 128]` prosodic style and `[B, 128]` acoustic reference.
    pub style: &'a [f32],
    pub reference: &'a [f32],
    /// `[B, 2]`: the window frame each item's core starts at, and the frames it renders.
    pub cores: &'a [i32],
    /// `[B]`: the factor on each item's predicted F0.
    pub pitch: &'a [f32],
    /// `[B, 9]` harmonic phases before each core.
    pub phase: &'a [f32],
    /// `[B]`: the noise seed of each window's first sample.
    pub seeds: &'a [u64],
}

pub struct WindowOutput {
    /// `[B, 128 * 600]`: the samples from the first of each core; the core's frames are valid.
    pub audio: Vec<f32>,
    /// `[B, 9]`: the phases after each core, which the next window starts from.
    pub phase: Vec<f32>,
}

/// A window's inputs and outputs in device memory, at fixed addresses a graph can bake in.
#[derive(Clone, Copy)]
pub(super) struct Buffers {
    pub rows: Tensor,
    /// Gathered from the row pool by `rows`: duration-encoder and text-encoder features per frame.
    pub encoding: Tensor,
    pub asr: Tensor,
    pub style: Tensor,
    pub reference: Tensor,
    pub cores: Tensor,
    pub pitch: Tensor,
    pub phase: Tensor,
    pub seeds: Tensor,
    pub audio: Tensor,
    pub next: Tensor,
}

impl Buffers {
    pub(super) fn alloc(gpu: &mut Gpu, batch: usize) -> Self {
        Self {
            rows: gpu.alloc(DType::I32, batch, WINDOW_FRAMES, 1, 0),
            encoding: gpu.alloc(DType::F32, batch, WINDOW_FRAMES, ENCODING, 0),
            asr: gpu.alloc(DType::F32, batch, WINDOW_FRAMES, TEXT, 0),
            style: gpu.alloc(DType::F32, batch, 1, 128, 0),
            reference: gpu.alloc(DType::F32, batch, 1, 128, 0),
            cores: gpu.alloc(DType::I32, batch, 1, 2, 0),
            pitch: gpu.alloc(DType::F32, batch, 1, 1, 0),
            phase: gpu.alloc(DType::F32, batch, 1, 9, 0),
            seeds: gpu.alloc(DType::U64, batch, 1, 1, 0),
            audio: gpu.alloc(DType::F32, batch, 1, WINDOW_CORE * SAMPLES_PER_FRAME, 0),
            next: gpu.alloc(DType::F32, batch, 1, 9, 0),
        }
    }

    /// The first `batch` items: every tensor is item-major, so a prefix is a valid tensor.
    fn items(&self, batch: usize) -> Self {
        let take = |tensor: Tensor| Tensor { batch, ..tensor };
        Self {
            rows: take(self.rows),
            encoding: take(self.encoding),
            asr: take(self.asr),
            style: take(self.style),
            reference: take(self.reference),
            cores: take(self.cores),
            pitch: take(self.pitch),
            phase: take(self.phase),
            seeds: take(self.seeds),
            audio: take(self.audio),
            next: take(self.next),
        }
    }
}

/// Renders decoder windows for up to `capacity` items at once. The arena is sized once for
/// `capacity`, and every batch size is captured as a graph up front, so a call only uploads,
/// replays and downloads.
/// Fills each frame's features from the pool row `buffers.rows` names.
fn gather(gpu: &mut Gpu, buffers: &Buffers, pool: RowTable) -> Result<()> {
    gather_rows(gpu, &buffers.rows, pool, 0, &buffers.asr)?;
    gather_rows(gpu, &buffers.rows, pool, TEXT, &buffers.encoding)
}

pub struct Decoder {
    gpu: Gpu,
    buffers: Buffers,
    graphs: Vec<Graph>,
}

impl Decoder {
    pub fn new(network: &Network, context: Context, pool: RowTable, capacity: usize) -> Result<Self> {
        let mut gpu = Gpu::new(context)?;
        gpu.reserve_for(|gpu| {
            let buffers = Buffers::alloc(gpu, capacity);
            network.compute(gpu, &buffers)
        })?;
        let buffers = Buffers::alloc(&mut gpu, capacity);
        let graphs = (1..=capacity)
            .map(|batch| {
                let items = buffers.items(batch);
                gpu.capture(|gpu| {
                    gather(gpu, &items, pool)?;
                    network.compute(gpu, &items)
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { gpu, buffers, graphs })
    }

    /// Bytes of activation memory held.
    #[cfg(test)]
    pub fn reserved(&self) -> usize {
        self.gpu.reserved()
    }

    pub fn run(&mut self, input: &WindowInput) -> Result<WindowOutput> {
        assert!(input.batch >= 1 && input.batch <= self.graphs.len(), "batch {} outside 1..={}", input.batch, self.graphs.len());
        let buffers = self.buffers.items(input.batch);
        let gpu = &mut self.gpu;
        gpu.upload(&buffers.rows, input.rows)?;
        gpu.upload(&buffers.style, input.style)?;
        gpu.upload(&buffers.reference, input.reference)?;
        gpu.upload(&buffers.cores, input.cores)?;
        gpu.upload(&buffers.pitch, input.pitch)?;
        gpu.upload(&buffers.phase, input.phase)?;
        gpu.upload(&buffers.seeds, input.seeds)?;
        gpu.replay(&self.graphs[input.batch - 1])?;
        Ok(WindowOutput { audio: gpu.download(&buffers.audio)?, phase: gpu.download(&buffers.next)? })
    }
}
