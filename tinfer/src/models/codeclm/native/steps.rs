//! The decode step as CUDA graphs, one per count of slots and of text rows: a step is some
//! 330 launches, and queued one by one they would cost the host a third of the time the
//! device takes to run them. Replayed, a step is one call. A model that takes adapters has
//! each step three times: a step none of whose rows has an adapter runs as it would without
//! them, and one whose adapters fit in the tiles its rows fill starts no block for the rest.

use std::collections::HashMap;

use crate::Result;
use crate::gpu::{Buffer, DType, Graph, Gpu, Pinned, Tensor};

use super::adapt::{ADAPT_TILE, group, listed, positions};
use super::adapters::Adapters;
use super::body::ROW_STEP;
use super::state::{FillRow, State};
use super::{Network, POINTER, PointerHead, Pool};

/// Text rows a step can take along; the host pads what it has to the next of these.
pub const FILL_BUCKETS: [usize; 9] = [0, 8, 16, 24, 32, 48, 64, 96, 128];

struct Step {
    graph: Graph,
    /// Where the graph leaves what the word pointer reads, when the model has the head.
    pointed: Option<Tensor>,
}

pub struct Steps {
    /// By slots, text rows and the positions the step lists for rows with adapters, zero for
    /// a step without them.
    steps: HashMap<(usize, usize, usize), Step>,
    /// The rows of a step that have an adapter and each one's adapter, as `group` lists
    /// them: the host's, written before the step that reads them.
    order: Buffer,
    adapters: Buffer,
}

impl Steps {
    /// Captures a step for every count of slots up to `capacity` and every bucket of text
    /// rows. Nothing runs; `gpu`'s arena must be as empty at every replay as it is now.
    pub fn capture(gpu: &mut Gpu, state: &State, network: &Network, head: Option<&PointerHead>, pool: &Pool, adapters: &Adapters, capacity: usize) -> Result<Self> {
        let most = positions(capacity + FILL_BUCKETS[FILL_BUCKETS.len() - 1]) * size_of::<i32>();
        let (order, slots) = (Buffer::new(gpu.context, most)?, Buffer::new(gpu.context, most)?);
        let adapting = adapters.adapting(order.ptr, slots.ptr);
        let mut steps = HashMap::new();
        for slots in (ROW_STEP..=capacity).step_by(ROW_STEP) {
            for fill in FILL_BUCKETS {
                let rows = slots + fill;
                let with = [rows.div_ceil(ADAPT_TILE) * ADAPT_TILE, positions(rows)];
                for positions in [0].into_iter().chain(with.into_iter().filter(|_| adapters.enabled())) {
                    let mut pointed = None;
                    let graph = gpu.capture(|gpu| {
                        pointed = state.pass(gpu, network, head, pool, slots, fill, (positions > 0).then_some((adapting, positions)))?;
                        Ok(())
                    })?;
                    steps.insert((slots, fill, positions), Step { graph, pointed });
                }
            }
        }
        Ok(Self { steps, order, adapters: slots })
    }

    /// Queues one decode step over the first `slots` slots with `fill` text rows after them;
    /// `adapters` names each row's adapter, negative for none. With `pointed`, queues a copy
    /// of every row's query or key for the word pointer.
    pub fn run(&self, gpu: &mut Gpu, state: &State, slots: usize, fill: &[FillRow], adapters: &[i32], pointed: Option<&mut Pinned<f32>>) -> Result<()> {
        assert_eq!(adapters.len(), slots + fill.len(), "an adapter or none for every row of the step");
        state.fill(gpu, slots, fill)?;
        let mut positions = 0;
        if adapters.iter().any(|adapter| *adapter >= 0) {
            let (order, of_positions) = group(adapters);
            positions = listed(&order, adapters.len());
            for (buffer, values) in [(&self.order, order), (&self.adapters, of_positions)] {
                gpu.upload(&Tensor { ptr: buffer.ptr, dtype: DType::I32, batch: 1, rows: positions, cols: 1, halo: 0 }, &values[..positions])?;
            }
        }
        let step = &self.steps[&(slots, fill.len(), positions)];
        gpu.replay(&step.graph)?;
        if let Some(pointed) = pointed {
            let source = step.pointed.expect("only a model with the head reads the pointer");
            gpu.read_later(source.ptr, pointed, (slots + fill.len()) * POINTER)?;
        }
        Ok(())
    }
}
