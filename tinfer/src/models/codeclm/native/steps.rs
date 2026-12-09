//! The decode step as CUDA graphs, one per count of slots and of text rows: a step is some
//! 330 launches, and queued one by one they would cost the host a third of the time the
//! device takes to run them. Replayed, a step is one call.

use std::collections::HashMap;

use crate::Result;
use crate::gpu::{Graph, Gpu, Pinned, Tensor};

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
    steps: HashMap<(usize, usize), Step>,
}

impl Steps {
    /// Captures a step for every count of slots up to `capacity` and every bucket of text
    /// rows. Nothing runs; `gpu`'s arena must be as empty at every replay as it is now.
    pub fn capture(gpu: &mut Gpu, state: &State, network: &Network, head: Option<&PointerHead>, pool: &Pool, capacity: usize) -> Result<Self> {
        let mut steps = HashMap::new();
        for slots in (ROW_STEP..=capacity).step_by(ROW_STEP) {
            for fill in FILL_BUCKETS {
                let mut pointed = None;
                let graph = gpu.capture(|gpu| {
                    pointed = state.pass(gpu, network, head, pool, slots, fill)?;
                    Ok(())
                })?;
                steps.insert((slots, fill), Step { graph, pointed });
            }
        }
        Ok(Self { steps })
    }

    /// Queues one decode step over the first `slots` slots with `fill` text rows after them.
    /// With `pointed`, queues a copy of every row's query or key for the word pointer.
    pub fn run(&self, gpu: &mut Gpu, state: &State, slots: usize, fill: &[FillRow], pointed: Option<&mut Pinned<f32>>) -> Result<()> {
        state.fill(gpu, slots, fill)?;
        let step = &self.steps[&(slots, fill.len())];
        gpu.replay(&step.graph)?;
        if let Some(pointed) = pointed {
            let source = step.pointed.expect("only a model with the head reads the pointer");
            gpu.read_later(source.ptr, pointed, (slots + fill.len()) * POINTER)?;
        }
        Ok(())
    }
}
