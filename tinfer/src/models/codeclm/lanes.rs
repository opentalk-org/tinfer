//! The codec on streams of its own, beside the decode steps: a job decodes a few takes' new
//! frames and copies the audio to the host; the loop picks it up when its event is done.

use std::collections::{HashMap, VecDeque};

use super::native::{HOP, Network, State};
use super::take::Window;
use crate::Result;
use crate::gpu::{Context, DType, Event, Gpu, Graph, Pinned, Tensor};

/// What one codec call decodes at most. A lane reserves the codec's working memory for it,
/// about a gigabyte for 400 frames, so each lane is sized for the chunks it carries: a first
/// chunk is a few frames, a later one fifty and the frames of context before them.
#[derive(Clone, Copy)]
pub(super) struct Size {
    pub windows: usize,
    pub frames: usize,
}

/// Frames a window is padded to a multiple of.
const FRAME_STEP: usize = 8;

pub(super) const FIRST: Size = Size { windows: 8, frames: 16 };
pub(super) const LATER: Size = Size { windows: 4, frames: 64 };

/// A take's window on its way through the codec.
pub(super) struct Item {
    pub stream: u64,
    pub unit: u64,
    pub slot: usize,
    pub window: Window,
}

struct Job {
    event: Event,
    audio: Pinned<f32>,
    frames: usize,
    items: Vec<Item>,
}

/// A codec call of one size, captured: a call is some 470 launches, and queued one by one
/// they held the loop for longer than a decode step of a few rows takes.
struct Decode {
    graph: Graph,
    /// Where the call reads its windows, int32 `[windows, 3]`, and leaves its samples.
    list: Tensor,
    audio: Tensor,
}

pub(super) struct Lane {
    size: Size,
    gpu: Gpu,
    /// By windows and frames, every count of windows and every eight frames up to `size`.
    decodes: HashMap<(usize, usize), Decode>,
    jobs: VecDeque<Job>,
    spare: Vec<Pinned<f32>>,
}

/// The codec over `windows` windows of `frames` frames; returns where it reads the windows
/// and where it leaves the samples.
fn decode(gpu: &mut Gpu, network: &Network, state: &State, windows: usize, frames: usize) -> Result<(Tensor, Tensor)> {
    let list = gpu.alloc(DType::I32, 1, windows, 3, 0);
    let codes = state.frames(gpu, &list, frames)?;
    Ok((list, network.codec.decode_on_device(gpu, &codes, windows, frames)?))
}

impl Lane {
    /// An `urgent` lane decodes ahead of the other lane; chunks a listener waits on go there.
    pub fn new(context: Context, network: &Network, state: &State, urgent: bool, size: Size) -> Result<Self> {
        let mut gpu = if urgent { Gpu::urgent(context)? } else { Gpu::new(context)? };
        gpu.reserve_for(|gpu| decode(gpu, network, state, size.windows, size.frames).map(drop))?;
        let mut decodes = HashMap::new();
        for windows in 1..=size.windows {
            for frames in (FRAME_STEP..=size.frames).step_by(FRAME_STEP) {
                let (mark, mut ends) = (gpu.mark(), None);
                let graph = gpu.capture(|gpu| {
                    ends = Some(decode(gpu, network, state, windows, frames)?);
                    Ok(())
                })?;
                gpu.release(mark);
                let (list, audio) = ends.expect("the capture ran the call");
                decodes.insert((windows, frames), Decode { graph, list, audio });
            }
        }
        Ok(Self { size, gpu, decodes, jobs: VecDeque::new(), spare: Vec::new() })
    }

    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Queues the codec for `items`, a few windows a call, after the steps `after` marks:
    /// they recorded the rows the windows read.
    pub fn launch(&mut self, after: &Event, items: Vec<Item>) -> Result<()> {
        self.gpu.after(after)?;
        let mut items = items.into_iter().peekable();
        while items.peek().is_some() {
            let group = items.by_ref().take(self.size.windows).collect::<Vec<_>>();
            let frames = group.iter().map(|item| item.window.decoded.len()).max().expect("a group has a window").next_multiple_of(FRAME_STEP);
            assert!(frames <= self.size.frames, "a codec window of {frames} frames");
            let windows = group.iter().map(|item| [item.slot as i32, item.window.decoded.start as i32, item.window.decoded.len() as i32]).collect::<Vec<_>>();
            let mut audio = match self.spare.pop() {
                Some(audio) => audio,
                None => Pinned::new(self.gpu.context, self.size.windows * self.size.frames * HOP)?,
            };
            // Calls queue one after another on the lane's stream, so each finds the arena
            // as its graph was captured.
            let decode = &self.decodes[&(group.len(), frames)];
            self.gpu.upload(&decode.list, &windows)?;
            self.gpu.replay(&decode.graph)?;
            self.gpu.read_later(decode.audio.ptr, &mut audio, group.len() * frames * HOP)?;
            self.jobs.push_back(Job { event: self.gpu.mark_event()?, audio, frames, items: group });
        }
        Ok(())
    }

    /// The samples each finished window hands out, oldest job first; with `wait`, of every
    /// job queued.
    pub fn finished(&mut self, wait: bool) -> Result<Vec<(Item, Vec<f32>)>> {
        let mut done = Vec::new();
        while let Some(job) = self.jobs.front() {
            if wait {
                job.event.wait()?;
            }
            if !job.event.done()? {
                break;
            }
            let job = self.jobs.pop_front().expect("checked above");
            for (index, item) in job.items.into_iter().enumerate() {
                let first = (index * job.frames + item.window.sent.start - item.window.decoded.start) * HOP;
                let samples = job.audio.values()[first..first + item.window.sent.len() * HOP].to_vec();
                done.push((item, samples));
            }
            self.spare.push(job.audio);
        }
        Ok(done)
    }
}
