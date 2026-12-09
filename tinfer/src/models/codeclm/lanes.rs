//! The codec on streams of its own, beside the decode steps: a job decodes a few takes' new
//! frames and copies the audio to the host; the loop picks it up when its event is done.

use std::collections::VecDeque;

use super::native::{HOP, Network, State};
use super::take::Window;
use crate::Result;
use crate::gpu::{Context, Event, Gpu, Pinned};

/// What one codec call decodes at most. A lane reserves the codec's working memory for it,
/// about a gigabyte for 400 frames, so each lane is sized for the chunks it carries: a first
/// chunk is a few frames, a later one fifty and the frames of context before them.
#[derive(Clone, Copy)]
pub(super) struct Size {
    pub windows: usize,
    pub frames: usize,
}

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

pub(super) struct Lane {
    size: Size,
    gpu: Gpu,
    jobs: VecDeque<Job>,
    spare: Vec<Pinned<f32>>,
}

impl Lane {
    /// An `urgent` lane decodes ahead of the other lane; chunks a listener waits on go there.
    pub fn new(context: Context, network: &Network, state: &State, urgent: bool, size: Size) -> Result<Self> {
        let mut gpu = if urgent { Gpu::urgent(context)? } else { Gpu::new(context)? };
        gpu.reserve_for(|gpu| {
            let codes = state.frames(gpu, &vec![[0, 0, 1]; size.windows], size.frames)?;
            network.codec.decode_on_device(gpu, &codes, size.windows, size.frames).map(drop)
        })?;
        Ok(Self { size, gpu, jobs: VecDeque::new(), spare: Vec::new() })
    }

    pub fn busy(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Queues the codec for `items`, a few windows a call, after the steps `after` marks:
    /// they recorded the rows the windows read.
    pub fn launch(&mut self, network: &Network, state: &State, after: &Event, items: Vec<Item>) -> Result<()> {
        self.gpu.after(after)?;
        let mut items = items.into_iter().peekable();
        while items.peek().is_some() {
            let group = items.by_ref().take(self.size.windows).collect::<Vec<_>>();
            let frames = group.iter().map(|item| item.window.decoded.len()).max().expect("a group has a window").next_multiple_of(8);
            assert!(frames <= self.size.frames, "a codec window of {frames} frames");
            let windows = group.iter().map(|item| [item.slot as i32, item.window.decoded.start as i32, item.window.decoded.len() as i32]).collect::<Vec<_>>();
            let mut audio = match self.spare.pop() {
                Some(audio) => audio,
                None => Pinned::new(self.gpu.context, self.size.windows * self.size.frames * HOP)?,
            };
            let mark = self.gpu.mark();
            let codes = state.frames(&mut self.gpu, &windows, frames)?;
            let decoded = network.codec.decode_on_device(&mut self.gpu, &codes, group.len(), frames)?;
            self.gpu.read_later(decoded.ptr, &mut audio, group.len() * frames * HOP)?;
            self.gpu.release(mark);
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
