use cudarc::driver::result::stream::StreamKind;
use cudarc::driver::{result, sys};

use super::device::{Context, Gpu};
use super::driver;
use crate::Result;

/// A captured sequence of launches, replayed with one call. Its kernels keep the arena
/// addresses they were captured with, so it replays only on the `Gpu` that captured it, with
/// the same tensors.
pub struct Graph {
    exec: sys::CUgraphExec,
    context: Context,
}

// SAFETY: the executable graph belongs to `context`, which drop binds first.
unsafe impl Send for Graph {}

impl Gpu {
    /// Records `pass` on this stream without running it.
    pub fn capture(&mut self, pass: impl FnOnce(&mut Self) -> Result<()>) -> Result<Graph> {
        assert!(!self.is_planning(), "capture needs a reserved arena");
        self.context.bind()?;
        driver(unsafe { result::stream::begin_capture(self.stream(), sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) })?;
        let recorded = pass(self);
        let graph = driver(unsafe { result::stream::end_capture(self.stream()) })?;
        recorded?;
        let exec =
            unsafe { result::graph::instantiate(graph, sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH) };
        driver(unsafe { result::graph::destroy(graph) })?;
        let exec = driver(exec)?;
        // Uploaded now, the graph's first launch costs no more than any other.
        driver(unsafe { sys::cuGraphUpload(exec, self.stream()) }.result())?;
        Ok(Graph { exec, context: self.context })
    }

    pub fn replay(&mut self, graph: &Graph) -> Result<()> {
        driver(unsafe { result::graph::launch(graph.exec, self.stream()) })
    }

    /// Queues `work` on a stream beside this one, to start once what this one has queued so
    /// far is done: work that reads what is ready and that the next launches here do not
    /// wait for. Captured, the two run side by side in the graph. `rejoin` ends it.
    pub fn beside(&mut self, work: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        if self.is_planning() {
            return work(self);
        }
        let side = self.side;
        driver(unsafe { result::event::record(side.fork, self.stream) })?;
        driver(unsafe { result::stream::wait_event(side.stream, side.fork, sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })?;
        let main = std::mem::replace(&mut self.stream, side.stream);
        let queued = work(self);
        self.stream = main;
        queued?;
        driver(unsafe { result::event::record(side.join, side.stream) })
    }

    /// Makes what this stream queues next wait for the work last queued `beside` it.
    pub fn rejoin(&mut self) -> Result<()> {
        if self.is_planning() {
            return Ok(());
        }
        driver(unsafe { result::stream::wait_event(self.stream, self.side.join, sys::CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) })
    }
}

/// A stream of work queued beside a `Gpu`'s own, with the events that tie the two.
#[derive(Clone, Copy)]
pub(super) struct Side {
    pub(super) stream: sys::CUstream,
    fork: sys::CUevent,
    join: sys::CUevent,
}

impl Side {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            stream: driver(result::stream::create(StreamKind::NonBlocking))?,
            fork: driver(result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?,
            join: driver(result::event::create(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?,
        })
    }

    pub(super) fn destroy(self) {
        for event in [self.fork, self.join] {
            unsafe { result::event::destroy(event) }.expect("destroy CUDA event");
        }
        unsafe { result::stream::destroy(self.stream) }.expect("destroy CUDA stream");
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        unsafe { result::graph::exec_destroy(self.exec) }.expect("destroy CUDA graph");
    }
}
