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
}

impl Drop for Graph {
    fn drop(&mut self) {
        self.context.bind().expect("bind CUDA context");
        unsafe { result::graph::exec_destroy(self.exec) }.expect("destroy CUDA graph");
    }
}
