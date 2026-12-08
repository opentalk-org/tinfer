#[cfg(test)]
use std::collections::HashMap;

use cudarc::driver::{result, sys};

#[cfg(test)]
use super::device::Gpu;
use super::driver;
use crate::Result;

/// Device time per launch, bracketed by events: for finding where a forward pass spends its
/// time. Not for graph capture, and it slows the launches it measures.
#[derive(Default)]
pub struct Profile {
    spans: Vec<(String, sys::CUevent, sys::CUevent)>,
}

impl Profile {
    pub(super) fn begin(stream: sys::CUstream) -> Result<sys::CUevent> {
        let event = driver(result::event::create(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        driver(unsafe { result::event::record(event, stream) })?;
        Ok(event)
    }

    pub(super) fn end(&mut self, stream: sys::CUstream, label: String, start: sys::CUevent) -> Result<()> {
        let end = Self::begin(stream)?;
        self.spans.push((label, start, end));
        Ok(())
    }
}

#[cfg(test)]
impl Gpu {
    pub fn start_profile(&mut self) {
        self.profile = Some(Profile::default());
    }

    /// Device milliseconds and launch counts per label, longest first.
    pub fn finish_profile(&mut self) -> Result<Vec<(String, f32, usize)>> {
        let profile = self.profile.take().expect("a profile was started");
        self.synchronize()?;
        let mut totals: HashMap<String, (f32, usize)> = HashMap::new();
        for (label, start, end) in profile.spans {
            let elapsed = driver(unsafe { result::event::elapsed(start, end) })?;
            let total = totals.entry(label).or_default();
            total.0 += elapsed;
            total.1 += 1;
            driver(unsafe { result::event::destroy(start) })?;
            driver(unsafe { result::event::destroy(end) })?;
        }
        let mut totals = totals.into_iter().map(|(label, (milliseconds, count))| (label, milliseconds, count)).collect::<Vec<_>>();
        totals.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(totals)
    }
}
