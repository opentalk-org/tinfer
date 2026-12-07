use std::collections::HashMap;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::caller::Call;
use super::engine::Delivery;
use super::registry::{EntryId, Registry};
use super::request::Request;
use crate::models::Model;
use crate::{Error, Result};

pub(crate) fn find_request(requests: &mut [Request], id: u64) -> Result<&mut Request> {
    requests.iter_mut().find(|request| request.id == id).ok_or_else(|| Error::Validation("stream is closed".into()))
}

/// Closes the model session unless a step is in flight; the step's completion closes it then.
pub(crate) fn close_session(request: &mut Request, model: &dyn Model) {
    if request.session_open && !request.in_flight {
        request.session_open = false;
        let _ = model.close(request.id);
    }
}

/// Requests waiting for a busy entry are skipped: the entry's `Complete` message wakes the
/// coordinator, so their already-due instants must not force a zero wait.
pub(crate) fn next_wait(requests: &[Request]) -> Duration {
    let now = Instant::now();
    requests
        .iter()
        .filter(|request| !request.in_flight && (request.rendering.is_empty() || request.waiting) && request.prepared.is_empty())
        .filter_map(|request| request.deadline)
        .chain(requests.iter().filter_map(|request| request.batch_at).filter(|batch_at| *batch_at > now))
        .min()
        .map_or(Duration::from_secs(3_600), |deadline| deadline.saturating_duration_since(now))
}

/// Starts one step on every idle entry that has ready streams, highest priority first.
pub(crate) fn dispatch(registry: &mut Registry, requests: &mut [Request], batch_wait: Duration) {
    let now = Instant::now();
    let planned = requests.par_iter_mut().map(|request| request.plan(now, batch_wait)).collect::<Vec<_>>();
    let mut ready: HashMap<EntryId, Vec<usize>> = HashMap::new();
    for (index, result) in planned.into_iter().enumerate() {
        match result {
            Ok(true) => ready.entry(requests[index].entry).or_default().push(index),
            Ok(false) => {}
            Err(error) => {
                let request = &mut requests[index];
                request.cancelled = true;
                close_session(request, registry.entry(request.entry).model.as_ref());
                let _ = request.output.send(Delivery::Error(error));
            }
        }
    }
    let mut entries = ready.into_iter().collect::<Vec<_>>();
    for (_, indices) in &mut entries {
        indices.sort_by_key(|index| std::cmp::Reverse(requests[*index].priority(now)));
    }
    entries.sort_by_key(|(_, indices)| std::cmp::Reverse(requests[indices[0]].priority(now)));
    for (entry, indices) in entries {
        let capacity = registry.entry(entry).config.max_batch;
        let starts = indices.iter().filter(|index| requests[**index].starting()).count();
        let start_due = indices
            .iter()
            .filter(|index| requests[**index].starting())
            .any(|index| requests[*index].batch_at.is_none_or(|deadline| deadline <= now));
        if starts == indices.len() && starts < capacity && !start_due {
            continue;
        }
        let Some(model) = registry.acquire(entry) else { continue };
        let mut inputs = Vec::with_capacity(capacity.min(indices.len()));
        for index in indices.into_iter().take(capacity) {
            inputs.push(requests[index].step(now));
        }
        registry.entry(entry).work.send(Call { entry, model, inputs }).expect("an entry's step loop runs while the entry exists");
    }
}
