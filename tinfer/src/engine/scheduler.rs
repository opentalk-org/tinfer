use std::collections::HashMap;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use super::caller::{Call, TokenizeJob, Tokenized};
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
        .filter(|request| {
            !request.in_flight && !request.tokenizing && (request.rendering.is_empty() || request.waiting) && request.prepared.is_empty()
        })
        .filter_map(|request| request.deadline)
        .chain(requests.iter().filter_map(|request| request.batch_at).filter(|batch_at| *batch_at > now))
        .min()
        .map_or(Duration::from_secs(3_600), |deadline| deadline.saturating_duration_since(now))
}

/// Ends a stream on an error before its next step.
fn fail(request: &mut Request, model: &dyn Model, error: Error) {
    request.cancelled = true;
    close_session(request, model);
    let _ = request.output.send(Delivery::Error(error));
}

/// Hands every chunk committed this round to its entry's tokenizer; the stream waits for the
/// tokens before it commits more.
fn tokenize(registry: &Registry, requests: &mut [Request]) {
    for request in requests.iter_mut().filter(|request| !request.chunks.is_empty() && !request.tokenizing) {
        request.tokenizing = true;
        let limit = request.limit();
        request.marks.chunks = request.chunks.iter().map(|chunk| request.marks.take(chunk, limit)).collect();
        let job = TokenizeJob {
            stream: request.id,
            scope: request.scope.clone(),
            texts: request.chunks.iter().map(|chunk| chunk.text.clone()).collect(),
            marks: request.marks.chunks.clone(),
        };
        registry.entry(request.entry).workers.tokenize.send(job).expect("an entry's tokenizer runs while the entry exists");
    }
}

/// Queues tokenized chunks as units; results for streams that ended meanwhile are dropped.
pub(crate) fn accept_tokens(registry: &Registry, requests: &mut [Request], results: Vec<Tokenized>, batch_wait: Duration) {
    let batch_at = Instant::now() + batch_wait;
    for result in results {
        let Some(request) = requests.iter_mut().find(|request| request.id == result.stream && !request.cancelled) else { continue };
        request.tokenizing = false;
        let model = registry.entry(request.entry).model.clone();
        let accepted = result.tokens.into_iter().collect::<Result<Vec<_>>>().and_then(|tokens| request.accept(tokens, model.max_tokens(), batch_at));
        if let Err(error) = accepted {
            fail(request, model.as_ref(), error);
        }
    }
}

/// Starts one step on every idle entry that has ready streams, highest priority first. A
/// stream that would start a unit joins only while the model has capacity for it.
pub(crate) fn dispatch(registry: &mut Registry, requests: &mut [Request]) {
    let now = Instant::now();
    let planned = requests.par_iter_mut().map(|request| request.plan(now)).collect::<Vec<_>>();
    for (request, result) in requests.iter_mut().zip(planned) {
        if let Err(error) = result {
            fail(request, registry.entry(request.entry).model.as_ref(), error);
        }
    }
    tokenize(registry, requests);
    let mut ready: HashMap<EntryId, Vec<usize>> = HashMap::new();
    for (index, request) in requests.iter().enumerate().filter(|(_, request)| request.ready()) {
        ready.entry(request.entry).or_default().push(index);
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
        // A batch of starts waits for streams still tokenizing, which join it once their tokens
        // return; with none on the way, waiting gains nothing.
        let joining = requests.iter().any(|request| request.entry == entry && request.tokenizing);
        if starts == indices.len() && starts < capacity && !start_due && joining {
            continue;
        }
        let mut free = registry.entry(entry).model.capacity();
        let admitted = indices
            .into_iter()
            .filter(|index| {
                let units = requests[*index].starting_units();
                let fits = units <= free;
                free -= units.min(free);
                fits
            })
            .take(capacity)
            .collect::<Vec<_>>();
        if admitted.is_empty() {
            continue;
        }
        let Some(model) = registry.acquire(entry) else { continue };
        let inputs = admitted.into_iter().map(|index| requests[index].step(now)).collect();
        registry.entry(entry).workers.step.send(Call { entry, model, inputs }).expect("an entry's step loop runs while the entry exists");
    }
}
