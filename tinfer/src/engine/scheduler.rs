use super::caller::{Call, Dispatch};
use super::chunker::{Chunker, PreparedChunk};
use super::engine::Delivery;
use super::registry::{EntryId, Registry};
use crate::{Error, ModelOperation, ModelRequest, Result, StreamParams};
use crossbeam_channel::Sender;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};
pub(crate) struct ActiveChunk {
    pub entry: EntryId,
    pub text: String,
    pub span: std::ops::Range<usize>,
}
pub(crate) struct Request {
    pub id: u64,
    pub model: String,
    pub voice: String,
    pub params: StreamParams,
    pub text: String,
    pub committed: usize,
    pub committed_chars: usize,
    pub text_index: usize,
    pub output_index: u64,
    pub pending: usize,
    pub forced: bool,
    pub finished: bool,
    pub cancelled: bool,
    pub deadline: Option<Instant>,
    pub batch_at: Option<Instant>,
    pub prepared: VecDeque<PreparedChunk>,
    pub active: Option<ActiveChunk>,
    pub created_at: Instant,
    pub start_time: Option<Instant>,
    pub collected_time: Duration,
    pub nonce: u64,
    pub chunker: Chunker,
    pub state: serde_json::Value,
    pub output: Sender<Delivery>,
}

impl Request {
    pub fn new(id: u64, model: String, voice: String, language: String, params: StreamParams, output: Sender<Delivery>) -> Result<Self> {
        Ok(Self {
            id,
            model,
            voice,
            params,
            text: String::new(),
            committed: 0,
            committed_chars: 0,
            text_index: 0,
            output_index: 0,
            pending: 0,
            forced: false,
            finished: false,
            cancelled: false,
            deadline: None,
            batch_at: None,
            prepared: VecDeque::new(),
            active: None,
            created_at: Instant::now(),
            start_time: None,
            collected_time: Duration::ZERO,
            nonce: 0,
            chunker: Chunker::new(&language)?,
            state: serde_json::Value::Object(Default::default()),
            output,
        })
    }

    /// Whitespace is kept because streaming clients send separators as their own appends.
    pub fn append(&mut self, text: String) {
        if self.drained() && !text.trim().is_empty() {
            self.deadline = Some(Instant::now() + self.params.timeout);
        }
        self.text.push_str(&text);
    }

    /// Uncommitted whitespace produces no audio, so it does not keep a stream open.
    pub fn drained(&self) -> bool {
        self.text[self.committed..].trim().is_empty()
    }

    pub fn finish(&mut self) {
        self.forced = true;
        self.finished = true;
        if self.pending == 0 && self.active.is_none() && self.drained() {
            let _ = self.output.send(Delivery::End(true));
        }
    }

    fn prepare(&mut self, now: Instant, batch_wait: Duration) -> Result<bool> {
        if self.cancelled || self.pending > 0 {
            return Ok(false);
        }
        if self.active.is_some() {
            return Ok(true);
        }
        if !self.prepared.is_empty() {
            return Ok(true);
        }
        if self.drained() {
            self.deadline = None;
            return Ok(false);
        }
        let pending = &self.text[self.committed..];
        let index = self.text_index;
        let trigger = self.params.chunk_length_schedule[index.min(self.params.chunk_length_schedule.len() - 1)];
        let trigger_now = if self.forced {
            self.forced = false;
            true
        } else {
            pending.chars().count() > trigger || self.deadline.is_some_and(|deadline| deadline <= now)
        };
        if !trigger_now {
            return Ok(false);
        }
        let base = self.committed;
        self.prepared = self
            .chunker
            .prepare(pending, self.committed_chars, index, &self.params.chunk_length_schedule)?
            .into_iter()
            .map(|mut chunk| {
                chunk.bytes += base;
                chunk
            })
            .collect();
        self.batch_at = Some(now + batch_wait);
        Ok(true)
    }

    fn priority(&self, now: Instant) -> u128 {
        let first_audio = (self.output_index == 0) as u128 * 2_000_000_000_000_000_000;
        let realtime =
            self.start_time.is_some_and(|start| now.duration_since(start) > self.collected_time) as u128 * 1_000_000_000_000_000_000;
        first_audio + realtime + now.duration_since(self.created_at).as_nanos()
    }
}

pub(crate) fn find_request(requests: &mut [Request], id: u64) -> Result<&mut Request> {
    requests.iter_mut().find(|request| request.id == id).ok_or_else(|| Error::Validation("stream is closed".into()))
}

/// Prepared requests whose batch is already due are waiting for a busy entry; its
/// `Complete` message wakes the coordinator, so their past instants must not force a zero wait.
pub(crate) fn next_wait(requests: &[Request]) -> Duration {
    let now = Instant::now();
    requests
        .iter()
        .filter(|request| request.pending == 0 && request.active.is_none() && request.prepared.is_empty())
        .filter_map(|request| request.deadline)
        .chain(requests.iter().filter_map(|request| request.batch_at).filter(|batch_at| *batch_at > now))
        .min()
        .map_or(Duration::from_secs(3_600), |deadline| deadline.saturating_duration_since(now))
}

pub(crate) fn unload(requests: &mut Vec<Request>, model: &str) {
    requests.retain(|request| {
        if request.model != model {
            return true;
        }
        let _ = request.output.send(Delivery::Error(Error::Catalog(format!("model unloaded: {model}"))));
        false
    });
}

pub(crate) fn dispatch(registry: &mut Registry, requests: &mut [Request], work: &Sender<Call>, batch_wait: Duration) {
    let now = Instant::now();
    let mut ready: HashMap<String, Vec<usize>> = HashMap::new();
    let mut model_order = Vec::new();
    let prepared = requests.par_iter_mut().map(|request| request.prepare(now, batch_wait)).collect::<Vec<_>>();
    for (index, result) in prepared.into_iter().enumerate() {
        let request = &requests[index];
        match result {
            Ok(true) => {
                if !ready.contains_key(&request.model) {
                    model_order.push(request.model.clone());
                }
                ready.entry(request.model.clone()).or_default().push(index);
            }
            Ok(false) => {}
            Err(error) => {
                let _ = request.output.send(Delivery::Error(error));
            }
        }
    }
    for indices in ready.values_mut() {
        indices.sort_by_key(|index| std::cmp::Reverse(requests[*index].priority(now)));
    }
    model_order.sort_by_key(|model| std::cmp::Reverse(ready[model].first().map_or(0, |index| requests[*index].priority(now))));
    for model_id in model_order {
        let indices = ready.get_mut(&model_id).expect("model came from ready map");
        let starts = indices.iter().filter(|index| requests[**index].active.is_none()).count();
        let capacity = registry.batch_capacity(&model_id).expect("ready model is loaded");
        let start_due = indices
            .iter()
            .filter(|index| requests[**index].active.is_none())
            .any(|index| requests[*index].batch_at.is_none_or(|deadline| deadline <= now));
        if starts == indices.len() && starts < capacity && !start_due {
            continue;
        }
        while !indices.is_empty() {
            let Some((position, (entry, model, max_batch))) = indices.iter().enumerate().find_map(|(position, index)| {
                let pinned = requests[*index].active.as_ref().map(|active| active.entry);
                registry.choose(&model_id, pinned).map(|chosen| (position, chosen))
            }) else {
                break;
            };
            let first = indices.remove(position);
            let operation = if requests[first].active.is_some() { ModelOperation::Continue } else { ModelOperation::Start };
            let mut selected = vec![first];
            let mut candidate = 0;
            while selected.len() < max_batch && candidate < indices.len() {
                let request = &requests[indices[candidate]];
                let request_operation = if request.active.is_some() { ModelOperation::Continue } else { ModelOperation::Start };
                let compatible_entry = request.active.as_ref().is_none_or(|active| active.entry == entry);
                if request_operation == operation && compatible_entry {
                    selected.push(indices.remove(candidate));
                } else {
                    candidate += 1;
                }
            }
            let mut batch = Vec::with_capacity(selected.len());
            let mut dispatches = Vec::with_capacity(selected.len());
            for index in selected {
                let request = &mut requests[index];
                if operation == ModelOperation::Start {
                    let chunk = request.prepared.pop_front().expect("ready request has prepared text");
                    request.committed = chunk.bytes;
                    request.committed_chars = chunk.span.end;
                    request.active = Some(ActiveChunk { entry, text: chunk.text, span: chunk.span });
                    request.text_index += 1;
                    request.start_time = Some(now);
                    request.batch_at = None;
                    request.collected_time = Duration::ZERO;
                    request.deadline = (!request.drained()).then(|| now + request.params.timeout);
                }
                let active = request.active.as_ref().expect("ready request has active text");
                request.pending += 1;
                batch.push(ModelRequest {
                    stream_id: request.id,
                    operation,
                    text: active.text.clone(),
                    voice_id: request.voice.clone(),
                    params: request.params.model.clone(),
                    state: request.state.clone(),
                    alignment_type: request.params.alignment_type,
                });
                dispatches.push(Dispatch {
                    request_id: request.id,
                    chunk_index: request.output_index,
                    text_span: active.span.clone(),
                    nonce: request.nonce,
                });
            }
            work.send(Call { entry, model, batch, dispatches }).expect("caller pool exists while coordinator runs");
        }
    }
}
