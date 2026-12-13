use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};

use super::cache::{self, Cache, Origin};
use super::caller::Workers;
use super::engine::{Delivery, Message};
use super::lifecycle::{Instance, InstanceInfo, InstanceState};
use super::lifecycle::{self, Drain};
use super::registry::{EntryId, Registry, variant_of};
use super::request::Request;
use super::scheduler::{close_session, dispatch, find_request, next_wait};
use super::timeline::Barrier;
use crate::markup::{Input, Resolution};
use crate::models::{Controls, Scope, SessionSpec};
use crate::trace::Outlet;
use crate::{Error, Result, StreamParams};

/// Everything the coordinator thread owns.
struct State {
    registry: Registry,
    requests: Vec<Request>,
    drains: Vec<Drain>,
    next_id: u64,
    /// Handed to each instance's step loop for its completions.
    tx: Sender<Message>,
    /// How long a stream ready to start waits for others to batch with.
    batch_wait: Duration,
    /// None when the configuration turns it off.
    cache: Option<Cache>,
}

impl State {
    fn add(&mut self, instance: Instance) -> EntryId {
        let workers = Workers::spawn(instance.model.clone(), self.tx.clone());
        self.registry.add(instance.model, instance.config, workers)
    }
}

pub(super) fn coordinate(instances: Vec<Instance>, rx: Receiver<Message>, tx: Sender<Message>, batch_wait: Duration, cache: Option<Cache>) {
    let mut state = State { registry: Registry::default(), requests: Vec::new(), drains: Vec::new(), next_id: 1, tx, batch_wait, cache };
    for instance in instances {
        state.add(instance);
    }
    loop {
        let drain_wait =
            lifecycle::next_deadline(&state.drains).map_or(Duration::MAX, |deadline| deadline.saturating_duration_since(Instant::now()));
        let mut stop = match rx.recv_timeout(next_wait(&state.requests).min(drain_wait)) {
            Ok(message) => process(message, &mut state),
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => true,
        };
        while !stop && let Ok(message) = rx.try_recv() {
            stop = process(message, &mut state);
        }
        if stop {
            break;
        }
        dispatch(&mut state.registry, &mut state.requests);
        let removed = lifecycle::settle(&mut state.registry, &mut state.requests, &mut state.drains);
        if let Some(cache) = state.cache.as_mut().filter(|_| !removed.is_empty()) {
            cache.forget(&removed);
        }
    }
    // Step loops blocked on sending a completion fail once the receiver is gone, so joining cannot deadlock.
    drop(rx);
    state.registry.shutdown();
}

fn process(message: Message, state: &mut State) -> bool {
    let State { registry, requests, drains, next_id, batch_wait, cache, .. } = state;
    match message {
        Message::Add(instance, reply) => {
            let id = instance.config.id.clone();
            let result = if registry.serving(&id) {
                Err(Error::Validation(format!("model already loaded: {id}")))
            } else {
                state.add(instance);
                Ok(())
            };
            let _ = reply.send(result);
        }
        Message::Replace(instance, drain, reply) => {
            let id = instance.config.id.clone();
            if !registry.serving(&id) {
                let _ = reply.send(Err(Error::Catalog(format!("model not found: {id}"))));
                return false;
            }
            let entry = state.add(instance);
            lifecycle::begin(&mut state.registry, &mut state.drains, &id, Some(entry), drain, reply);
        }
        Message::Unload(model, drain, reply) => lifecycle::begin(registry, drains, &model, None, drain, reply),
        Message::Instances(reply) => {
            let instances = registry
                .entries
                .iter()
                .map(|entry| InstanceInfo {
                    instance: entry.id.0,
                    state: if entry.draining { InstanceState::Draining } else { InstanceState::Ready },
                    streams: requests.iter().filter(|request| request.entry == entry.id).count(),
                    config: entry.config.clone(),
                })
                .collect();
            let _ = reply.send(Ok(instances));
        }
        Message::Models(reply) => {
            let _ = reply.send(Ok(registry.infos()));
        }
        Message::Health(reply) => {
            let _ = reply.send(registry.health());
        }
        Message::Voices(model, reply) => {
            let _ = reply.send(registry.voices(&model));
        }
        Message::Serving(model, reply) => {
            let _ = reply.send(registry.serving_models(&model));
        }
        Message::Create(model, voice, params, text, reply) => {
            let id = *next_id;
            *next_id += 1;
            // Text given with the stream is taken as text that may still grow.
            let cached = cache.is_some() && text.is_none();
            let result = create(registry, requests, id, &model, &voice, params, cached).and_then(|(mut request, rx)| {
                if let Some(text) = text {
                    request.push(vec![Input::Text(text)])?;
                    request.forced = true;
                }
                requests.push(request);
                Ok((id, rx))
            });
            let _ = reply.send(result);
        }
        Message::Push(id, inputs, reply) => {
            let result = find_request(requests, id).and_then(|request| {
                request.origin = None;
                request.push(inputs)
            });
            let _ = reply.send(result);
        }
        Message::Flush(id, sequence, reply) => {
            let result = find_request(requests, id).map(|request| {
                request.origin = None;
                request.insert(Barrier::Flush(sequence));
            });
            let _ = reply.send(result);
        }
        Message::Wake(id, reply) => {
            let _ = reply.send(find_request(requests, id).map(drop));
        }
        Message::Force(id, reply) => {
            let result = find_request(requests, id).map(|request| request.forced = true);
            let _ = reply.send(result);
        }
        Message::Finish(id, reply) => {
            let result = find_request(requests, id).map(Request::finish);
            let _ = reply.send(result);
        }
        Message::Last(id, inputs, reply) => {
            let result = find_request(requests, id).and_then(|request| cache::last(cache, request, inputs));
            let _ = reply.send(result);
        }
        Message::Cancel(id, reply) => {
            let result = find_request(requests, id).map(|request| {
                request.cancelled = true;
                request.text.clear();
                request.committed = 0;
                request.events.clear();
                request.prepared.clear();
                request.rendering.clear();
                request.deadline = None;
                request.batch_at = None;
                request.forced = false;
                close_session(request, registry.entry(request.entry).model.as_ref());
                let _ = request.output.send(Delivery::Error(Error::Cancelled));
            });
            let _ = reply.send(result);
        }
        Message::Close(id, reply) => {
            let result = find_request(requests, id).map(|request| {
                close_session(request, registry.entry(request.entry).model.as_ref());
                cache::keep(cache, request);
            });
            if result.is_ok() {
                requests.retain(|request| request.id != id);
            }
            let _ = reply.send(result);
        }
        Message::Complete(call, result) => super::completion::complete(registry, requests, call, result),
        Message::Tokens(results) => super::scheduler::accept_tokens(registry, requests, results, *batch_wait),
        Message::Cache(query) => cache::answer(cache, query),
        Message::Stop(reply) => {
            for mut request in requests.drain(..) {
                let model = registry.entry(request.entry).model.clone();
                close_session(&mut request, model.as_ref());
                let _ = request.output.send(Delivery::Error(Error::Shutdown));
            }
            let _ = reply.send(Ok(()));
            return true;
        }
    }
    false
}

/// Resolves language and settings, then opens the model session on the least loaded entry.
fn create(
    registry: &Registry,
    requests: &[Request],
    id: u64,
    model: &str,
    voice: &str,
    params: StreamParams,
    cached: bool,
) -> Result<(Request, crossbeam_channel::Receiver<Delivery>)> {
    let streams = |entry| requests.iter().filter(|request| request.entry == entry).count();
    let (base, variant) = variant_of(model);
    let entry = registry.assign(base, streams)?;
    if variant.is_some_and(|variant| !entry.model.variants().iter().any(|known| known == variant)) {
        return Err(Error::Catalog(format!("model not found: {model}")));
    }
    if streams(entry.id) >= entry.config.max_streams {
        return Err(Error::Busy(format!("model {model} serves its limit of {} streams", entry.config.max_streams)));
    }
    let overrides = params.model.as_object().ok_or_else(|| Error::Validation("model request settings must be an object".into()))?;
    if let Some(fixed) = overrides.keys().find(|name| entry.model.fixed_settings().contains(&name.as_str())) {
        return Err(Error::Validation(format!("model {model} holds {fixed} for all its streams; a stream cannot set it")));
    }
    let mut settings = entry.settings.clone();
    settings.extend(overrides.clone());
    let voices = entry.model.voices();
    let resolution = Resolution::new(entry.model.info(), &voices);
    let language = match params.language.as_deref().filter(|language| !language.is_empty()) {
        Some(tag) => resolution
            .language(tag)
            .ok_or_else(|| Error::Validation(format!("model {} does not support language: {tag}", entry.model.info().model_id)))?,
        None => entry.model.info().default_language.clone(),
    };
    if !voices.iter().any(|known| known == voice) {
        return Err(Error::Catalog(format!("voice not found: {voice}")));
    }
    let scope = Scope { voice: voice.to_owned(), language, controls: Controls::NEUTRAL, gain: 1.0 };
    entry.model.open(id, &SessionSpec { alignment: params.alignment_type, variant, settings: &settings })?;
    let origin = cached.then(|| Origin { model: base.to_owned(), variant: variant.map(str::to_owned), settings: settings.clone() });
    // A stalled consumer must not block control messages for every stream.
    let (tx, rx) = unbounded();
    let trace = &params.trace;
    let span = tracing::info_span!(parent: None, "stream", trace_id = %trace.trace_id, span_id = %trace.span_id, call_id = trace.call_id.as_deref(), tts.stream = id, tts.model = model, tts.voice = voice);
    // The settings the stream runs with, the model's configured ones under the request's:
    // what a repeat of the request needs beside its text.
    span.in_scope(|| tracing::info!(tts.language = scope.language, tts.settings = %serde_json::Value::Object(settings), "Stream opened"));
    crate::log::enter(id, span.clone());
    let outlet = Outlet::new(tx, id, span, entry.model.sample_rate(), streams(entry.id) + 1);
    match Request::new(id, entry.id, entry.model.text_input(), resolution, scope, entry.model.sample_rate(), params, outlet) {
        Ok(request) => Ok((Request { origin, ..request }, rx)),
        Err(error) => {
            let _ = entry.model.close(id);
            Err(error)
        }
    }
}
