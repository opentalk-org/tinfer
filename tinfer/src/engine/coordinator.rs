use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};

use super::caller;
use super::engine::{Delivery, Instance, InstanceInfo, InstanceState, Message};
use super::lifecycle::{self, Drain};
use super::registry::{EntryId, Registry};
use super::request::Request;
use super::scheduler::{close_session, dispatch, find_request, next_wait};
use super::timeline::Event;
use crate::models::{Model, Scope, SessionSpec};
use crate::text::Chunker;
use crate::{Error, Result, StreamParams};

/// Everything the coordinator thread owns.
struct State {
    registry: Registry,
    requests: Vec<Request>,
    drains: Vec<Drain>,
    next_id: u64,
    /// Handed to each instance's step loop for its completions.
    tx: Sender<Message>,
}

impl State {
    fn add(&mut self, instance: Instance) -> EntryId {
        let (work, join) = caller::spawn(self.tx.clone());
        self.registry.add(instance.model, instance.config, work, join)
    }
}

pub(super) fn coordinate(instances: Vec<Instance>, rx: Receiver<Message>, tx: Sender<Message>, batch_wait: Duration) {
    let mut state = State { registry: Registry::default(), requests: Vec::new(), drains: Vec::new(), next_id: 1, tx };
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
        dispatch(&mut state.registry, &mut state.requests, batch_wait);
        lifecycle::settle(&mut state.registry, &mut state.requests, &mut state.drains);
    }
    // Step loops blocked on sending a completion fail once the receiver is gone, so joining cannot deadlock.
    drop(rx);
    state.registry.shutdown();
}

fn process(message: Message, state: &mut State) -> bool {
    let State { registry, requests, drains, next_id, .. } = state;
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
        Message::Voices(model, reply) => {
            let _ = reply.send(registry.voices(&model));
        }
        Message::Create(model, voice, params, text, reply) => {
            let id = *next_id;
            *next_id += 1;
            let result = create(registry, requests, id, &model, &voice, params).map(|(mut request, rx)| {
                if let Some(text) = text {
                    request.append(text);
                    request.forced = true;
                }
                requests.push(request);
                (id, rx)
            });
            let _ = reply.send(result);
        }
        Message::Append(id, text, reply) => {
            let result = find_request(requests, id).map(|request| request.append(text));
            let _ = reply.send(result);
        }
        Message::Insert(id, event, reply) => {
            let result = find_request(requests, id).map(|request| request.insert(event));
            let _ = reply.send(result);
        }
        Message::Scope(id, scope, reply) => {
            let result = find_request(requests, id).and_then(|request| {
                let chunker = check_scope(registry.entry(request.entry).model.as_ref(), &scope)?;
                request.insert(Event::Scope(scope, chunker));
                Ok(())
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
            let result = find_request(requests, id).map(|request| close_session(request, registry.entry(request.entry).model.as_ref()));
            if result.is_ok() {
                requests.retain(|request| request.id != id);
            }
            let _ = reply.send(result);
        }
        Message::Complete(call, result) => super::completion::complete(registry, requests, call, result),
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
) -> Result<(Request, crossbeam_channel::Receiver<Delivery>)> {
    let entry = registry.assign(model, |entry| requests.iter().filter(|request| request.entry == entry).count())?;
    let overrides = params.model.as_object().ok_or_else(|| Error::Validation("model request settings must be an object".into()))?;
    let mut settings = entry.settings.clone();
    settings.extend(overrides.clone());
    let language =
        params.language.clone().filter(|language| !language.is_empty()).unwrap_or_else(|| entry.model.info().default_language.clone());
    let scope = Scope { voice: voice.to_owned(), language };
    check_scope(entry.model.as_ref(), &scope)?;
    entry.model.open(id, &SessionSpec { alignment: params.alignment_type, settings: &settings })?;
    // A stalled consumer must not block control messages for every stream.
    let (tx, rx) = unbounded();
    match Request::new(id, entry.id, entry.model.text_input(), scope, entry.model.sample_rate(), params, tx) {
        Ok(request) => Ok((request, rx)),
        Err(error) => {
            let _ = entry.model.close(id);
            Err(error)
        }
    }
}

/// Every voice and language a stream renders with is checked before its text is accepted.
fn check_scope(model: &dyn Model, scope: &Scope) -> Result<Chunker> {
    if !model.voices().contains(&scope.voice) {
        return Err(Error::Catalog(format!("voice not found: {}", scope.voice)));
    }
    if !model.info().supported_languages.contains(&scope.language) {
        return Err(Error::Validation(format!("model {} does not support language: {}", model.info().model_id, scope.language)));
    }
    Chunker::new(&scope.language)
}
