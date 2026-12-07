use std::time::{Duration, Instant};

use crossbeam_channel::Sender;

use super::engine::Delivery;
use super::registry::{EntryId, Registry};
use super::request::Request;
use super::scheduler::close_session;
use crate::{Error, Result};

/// Instances waiting for their streams to end before removal; `reply` answers the unload or reload.
pub(crate) struct Drain {
    model: String,
    entries: Vec<EntryId>,
    deadline: Instant,
    reply: Sender<Result<()>>,
}

/// Stops new streams on every instance of `model` except `keep` and schedules their removal.
pub(crate) fn begin(
    registry: &mut Registry,
    drains: &mut Vec<Drain>,
    model: &str,
    keep: Option<EntryId>,
    timeout: Duration,
    reply: Sender<Result<()>>,
) {
    let entries = registry.drain(model, keep);
    if entries.is_empty() {
        let _ = reply.send(Err(Error::Catalog(format!("model not found: {model}"))));
        return;
    }
    drains.push(Drain { model: model.to_owned(), entries, deadline: Instant::now() + timeout, reply });
}

/// Removes drained instances. At the deadline the remaining streams fail; a step still in
/// flight closes its session on completion through the call's own model handle.
pub(crate) fn settle(registry: &mut Registry, requests: &mut Vec<Request>, drains: &mut Vec<Drain>) {
    let now = Instant::now();
    drains.retain(|drain| {
        let working = requests.iter().any(|request| drain.entries.contains(&request.entry) && (!request.cancelled || request.in_flight));
        if working && now < drain.deadline {
            return true;
        }
        requests.retain_mut(|request| {
            if !drain.entries.contains(&request.entry) {
                return true;
            }
            close_session(request, registry.entry(request.entry).model.as_ref());
            if !request.cancelled {
                let _ = request.output.send(Delivery::Error(Error::Catalog(format!("model unloaded: {}", drain.model))));
            }
            false
        });
        registry.remove(&drain.entries);
        let _ = drain.reply.send(Ok(()));
        false
    });
}

pub(crate) fn next_deadline(drains: &[Drain]) -> Option<Instant> {
    drains.iter().map(|drain| drain.deadline).min()
}
