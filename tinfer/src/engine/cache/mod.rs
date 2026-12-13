//! The audio of whole requests, kept in memory so that a request asked for again is answered
//! without the model. Only a request that reaches its stream in one piece is looked up: text
//! that arrives in parts is cut by when it arrives, so no two such streams are alike.

mod capture;
mod key;
mod serve;
mod store;

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use crossbeam_channel::Sender;
use serde_json::{Map, Value};

pub(crate) use capture::Capture;
pub(crate) use key::Origin;
pub(crate) use serve::{keep, last};
pub(crate) use store::Cache;
use store::Stored;

use super::engine::{Engine, Message};
use crate::{AlignmentType, Error, Result};

/// Which entries a removal takes: every one, or those of a model, of a voice, or of both.
#[derive(Clone, Debug, Default)]
pub struct CacheFilter {
    /// A model, or one variant of it as `model/variant`.
    pub model: Option<String>,
    pub voice: Option<String>,
}

/// A cached request: what it asked for and the audio kept for it.
#[derive(Clone, Debug)]
pub struct CacheEntry {
    pub id: u64,
    pub model: String,
    pub voice: String,
    pub language: String,
    /// The request's text without its markup.
    pub text: String,
    pub settings: Map<String, Value>,
    pub alignment: AlignmentType,
    pub audio: Duration,
    pub bytes: usize,
    pub hits: u64,
    pub last_used: SystemTime,
}

#[derive(Clone, Debug)]
pub struct CacheStatus {
    /// The most recently used first.
    pub entries: Vec<CacheEntry>,
    pub bytes: usize,
    pub max_bytes: usize,
}

/// An entry as the coordinator lists it, with what never changes of it shared.
pub(crate) struct Listed {
    id: u64,
    stored: Arc<Stored>,
    hits: u64,
    last_used: SystemTime,
}

pub(crate) enum Query {
    List(Sender<Result<(Vec<Listed>, usize, usize)>>),
    Remove(u64, Sender<Result<()>>),
    Purge(CacheFilter, Sender<Result<usize>>),
}

fn disabled() -> Error {
    Error::Validation("the cache is disabled".into())
}

pub(crate) fn answer(cache: &mut Option<Cache>, query: Query) {
    match query {
        Query::List(reply) => {
            let _ = reply.send(cache.as_ref().map(Cache::list).ok_or_else(disabled));
        }
        Query::Remove(id, reply) => {
            let removed = cache.as_mut().ok_or_else(disabled).and_then(|cache| match cache.remove(id) {
                true => Ok(()),
                false => Err(Error::Catalog(format!("cache entry not found: {id:016x}"))),
            });
            let _ = reply.send(removed);
        }
        // A voice or a model that changes asks for this whether or not anything is cached.
        Query::Purge(filter, reply) => {
            let _ = reply.send(Ok(cache.as_mut().map_or(0, |cache| cache.purge(&filter))));
        }
    }
}

impl Engine {
    /// The cached requests. The entries are put together on the caller's thread, so that a
    /// long list holds up no stream.
    pub fn cache(&self) -> Result<CacheStatus> {
        let (listed, bytes, max_bytes) = self.ask(|reply| Message::Cache(Query::List(reply)))?;
        let entries = listed
            .into_iter()
            .map(|Listed { id, stored, hits, last_used }| CacheEntry {
                id,
                model: stored.key.name(),
                voice: stored.key.voice.clone(),
                language: stored.key.language.clone(),
                text: stored.key.text(),
                settings: stored.key.settings.clone(),
                alignment: stored.key.alignment,
                audio: stored.audio,
                bytes: stored.bytes,
                hits,
                last_used,
            })
            .collect();
        Ok(CacheStatus { entries, bytes, max_bytes })
    }

    /// Drops one cached request, so that it is rendered anew the next time it is asked for.
    pub fn remove_cached(&self, id: u64) -> Result<()> {
        self.ask(|reply| Message::Cache(Query::Remove(id, reply)))
    }

    /// Drops the cached requests a filter names and says how many they were.
    pub fn purge_cache(&self, filter: CacheFilter) -> Result<usize> {
        self.ask(|reply| Message::Cache(Query::Purge(filter, reply)))
    }

    /// Drops what was rendered with the model's voice or variant of this name, which is
    /// another one now or gone.
    pub(crate) fn uncache(&self, model: &str, name: &str) -> Result<()> {
        self.purge_cache(CacheFilter { model: Some(model.to_owned()), voice: Some(name.to_owned()) })?;
        self.purge_cache(CacheFilter { model: Some(format!("{model}/{name}")), voice: None })?;
        Ok(())
    }
}
