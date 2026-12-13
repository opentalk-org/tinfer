//! The speech cache on the admin port: what it holds, and dropping entries so that their
//! requests are rendered anew.

use std::collections::HashMap;
use std::time::UNIX_EPOCH;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::{Map, Value};

use super::{Admin, AdminError};
use crate::{AlignmentType, CacheEntry, CacheFilter, Error};

#[derive(Serialize)]
struct EntryView {
    /// The entry's number in hexadecimal: a JSON number does not hold all of its digits.
    id: String,
    model: String,
    voice: String,
    language: String,
    text: String,
    settings: Map<String, Value>,
    alignment: &'static str,
    audio_seconds: f64,
    bytes: usize,
    hits: u64,
    last_used_unix_ms: u64,
}

impl From<CacheEntry> for EntryView {
    fn from(entry: CacheEntry) -> Self {
        let alignment = match entry.alignment {
            AlignmentType::Word => "word",
            AlignmentType::Char => "char",
            AlignmentType::Phoneme => "phoneme",
            AlignmentType::None => "none",
        };
        Self {
            id: format!("{:016x}", entry.id),
            model: entry.model,
            voice: entry.voice,
            language: entry.language,
            text: entry.text,
            settings: entry.settings,
            alignment,
            audio_seconds: entry.audio.as_secs_f64(),
            bytes: entry.bytes,
            hits: entry.hits,
            last_used_unix_ms: entry.last_used.duration_since(UNIX_EPOCH).expect("the clock is past 1970").as_millis() as u64,
        }
    }
}

#[derive(Serialize)]
struct CacheView {
    entries: Vec<EntryView>,
    bytes: usize,
    max_bytes: usize,
}

#[derive(Serialize)]
struct Purged {
    removed: usize,
}

pub(super) fn routes() -> Router<Admin> {
    Router::new().route("/admin/cache", get(list).delete(purge)).route("/admin/cache/{id}", delete(remove))
}

async fn list(State(admin): State<Admin>) -> Result<Json<CacheView>, AdminError> {
    let status = admin.engine.cache().await?;
    Ok(Json(CacheView { entries: status.entries.into_iter().map(EntryView::from).collect(), bytes: status.bytes, max_bytes: status.max_bytes }))
}

async fn remove(State(admin): State<Admin>, Path(id): Path<String>) -> Result<StatusCode, AdminError> {
    let id = u64::from_str_radix(&id, 16).map_err(|_| Error::Validation("a cache entry id is a hexadecimal number".into()))?;
    admin.engine.remove_cached(id).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Drops the entries of `model` and `voice` in the query; with neither, every entry.
async fn purge(State(admin): State<Admin>, Query(query): Query<HashMap<String, String>>) -> Result<Json<Purged>, AdminError> {
    if let Some(field) = query.keys().find(|key| !["model", "voice"].contains(&key.as_str())) {
        return Err(Error::Validation(format!("unsupported query parameter: {field}")).into());
    }
    let filter = CacheFilter { model: query.get("model").cloned(), voice: query.get("voice").cloned() };
    Ok(Json(Purged { removed: admin.engine.purge_cache(filter).await? }))
}
