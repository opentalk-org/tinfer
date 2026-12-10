//! A model's adapters on the admin port: weights that change how the model speaks, each
//! with voices of its own. A voice of an adapter is removed as any other voice is.

use std::collections::HashMap;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;

use super::{Admin, AdminError, RECORDING_BYTES};
use crate::{Error, Recording};

/// The largest file an adapter is taken from.
const ADAPTER_BYTES: usize = 1 << 30;

#[derive(Serialize)]
struct AdapterView {
    adapter: String,
    voices: Vec<String>,
}

pub(super) fn routes() -> Router<Admin> {
    Router::new()
        .route("/admin/models/{id}/adapters", get(list))
        .route("/admin/models/{id}/adapters/{adapter}", post(add).delete(remove).layer(DefaultBodyLimit::max(ADAPTER_BYTES)))
        .route("/admin/models/{id}/adapters/{adapter}/voices/{voice}", post(add_voice).layer(DefaultBodyLimit::max(RECORDING_BYTES)))
}

async fn list(State(admin): State<Admin>, Path(id): Path<String>) -> Result<Json<Vec<AdapterView>>, AdminError> {
    let adapters = admin.engine.adapters(&id).await?;
    Ok(Json(adapters.into_iter().map(|(adapter, voices)| AdapterView { adapter, voices }).collect()))
}

/// Takes the adapter in the body, a file of the model's own kind. Responds once it is
/// served; it has no voices until they are added.
async fn add(State(admin): State<Admin>, Path((id, adapter)): Path<(String, String)>, body: Bytes) -> Result<StatusCode, AdminError> {
    if body.is_empty() {
        return Err(Error::Validation("the body is the adapter's file".into()).into());
    }
    admin.engine.add_adapter(&id, &adapter, body.to_vec()).await?;
    Ok(StatusCode::CREATED)
}

async fn remove(State(admin): State<Admin>, Path((id, adapter)): Path<(String, String)>) -> Result<StatusCode, AdminError> {
    admin.engine.remove_adapter(&id, &adapter).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Makes a voice that speaks with the adapter from the recording in the body, as a voice
/// of the model's own is made.
async fn add_voice(
    State(admin): State<Admin>,
    Path((id, adapter, voice)): Path<(String, String, String)>,
    Query(query): Query<HashMap<String, String>>,
    body: Bytes,
) -> Result<StatusCode, AdminError> {
    if body.is_empty() {
        return Err(Error::Validation("the body is the recording to make the voice from".into()).into());
    }
    admin.engine.add_adapter_voice(&id, &adapter, &voice, Recording { audio: body.to_vec(), text: query.get("text").cloned() }).await?;
    Ok(StatusCode::CREATED)
}
