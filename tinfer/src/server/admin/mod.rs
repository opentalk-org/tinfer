mod cache;
mod server;
mod variants;

pub use server::AdminServer;

use std::collections::HashMap;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;

use crate::{AsyncEngine, Error, InstanceInfo, InstanceState, ModelConfig, Recording};

/// The largest recording a voice is made from.
const RECORDING_BYTES: usize = 64 << 20;

#[derive(Clone)]
struct Admin {
    engine: AsyncEngine,
    drain_timeout: Duration,
}

#[derive(Serialize)]
struct InstanceView {
    instance: u64,
    state: &'static str,
    streams: usize,
    config: ModelConfig,
}

impl From<InstanceInfo> for InstanceView {
    fn from(info: InstanceInfo) -> Self {
        let state = match info.state {
            InstanceState::Ready => "ready",
            InstanceState::Draining => "draining",
        };
        Self { instance: info.instance, state, streams: info.streams, config: info.config }
    }
}

struct AdminError(StatusCode, String);

impl From<Error> for AdminError {
    fn from(error: Error) -> Self {
        let status = match error {
            Error::Validation(_) | Error::Unsupported { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            Error::Catalog(_) => StatusCode::NOT_FOUND,
            Error::Cancelled | Error::Inference(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Error::Busy(_) | Error::Shutdown => StatusCode::SERVICE_UNAVAILABLE,
        };
        Self(status, error.to_string())
    }
}

impl IntoResponse for AdminError {
    fn into_response(self) -> Response {
        tracing::warn!(rpc.system = "admin", http.response.status_code = self.0.as_u16(), error.message = self.1, "Request refused");
        (self.0, Json(serde_json::json!({"detail": {"status": self.0.as_u16(), "message": self.1}}))).into_response()
    }
}

fn router(engine: AsyncEngine, drain_timeout: Duration) -> Router {
    Router::new()
        .route("/admin/models", get(list).post(load))
        .route("/admin/models/{id}", get(show).delete(unload))
        .route("/admin/models/{id}/reload", post(reload))
        .route("/admin/models/{id}/voices/{voice}", post(add_voice).delete(remove_voice).layer(DefaultBodyLimit::max(RECORDING_BYTES)))
        .merge(variants::routes())
        .merge(cache::routes())
        .with_state(Admin { engine, drain_timeout })
}

async fn list(State(admin): State<Admin>) -> Result<Json<Vec<InstanceView>>, AdminError> {
    Ok(Json(admin.engine.instances().await?.into_iter().map(InstanceView::from).collect()))
}

async fn show(State(admin): State<Admin>, Path(id): Path<String>) -> Result<Json<Vec<InstanceView>>, AdminError> {
    let instances = instances_of(&admin, &id).await?;
    if instances.is_empty() {
        return Err(Error::Catalog(format!("model not found: {id}")).into());
    }
    Ok(Json(instances))
}

async fn load(State(admin): State<Admin>, Json(config): Json<ModelConfig>) -> Result<(StatusCode, Json<Vec<InstanceView>>), AdminError> {
    let id = config.id.clone();
    admin.engine.load_model(config).await?;
    Ok((StatusCode::CREATED, Json(instances_of(&admin, &id).await?)))
}

/// Loads a fresh instance from the given configuration, or from the serving one when the body
/// is empty, then drains the old instances. Responds once they are removed.
async fn reload(
    State(admin): State<Admin>,
    Path(id): Path<String>,
    Query(query): Query<HashMap<String, String>>,
    body: Bytes,
) -> Result<Json<Vec<InstanceView>>, AdminError> {
    let config = if body.is_empty() {
        serving_config(&admin, &id).await?
    } else {
        serde_json::from_slice::<ModelConfig>(&body).map_err(|error| Error::Validation(format!("invalid model configuration: {error}")))?
    };
    if config.id != id {
        return Err(Error::Validation(format!("configuration id {} does not match {id}", config.id)).into());
    }
    admin.engine.reload_model(config, drain_timeout(&admin, &query)?).await?;
    Ok(Json(instances_of(&admin, &id).await?))
}

async fn unload(
    State(admin): State<Admin>,
    Path(id): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Result<StatusCode, AdminError> {
    admin.engine.unload_model(&id, drain_timeout(&admin, &query)?).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// Makes a voice from the recording in the body, a sound file; `text` in the query is what
/// it says, for models that need the transcript. Responds once the voice is served.
async fn add_voice(
    State(admin): State<Admin>,
    Path((id, voice)): Path<(String, String)>,
    Query(query): Query<HashMap<String, String>>,
    body: Bytes,
) -> Result<StatusCode, AdminError> {
    if body.is_empty() {
        return Err(Error::Validation("the body is the recording to make the voice from".into()).into());
    }
    admin.engine.add_voice(&id, &voice, Recording { audio: body.to_vec(), text: query.get("text").cloned() }).await?;
    Ok(StatusCode::CREATED)
}

async fn remove_voice(State(admin): State<Admin>, Path((id, voice)): Path<(String, String)>) -> Result<StatusCode, AdminError> {
    admin.engine.remove_voice(&id, &voice).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn instances_of(admin: &Admin, id: &str) -> Result<Vec<InstanceView>, AdminError> {
    Ok(admin.engine.instances().await?.into_iter().filter(|info| info.config.id == id).map(InstanceView::from).collect())
}

async fn serving_config(admin: &Admin, id: &str) -> Result<ModelConfig, AdminError> {
    admin
        .engine
        .instances()
        .await?
        .into_iter()
        .find(|info| info.config.id == id && info.state == InstanceState::Ready)
        .map(|info| info.config)
        .ok_or_else(|| Error::Catalog(format!("model not found: {id}")).into())
}

/// `drain_timeout_ms` in the query overrides the configured drain timeout.
fn drain_timeout(admin: &Admin, query: &HashMap<String, String>) -> Result<Duration, AdminError> {
    match query.get("drain_timeout_ms") {
        Some(value) => value
            .parse()
            .map(Duration::from_millis)
            .map_err(|_| Error::Validation("drain_timeout_ms must be a non-negative integer".into()).into()),
        None => Ok(admin.drain_timeout),
    }
}
